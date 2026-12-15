from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from tools.lesson24_reader import READER_FIELDS, TrainingImageStore


ROOT = Path(__file__).resolve().parents[1]


class TrainingImageStoreTests(unittest.TestCase):
    def setUp(self):
        fixture_root = Path(tempfile.gettempdir()).resolve()
        fixture_root.mkdir(exist_ok=True)
        directory = tempfile.TemporaryDirectory(prefix="lesson24_reader_", dir=fixture_root)
        self.fixture = Path(directory.name).resolve()
        self.fixture.relative_to(fixture_root)
        self.addCleanup(directory.cleanup)
        self.cache = self.fixture / "cache"

    def fixture_image(self, offset=0):
        pixels = np.arange(105, dtype=np.uint8).reshape(5, 7, 3) + offset
        path = self.fixture / f"{offset}.png"
        Image.fromarray(pixels).save(path)
        return path, pixels

    def store(self, **kwargs):
        return TrainingImageStore(self.cache, reserve_mb=0, **kwargs)

    def test_png_and_cached_pixels_match_without_opening_png_again(self):
        path, expected = self.fixture_image()
        reader = self.store()
        self.assertFalse(self.cache.exists())

        cold, cold_stats = reader.read(path)
        np.testing.assert_array_equal(cold, expected)
        self.assertEqual(cold.dtype, np.uint8)
        self.assertFalse(cold.flags.writeable)
        self.assertEqual(cold_stats["png_decodes"], 1.0)
        self.assertEqual(cold_stats["cache_writes"], 1.0)
        self.assertEqual(cold_stats["disk_cache_reads"], 0.0)

        fresh = self.store()
        with (mock.patch.object(Path, "read_bytes", side_effect=AssertionError("Read PNG again")),
              mock.patch.object(Image, "open", side_effect=AssertionError("Decoded PNG again"))):
            same_store, same_store_stats = reader.read(path)
            mapped, mapped_stats = fresh.read(path)
            reused, reused_stats = fresh.read(path)
        np.testing.assert_array_equal(same_store, expected)
        self.assertEqual(same_store_stats["disk_cache_reads"], 1.0)
        np.testing.assert_array_equal(mapped, expected)
        np.testing.assert_array_equal(reused, expected)
        self.assertIsInstance(mapped, np.memmap)
        self.assertEqual(mapped.dtype, np.uint8)
        with self.assertRaises(ValueError):
            mapped[0, 0, 0] = 3
        self.assertEqual(mapped_stats["disk_cache_reads"], 1.0)
        self.assertEqual(mapped_stats["png_decodes"], 0.0)
        self.assertEqual(reused_stats["memory_hits"], 1.0)
        self.assertEqual(reused_stats["disk_cache_reads"], 0.0)
        self.assertEqual(reused_stats["png_decodes"], 0.0)
        for stats in (cold_stats, mapped_stats, reused_stats):
            self.assertEqual(set(stats), set(READER_FIELDS))
            self.assertEqual(stats["crop_seconds"], 0.0)
            self.assertTrue(all(isinstance(value, float) and value >= 0 for value in stats.values()))

    def test_non_rgb_is_rejected_at_decode(self):
        path = self.fixture / "grayscale.png"
        Image.fromarray(np.zeros((5, 7), dtype=np.uint8)).save(path)
        with self.assertRaisesRegex(ValueError, "Expected an RGB PNG"):
            self.store().read(path)
        self.assertFalse(self.cache.exists())

    def test_mapping_lru_keeps_borrowed_views_alive(self):
        first, _ = self.fixture_image(0)
        second, expected = self.fixture_image(1)
        third, _ = self.fixture_image(2)
        reader = self.store(max_open=2)
        for path in (first, second, third):
            reader.read(path)

        reader.read(first)
        borrowed = reader.read(second)[0][1:4, 1:5]
        self.assertEqual(reader.read(first)[1]["memory_hits"], 1.0)
        reader.read(third)
        np.testing.assert_array_equal(borrowed, expected[1:4, 1:5])
        self.assertEqual(reader.read(first)[1]["memory_hits"], 1.0)
        self.assertEqual(reader.read(second)[1]["disk_cache_reads"], 1.0)
        np.testing.assert_array_equal(borrowed, expected[1:4, 1:5])

    def test_interrupted_publish_leaves_only_unrelated_partial(self):
        path, expected = self.fixture_image()
        self.cache.mkdir()
        unrelated = self.cache / "other-worker.123.tmp"
        unrelated.write_bytes(b"partial")

        def interrupt(stream, *_args, **_kwargs):
            stream.write(b"partial")
            raise KeyboardInterrupt

        with mock.patch.object(np, "save", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.store().read(path)
        self.assertEqual(list(self.cache.iterdir()), [unrelated])
        rebuilt, stats = self.store().read(path)
        np.testing.assert_array_equal(rebuilt, expected)
        self.assertEqual(stats["cache_writes"], 1.0)
        self.assertEqual(unrelated.read_bytes(), b"partial")

    def test_invalid_cache_is_repaired_lazily(self):
        path, expected = self.fixture_image()
        self.store().read(path)
        cached_file, = self.cache.glob("*.npy")
        for invalid in (b"\x93NUMPY\x01\x00", np.ones((5, 7, 3), dtype=np.float32)):
            if isinstance(invalid, bytes):
                cached_file.write_bytes(invalid)
            else:
                np.save(cached_file, invalid, allow_pickle=False)
            rebuilt, stats = self.store().read(path)
            np.testing.assert_array_equal(rebuilt, expected)
            self.assertEqual(stats["cache_errors"], 1.0)
            self.assertEqual(stats["png_decodes"], 1.0)
            self.assertEqual(stats["cache_writes"], 1.0)
            np.testing.assert_array_equal(self.store().read(path)[0], expected)

    def test_two_initial_writers_publish_complete_arrays(self):
        path, expected = self.fixture_image()
        ready = Barrier(2)
        save = np.save

        def save_together(*args, **kwargs):
            ready.wait(timeout=10)
            save(*args, **kwargs)

        with mock.patch.object(np, "save", side_effect=save_together):
            with ThreadPoolExecutor(max_workers=2) as pool:
                requests = [pool.submit(self.store().read, path) for _ in range(2)]
                writes = 0
                for request in requests:
                    array, stats = request.result(timeout=15)
                    np.testing.assert_array_equal(array, expected)
                    self.assertEqual(stats["cache_writes"] + stats["cache_errors"], 1.0)
                    writes += stats["cache_writes"]
        self.assertGreaterEqual(writes, 1.0)
        cached_file, = self.cache.iterdir()
        self.assertEqual(cached_file.suffix, ".npy")
        self.assertEqual(self.store().read(path)[1]["disk_cache_reads"], 1.0)
        np.testing.assert_array_equal(np.load(cached_file, allow_pickle=False), expected)

    def test_low_disk_keeps_at_most_the_ram_budget(self):
        first, expected = self.fixture_image(0)
        second, expected_second = self.fixture_image(1)
        reader = self.store(memory_mb=expected.nbytes / 1024**2)
        with mock.patch("tools.lesson24_reader.shutil.disk_usage", return_value=SimpleNamespace(free=0)):
            cold, initial = reader.read(first)
            _, hit = reader.read(first)
            other, _ = reader.read(second)
            rebuilt, after_eviction = reader.read(first)
        np.testing.assert_array_equal(cold, expected)
        np.testing.assert_array_equal(other, expected_second)
        np.testing.assert_array_equal(rebuilt, expected)
        self.assertFalse(cold.flags.writeable)
        self.assertEqual(initial["cache_write_skips"], 1.0)
        self.assertEqual(initial["cache_errors"], 0.0)
        self.assertEqual(hit["memory_hits"], 1.0)
        self.assertEqual(hit["png_decodes"], 0.0)
        self.assertEqual(after_eviction["png_decodes"], 1.0)
        self.assertFalse(list(self.cache.iterdir()))

    def test_write_failure_removes_own_partial_and_keeps_pixels(self):
        path, expected = self.fixture_image()
        reader = self.store()
        with mock.patch("tools.lesson24_reader.os.replace", side_effect=PermissionError):
            array, stats = reader.read(path)
        np.testing.assert_array_equal(array, expected)
        self.assertEqual(stats["cache_errors"], 1.0)
        self.assertEqual(stats["cache_writes"], 0.0)
        self.assertEqual(reader.read(path)[1]["memory_hits"], 1.0)
        self.assertFalse(list(self.cache.iterdir()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
