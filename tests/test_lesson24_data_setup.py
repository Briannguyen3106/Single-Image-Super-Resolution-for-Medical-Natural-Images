"""Only isolated data helpers and tiny filesystem fixtures; never run a notebook cell/model."""
import ast
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT/'lesson_24_msrresnet_baseline_kaggle.ipynb'
notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
tree = ast.parse(''.join(notebook['cells'][5]['source']))
# Compile definitions/imports only: exclude all cell statements, Dataset classes and training.
definitions = ast.Module(body=[n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))], type_ignores=[])
helper = types.ModuleType('isolated_lesson24_data_helpers')
exec(compile(definitions, 'isolated_data_helpers', 'exec'), helper.__dict__)


class DataSetupTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='lesson24_cache_test_', dir=ROOT/'tmp')
        self.root = Path(self.temporary.name).resolve()
        assert self.root.is_relative_to((ROOT/'tmp').resolve())
        self.cache = self.root/'cache'
        self.source = self.root/'source'
        self.source.mkdir()
        self.archive = self.root/'images.zip'
        helper.DATA_ROOT_OVERRIDE = self.source
        helper.TEMP = self.cache
        helper.HR_DIR_OVERRIDE = helper.LR_DIR_OVERRIDE = None
        helper.require_time = lambda reserve=120: None
        helper._DATA_PROGRESS_MARKS = {}
        self.output = io.StringIO()
        self.redirect = contextlib.redirect_stdout(self.output)
        self.redirect.__enter__()

    def tearDown(self):
        self.redirect.__exit__(None, None, None)
        assert self.root.is_relative_to((ROOT/'tmp').resolve())
        self.temporary.cleanup()

    def fake_paths(self, name, lr=False):
        folder = self.source/name
        folder.mkdir(parents=True, exist_ok=True)
        (folder/('0001x4.png' if lr else '0001.png')).write_bytes(b'name-only')
        return folder

    def write_archive(self, missing=None, color=30, destination=None):
        destination = destination or self.archive
        with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_STORED) as z:
            for number in range(1, 4):
                for lr in (False, True):
                    name = (f'DIV2K_train_LR_bicubic/X4/{number:04d}x4.png' if lr else f'DIV2K_train_HR/{number:04d}.png')
                    if name == missing:
                        continue
                    contents = io.BytesIO()
                    Image.new('RGB', (32, 32) if lr else (128, 128), color=(color, number, 60)).save(contents, format='PNG')
                    z.writestr(name, contents.getvalue())
        return destination

    def prepare_zip(self):
        return helper.prepare_zip_data([self.archive], self.cache, image_count=3)

    def test_nested_hr_and_lr_alias(self):
        hr = self.fake_paths('dataset/DIV2K_train_HR/DIV2K_train_HR')
        lr = self.fake_paths('dataset/DIV2K_train_LR_bicubic_X4/DIV2K_train_LR_bicubic/X4', lr=True)
        self.assertEqual(helper.prepare_data(), (hr, lr))

    def test_flat_alias_and_separate_mounts(self):
        hr = self.fake_paths('hr/DIV2K_train_HR')
        lr = self.fake_paths('lr/DIV2K_train_LR_bicubic_X4', lr=True)
        self.assertEqual(helper.prepare_data(), (hr, lr))

    def test_multiple_raw_datasets_rejected(self):
        self.fake_paths('one/DIV2K_train_HR')
        self.fake_paths('two/DIV2K_train_HR')
        self.fake_paths('one/DIV2K_train_LR_bicubic/X4', lr=True)
        with self.assertRaisesRegex(RuntimeError, 'nhiều thư mục'):
            helper.prepare_data()

    def test_partial_raw_dataset_rejected(self):
        self.fake_paths('one/DIV2K_train_HR')
        with self.assertRaisesRegex(RuntimeError, 'chưa tìm đủ'):
            helper.prepare_data()

    def test_explicit_overrides(self):
        hr = self.fake_paths('custom/hr')
        lr = self.fake_paths('custom/lr', lr=True)
        helper.HR_DIR_OVERRIDE, helper.LR_DIR_OVERRIDE = hr, lr
        self.assertEqual(helper.prepare_data(), (hr, lr))

    def test_empty_input_has_clear_message(self):
        with self.assertRaisesRegex(AssertionError, 'Không thấy PNG'):
            helper.prepare_data()

    def test_extract_and_catalog_preserves_original_rows(self):
        self.write_archive()
        hr, lr = self.prepare_zip()
        catalog = helper.build_data_catalog(hr, lr, self.cache, image_count=3)
        expected = [[f'{i:04d}', [128, 128], [32, 32], (hr/f'{i:04d}.png').stat().st_size,
                     (lr/f'{i:04d}x4.png').stat().st_size] for i in range(1, 4)]
        self.assertEqual(catalog, expected)
        self.assertIn('Giải nén / dùng lại', self.output.getvalue())
        self.assertIn('Kiểm cặp HR/LR', self.output.getvalue())

    def test_second_run_opens_no_image_members_and_preserves_mtime(self):
        self.write_archive()
        first = self.prepare_zip()
        image = first[0]/'0001.png'
        before = image.stat().st_mtime_ns
        with mock.patch.object(zipfile.ZipFile, 'open', side_effect=AssertionError('Image member reopened')) as opened:
            self.assertEqual(self.prepare_zip(), first)
        opened.assert_not_called()
        self.assertEqual(image.stat().st_mtime_ns, before)

    def test_controlled_interrupt_resumes_only_missing_files(self):
        self.write_archive()
        calls = 0
        def interrupt(reserve):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise KeyboardInterrupt()
        helper.require_time = interrupt
        with self.assertRaises(KeyboardInterrupt):
            self.prepare_zip()
        journals = list(self.cache.glob('div2k_zip_*/extraction_state.json'))
        self.assertEqual(len(journals), 1)
        self.assertEqual(len(json.loads(journals[0].read_text(encoding='utf-8'))['files']), 2)
        helper.require_time = lambda reserve: None
        original_open = zipfile.ZipFile.open
        with mock.patch.object(zipfile.ZipFile, 'open', autospec=True, side_effect=original_open) as opened:
            self.prepare_zip()
        self.assertEqual(opened.call_count, 4)

    def test_existing_legacy_cache_is_reused_after_crc(self):
        self.write_archive()
        legacy = self.cache/'data_previous_cell'
        with zipfile.ZipFile(self.archive) as z:
            z.extractall(legacy)  # Only test-generated trusted archive.
        with mock.patch.object(zipfile.ZipFile, 'open', side_effect=AssertionError('ZIP image reopened')):
            hr, lr = self.prepare_zip()
        self.assertEqual(hr, legacy/'DIV2K_train_HR')
        self.assertEqual(lr, legacy/'DIV2K_train_LR_bicubic/X4')

    def test_legacy_partial_and_part_file(self):
        self.write_archive()
        legacy = self.cache/'data_partial'
        p = legacy/'DIV2K_train_HR/0001.png'
        p.parent.mkdir(parents=True)
        with zipfile.ZipFile(self.archive) as z:
            p.write_bytes(z.read('DIV2K_train_HR/0001.png'))
        (p.parent/'0002.png.part').write_bytes(b'incomplete')
        hr, _ = self.prepare_zip()
        self.assertEqual(hr, p.parent)
        with Image.open(hr/'0002.png') as im:
            self.assertEqual(im.size, (128, 128))

    def test_modified_cached_image_is_repaired(self):
        self.write_archive()
        hr, _ = self.prepare_zip()
        p = hr/'0001.png'
        p.write_bytes(b'corrupted')
        original_open = zipfile.ZipFile.open
        with mock.patch.object(zipfile.ZipFile, 'open', autospec=True, side_effect=original_open) as opened:
            self.prepare_zip()
        self.assertEqual(opened.call_count, 1)
        with Image.open(p) as im:
            self.assertEqual(im.mode, 'RGB')

    def test_zip_change_uses_new_cache(self):
        self.write_archive()
        first = self.prepare_zip()
        self.write_archive(color=90)
        second = self.prepare_zip()
        self.assertNotEqual(first, second)

    def test_duplicate_zip_images_rejected_before_copy(self):
        self.write_archive()
        other = self.write_archive(destination=self.root/'duplicate.zip')
        with self.assertRaisesRegex(AssertionError, 'Trùng ảnh'):
            helper.prepare_zip_data([self.archive, other], self.cache, image_count=3)
        self.assertFalse(any(self.cache.rglob('*.png')))

    def test_missing_image_rejected_before_copy(self):
        self.write_archive(missing='DIV2K_train_HR/0003.png')
        with self.assertRaisesRegex(AssertionError, 'chưa đủ'):
            self.prepare_zip()
        self.assertFalse(any(self.cache.rglob('*.png')))

    def test_bad_zip_crc_does_not_commit_image(self):
        self.write_archive()
        with zipfile.ZipFile(self.archive) as z:
            info = z.infolist()[0]
        data = bytearray(self.archive.read_bytes())
        offset = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
        data[offset + 10] ^= 1
        self.archive.write_bytes(data)
        with self.assertRaises(zipfile.BadZipFile):
            self.prepare_zip()
        self.assertFalse(any(self.cache.rglob('*.png')))
        journal = next(self.cache.glob('div2k_zip_*/extraction_state.json'))
        self.assertEqual(json.loads(journal.read_text(encoding='utf-8'))['files'], {})

    def test_header_cache_does_not_reopen_unchanged_images(self):
        self.write_archive()
        hr, lr = self.prepare_zip()
        first = helper.build_data_catalog(hr, lr, self.cache, image_count=3)
        with mock.patch.object(helper.Image, 'open', side_effect=AssertionError('Header reopened')):
            second = helper.build_data_catalog(hr, lr, self.cache, image_count=3)
        self.assertEqual(first, second)

    def test_header_change_rechecked_and_invalid_mode_rejected(self):
        self.write_archive()
        hr, lr = self.prepare_zip()
        helper.build_data_catalog(hr, lr, self.cache, image_count=3)
        Image.new('L', (128, 128)).save(hr/'0001.png')
        with self.assertRaises(AssertionError):
            helper.build_data_catalog(hr, lr, self.cache, image_count=3)

    def test_scan_ignores_official_validation_and_limits_progress(self):
        self.fake_paths('valid/DIV2K_valid_HR')
        for i in range(100):
            (self.source/f'unrelated_{i}').mkdir()
        self.assertEqual(helper.find_div2k_image_dirs(self.source), ([], []))
        self.assertLess(len(self.output.getvalue().splitlines()), 10)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    unittest.main(verbosity=2)
