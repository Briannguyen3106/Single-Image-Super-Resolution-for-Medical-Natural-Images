"""Read exact RGB pixels from Lesson 24's immutable DIV2K input.

Use a separate cache root for a different source package at the same paths.
Only complete .npy files are shared between workers.
"""

from collections import OrderedDict
import hashlib
import io
import os
from pathlib import Path
import shutil
import time
import uuid
from zipfile import BadZipFile

import numpy as np
from PIL import Image


READER_FIELDS = (
    "png_read_seconds", "png_decode_seconds", "cache_open_seconds",
    "cache_write_seconds", "crop_seconds", "png_decodes", "disk_cache_reads",
    "memory_hits", "cache_writes", "cache_write_skips", "cache_errors",
)


class TrainingImageStore:
    """Return read-only HWC uint8 arrays and per-read timing and work counts."""

    def __init__(self, cache_root, max_open=64, reserve_mb=1024, memory_mb=512):
        if max_open < 0 or reserve_mb < 0 or memory_mb < 0:
            raise ValueError("Image cache limits must be nonnegative.")
        self._root = Path(cache_root)
        self._max_open = max_open
        self._reserve_bytes = int(reserve_mb * 1024**2)
        self._memory_limit = int(memory_mb * 1024**2)
        self._memory_bytes = 0
        self._mapped = OrderedDict()
        self._memory = OrderedDict()

    def read(self, path):
        stats = dict.fromkeys(READER_FIELDS, 0.0)
        source = Path(os.path.abspath(path))
        for items in (self._mapped, self._memory):
            if source in items:
                items.move_to_end(source)
                stats["memory_hits"] = 1.0
                return items[source], stats

        key = hashlib.sha256(os.fsencode(source)).hexdigest()
        target = self._root / (key + ".npy")
        started = time.perf_counter()
        try:
            array = np.load(target, mmap_mode="r", allow_pickle=False)
            if not isinstance(array, np.memmap):
                array.close()  # np.load also recognizes .npz archives.
                raise ValueError("Expected a memory-mapped .npy image.")
            if (array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3
                    or array.size == 0):
                del array
                raise ValueError("Expected a nonempty HWC uint8 RGB image.")
        except FileNotFoundError:
            pass
        except (OSError, ValueError, EOFError, TypeError, OverflowError, BadZipFile):
            stats["cache_errors"] += 1.0
        else:
            stats["disk_cache_reads"] = 1.0
            self._mapped[source] = array
            if len(self._mapped) > self._max_open:
                self._mapped.popitem(last=False)
            return array, stats
        finally:
            stats["cache_open_seconds"] = time.perf_counter() - started

        started = time.perf_counter()
        encoded = source.read_bytes()
        stats["png_read_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        with Image.open(io.BytesIO(encoded)) as image:
            if image.mode != "RGB":
                raise ValueError(f"Expected an RGB PNG at {source}, got mode {image.mode}.")
            array = np.asarray(image, dtype=np.uint8)
        array.setflags(write=False)
        stats["png_decode_seconds"] = time.perf_counter() - started
        stats["png_decodes"] = 1.0

        if not self._publish(target, array, stats) and array.nbytes <= self._memory_limit:
            while self._memory_bytes + array.nbytes > self._memory_limit:
                _, evicted = self._memory.popitem(last=False)
                self._memory_bytes -= evicted.nbytes
            self._memory[source] = array
            self._memory_bytes += array.nbytes
        return array, stats

    def _publish(self, target, array, stats):
        started = time.perf_counter()
        temporary = None
        try:
            self._root.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(self._root).free < self._reserve_bytes + array.nbytes:
                stats["cache_write_skips"] = 1.0
                return False

            candidate = target.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
            with candidate.open("xb") as stream:
                temporary = candidate
                np.save(stream, array, allow_pickle=False)
            os.replace(temporary, target)
            temporary = None
            stats["cache_writes"] = 1.0
            return True
        except OSError:
            stats["cache_errors"] += 1.0
            return False
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    stats["cache_errors"] += 1.0
            stats["cache_write_seconds"] = time.perf_counter() - started

import random
import torch
from torch.utils.data import Dataset, Sampler
class PairedSamples(Dataset):
    def __init__(self):
        self.images = TrainingImageStore(TRAIN_STORE_PATH, max_open=TRAIN_MEMMAP_OPEN,
            reserve_mb=CACHE_RESERVE_MB, memory_mb=TRAIN_FALLBACK_MB)

    def __len__(self):
        return TOTAL * CONFIG['batch_size']

    def __getitem__(self, sample_index):
        digest = hashlib.sha256(f"lesson24:{CONFIG['seed']}:{sample_index}".encode()).digest()
        rng = random.Random(int.from_bytes(digest[:16], 'little'))
        image_id = SPLIT['train_ids'][rng.randrange(len(SPLIT['train_ids']))]
        low, low_stats = self.images.read(LR_DIR/f'{image_id}x4.png')
        started = time.perf_counter()
        x, y = rng.randrange(low.shape[1]-31), rng.randrange(low.shape[0]-31)
        lr = np.array(low[y:y+32,x:x+32], dtype=np.float32)/255
        crop_seconds = time.perf_counter()-started
        high, high_stats = self.images.read(HR_DIR/f'{image_id}.png')
        started = time.perf_counter()
        hr = np.array(high[4*y:4*(y+32),4*x:4*(x+32)], dtype=np.float32)/255
        flips = [rng.random() < .5 for _ in range(3)]
        if flips[0]: lr,hr = lr[:,::-1],hr[:,::-1]
        if flips[1]: lr,hr = lr[::-1],hr[::-1]
        if flips[2]: lr,hr = lr.transpose(1,0,2),hr.transpose(1,0,2)
        stats = {key:low_stats[key]+high_stats[key] for key in READER_FIELDS}
        stats['crop_seconds'] += crop_seconds+time.perf_counter()-started
        return {'lr':torch.from_numpy(lr.transpose(2,0,1).copy()),
                'hr':torch.from_numpy(hr.transpose(2,0,1).copy()),
                'sample_index':sample_index, 'image_id':image_id,
                'input_profile':np.asarray([stats[key] for key in READER_FIELDS],dtype=np.float64)}

class UpdateBatches(Sampler):
    def __init__(self, completed, target):
        self.completed, self.target = completed, target
    def __iter__(self):
        for update_index in range(self.completed, self.target):
            yield list(range(update_index*16, (update_index+1)*16))
    def __len__(self):
        return self.target-self.completed
