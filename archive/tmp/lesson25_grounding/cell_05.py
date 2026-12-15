from collections import OrderedDict

CATALOG_SHA = '09c150946576608221c5f6fc970edbb576bec298e15abb3d8641cb05430aa12e'

def prepare_data():
    hr_override, lr_override = globals().get('HR_DIR_OVERRIDE'), globals().get('LR_DIR_OVERRIDE')
    if hr_override is not None or lr_override is not None:
        if hr_override is None or lr_override is None:
            raise ValueError('Đặt cả HR_DIR_OVERRIDE và LR_DIR_OVERRIDE.')
        return Path(hr_override), Path(lr_override)
    root = Path(DATA_ROOT_OVERRIDE) if DATA_ROOT_OVERRIDE is not None else Path('/kaggle/input')
    print('Tìm thư mục ảnh trong:', root, flush=True)
    hr_dirs, lr_dirs, archives = set(), set(), []
    for directory, _, names in os.walk(root):
        folder = Path(directory)
        parts = set(folder.parts)
        if '0001.png' in names and 'DIV2K_train_HR' in parts:
            hr_dirs.add(folder)
        if '0001x4.png' in names and parts & {'DIV2K_train_LR_bicubic', 'DIV2K_train_LR_bicubic_X4'}:
            lr_dirs.add(folder)
        archives.extend(folder/name for name in names if name.lower().endswith('.zip'))
    if len(hr_dirs) == len(lr_dirs) == 1:
        return next(iter(hr_dirs)), next(iter(lr_dirs))
    if hr_dirs or lr_dirs:
        raise ValueError(f'Chọn đúng một bộ HR/LR bằng DATA_ROOT_OVERRIDE. HR={hr_dirs}; LR={lr_dirs}')
    # Chỉ chép PNG cần thiết. File .part không được coi là ảnh đã hoàn tất.
    images = []
    for archive in sorted(archives):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                parts = info.filename.replace('\\', '/').split('/')
                name = parts[-1]
                if len(name) == 8 and name[:4].isdigit() and name.endswith('.png') and ('DIV2K_train_HR' in parts or archive.stem == 'DIV2K_train_HR'):
                    images.append((archive, info.filename, 'DIV2K_train_HR/'+name, info.file_size))
                elif len(name) == 10 and name[:4].isdigit() and name.endswith('x4.png') and (set(parts) & {'DIV2K_train_LR_bicubic', 'DIV2K_train_LR_bicubic_X4'} or archive.stem == 'DIV2K_train_LR_bicubic_X4'):
                    images.append((archive, info.filename, 'DIV2K_train_LR_bicubic/X4/'+name, info.file_size))
    if not images:
        raise FileNotFoundError('Gắn gói DIV2K Input đã cung cấp vào Notebook24.')
    if len({item[2] for item in images}) != len(images):
        raise ValueError('Chỉ gắn một gói ảnh DIV2K; đang có nhiều bản ảnh cùng tên trong Input.')
    # Dùng lại thư mục của các bản Notebook24 trước, không đọc CRC từng ảnh.
    candidates = [p for pattern in ('data_*', 'div2k_zip_*', 'images_*') for p in TEMP.glob(pattern)
                  if (p/'DIV2K_train_HR').is_dir() and (p/'DIV2K_train_LR_bicubic/X4').is_dir()]
    key = hashlib.sha256(json.dumps([[str(p),p.stat().st_size,p.stat().st_mtime_ns] for p in sorted(archives)]).encode()).hexdigest()[:16]
    dest = max(candidates, key=lambda p: sum(1 for _ in p.rglob('*.png'))) if candidates else TEMP/('images_'+key)
    dest.mkdir(parents=True, exist_ok=True)
    opened, reused = {}, 0
    started = time.monotonic()
    try:
        for number, (archive, member, relative, size) in enumerate(images, 1):
            target = dest/relative
            if target.is_file() and target.stat().st_size == size:
                reused += 1
            else:
                require_time(180)
                target.parent.mkdir(parents=True, exist_ok=True)
                if archive not in opened:
                    opened[archive] = zipfile.ZipFile(archive)
                partial = target.with_name(target.name+'.part')
                with opened[archive].open(member) as source, partial.open('wb') as out:
                    shutil.copyfileobj(source, out, length=1024*1024)
                os.replace(partial, target)
            if number % 100 == 0 or number == len(images):
                print(f'Chuẩn bị ảnh {number}/{len(images)} | dùng lại {reused} | {time.monotonic()-started:.1f}s', flush=True)
    finally:
        for z in opened.values():
            z.close()
    return dest/'DIV2K_train_HR', dest/'DIV2K_train_LR_bicubic/X4'

class ImageCache:
    """Giải mã ảnh khi cần, giữ uint8 trong RAM có giới hạn; không đọc trước toàn dataset."""
    def __init__(self, megabytes):
        self.limit = int(megabytes*1024**2)
        self.bytes = 0
        self.items = OrderedDict()

    def get(self, path):
        key = str(path)
        if key in self.items:
            self.items.move_to_end(key)
            return self.items[key]
        with Image.open(path) as image:
            array = np.array(image, dtype=np.uint8)
        if array.nbytes <= self.limit:
            while self.items and self.bytes + array.nbytes > self.limit:
                _, old = self.items.popitem(last=False)
                self.bytes -= old.nbytes
            self.items[key] = array
            self.bytes += array.nbytes
        return array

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

TRAINING_READER_SOURCE = '"""Read exact RGB pixels from Lesson 24\'s immutable DIV2K input.\n\nUse a separate cache root for a different source package at the same paths.\nOnly complete .npy files are shared between workers.\n"""\n\nfrom collections import OrderedDict\nimport hashlib\nimport io\nimport os\nfrom pathlib import Path\nimport shutil\nimport time\nimport uuid\nfrom zipfile import BadZipFile\n\nimport numpy as np\nfrom PIL import Image\n\n\nREADER_FIELDS = (\n    "png_read_seconds", "png_decode_seconds", "cache_open_seconds",\n    "cache_write_seconds", "crop_seconds", "png_decodes", "disk_cache_reads",\n    "memory_hits", "cache_writes", "cache_write_skips", "cache_errors",\n)\n\n\nclass TrainingImageStore:\n    """Return read-only HWC uint8 arrays and per-read timing and work counts."""\n\n    def __init__(self, cache_root, max_open=64, reserve_mb=1024, memory_mb=512):\n        if max_open < 0 or reserve_mb < 0 or memory_mb < 0:\n            raise ValueError("Image cache limits must be nonnegative.")\n        self._root = Path(cache_root)\n        self._max_open = max_open\n        self._reserve_bytes = int(reserve_mb * 1024**2)\n        self._memory_limit = int(memory_mb * 1024**2)\n        self._memory_bytes = 0\n        self._mapped = OrderedDict()\n        self._memory = OrderedDict()\n\n    def read(self, path):\n        stats = dict.fromkeys(READER_FIELDS, 0.0)\n        source = Path(os.path.abspath(path))\n        for items in (self._mapped, self._memory):\n            if source in items:\n                items.move_to_end(source)\n                stats["memory_hits"] = 1.0\n                return items[source], stats\n\n        key = hashlib.sha256(os.fsencode(source)).hexdigest()\n        target = self._root / (key + ".npy")\n        started = time.perf_counter()\n        try:\n            array = np.load(target, mmap_mode="r", allow_pickle=False)\n            if not isinstance(array, np.memmap):\n                array.close()  # np.load also recognizes .npz archives.\n                raise ValueError("Expected a memory-mapped .npy image.")\n            if (array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3\n                    or array.size == 0):\n                del array\n                raise ValueError("Expected a nonempty HWC uint8 RGB image.")\n        except FileNotFoundError:\n            pass\n        except (OSError, ValueError, EOFError, TypeError, OverflowError, BadZipFile):\n            stats["cache_errors"] += 1.0\n        else:\n            stats["disk_cache_reads"] = 1.0\n            self._mapped[source] = array\n            if len(self._mapped) > self._max_open:\n                self._mapped.popitem(last=False)\n            return array, stats\n        finally:\n            stats["cache_open_seconds"] = time.perf_counter() - started\n\n        started = time.perf_counter()\n        encoded = source.read_bytes()\n        stats["png_read_seconds"] = time.perf_counter() - started\n        started = time.perf_counter()\n        with Image.open(io.BytesIO(encoded)) as image:\n            if image.mode != "RGB":\n                raise ValueError(f"Expected an RGB PNG at {source}, got mode {image.mode}.")\n            array = np.asarray(image, dtype=np.uint8)\n        array.setflags(write=False)\n        stats["png_decode_seconds"] = time.perf_counter() - started\n        stats["png_decodes"] = 1.0\n\n        if not self._publish(target, array, stats) and array.nbytes <= self._memory_limit:\n            while self._memory_bytes + array.nbytes > self._memory_limit:\n                _, evicted = self._memory.popitem(last=False)\n                self._memory_bytes -= evicted.nbytes\n            self._memory[source] = array\n            self._memory_bytes += array.nbytes\n        return array, stats\n\n    def _publish(self, target, array, stats):\n        started = time.perf_counter()\n        temporary = None\n        try:\n            self._root.mkdir(parents=True, exist_ok=True)\n            if shutil.disk_usage(self._root).free < self._reserve_bytes + array.nbytes:\n                stats["cache_write_skips"] = 1.0\n                return False\n\n            candidate = target.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex}.tmp")\n            with candidate.open("xb") as stream:\n                temporary = candidate\n                np.save(stream, array, allow_pickle=False)\n            os.replace(temporary, target)\n            temporary = None\n            stats["cache_writes"] = 1.0\n            return True\n        except OSError:\n            stats["cache_errors"] += 1.0\n            return False\n        finally:\n            if temporary is not None:\n                try:\n                    temporary.unlink(missing_ok=True)\n                except OSError:\n                    stats["cache_errors"] += 1.0\n            stats["cache_write_seconds"] = time.perf_counter() - started\n\nimport random\nimport torch\nfrom torch.utils.data import Dataset, Sampler\nclass PairedSamples(Dataset):\n    def __init__(self):\n        self.images = TrainingImageStore(TRAIN_STORE_PATH, max_open=TRAIN_MEMMAP_OPEN,\n            reserve_mb=CACHE_RESERVE_MB, memory_mb=TRAIN_FALLBACK_MB)\n\n    def __len__(self):\n        return TOTAL * CONFIG[\'batch_size\']\n\n    def __getitem__(self, sample_index):\n        digest = hashlib.sha256(f"lesson24:{CONFIG[\'seed\']}:{sample_index}".encode()).digest()\n        rng = random.Random(int.from_bytes(digest[:16], \'little\'))\n        image_id = SPLIT[\'train_ids\'][rng.randrange(len(SPLIT[\'train_ids\']))]\n        low, low_stats = self.images.read(LR_DIR/f\'{image_id}x4.png\')\n        started = time.perf_counter()\n        x, y = rng.randrange(low.shape[1]-31), rng.randrange(low.shape[0]-31)\n        lr = np.array(low[y:y+32,x:x+32], dtype=np.float32)/255\n        crop_seconds = time.perf_counter()-started\n        high, high_stats = self.images.read(HR_DIR/f\'{image_id}.png\')\n        started = time.perf_counter()\n        hr = np.array(high[4*y:4*(y+32),4*x:4*(x+32)], dtype=np.float32)/255\n        flips = [rng.random() < .5 for _ in range(3)]\n        if flips[0]: lr,hr = lr[:,::-1],hr[:,::-1]\n        if flips[1]: lr,hr = lr[::-1],hr[::-1]\n        if flips[2]: lr,hr = lr.transpose(1,0,2),hr.transpose(1,0,2)\n        stats = {key:low_stats[key]+high_stats[key] for key in READER_FIELDS}\n        stats[\'crop_seconds\'] += crop_seconds+time.perf_counter()-started\n        return {\'lr\':torch.from_numpy(lr.transpose(2,0,1).copy()),\n                \'hr\':torch.from_numpy(hr.transpose(2,0,1).copy()),\n                \'sample_index\':sample_index, \'image_id\':image_id,\n                \'input_profile\':np.asarray([stats[key] for key in READER_FIELDS],dtype=np.float64)}\n\nclass UpdateBatches(Sampler):\n    def __init__(self, completed, target):\n        self.completed, self.target = completed, target\n    def __iter__(self):\n        for update_index in range(self.completed, self.target):\n            yield list(range(update_index*16, (update_index+1)*16))\n    def __len__(self):\n        return self.target-self.completed\n'
HR_DIR, LR_DIR = prepare_data()
TRAIN_STORE_PATH = TEMP/'decoded_uint8'/CATALOG_SHA[:16]
TRAIN_DATA = PairedSamples()
DATA_SOURCE = {'hr':str(HR_DIR), 'lr':str(LR_DIR), 'catalog_sha256':CATALOG_SHA,
 'identity_basis':'trusted supplied DIV2K package; no runtime content/header audit', 'training_storage':'lossless_uint8_npy_mmap_on_demand'}
print('Dữ liệu sẵn sàng; cache ảnh được tạo khi training cần dùng.', HR_DIR, LR_DIR, sep='\n',flush=True)
