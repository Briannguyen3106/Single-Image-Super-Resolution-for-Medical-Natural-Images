from pathlib import Path
from datetime import datetime, timezone
from PIL import Image
import hashlib
import json
import shutil
import sys
import zipfile

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'deliverables/kaggle/lesson24_div2k_bicubic_x4_fresh_input.zip'
PARTIAL = DEST.with_suffix('.zip.partial')
SIDECAR = DEST.parent / 'lesson24_input_manifest.json'
assert not DEST.exists() and not PARTIAL.exists() and not SIDECAR.exists()
HR = ROOT / 'data/DIV2K/DIV2K_train_HR'
LR = ROOT / 'data/DIV2K/DIV2K_train_LR_bicubic/X4'
SPLIT_PATH = ROOT / 'data/splits/div2k_750_50_seed42.json'
split_bytes = SPLIT_PATH.read_bytes()
split = json.loads(split_bytes)
split_sha = hashlib.sha256(split_bytes).hexdigest()
assert split_sha == '6b143c06fd5d383aa2c2288753a68fb06c7569ad3a40474ab6c36ee87c908b48'
assert len(split['train_ids']) == 750 and len(split['val_ids']) == 50
assert not set(split['train_ids']) & set(split['val_ids'])
assert set(split['train_ids']) | set(split['val_ids']) == {f'{i:04d}' for i in range(1, 801)}
assert {p.name for p in HR.glob('*.png')} == {f'{i:04d}.png' for i in range(1, 801)}
assert {p.name for p in LR.glob('*.png')} == {f'{i:04d}x4.png' for i in range(1, 801)}
entries = []
catalog = []
for i in range(1, 801):
    image_id = f'{i:04d}'
    hp, lp = HR / f'{image_id}.png', LR / f'{image_id}x4.png'
    with Image.open(hp) as h, Image.open(lp) as l:
        assert h.mode == l.mode == 'RGB' and h.format == l.format == 'PNG'
        assert h.size == (l.width * 4, l.height * 4) and min(l.size) >= 32
        catalog.append([image_id, list(h.size), list(l.size), hp.stat().st_size, lp.stat().st_size])
    entries.extend([(hp, f'DIV2K_train_HR/{hp.name}'), (lp, f'DIV2K_train_LR_bicubic/X4/{lp.name}')])
image_bytes = sum(p.stat().st_size for p, _ in entries)
assert shutil.disk_usage(DEST.parent).free > image_bytes + 1024**3
print(f'Validated headers: 800 HR/LR RGB pairs, x4; image bytes={image_bytes}', flush=True)
catalog_sha = hashlib.sha256(json.dumps(catalog, separators=(',', ':')).encode()).hexdigest()
readme = '''# Dữ liệu Input cho Notebook24

Gói chỉ chứa dữ liệu DIV2K training HR/LR Bicubic x4 và thông tin kiểm tra.
Không chứa checkpoint, weights, optimizer, code training hoặc kết quả cũ.

Tải ZIP này lên Kaggle làm dataset/input, gắn dataset vào Notebook24.
Notebook24 hỗ trợ cả ảnh được giải nén và ZIP giữ nguyên trong Input.
Chỉ gắn một bản DIV2K training HR/LR để tránh trùng dữ liệu.
Phiên đầu giữ RESUME_FROM=None; mục4 phải báo đã hoàn tất 0 update.
750 ảnh train / 50 ảnh validation nội bộ; seed42, manifest đi kèm.
Notebook24 dùng manifest đã nhúng; file split trong gói phục vụ đối chiếu.
Phiên sau mới nạp last.pt hoặc ZIP output Lesson24 của chính lượt mới.

Nguồn ảnh: data/DIV2K trong workspace của project, không tái sinh/resize ảnh.
Tên chuẩn: DIV2K_train_HR/0001.png và DIV2K_train_LR_bicubic/X4/0001x4.png.
Gói không bao gồm 100 ảnh official validation.
'''
inventory = []
DEST.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(PARTIAL, 'x', compression=zipfile.ZIP_STORED, allowZip64=True) as z:
    for index, (path, arcname) in enumerate(entries, 1):
        digest = hashlib.sha256()
        before = path.stat()
        copied = 0
        with path.open('rb') as src, z.open(arcname, 'w', force_zip64=True) as dst:
            for block in iter(lambda: src.read(1024 * 1024), b''):
                dst.write(block)
                digest.update(block)
                copied += len(block)
        after = path.stat()
        assert copied == before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns
        inventory.append({'path': arcname, 'bytes': copied, 'sha256': digest.hexdigest()})
        if index % 200 == 0:
            print(f'Packed {index}/1600 images', flush=True)
    z.writestr('data/splits/div2k_750_50_seed42.json', split_bytes)
    z.writestr('README_INPUT.md', readme.encode('utf-8'))
    package_manifest = {
        'kind': 'lesson24_div2k_data_only_v1', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_root': 'data/DIV2K', 'scale': 4, 'degradation': 'DIV2K provided Bicubic x4',
        'hr_count': 800, 'lr_count': 800, 'train_count': 750, 'validation_count': 50,
        'split_sha256': split_sha, 'catalog_sha256': catalog_sha,
        'checkpoints_included': False, 'pixels_modified': False,
        'image_checks': 'PNG/RGB headers, dimensions x4, naming and bytes; no full image decode',
        'inventory': inventory,
    }
    z.writestr('input_manifest.json', json.dumps(package_manifest, ensure_ascii=False, indent=2).encode('utf-8'))
print('Checking all ZIP member CRCs...', flush=True)
with zipfile.ZipFile(PARTIAL) as z:
    assert z.testzip() is None
    names = z.namelist()
    assert len(names) == len(set(names)) == 1603
    assert not any(Path(n).suffix.lower() in {'.pt', '.pth', '.ckpt', '.ipynb'} for n in names)
    assert len([n for n in names if n.startswith('DIV2K_train_HR/')]) == 800
    assert len([n for n in names if n.startswith('DIV2K_train_LR_bicubic/X4/')]) == 800
digest = hashlib.sha256()
with PARTIAL.open('rb') as f:
    for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
        digest.update(block)
assert not DEST.exists()
PARTIAL.rename(DEST)
summary = {k: v for k, v in package_manifest.items() if k != 'inventory'}
summary.update({'archive_name': DEST.name, 'archive_bytes': DEST.stat().st_size,
                'archive_sha256': digest.hexdigest(), 'members': 1603,
                'zip_crc_check': 'passed', 'notebook_compatible_paths': True,
                'model_or_notebook_execution': False})
SIDECAR.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
