"""Standalone filesystem helpers mirrored into Lesson24; no models or cell execution."""
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import stat
import time
import zipfile
import zlib
from PIL import Image


def data_progress(stage, done, total, started, detail='', force=False):
    now = time.monotonic()
    marks = globals().setdefault('_DATA_PROGRESS_MARKS', {})
    if force or (total and done == total) or now - marks.get(stage, -float('inf')) >= 2:
        count = f' {done}/{total}' if total else ''
        print(f'[Dữ liệu] {stage}{count} | {now-started:.1f}s | {detail}', flush=True)
        marks[stage] = now


def data_json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
    os.replace(temporary, path)


def data_json_read(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def scan_div2k_sources(root):
    root = Path(root)
    hr, lr, archives = set(), set(), []
    started = time.monotonic()
    data_progress('Dò thư mục Input', 0, 0, started, str(root), force=True)
    def raise_walk_error(error):
        raise error
    for directory, _, filenames in os.walk(root, followlinks=False, onerror=raise_walk_error):
        folder = Path(directory)
        parts = set(folder.parts)
        for name in filenames:
            if name.lower().endswith('.zip'):
                archives.append(folder/name)
            if 'DIV2K_train_HR' in parts and re.fullmatch(r'\d{4}\.png', name) and 1 <= int(name[:4]) <= 800:
                hr.add(folder)
            if parts & {'DIV2K_train_LR_bicubic', 'DIV2K_train_LR_bicubic_X4'} and re.fullmatch(r'\d{4}x4\.png', name) and 1 <= int(name[:4]) <= 800:
                lr.add(folder)
        data_progress('Dò thư mục Input', 0, 0, started, str(folder))
    data_progress('Dò thư mục Input', 0, 0, started,
                  f'HR:{len(hr)} thư mục, LR:{len(lr)} thư mục, ZIP:{len(archives)}', force=True)
    return sorted(hr), sorted(lr), sorted(archives)


def find_div2k_image_dirs(root):
    hr, lr, _ = scan_div2k_sources(root)
    return hr, lr


def prepare_zip_data(archives, cache_root, image_count=800):
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    expected = {f'{i:04d}{suffix}.png' for i in range(1, image_count+1) for suffix in ('', 'x4')}
    entries, sources = {}, []
    started = time.monotonic()
    data_progress('Đọc danh sách ZIP', 0, len(archives), started, force=True)
    for index, archive in enumerate(archives, 1):
        archive = Path(archive)
        members = []
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                parts = member.filename.replace('\\', '/').split('/')
                base = parts[-1]
                if base not in expected:
                    continue
                hr = 'DIV2K_train_HR' in parts or archive.stem == 'DIV2K_train_HR'
                lr = bool(set(parts) & {'DIV2K_train_LR_bicubic', 'DIV2K_train_LR_bicubic_X4'}) or archive.stem == 'DIV2K_train_LR_bicubic_X4'
                if not ((hr and re.fullmatch(r'\d{4}\.png', base)) or (lr and re.fullmatch(r'\d{4}x4\.png', base))):
                    continue
                assert not stat.S_ISLNK(member.external_attr >> 16), member.filename
                assert not member.flag_bits & 1, 'ZIP mã hóa không được hỗ trợ.'
                assert base not in entries, f'Trùng ảnh giữa các ZIP: {base}; chỉ gắn một bản dữ liệu.'
                relative = ('DIV2K_train_LR_bicubic/X4/' if 'x4' in base else 'DIV2K_train_HR/') + base
                entries[base] = (archive, member.filename, member.file_size, member.CRC, relative)
                members.append([member.filename, member.file_size, member.CRC])
        if members:
            s = archive.stat()
            sources.append([str(archive.resolve()), s.st_size, s.st_mtime_ns, members])
        data_progress('Đọc danh sách ZIP', index, len(archives), started, archive.name)
    missing = sorted(expected - set(entries))
    assert not missing, f'ZIP chưa đủ {image_count}cặp; thiếu {len(missing)}ảnh, ví dụ:{missing[:5]}.'
    key = hashlib.sha256(json.dumps(sources, separators=(',', ':')).encode()).hexdigest()
    state_dir = cache_root/('div2k_zip_'+key[:20])
    state_dir.mkdir(parents=True, exist_ok=True)
    journal_path = state_dir/'extraction_state.json'
    journal = data_json_read(journal_path)
    if journal.get('source_key') != key:
        journal = {'source_key': key, 'files': {}, 'data_root': str(state_dir.resolve())}
        # Recover folders created by the previous notebook cell, including partial extractions.
        candidates = []
        for candidate in cache_root.glob('data_*'):
            if candidate.is_dir() and not candidate.is_symlink():
                hits = sum((candidate/entry[4]).is_file() for entry in entries.values())
                if hits:
                    candidates.append((hits, str(candidate.resolve())))
        if candidates:
            hits, directory = max(candidates)
            journal['data_root'] = directory
            print(f'[Dữ liệu] Có {hits}ảnh từ lần chạy cũ; kiểm CRC trước khi dùng lại.', flush=True)
    data_root = Path(journal['data_root']).resolve()
    assert data_root.is_relative_to(cache_root.resolve()), 'Cache phải nằm trong thư mục tạm Lesson24.'
    data_root.mkdir(parents=True, exist_ok=True)
    file_states = journal.setdefault('files', {})
    total_bytes = sum(entry[2] for entry in entries.values())
    progress_started = time.monotonic()
    reused = copied = 0
    opened = {}
    def file_progress(done, detail):
        data_progress('Giải nén / dùng lại ảnh', done, len(entries), progress_started, detail)
    file_progress(0, f'{total_bytes/1e9:.2f}GB; {data_root}')
    try:
        for done, base in enumerate(sorted(entries), 1):
            archive, member_name, size, crc, relative = entries[base]
            target = data_root/relative
            assert target.resolve().is_relative_to(data_root), f'Ảnh cache nằm ngoài thư mục tạm:{target}'
            assert not target.is_symlink(), f'Không ghi qua symlink:{target}'
            saved = file_states.get(relative, {})
            s = target.stat() if target.is_file() else None
            valid = bool(s and saved.get('bytes') == size == s.st_size and saved.get('mtime_ns') == s.st_mtime_ns and saved.get('crc32') == crc)
            if s and s.st_size == size and not valid:
                actual_crc = 0
                with target.open('rb') as source:
                    for block in iter(lambda: source.read(1024*1024), b''):
                        actual_crc = zlib.crc32(block, actual_crc)
                        file_progress(done-1, f'Kiểm ảnh đã có: {relative}')
                valid = actual_crc == crc
            if valid:
                reused += 1
            else:
                require_time(900)
                target.parent.mkdir(parents=True, exist_ok=True)
                assert shutil.disk_usage(data_root).free > size + 64*1024*1024, 'Thiếu dung lượng giải nén.'
                if archive not in opened:
                    opened[archive] = zipfile.ZipFile(archive)
                temporary = target.with_name(target.name + '.part')
                assert not temporary.is_symlink(), temporary
                read_bytes = 0
                with opened[archive].open(member_name) as source, temporary.open('wb') as destination:
                    for block in iter(lambda: source.read(1024*1024), b''):
                        destination.write(block)
                        read_bytes += len(block)
                        file_progress(done-1, f'{relative}: {read_bytes/1e6:.1f}/{size/1e6:.1f}MB')
                assert read_bytes == size
                os.replace(temporary, target)
                copied += 1
            s = target.stat()
            file_states[relative] = {'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns, 'crc32': crc}
            if done % 32 == 0:
                data_json_write(journal_path, journal)
            file_progress(done, f'dùng lại:{reused}, chép mới:{copied}')
    finally:
        for archive in opened.values():
            archive.close()
        # A controlled interrupt preserves completed files; .part is never trusted.
        data_json_write(journal_path, journal)
    data_progress('Giải nén / dùng lại ảnh', len(entries), len(entries), progress_started,
                  f'dùng lại:{reused}, chép mới:{copied}', force=True)
    return data_root/'DIV2K_train_HR', data_root/'DIV2K_train_LR_bicubic'/'X4'


def prepare_data():
    hr_override = globals().get('HR_DIR_OVERRIDE')
    lr_override = globals().get('LR_DIR_OVERRIDE')
    if hr_override is not None or lr_override is not None:
        assert hr_override is not None and lr_override is not None, 'Cần đặt cả HR_DIR_OVERRIDE và LR_DIR_OVERRIDE.'
        hr, lr = Path(hr_override), Path(lr_override)
        assert hr.is_dir() and lr.is_dir(), f'Đường dẫn override không tồn tại:{hr}, {lr}'
        print('[Dữ liệu] Dùng thư mục ảnh đã chọn:', hr, lr, sep='\n', flush=True)
        return hr, lr
    root = Path(DATA_ROOT_OVERRIDE) if DATA_ROOT_OVERRIDE is not None else Path('/kaggle/input')
    assert root.is_dir(), f'Không có thư mục dữ liệu:{root}'
    hr, lr, archives = scan_div2k_sources(root)
    if len(hr) == len(lr) == 1:
        print('[Dữ liệu] Dùng PNG có sẵn; không giải nén lại:', hr[0], lr[0], sep='\n', flush=True)
        return hr[0], lr[0]
    if len(hr) > 1 or len(lr) > 1:
        raise RuntimeError(f'Có nhiều thư mục ảnh DIV2K. HR={hr}; LR={lr}. Chọn DATA_ROOT_OVERRIDE hoặc cả HR_DIR_OVERRIDE/LR_DIR_OVERRIDE.')
    if hr or lr:
        raise RuntimeError(f'Đã thấy ảnh có sẵn nhưng chưa tìm đủ hai thư mục. HR={hr}; LR={lr}. Kiểm tra/gắn phần còn thiếu.')
    assert archives, 'Không thấy PNG train hoặc ZIP; kiểm tra Input đã gắn.'
    return prepare_zip_data(archives, TEMP)


def build_data_catalog(hr, lr, cache_root, image_count=800):
    key = hashlib.sha256(json.dumps([str(Path(hr).resolve()), str(Path(lr).resolve())]).encode()).hexdigest()
    path = Path(cache_root)/('headers_'+key[:20]+'.json')
    stored = data_json_read(path).get('files', {})
    current, catalog = {}, []
    started = time.monotonic()
    reused = 0
    data_progress('Kiểm cặp HR/LR', 0, image_count, started, force=True)
    for number in range(1, image_count+1):
        image_id = f'{number:04d}'
        dimensions, sizes = [], []
        for image_path in (Path(hr)/f'{image_id}.png', Path(lr)/f'{image_id}x4.png'):
            s = image_path.stat()
            record = stored.get(str(image_path), {})
            if record.get('bytes') == s.st_size and record.get('mtime_ns') == s.st_mtime_ns:
                size, mode = record['size'], record['mode']
                reused += 1
            else:
                with Image.open(image_path) as im:
                    size, mode = list(im.size), im.mode
                record = {'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns, 'size': size, 'mode': mode}
            assert mode == 'RGB', (image_id, mode)
            dimensions.append(size); sizes.append(s.st_size)
            current[str(image_path)] = record
        assert dimensions[0] == [v*4 for v in dimensions[1]], image_id
        assert min(dimensions[1]) >= 32, image_id
        catalog.append([image_id, *dimensions, *sizes])
        if number % 100 == 0:
            data_json_write(path, {'files': current})
        data_progress('Kiểm cặp HR/LR', number, image_count, started, f'header dùng lại:{reused}/{number*2}')
    data_json_write(path, {'files': current})
    data_progress('Kiểm cặp HR/LR', image_count, image_count, started, f'header dùng lại:{reused}/{image_count*2}', force=True)
    return catalog
