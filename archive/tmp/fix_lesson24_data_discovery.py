"""Patch path discovery only; never execute notebook cells or model code."""
import ast
import hashlib
import json
from pathlib import Path

HELPERS = r'''def div2k_image_leaf_dirs(root, directory_names, filename_pattern):
    import re
    root = Path(root)
    containers = {root} if root.is_dir() and root.name in directory_names else set()
    if root.is_dir():
        for name in directory_names:
            containers.update(p for p in root.rglob(name) if p.is_dir())
    leaves = set()
    for container in sorted(containers):
        for image_path in container.rglob('*.png'):
            if (image_path.is_file() and re.fullmatch(filename_pattern, image_path.name)
                    and 1 <= int(image_path.name[:4]) <= 800):
                leaves.add(image_path.parent)
    return sorted(leaves)

def find_div2k_image_dirs(root):
    # Return actual PNG-containing directories, deduplicating nested container names.
    hr_dirs = div2k_image_leaf_dirs(root, {'DIV2K_train_HR'}, r'\d{4}\.png')
    lr_dirs = div2k_image_leaf_dirs(root,
        {'DIV2K_train_LR_bicubic', 'DIV2K_train_LR_bicubic_X4'}, r'\d{4}x4\.png')
    return hr_dirs, lr_dirs
'''

PREPARE = r'''def prepare_data():
    # globals().get keeps this replacement cell compatible with the original setup cell.
    hr_override = globals().get('HR_DIR_OVERRIDE')
    lr_override = globals().get('LR_DIR_OVERRIDE')
    if hr_override is not None or lr_override is not None:
        assert hr_override is not None and lr_override is not None, 'Cần đặt cả HR_DIR_OVERRIDE và LR_DIR_OVERRIDE.'
        hr, lr = Path(hr_override), Path(lr_override)
        assert hr.is_dir() and lr.is_dir(), f'Đường dẫn override không tồn tại: {hr}, {lr}'
        print('Dùng hai thư mục PNG đã chọn:', hr, lr, sep='\n')
        return hr, lr

    search_root = Path(DATA_ROOT_OVERRIDE) if DATA_ROOT_OVERRIDE is not None else Path('/kaggle/input')
    assert search_root.is_dir(), f'Không có thư mục dữ liệu: {search_root}'
    hr_dirs, lr_dirs = find_div2k_image_dirs(search_root)
    if len(hr_dirs) == len(lr_dirs) == 1:
        print('Tìm thấy ảnh đã giải nén:', 'HR: '+str(hr_dirs[0]), 'LR: '+str(lr_dirs[0]), sep='\n')
        return hr_dirs[0], lr_dirs[0]
    if len(hr_dirs) > 1 or len(lr_dirs) > 1:
        raise RuntimeError(f'Có nhiều thư mục ảnh DIV2K. HR={list(map(str,hr_dirs))}; LR={list(map(str,lr_dirs))}. '
            'Chọn DATA_ROOT_OVERRIDE hẹp hơn hoặc đặt cả HR_DIR_OVERRIDE/LR_DIR_OVERRIDE rồi chạy lại cell dữ liệu.')
    if hr_dirs or lr_dirs:
        raise RuntimeError(f'Đã thấy ảnh có sẵn nhưng chưa tìm đủ hai thư mục. '
            f'HR={list(map(str,hr_dirs))}; LR={list(map(str,lr_dirs))}. '
            'LR cần ảnh như 0001x4.png. Kiểm tra/gắn phần còn thiếu hoặc đặt hai đường dẫn override; '
            'không kết luận dataset thiếu800cặp từ số ZIP=0.')
    assert DATA_ROOT_OVERRIDE is None, ('Không tìm thấy PNG train trong DATA_ROOT_OVERRIDE. '
        'Chọn thư mục gốc dataset, hoặc đặt HR_DIR_OVERRIDE/LR_DIR_OVERRIDE tới nơi chứa PNG.')

    # Only fall back to ZIP when no already-extracted training images were found.
    dest = TEMP / ('data_' + uuid4().hex[:8])
    hr_dest, lr_dest = dest/'DIV2K_train_HR', dest/'DIV2K_train_LR_bicubic'/'X4'
    import re
    counts = {'hr': 0, 'lr': 0}
    archives = sorted(Path('/kaggle/input').rglob('*.zip'))
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                name = member.filename.replace('\\', '/')
                parts = Path(name).parts
                base = Path(name).name
                kind = None
                if ('DIV2K_train_HR' in parts or archive.stem == 'DIV2K_train_HR') and re.fullmatch(r'\d{4}\.png', base):
                    kind, output = 'hr', hr_dest/base
                elif (any(p in {'DIV2K_train_LR_bicubic', 'DIV2K_train_LR_bicubic_X4'} for p in parts)
                      or archive.stem == 'DIV2K_train_LR_bicubic_X4') and re.fullmatch(r'\d{4}x4\.png', base):
                    kind, output = 'lr', lr_dest/base
                if kind is None or not 1 <= int(base[:4]) <= 800:
                    continue
                assert not stat.S_ISLNK(member.external_attr >> 16)
                assert not member.flag_bits & 1, 'ZIP mã hóa không được hỗ trợ.'
                output.parent.mkdir(parents=True, exist_ok=True)
                assert not output.exists(), f'Trùng ảnh giữa các ZIP: {output}; gắn một bản dataset.'
                require_time(900)
                with z.open(member) as source, output.open('wb') as target:
                    shutil.copyfileobj(source, target)
                assert output.stat().st_size == member.file_size
                counts[kind] += 1
    assert counts == {'hr':800, 'lr':800}, (
        f'Không tìm thấy đủ PNG train trong thư mục/ZIP đã gắn: {counts}; đã xét {len(archives)}ZIP. '
        'Kiểm tra cây thư mục Input và mẫu tên HR0001.png/LR0001x4.png, không suy ra thiếu dữ liệu chỉ từ lỗi dò đường dẫn.')
    return hr_dest, lr_dest
'''

def patch():
    path = Path('lesson_24_msrresnet_baseline_kaggle.ipynb')
    before = json.loads(path.read_text(encoding='utf-8'))
    after = json.loads(path.read_text(encoding='utf-8'))
    source = ''.join(after['cells'][5]['source'])
    marker = 'HR_DIR, LR_DIR = prepare_data()'
    assert marker in source and source.startswith('def prepare_data():'), 'Notebook changed; inspect before patching.'
    tail = source[source.index(marker):]
    new_source = HELPERS + '\n' + PREPARE + '\n' + tail
    ast.parse(new_source)
    after['cells'][5]['source'] = new_source.splitlines(keepends=True)
    for i in range(len(before['cells'])):
        if i != 5:
            assert before['cells'][i] == after['cells'][i]
    for key in ['metadata','execution_count','outputs','id']:
        assert before['cells'][5].get(key) == after['cells'][5].get(key)
    for c in after['cells']:
        if c['cell_type']=='code': compile(''.join(c['source']),path.name,'exec')
    path.write_bytes((json.dumps(after,ensure_ascii=False,indent=1)+'\n').encode('utf-8'))
    # Standalone helper module for filesystem-only regression tests, not a lesson artifact.
    Path('tmp/lesson24_discovery_helpers.py').write_bytes(('from pathlib import Path\n\n'+HELPERS+'\n'+PREPARE).encode('utf-8'))
    print('Patched only data cell; other cells/outputs preserved; no notebook execution.')

if __name__ == '__main__':
    patch()
