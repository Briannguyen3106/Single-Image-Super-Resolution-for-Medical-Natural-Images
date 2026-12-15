"""Authoring only: preserve existing notebook cells and user outputs."""
from pathlib import Path
import ast
import hashlib
import json
import sys
import nbformat

sys.stdout.reconfigure(encoding='utf-8')
root = Path(__file__).resolve().parents[1]
helper_path = root/'tmp/lesson24_data_cache_helpers.py'
helpers = helper_path.read_text(encoding='utf-8')
helpers = helpers[helpers.index('from pathlib import Path'):]
paths = [root/'lesson_24_msrresnet_baseline_kaggle.ipynb',
         root/'deliverables/kaggle/lesson24_session01_fresh.ipynb']
backup = root/'outputs/notebook_backups/lesson24_before_data_cache_20261120'
backup.mkdir(parents=True, exist_ok=True)
reports = []
for path in paths:
    old_bytes = path.read_bytes()
    original = json.loads(old_bytes)
    notebook = json.loads(old_bytes)
    original_cell = ''.join(original['cells'][5]['source'])
    assert 'def prepare_zip_data(' not in original_cell, 'Do not apply this authoring patch twice.'
    tail = original_cell[original_cell.index('class PairedSamples(Dataset):'):]
    before_classes = (
        '\nDATA_PREP_STARTED = time.monotonic()\n'
        'HR_DIR, LR_DIR = prepare_data()\n'
        'catalog = build_data_catalog(HR_DIR, LR_DIR, TEMP)\n'
        "CATALOG_SHA = hashlib.sha256(json.dumps(catalog, separators=(',',':')).encode()).hexdigest()\n\n"
    )
    tail = tail.replace('example = TRAIN_DATA[0]',
        "print('[Dữ liệu] Đọc mẫu PNG minh họa; chưa training.', flush=True)\nexample = TRAIN_DATA[0]", 1)
    cell = helpers + before_classes + tail + "\nprint(f'[Dữ liệu] Mục2 hoàn tất sau {time.monotonic()-DATA_PREP_STARTED:.1f}s.', flush=True)\n"
    notebook['cells'][5]['source'] = cell.splitlines(keepends=True)
    notebook['cells'][4]['source'] = (''.join(original['cells'][4]['source']) + (
        '\n**Chuẩn bị dữ liệu có tiến độ:** dò Input một lượt; dùng trực tiếp PNG nếu có. '
        'Với ZIP, giữ cache trong `/kaggle/temp/lesson24`, dùng lại ảnh đã hoàn tất và tiếp tục phần còn thiếu '
        'sau khi ngắt cell. Ảnh từ thư mục giải nén của cell cũ được kiểm CRC trước khi tái sử dụng.\n'
        'Kiểm header được nhớ theo đường dẫn/kích thước file/mtime; ảnh thay đổi sẽ kiểm lại. '
        'Đây không phải hash toàn bộ nội dung ảnh. Cache chỉ dùng khi còn trong phiên; phiên Kaggle mới '
        'có thể phải chuẩn bị lại. Console báo bước, tiến độ và thời gian, kể cả trước khi đọc mẫu minh họa.\n'
    )).splitlines(keepends=True)
    if path != paths[0]:
        notebook['metadata']['handoff']['source_sha256'] = hashlib.sha256(paths[0].read_bytes()).hexdigest()
        notebook['metadata']['handoff']['data_setup_revision'] = '2026-11-20-cache-progress'
    for index,(before,after) in enumerate(zip(original['cells'],notebook['cells'])):
        if index not in (4,5):
            assert before == after, index
        if after['cell_type'] == 'code':
            assert before.get('outputs') == after.get('outputs')
            assert before.get('execution_count') == after.get('execution_count')
            compile(''.join(after['source']), f'{path.name}:cell{index}', 'exec')
    old_classes = {x.name:ast.dump(x,include_attributes=False) for x in ast.parse(original_cell).body if isinstance(x,ast.ClassDef)}
    new_classes = {x.name:ast.dump(x,include_attributes=False) for x in ast.parse(cell).body if isinstance(x,ast.ClassDef)}
    assert old_classes == new_classes
    nbformat.validate(nbformat.from_dict(notebook))
    backup_path = backup/path.name
    assert not backup_path.exists()
    backup_path.write_bytes(old_bytes)
    path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n', encoding='utf-8',newline='\n')
    reports.append({'path':str(path.relative_to(root)), 'before_sha256':hashlib.sha256(old_bytes).hexdigest(),
                    'after_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                    'only_changed_cells':[4,5], 'other_cells_outputs_preserved':True,
                    'sampler_dataset_classes_ast_unchanged':True})
audit = {'revision':'2026-11-20-cache-progress', 'notebooks':reports,
         'notebook_cells_executed':False,'models_or_training_executed':False,
         'static_checks':['nbformat schema','code compilation','unmodified cells equality','sampler/Dataset AST parity']}
audit_path = root/'outputs/code_audit/lesson24_data_cache_fix_audit.json'
audit_path.write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
print(json.dumps(audit,ensure_ascii=False,indent=2))
