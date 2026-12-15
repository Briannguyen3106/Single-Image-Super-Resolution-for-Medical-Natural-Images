from pathlib import Path
from datetime import datetime, timezone
import ast
import copy
import hashlib
import json
import sys
import nbformat

sys.stdout.reconfigure(encoding='utf-8')
root = Path(__file__).resolve().parents[1]
source = root / 'lesson_24_msrresnet_baseline_kaggle.ipynb'
target = root / 'deliverables/kaggle/lesson24_session01_fresh.ipynb'
assert not target.exists(), 'Do not overwrite a supplied notebook.'
original = json.loads(source.read_text(encoding='utf-8'))
fresh = copy.deepcopy(original)
assert all(c.get('execution_count') is None and not c.get('outputs')
           for c in fresh['cells'] if c['cell_type'] == 'code')
notice = (
    '**BẢN NHẬP KAGGLE · PHIÊN 01 · TRAIN TỪ ĐẦU**\n\n'
    'Import file này bằng Import Notebook. Phần Add Input chỉ cần bộ ảnh DIV2K Bicubic×4; '
    'không cần gói kết quả/checkpoint cũ. RESUME_FROM=None.\n'
    'Mục4 phải báo đã hoàn tất 0 update. Validation0 là đo trước training; '
    'update1 là bước học đầu tiên. Bản này có chốt kiểm tra không nạp checkpoint.\n'
    'Giữ cờ training dài=False trong lượt kiểm tra đầu; sau khi mục5–7 đạt, '
    'đổi RUN_LONG_TRAINING=True ở mục8. Không chạy lại mục4 trong cùng lượt đang học.\n'
    'Phiên02 dùng notebook Lesson24 chuẩn và checkpoint mới xuất từ chính lượt này.\n\n'
)
fresh['cells'][0]['source'] = (notice + ''.join(original['cells'][0]['source'])).splitlines(keepends=True)
guard = "assert RESUME_FROM is None, 'Bản phiên01 chỉ train từ đầu; không nạp checkpoint cũ.'\n"
fresh['cells'][9]['source'] = (guard + ''.join(original['cells'][9]['source'])).splitlines(keepends=True)
setup = ast.parse(''.join(fresh['cells'][3]['source']))
resume_values = [n.value for n in setup.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'RESUME_FROM' for t in n.targets)]
assert len(resume_values) == 1 and isinstance(resume_values[0], ast.Constant) and resume_values[0].value is None
assert 'RUN_LONG_TRAINING = False' in ''.join(fresh['cells'][17]['source']) or 'RUN_LONG_TRAINING=False' in ''.join(fresh['cells'][17]['source'])
for index, (before, after) in enumerate(zip(original['cells'], fresh['cells'])):
    if index not in (0, 9):
        assert before == after, index
    if after['cell_type'] == 'code':
        compile(''.join(after['source']), f'cell_{index}', 'exec')
assert ''.join(fresh['cells'][9]['source'])[len(guard):] == ''.join(original['cells'][9]['source'])
source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
fresh['metadata']['handoff'] = {
    'purpose': 'session01_fresh_only', 'source_notebook': source.name,
    'source_sha256': source_sha, 'prepared_at_utc': datetime.now(timezone.utc).isoformat(),
    'changes': ['Vietnamese fresh-start instructions', 'Assert RESUME_FROM is None before initialization'],
    'execution': 'static_checks_only_no_cells_executed',
}
nbformat.validate(nbformat.from_dict(fresh))
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(fresh, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
audit = {
    'source_notebook': str(source.relative_to(root)), 'source_sha256': source_sha,
    'delivery_notebook': str(target.relative_to(root)),
    'delivery_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
    'cells': len(fresh['cells']), 'schema': 'passed', 'code_compilation': 'passed',
    'only_changed_cell_indices': [0, 9], 'fresh_resume_is_none': True,
    'long_training_default': False, 'all_outputs_empty': True,
    'model_recipe_data_scheduler_other_code_unchanged': True,
    'executed_notebook_cells': False,
}
audit_path = root / 'outputs/code_audit/lesson24_session01_fresh_static_audit.json'
audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(audit, ensure_ascii=False, indent=2))
