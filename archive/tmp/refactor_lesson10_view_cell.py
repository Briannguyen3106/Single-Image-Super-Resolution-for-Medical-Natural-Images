import ast
import copy
import hashlib
import json
import re
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import nbformat

root = Path(__file__).resolve().parents[1]
path = root / 'lesson_10_srresnet_checkpoint_preview.ipynb'
original_bytes = path.read_bytes()
notebook = json.loads(original_bytes)
old_cells = copy.deepcopy(notebook['cells'])
assert len(old_cells) == 15 and old_cells[11]['id'] == 'preview-11'

selection_source = ''.join(old_cells[11]['source'])
selection_tree = ast.parse(selection_source)
editable_nodes = selection_tree.body[:9]
assert all(isinstance(node, ast.Assign) for node in editable_nodes)
editable_source = '\n'.join(ast.get_source_segment(selection_source, node) for node in editable_nodes)
helper_nodes = [node for node in selection_tree.body if isinstance(node, ast.FunctionDef)]
assert [node.name for node in helper_nodes] == ['find_image_dir', 'read_rgb']
helpers = '\n\n'.join(ast.get_source_segment(selection_source, node) for node in helper_nodes)
selection_body = '\n'.join(ast.get_source_segment(selection_source, node)
                           for node in selection_tree.body[9:] if not isinstance(node, ast.FunctionDef))
render_source = ''.join(old_cells[13]['source'])
plot_source = ''.join(old_cells[14]['source'])
plot_source = plot_source.replace("assert rendered_label == view_label, 'Đã đổi ID: chạy lại cell suy luận phía trên.'\n", '')
fixed_body = selection_body + '\n\n' + render_source + '\n' + plot_source
names = {
    'IMAGE_ID': 'image_id', 'CROP_SIZE_LR': 'crop_size_lr',
    'CROP_X_LR': 'crop_x_lr', 'CROP_Y_LR': 'crop_y_lr', 'CORE_LR': 'core_lr',
    'LR_DIR_OVERRIDE': 'lr_dir_override', 'HR_DIR_OVERRIDE': 'hr_dir_override',
    'CUSTOM_LR_PATH': 'custom_lr_path', 'CUSTOM_HR_PATH': 'custom_hr_path',
}
for before, after in names.items():
    fixed_body = re.sub(r'\b' + before + r'\b', after, fixed_body)
fixed_body = fixed_body.replace('rendered_label = view_label\n', '')
fixed_body += '\nplt.close(fig)\n'
function_source = '''def show_sr_preview(*, image_id='0007', crop_size_lr=48,
                    crop_x_lr=None, crop_y_lr=None, core_lr=64,
                    lr_dir_override=None, hr_dir_override=None,
                    custom_lr_path=None, custom_hr_path=None):
    """Đọc ảnh, chạy best model, hiển thị hai hàng toàn ảnh/crop và lưu PNG."""
'''
function_source += textwrap.indent(fixed_body, '    ')
fixed_source = helpers + '\n\n' + function_source
interactive_source = '''# Chỉ sửa các lựa chọn trong cell này rồi Shift+Enter để xem ảnh khác.
# Tọa độ crop tính trên LR; None là crop giữa ảnh.
'''
interactive_source += editable_source + '''

show_sr_preview(
    image_id=IMAGE_ID,
    crop_size_lr=CROP_SIZE_LR,
    crop_x_lr=CROP_X_LR,
    crop_y_lr=CROP_Y_LR,
    core_lr=CORE_LR,
    lr_dir_override=LR_DIR_OVERRIDE,
    hr_dir_override=HR_DIR_OVERRIDE,
    custom_lr_path=CUSTOM_LR_PATH,
    custom_hr_path=CUSTOM_HR_PATH,
)
'''

helper_markdown = copy.deepcopy(old_cells[10])
helper_markdown['source'] = ['## 5. Các hàm xem ảnh cố định — chạy một lần\n', '\n',
    'Cell dưới định nghĩa cách tìm/đọc ảnh, chọn crop, chạy model và vẽ hình. Chạy một lần sau mục4.\n',
    'Khi đổi ảnh hoặc crop, chỉ cần sửa và chạy cell ở **mục6**.\n']
helper_cell = copy.deepcopy(old_cells[11])
helper_cell.update(source=fixed_source.splitlines(keepends=True), execution_count=None, outputs=[])
interactive_markdown = copy.deepcopy(old_cells[12])
interactive_markdown['source'] = textwrap.dedent('''\
    ## 6. Đổi ảnh/crop và chạy ngay trong một cell

    Chỉ sửa các lựa chọn ở đầu cell dưới rồi **Shift+Enter**: cell tự đọc ảnh, chạy best.pt và hiển thị
    **LR / Bicubic / SRResNet / HR**, gồm toàn ảnh có khung đỏ và hàng crop. Không cần chạy lại mục1–5 mỗi lần đổi ảnh.

    - `IMAGE_ID`: ví dụ `'0007'`, `'0368'`.
    - `CROP_SIZE_LR=48`: crop48LR tương ứng192SR/HR.
    - `CROP_X_LR`, `CROP_Y_LR`: góc trái trên tính trên LR; `None` để chọn giữa ảnh.
    - `LR_DIR_OVERRIDE`, `HR_DIR_OVERRIDE`: chỉ điền nếu cần chỉ rõ thư mục ảnh.
    - `CUSTOM_LR_PATH=Path(...)`: xem ảnh riêng; `CUSTOM_HR_PATH=None` nếu không có HR.

    Ảnh DIV2K phải được giải nén trong DATA_ROOT hoặc thư mục override. Trên Kaggle nếu cần,
    đặt DATA_ROOT ở mục1 tới `/kaggle/temp/srresnet_data` sau bước giải nén lesson09.
    PNG SR và hình so sánh lưu trong PREVIEW_DIR; biểu đồ vẫn dùng metric validation gốc.
    ''').splitlines(keepends=True)
interactive_cell = copy.deepcopy(old_cells[14])
interactive_cell['source'] = interactive_source.splitlines(keepends=True)
# Giữ toàn bộ output người dùng đã chạy từ ba cell cũ, gồm ảnh so sánh.
interactive_cell['outputs'] = [copy.deepcopy(output) for i in (11, 13, 14)
                               for output in old_cells[i].get('outputs', [])]
notebook['cells'] = old_cells[:10] + [helper_markdown, helper_cell, interactive_markdown, interactive_cell]
notebook['cells'][0]['source'] = ''.join(notebook['cells'][0]['source']).replace(
    'mục 4–6 mới chạy suy luận khi bạn thực thi cell.',
    'mục4 nạp model, mục5 định nghĩa hàm, mục6 chọn ảnh và chạy suy luận trong một cell.').splitlines(keepends=True)

nbformat.validate(nbformat.from_dict(notebook))
for cell in notebook['cells']:
    if cell['cell_type'] == 'code':
        ast.parse(''.join(cell['source']))
assert notebook['cells'][1:10] == old_cells[1:10], 'Không đổi setup/path/checkpoint/model/biểu đồ của người dùng.'
def outputs_digest(cells):
    outputs = [output for cell in cells for output in cell.get('outputs', [])]
    return hashlib.sha256(json.dumps(outputs, sort_keys=True).encode()).hexdigest()
assert outputs_digest(old_cells) == outputs_digest(notebook['cells']), 'Phải giữ mọi output cũ.'

stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
backup = root / 'outputs/notebook_backups' / f'lesson10_before_single_view_cell_{stamp}.ipynb'
backup.parent.mkdir(parents=True, exist_ok=True)
backup.write_bytes(original_bytes)
assert path.read_bytes() == original_bytes, 'Notebook vừa thay đổi trên đĩa; dừng để tránh ghi đè.'
path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
print('Updated:', path.name)
print('Backup:', backup.relative_to(root))
print('PASS: schema, syntax, setup/user settings unchanged, all saved outputs preserved.')
print('No notebook cells/model/training executed.')
