import ast
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
source_nb = json.loads((ROOT / 'lesson_09_srresnet_kaggle_batch16.ipynb').read_text(encoding='utf-8'))
cells = []


def add(kind, text):
    cell = {'cell_type': kind, 'metadata': {}, 'source': dedent(text).strip() + '\n'}
    if kind == 'code':
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


add('markdown', '''
# Lesson 10 — Kiểm tra checkpoint, xem ảnh SRResNet và biểu đồ validation

Notebook riêng cho **local hoặc Kaggle**: đọc kết quả đã có, không khởi tạo optimizer hay training.

1. Liệt kê đường dẫn, epoch, batch và dấu vân tay nội dung của các `last.pt`.
2. Chọn đúng thư mục run; vẽ PSNR ↑, SSIM ↑, LPIPS ↓ qua các epoch so với Bicubic.
3. Nạp **best.pt cùng run**, chọn ảnh LR, xem ảnh ×4 và cùng vùng crop với Bicubic/HR.

`last.pt` phục vụ resume; `best.pt` được chọn theo mean PSNR validation, không nhất thiết tốt nhất theo SSIM/LPIPS.
Trong lesson09, mỗi run chỉ có một last.pt được ghi đè; nhiều đường dẫn có thể thuộc nhiều run hoặc bản sao.
Không chọn theo vị trí trong giao diện hay tên file. Chỉ so epoch để resume sau khi xác nhận cùng lượt thí nghiệm.

Chạy tuần tự. Mục 1–3 chỉ đọc metadata và vẽ số liệu đã lưu; mục 4–6 mới chạy suy luận khi bạn thực thi cell.
Biểu đồ dùng internal validation đã lưu, không chạy lại bộ final evaluation 100 ảnh.
''')

add('markdown', '''
## 1. Chọn nơi chứa kết quả

Sửa `RESULT_SOURCE` thành **ZIP kết quả hoặc thư mục chứa run vừa tải**.
Trên Kaggle có thể dùng `/kaggle/working/sr_project/outputs/lesson_09_srresnet_batch16`
(phiên đang chạy) hoặc đường dẫn dataset kết quả trong Input (phiên mới).
Nếu nhiều run, cell sau liệt kê đầy đủ để chọn, không tự lấy run có epoch lớn nhất.

Mặc định local là recovery cũ **epoch234** đã có trong project. Đổi đường dẫn nếu muốn xem lượt mới trong ảnh Kaggle.
`DATA_ROOT` chỉ dùng để tìm ảnh ở mục5; biểu đồ không cần ảnh hoặc cài LPIPS/scikit-image.
''')
add('code', r'''
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
from contextlib import contextmanager
import csv, hashlib, json, stat, zipfile
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

ON_KAGGLE = Path('/kaggle/input').is_dir()
PROJECT_ROOT = (Path('/kaggle/working/sr_project') if ON_KAGGLE
                else Path(r'F:\Downloads\khu lap trinh\DeepLearning\project'))
RESULT_SOURCE = (Path('/kaggle/input') if ON_KAGGLE
                 else PROJECT_ROOT / 'outputs/kaggle_transfer/batch32_recovery')
DATA_ROOT = Path('/kaggle/input') if ON_KAGGLE else PROJECT_ROOT / 'data/DIV2K'

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8]
PREVIEW_DIR = PROJECT_ROOT / 'outputs/lesson_10_preview' / stamp
PREVIEW_DIR.mkdir(parents=True, exist_ok=False)
print('Kết quả nguồn:', RESULT_SOURCE)
print('Thiết bị xem ảnh:', DEVICE, '| Lưu hình:', PREVIEW_DIR)
''')
add('code', '''
def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

assert RESULT_SOURCE.exists(), f'Chưa có đường dẫn: {RESULT_SOURCE}. Sửa RESULT_SOURCE.'
if RESULT_SOURCE.is_file():
    assert zipfile.is_zipfile(RESULT_SOURCE), 'Chọn ZIP kết quả hoặc thư mục run.'
    SEARCH_ROOT = PREVIEW_DIR / 'extracted_results'
    SEARCH_ROOT.mkdir()
    with zipfile.ZipFile(RESULT_SOURCE) as archive:
        # Checkpoint .pt cũng là ZIP native nhưng không phải ZIP kết quả để giải nén.
        assert not any(p.endswith('/data.pkl') or p == 'data.pkl' for p in archive.namelist()), (
            'Đây là checkpoint PyTorch native. Đặt đúng tên .pt trong thư mục run, không giải nén nó.')
        for member in archive.infolist():
            target = (SEARCH_ROOT / member.filename).resolve()
            assert target.is_relative_to(SEARCH_ROOT.resolve()), 'ZIP chứa đường dẫn ra ngoài thư mục đích.'
            assert not stat.S_ISLNK(member.external_attr >> 16), 'ZIP chứa symlink.'
        assert archive.testzip() is None, 'ZIP bị lỗi CRC.'
        archive.extractall(SEARCH_ROOT)
else:
    SEARCH_ROOT = RESULT_SOURCE

run_candidates = sorted({p.parent.resolve() for name in ('last.pt', 'best.pt')
                         for p in SEARCH_ROOT.rglob(name) if p.is_file()})
assert run_candidates, 'Không thấy last.pt/best.pt. Kiểm tra đường dẫn hoặc giải nén gói kết quả.'
inventory = []
for index, folder in enumerate(run_candidates):
    print(f'\\n[{index}] {folder}')
    entry = {'index': index, 'run_dir': str(folder)}
    for name in ('last.pt', 'best.pt'):
        path = folder / name
        if not path.is_file():
            print('  Thiếu', name)
            continue
        # Chỉ đọc checkpoint do bạn tạo; không xây model/forward ở cell này.
        saved_meta = torch.load(path, map_location='cpu', weights_only=True)
        meta = {'path': str(path), 'epoch': int(saved_meta['epoch']),
                'pending_validation': bool(saved_meta.get('pending_validation', False)),
                'batch_size': saved_meta['config'].get('batch_size'),
                'history_length': len(saved_meta.get('history', [])),
                'sha256': file_sha256(path)}
        entry[name] = meta
        print(f"  {name}: epoch={meta['epoch']} | batch={meta['batch_size']} | "
              f"pending={meta['pending_validation']} | SHA256={meta['sha256'][:16]}")
        del saved_meta
    inventory.append(entry)
(PREVIEW_DIR / 'checkpoint_inventory.json').write_text(
    json.dumps(inventory, indent=2, ensure_ascii=False), encoding='utf-8')
print('\\nHai file có SHA256 đầy đủ bằng nhau là bản sao cùng nội dung.')
print('Nếu epoch/batch giống nhau nhưng SHA khác, chưa đủ để coi chúng là cùng checkpoint.')
''')

add('markdown', '''
## 2. Chọn một run và đọc lịch sử

Nếu chỉ có một run, giữ `RUN_INDEX=None`. Nếu nhiều run, thay bằng chỉ số `[0]`, `[1]`... ở trên.
Chọn đúng **thư mục của lượt mới**, không trộn last của run này với best/history của run khác.
Cell kiểm tra history và best có nhất quán. Nếu last đang chờ validation, đồ thị chỉ có các epoch đã đánh giá xong.
Baseline lấy từ CSV gốc đã lưu cùng protocol/split; không nhập tay ba hằng số.
''')
add('code', '''
RUN_INDEX = None  # Ví dụ 2 nếu muốn run [2].
BASELINE_DIR_OVERRIDE = None  # Chỉ điền Path(...) nếu run tải về thiếu bicubic_baseline.

if RUN_INDEX is None:
    assert len(run_candidates) == 1, 'Có nhiều run: điền RUN_INDEX theo danh sách mục1.'
    RUN_INDEX = 0
assert isinstance(RUN_INDEX, int) and 0 <= RUN_INDEX < len(run_candidates)
RUN_DIR = run_candidates[RUN_INDEX]
BEST_PATH = RUN_DIR / 'best.pt'
assert BEST_PATH.is_file(), 'Run chưa có best.pt; cần tải best.pt cùng run hoặc hoàn tất validation.'
best_checkpoint = torch.load(BEST_PATH, map_location='cpu', weights_only=True)
config = best_checkpoint['config']
best_epoch = int(best_checkpoint['epoch'])

# Lịch sử trong last.pt là trạng thái đã commit; JSON có thể đi trước checkpoint nếu lần lưu bị ngắt.
if (RUN_DIR / 'last.pt').is_file():
    last_metadata = torch.load(RUN_DIR / 'last.pt', map_location='cpu', weights_only=True)
    assert {k:v for k,v in last_metadata['config'].items() if k != 'versions'} == {k:v for k,v in config.items() if k != 'versions'}, 'best/last không cùng cấu hình thí nghiệm.'
    history = last_metadata['history']
    last_epoch = int(last_metadata['epoch'])
    pending = bool(last_metadata.get('pending_validation', False))
    assert len(history) == last_epoch - int(pending), 'last/history/pending không nhất quán.'
    assert best_checkpoint['history'] == history[:len(best_checkpoint['history'])], 'best không cùng lịch sử với last.'
    if (RUN_DIR / 'history.json').is_file():
        disk_history = json.loads((RUN_DIR / 'history.json').read_text(encoding='utf-8'))
        if disk_history != history:
            print('history.json khác checkpoint: dùng history trong last.pt làm nguồn cho biểu đồ.')
    print('last epoch:', last_epoch, '| pending validation:', pending)
    del last_metadata
else:
    assert (RUN_DIR / 'history.json').is_file(), 'Thiếu last.pt và history.json.'
    history = json.loads((RUN_DIR / 'history.json').read_text(encoding='utf-8'))
    assert best_checkpoint['history'] == history[:len(best_checkpoint['history'])]
    print('Không có last.pt: chỉ xem ảnh/đồ thị; chưa đủ checkpoint để resume đầy đủ.')

assert history and [int(r['epoch']) for r in history] == list(range(1, len(history) + 1))
METRICS = ['PSNR_dB', 'SSIM', 'LPIPS']
for row in history:
    for key in METRICS:
        row[key] = float(row[key])  # Hỗ trợ chuỗi Infinity trong JSON chuẩn.
        assert not np.isnan(row[key])
        assert np.isfinite(row[key]) if key != 'PSNR_dB' else row[key] != -np.inf
best_row = next(r for r in history if int(r['epoch']) == best_epoch)
assert len(best_checkpoint['history']) == best_epoch
max_psnr = max(r['PSNR_dB'] for r in history)
assert np.isclose(best_row['PSNR_dB'], max_psnr, rtol=0, atol=1e-10), 'best.pt không khớp best PSNR của history.'

BASELINE_DIR = (Path(BASELINE_DIR_OVERRIDE) if BASELINE_DIR_OVERRIDE is not None
                else RUN_DIR / 'bicubic_baseline')
assert (BASELINE_DIR / 'protocol.json').is_file(), 'Thiếu baseline protocol; điền BASELINE_DIR_OVERRIDE đúng baseline của run.'
baseline_protocol = json.loads((BASELINE_DIR / 'protocol.json').read_text(encoding='utf-8'))
assert baseline_protocol['manifest_sha256'] == config['manifest_sha256']
assert baseline_protocol['color'] == 'RGB'
assert baseline_protocol['region'] == 'full image; no manual border crop'
with (BASELINE_DIR / 'per_image.csv').open(encoding='utf-8', newline='') as stream:
    baseline_rows = list(csv.DictReader(stream))
assert len(baseline_rows) == 50
assert [r['image_id'] for r in baseline_rows] == baseline_protocol['image_ids']
baseline_mean = {key: float(np.mean([float(r[key]) for r in baseline_rows])) for key in METRICS}

print('Run đã chọn:', RUN_DIR)
print('BEST epoch:', best_epoch, '| Batch:', config.get('batch_size'))
print('Epoch đã có validation:', len(history))
print('Bicubic:', baseline_mean)
print('SRResNet best PSNR:', {key: best_row[key] for key in METRICS})
''')

add('markdown', '''
## 3. Ba biểu đồ qua các epoch và so sánh best với baseline

Đường liền là mean của50 ảnh internal validation mỗi epoch; đường đứt là Bicubic trên cùng50 ảnh.
Đường dọc đánh dấu epoch của **best.pt theo PSNR**. Dấu sao là giá trị tốt nhất riêng từng metric,
có thể thuộc epoch khác và không có checkpoint riêng được lưu. Số ở đây được đọc từ history, không tính lại trên một crop.
''')
add('code', '''
epochs = [int(row['epoch']) for row in history]
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
for ax, key, title in zip(axes, METRICS, ['PSNR ↑ (dB)', 'SSIM ↑', 'LPIPS ↓']):
    values = [row[key] for row in history]
    ax.plot(epochs, values, linewidth=1.3, label='SRResNet validation')
    ax.axhline(baseline_mean[key], linestyle='--', color='tab:orange', label='Bicubic')
    ax.axvline(best_epoch, color='gray', linestyle=':', label=f'best.pt: epoch {best_epoch}')
    metric_best = min(history, key=lambda row: row[key]) if key == 'LPIPS' else max(history, key=lambda row: row[key])
    if np.isfinite(metric_best[key]):
        ax.scatter(metric_best['epoch'], metric_best[key], marker='*', s=120, color='tab:red', zorder=5)
    ax.set_title(title)
    ax.set_xlabel('Epoch')
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
fig.suptitle(f"Batch {config.get('batch_size')} | {len(history)} validation epochs | RGB, full images")
fig.tight_layout()
curve_path = PREVIEW_DIR / 'validation_vs_bicubic.png'
fig.savefig(curve_path, dpi=160, bbox_inches='tight')
plt.show()

print(f"{'Metric':<12} {'Bicubic':>12} {'best.pt':>12} {'SR - Bicubic':>15}")
for key in METRICS:
    delta = best_row[key] - baseline_mean[key]
    print(f'{key:<12} {baseline_mean[key]:12.6f} {best_row[key]:12.6f} {delta:15.6f}')
print('PSNR/SSIM: chênh lệch dương là tốt hơn; LPIPS: chênh lệch âm là tốt hơn.')
print('Đã lưu biểu đồ:', curve_path)
''')

add('markdown', '''
## 4. Nạp best.pt và suy luận theo tile

Kiến trúc sao chép nguyên các class SRResNet của lesson09, nạp weight và thống kê BatchNorm bằng `strict=True`.
`eval()` dùng thống kê BN đã lưu; `inference_mode()` bỏ theo dõi gradient khi xem ảnh.
Chia tile LR với halo48 để giữ ngữ cảnh, ghép phần lõi thành ảnh SR toàn phần; không crop ảnh đánh giá.
Dùng core64 để phù hợp GPU local4GB. Nếu thiếu VRAM, thử core32 rồi chuyển CPU; thời gian có thể lâu hơn.
''')

model_tree = ast.parse(''.join(source_nb['cells'][8]['source']))
model_lines = ''.join(source_nb['cells'][8]['source']).splitlines()
model_source = '\n\n'.join('\n'.join(model_lines[node.lineno - 1:node.end_lineno])
                           for node in model_tree.body if isinstance(node, ast.ClassDef) and node.name != 'DIV2KPatchDataset')
inference_tree = ast.parse(''.join(source_nb['cells'][16]['source']))
inference_lines = ''.join(source_nb['cells'][16]['source']).splitlines()
selected = []
for node in inference_tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in ['full_fp32_convolution', 'forward_eval_fp32', 'infer_tiled']:
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        selected.append('\n'.join(inference_lines[start-1:node.end_lineno]))
add('code', model_source + '\n\n' + '\n\n'.join(selected) + dedent('''

model = SRResNet(channels=config['channels'], num_blocks=config['num_blocks'])
model.load_state_dict(best_checkpoint['model_state'], strict=True)
model.eval()
# Không giữ optimizer_state của checkpoint trong RAM sau khi nạp model.
del best_checkpoint
try:
    model.to(DEVICE)
except torch.cuda.OutOfMemoryError:
    model.cpu()
    torch.cuda.empty_cache()
    DEVICE = torch.device('cpu')
    print('Không đủ VRAM để nạp model: dùng CPU.')
print('Đã nạp best.pt epoch', best_epoch, '| device:', next(model.parameters()).device)

@torch.inference_mode()
def render_sr(lr_tensor, core=64):
    for trial_core in dict.fromkeys([core, 32]):
        try:
            return infer_tiled(model, lr_tensor, core=trial_core, halo=48).clamp(0, 1)
        except torch.cuda.OutOfMemoryError:
            if next(model.parameters()).device.type != 'cuda':
                raise
            torch.cuda.empty_cache()
            print('Thiếu VRAM với core', trial_core, ': thử mức kế tiếp.')
    model.cpu()
    torch.cuda.empty_cache()
    print('Dùng CPU cho model để hoàn tất ảnh này và các ảnh tiếp theo.')
    return infer_tiled(model, lr_tensor, core=64, halo=48).clamp(0, 1)
'''))

add('markdown', '''
## 5. Chọn ảnh và vị trí crop

Đổi `IMAGE_ID` (ví dụ `'0007'`, `'0368'`) rồi chạy lại mục5–6 để xem ảnh khác.
Crop dùng tọa độ **trên ảnh LR**: `(x,y)` là góc trái trên, kích thước48LR tương ứng192HR/SR.
Giữ `None` để crop giữa ảnh. Khung đỏ trên hàng toàn ảnh cho biết đúng vùng đang phóng lớn.

Cell tự tìm đúng thư mục DIV2K training đã giải nén trong DATA_ROOT. Nếu có nhiều bản, điền hai đường dẫn override.
Nếu Kaggle chỉ có hai ZIP ảnh, chạy bước giải nén dữ liệu ở lesson09 rồi đặt DATA_ROOT tới thư mục đã giải nén
(thường `/kaggle/temp/srresnet_data`). Notebook xem ảnh không giải nén toàn bộ dữ liệu tự động.
Ảnh riêng: đặt `CUSTOM_LR_PATH=Path(...)`; nếu không có HR thì giữ `CUSTOM_HR_PATH=None`, không báo metric tham chiếu.
''')
add('code', '''
IMAGE_ID = '0007'
CROP_SIZE_LR = 48
CROP_X_LR = None
CROP_Y_LR = None
CORE_LR = 64
LR_DIR_OVERRIDE = None
HR_DIR_OVERRIDE = None
CUSTOM_LR_PATH = None
CUSTOM_HR_PATH = None

def find_image_dir(folder_name, filename):
    candidates = sorted({p.resolve() for p in DATA_ROOT.rglob(folder_name)
                         if p.is_dir() and (p / filename).is_file()})
    assert len(candidates) == 1, (f'Tìm thấy {len(candidates)} thư mục {folder_name}: {candidates}. '
                                  'Đặt DATA_ROOT hoặc LR_DIR_OVERRIDE/HR_DIR_OVERRIDE tới dữ liệu đã giải nén.')
    return candidates[0]

if CUSTOM_LR_PATH is None:
    lr_parent = (Path(LR_DIR_OVERRIDE) if LR_DIR_OVERRIDE is not None
                 else find_image_dir('DIV2K_train_LR_bicubic', f'X4/{IMAGE_ID}x4.png') / 'X4')
    hr_parent = (Path(HR_DIR_OVERRIDE) if HR_DIR_OVERRIDE is not None
                 else find_image_dir('DIV2K_train_HR', f'{IMAGE_ID}.png'))
    lr_path, hr_path = lr_parent / f'{IMAGE_ID}x4.png', hr_parent / f'{IMAGE_ID}.png'
    view_label = IMAGE_ID
else:
    lr_path = Path(CUSTOM_LR_PATH)
    hr_path = None if CUSTOM_HR_PATH is None else Path(CUSTOM_HR_PATH)
    view_label = lr_path.stem

def read_rgb(path):
    assert Path(path).is_file(), f'Chưa có ảnh: {path}'
    with Image.open(path) as image:
        return np.array(image.convert('RGB'), dtype=np.float32) / 255.0

view_lr = read_rgb(lr_path)
view_hr = None if hr_path is None else read_rgb(hr_path)
lr_h, lr_w = view_lr.shape[:2]
if view_hr is not None:
    assert view_hr.shape == (4 * lr_h, 4 * lr_w, 3), 'HR/LR không đúng tỉ lệ ×4.'
assert isinstance(CROP_SIZE_LR, int) and CROP_SIZE_LR > 0
crop_size = min(CROP_SIZE_LR, lr_h, lr_w)
crop_x = (lr_w - crop_size) // 2 if CROP_X_LR is None else int(CROP_X_LR)
crop_y = (lr_h - crop_size) // 2 if CROP_Y_LR is None else int(CROP_Y_LR)
assert 0 <= crop_x <= lr_w - crop_size and 0 <= crop_y <= lr_h - crop_size, 'Crop vượt biên LR.'
assert isinstance(CORE_LR, int) and CORE_LR > 0
print('LR:', lr_path)
print('HR:', hr_path)
print('Crop LR (x,y,size):', crop_x, crop_y, crop_size)
print('Crop HR/SR:', 4 * crop_x, 4 * crop_y, 4 * crop_size)
''')

add('markdown', '''
## 6. Tạo ảnh ×4 và hiển thị toàn ảnh + crop

Cell này mới chạy model. Khi thay crop mà vẫn giữ cùng ảnh/model, chỉ cần chạy lại cell vẽ tiếp theo;
khi thay ID/đường dẫn hoặc best, chạy lại cell suy luận. Ảnh PNG lưu ở PREVIEW_DIR mới, không ghi đè run đã tải.
PNG dùng uint8 để xem/tải; biểu đồ metric vẫn lấy từ validation gốc, không đo lại trên ảnh PNG đã làm tròn.
''')
add('code', '''
view_tensor = torch.from_numpy(view_lr).permute(2, 0, 1).unsqueeze(0)
print('Đang xử lý', view_label, '| best epoch', best_epoch, flush=True)
view_sr_tensor = render_sr(view_tensor, core=CORE_LR)
view_sr = view_sr_tensor[0].permute(1, 2, 0).cpu().numpy()
with torch.inference_mode():
    view_bc = F.interpolate(view_tensor, scale_factor=4, mode='bicubic',
                            align_corners=False, antialias=False).clamp(0, 1)[0].permute(1, 2, 0).numpy()
assert view_sr.shape == (4 * lr_h, 4 * lr_w, 3) and np.isfinite(view_sr).all()
rendered_label = view_label
print('SR:', view_sr.shape, '| thiết bị:', next(model.parameters()).device)
''')
add('code', '''
assert rendered_label == view_label, 'Đã đổi ID: chạy lại cell suy luận phía trên.'
panels = [(view_lr, 'LR', 1), (view_bc, 'Bicubic ×4', 4),
          (view_sr, f'SRResNet ×4 | best epoch {best_epoch}', 4)]
if view_hr is not None:
    panels.append((view_hr, 'HR', 4))
fig, axes = plt.subplots(2, len(panels), figsize=(5 * len(panels), 9), squeeze=False)
for col, (image, title, scale) in enumerate(panels):
    h, w = image.shape[:2]
    x, y, p = crop_x * scale, crop_y * scale, crop_size * scale
    axes[0, col].imshow(image, interpolation='nearest')
    axes[0, col].add_patch(Rectangle((x - .5, y - .5), p, p, fill=False, edgecolor='red', linewidth=1.5))
    axes[0, col].set_title(f'{view_label} | {title} | {w}×{h}')
    axes[1, col].imshow(image[y:y+p, x:x+p], interpolation='nearest')
    axes[1, col].set_title(f'{title} | crop {p}×{p}')
    axes[0, col].axis('off')
    axes[1, col].axis('off')
fig.tight_layout()
view_key = hashlib.sha256((str(lr_path.resolve()) + f'|{crop_x},{crop_y},{crop_size}').encode()).hexdigest()[:8]
comparison_path = PREVIEW_DIR / f'{view_label}_{view_key}_best_epoch_{best_epoch}_comparison.png'
sr_path = PREVIEW_DIR / f'{view_label}_best_epoch_{best_epoch}_SR.png'
fig.savefig(comparison_path, dpi=150, bbox_inches='tight')
plt.show()
Image.fromarray(np.rint(view_sr * 255).astype(np.uint8)).save(sr_path)
print('Ảnh SR:', sr_path)
print('Hình so sánh:', comparison_path)
''')

nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                  'language_info': {'name': 'python', 'version': '3.11'}},
      'nbformat': 4, 'nbformat_minor': 5}
for i, cell in enumerate(cells):
    cell['id'] = f'preview-{i:02d}'
    cell['source'] = cell['source'].splitlines(keepends=True)
    if cell['cell_type'] == 'code':
        ast.parse(''.join(cell['source']))
target = ROOT / 'lesson_10_srresnet_checkpoint_preview.ipynb'
assert not target.exists(), 'Không ghi đè notebook người dùng.'
target.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
print(f'Created {target.name}: {len(cells)} cells; code syntax checked only.')
