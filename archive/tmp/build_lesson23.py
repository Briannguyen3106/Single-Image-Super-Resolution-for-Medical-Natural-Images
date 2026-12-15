import ast
import hashlib
import json
from pathlib import Path
import shutil

root = Path.cwd()
out = root / 'outputs/srgan_reference_basicsr'
docs = root / 'docs/references'
docs.mkdir(parents=True, exist_ok=True)
shutil.copyfile(root / 'outputs/code_audit/lesson18_reference/LICENSE.txt', docs / 'LICENSE.BasicSR.txt')
provenance = {
    'checked_on': '2026-11-16',
    'model_zoo': 'https://github.com/XPixelGroup/BasicSR/blob/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a/docs/ModelZoo.md',
    'experiment': '004_MSRGAN_x4_f64b16_DIV2K_400k_B16G1_wandb',
    'experiment_folder': 'https://drive.google.com/drive/folders/1S9sizGNLAEy3XPHxAbsIInG_B0MybU9O',
    'training_version_in_log': '1.0.0+b638e0e',
    'historical_commit_full_sha_verified': False,
    'implementation_reference_commit': '8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a',
    'checkpoint_key_observed_with_pickletools': 'params',
    'ema_key_observed': False,
    'model_execution_performed': False,
    'files': {}
}
for name, file_id in [('net_g_400000.pth', '1Wxm_vj1QphkK4jfI7Dh3hrVqxKFpICLB'),
                      ('train_004_MSRGAN_20200711_154512.log', '1RD3h1ztRpEyRmc8XDE1l035hZ1hvp6IA')]:
    b = (out / name).read_bytes()
    provenance['files'][name] = {'path': f'outputs/srgan_reference_basicsr/{name}',
        'url': f'https://drive.google.com/uc?export=download&id={file_id}',
        'sha256': hashlib.sha256(b).hexdigest(), 'bytes': len(b)}
(docs / 'basicsr_msrgan_400k.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
cells = []
def cell(kind, text):
    c = {'cell_type': kind, 'metadata': {}, 'source': text.strip().splitlines(keepends=True)}
    if kind == 'code':
        ast.parse(text.strip())
        c.update(execution_count=None, outputs=[])
    cells.append(c)
cell('markdown', '''# Lesson 23 · Xem checkpoint MSRGAN công khai trên cùng đầu vào

**Mục đích:** tìm ứng viên cải thiện chi tiết mà không gây sọc khó chấp nhận, phục vụ K3/K4.
Đầu vào là LR Bicubic ×4 có sẵn; đầu ra là crop RGB ×4, so cùng tọa độ với HR.
MSRGAN là biến thể Modified SRGAN của BasicSR, không phải bản SRGAN nguyên gốc của tác giả paper.

Đã tải checkpoint và log từ thư mục được Model Zoo BasicSR dẫn tới. Log ghi
`BasicSR 1.0.0+b638e0e`, 400.000 update; file có khóa `params`, không thấy `params_ema`.
Recipe mới tại commit `8d56e3a...` có EMA nên không dùng nó để mô tả lịch sử file này.
Mã G dưới đây dựa trên MSRResNet tại commit đã lưu, phù hợp cấu trúc G in trong log.
**Chưa đối chiếu đầy đủ forward/preprocessing với mã lịch sử b638e0e.** Strict load kiểm
key/shape, không chứng minh forward parity. Kết quả ở đây là phép xem ứng viên với adapter được mô tả.

Không training, không sweep, không benchmark toàn bộ dataset. Bạn chạy các cell từ trên xuống.
Cell nạp model tạo object mới rồi nạp đủ trọng số; không sửa checkpoint gốc.
Ưu tiên chạy 1 crop trước; sau đó tối đa 4 ảnh × 4 phương pháp, dừng để nhận xét.
Chưa có thời gian đo trên máy này. Khi thiếu bộ nhớ, giảm kích thước crop, không cần train thêm.

DIV2K train có thể đã nằm trong dữ liệu train của model công khai; đây là kiểm tra phù hợp
cho tích hợp, không gọi là holdout. Các crop/PSNR không thay cho benchmark full-image.
Nguồn và SHA256: `docs/references/basicsr_msrgan_400k.json`;
giới hạn: `docs/references/basicsr_msrgan_400k_audit.md`.
''')
cell('code', '''import hashlib
import json
from pathlib import Path
from uuid import uuid4
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path.cwd()
assert (ROOT / 'AGENTS.md').is_file(), 'Mở notebook từ project root hoặc sửa ROOT.'
DATA = ROOT / 'data/DIV2K'
HR_DIR = DATA / 'DIV2K_train_HR'
LR_DIR = DATA / 'DIV2K_train_LR_bicubic/X4'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
RUN = ROOT / 'outputs/lesson_21_srgan_long/kaggle_srgan_long21_b32_20261109T005326Z_ec9b3677'
OUT = ROOT / 'outputs/lesson_23_msrgan_preview' / uuid4().hex[:8]
print('Thiết bị:', DEVICE, '| PyTorch:', torch.__version__)
''')
cell('markdown', '''## Mã Generator và nạp trọng số

Giữ kiến trúc project để xem SRResNet/B260. Với BasicSR, G không BN, residual dùng ReLU,
upsampling dùng PixelShuffle và LeakyReLU 0,1, đầu ra cộng nền bilinear.
Chỉ đưa RGB float32 [0,1] vào G. Chuẩn hóa ImageNet thuộc VGG loss lúc training,
không áp lên input G. Đây là adapter theo nguồn đã audit; preprocessing lịch sử còn chờ đối chiếu.

Mã MSRResNet trích từ XPixelGroup/BasicSR, Apache-2.0; license tại
`docs/references/LICENSE.BasicSR.txt`. Bỏ registry và phần khởi tạo riêng vì sẽ strict-load
toàn bộ checkpoint. ResidualBlockNoBN bên dưới viết lại tối thiểu theo cấu trúc tham chiếu;
chưa chạy kiểm tra parity với upstream.
''')
old = json.loads((root / 'lesson_22_srgan_artifact_probe_local.ipynb').read_text(encoding='utf-8'))
cell('code', ''.join(old['cells'][3]['source']))
source = (root / 'outputs/code_audit/lesson18_reference/basicsr/archs/srresnet_arch.py').read_text(encoding='utf-8')
source = source[source.index('class MSRResNet'):]
lines = source.splitlines()
start = next(i for i,s in enumerate(lines) if s.strip() == '# initialization')
end = next(i for i,s in enumerate(lines) if s.startswith('    def forward'))
source = '\n'.join(lines[:start] + lines[end:])
cell('code', '''# Adapted from XPixelGroup/BasicSR; Apache-2.0.
class ResidualBlockNoBN(nn.Module):
    def __init__(self, num_feat=64):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return x + self.conv2(self.relu(self.conv1(x)))

def make_layer(block, num_blocks, **kwargs):
    return nn.Sequential(*(block(**kwargs) for _ in range(num_blocks)))

''' + source)
cell('code', '''provenance = json.loads((ROOT / 'docs/references/basicsr_msrgan_400k.json').read_text())
models = {}
hashes = {}
def read_checked(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == expected, f'SHA256 khác: {path}'
    hashes[str(path.relative_to(ROOT))] = actual
    return torch.load(path, map_location='cpu', weights_only=True)

for label, epoch, digest in [
    ('SRResNet best792', 0, 'a9cb98c1362b53bf7f4261bc9ca8d89f2ba4f90dfdec59d6504f3bf7cfd0d149'),
    ('B260', 260, 'c848d6eb2a1595f50471020f325692eccbd8db63659cb70e4265364d3f1cdc08')]:
    payload = read_checked(RUN / f'arms/B/candidates/epoch_{epoch:04d}_G.pt', digest)
    assert payload['epoch'] == epoch
    model = SRResNet()
    model.load_state_dict(payload['G'], strict=True)
    models[label] = model.to(DEVICE).eval()

info = provenance['files']['net_g_400000.pth']
payload = read_checked(ROOT / info['path'], info['sha256'])
assert 'params' in payload and 'params_ema' not in payload, payload.keys()
model = MSRResNet()
model.load_state_dict(payload['params'], strict=True)
assert sum(p.numel() for p in model.parameters()) == 1517571  # số in trong log nguồn
models['BasicSR MSRGAN 400k'] = model.to(DEVICE).eval()
print('Đã strict-load:', list(models))
''')
cell('markdown', '''## Hàm cố định: lấy crop có ngữ cảnh

Mỗi model nhận cùng vùng LR mở rộng 48 pixel mỗi phía, rồi chỉ giữ crop ở giữa.
Kiểm tra lại với halo 56 để phát hiện ảnh hưởng biên cắt trên mẫu đang xem.
Không ghép tile và không suy ra thời gian ứng dụng từ crop này.
Hiển thị và PSNR dùng ảnh đã clamp, làm tròn RGB 8 bit; lưu cả tỷ lệ vượt range trước clamp.
Bicubic dùng PIL, là baseline của phép xem này. PSNR RGB trên crop không cắt thêm biên.
''')
# Reuse only the precision context manager, not the inference/probe cells.
precision = ''.join(old['cells'][6]['source']).split('@torch.inference_mode()')[0]
cell('code', precision + '''
@torch.inference_mode()
def infer_crop(network, lr, box, halo):
    x, y, w, h = box
    H, W = lr.shape[-2:]
    x0, y0 = max(0, x-halo), max(0, y-halo)
    x1, y1 = min(W, x+w+halo), min(H, y+h+halo)
    with full_fp32_convolution(network):
        result = network(lr[:, :, y0:y1, x0:x1].to(DEVICE))
    result = result[:, :, 4*(y-y0):4*(y+h-y0), 4*(x-x0):4*(x+w-x0)].cpu()
    assert result.shape == (1, 3, 4*h, 4*w)
    assert torch.isfinite(result).all()
    return result

def uint8_image(tensor):
    return tensor[0].clamp(0, 1).permute(1, 2, 0).mul(255).round().byte().numpy()

def psnr8(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float('inf') if mse == 0 else float(10 * np.log10(255**2 / mse))

def preview_case(image_id, box):
    lr_file, hr_file = LR_DIR / f'{image_id}x4.png', HR_DIR / f'{image_id}.png'
    with Image.open(lr_file) as im:
        lr_pil = im.convert('RGB')
    with Image.open(hr_file) as im:
        hr_pil = im.convert('RGB')
    assert hr_pil.size == (4*lr_pil.width, 4*lr_pil.height)
    x, y, w, h = box
    assert all(isinstance(v, int) for v in box)
    assert min(x,y) >= 0 and min(w,h) > 0
    assert x+w <= lr_pil.width and y+h <= lr_pil.height, (image_id, lr_pil.size, box)
    hr_box = (4*x, 4*y, 4*(x+w), 4*(y+h))
    target = np.array(hr_pil.crop(hr_box))
    bicubic = lr_pil.resize(hr_pil.size, Image.Resampling.BICUBIC).crop(hr_box)
    images = {'HR': target, 'Bicubic PIL': np.array(bicubic)}
    lr = torch.from_numpy(np.array(lr_pil).copy()).permute(2,0,1).float().unsqueeze(0)/255
    rows = []
    for label, network in models.items():
        a = infer_crop(network, lr, box, 48)
        b = infer_crop(network, lr, box, 56)
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-3)
        images[label] = uint8_image(a)
        rows.append({'method': label, 'halo_max_abs': float((a-b).abs().max()),
                     'out_of_range_fraction': float(((a<0)|(a>1)).float().mean())})
    rows.insert(0, {'method': 'Bicubic PIL'})
    for row in rows:
        row['psnr_crop_rgb_uint8'] = psnr8(images[row['method']], target)
    fig, axes = plt.subplots(1, len(images), figsize=(18,4))
    for ax, (label, pixels) in zip(axes, images.items()):
        ax.imshow(pixels, interpolation='nearest'); ax.set_title(label); ax.axis('off')
    fig.suptitle(f'{image_id} | crop LR xywh={box}'); fig.tight_layout()
    folder = OUT / f'{image_id}_{x}_{y}_{w}_{h}'
    folder.mkdir(parents=True, exist_ok=False)
    for i,(label,pixels) in enumerate(images.items()):
        Image.fromarray(pixels).save(folder / f'{i:02d}.png')
    fig.savefig(folder / 'comparison.png', dpi=140)
    plt.show(); plt.close(fig)
    record = {'id': image_id, 'crop_lr_xywh': box, 'halo_lr': [48,56], 'rows': rows,
        'checkpoints': hashes, 'torch': torch.__version__, 'device': str(DEVICE),
        'source_images_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (lr_file, hr_file)},
        'scope': 'crop preview; historical forward parity pending; no runtime benchmark'}
    (folder / 'observations.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps(rows, indent=2), '\\nLưu tại:', folder)
''')
cell('markdown', '''## Chọn ảnh và crop ở một chỗ

Tọa độ dưới đây tính trên **LR**, không phải HR. Crop xe `0518` giữ đúng vùng
HR `(924,384,192,192)` của phép so trước. Ba vùng còn lại là gợi ý, xem khung trên
ảnh tổng thể rồi chỉnh cho đúng chữ/texture cần xem trước khi chạy.
`RUN_IDS` mặc định chỉ có xe; sau khi kiểm tra thành công, chọn tối đa bốn ID có sẵn.
Chạy lại cell tạo thư mục mới, giữ kết quả cũ.
''')
cell('code', '''CASES = {
    '0518': (231, 96, 48, 48),   # sơn xe và đường biên, vùng đã có đối chiếu
    '0007': (180, 120, 64, 64),  # cây/đá
    '0033': (160, 60, 96, 48),   # chữ trên sân khấu; chỉnh khung nếu cần
    '0759': (160, 120, 64, 64),  # lông chó/biên với nền
}
RUN_IDS = ['0518']
RUN_INFERENCE = False  # xem khung trước; đổi True để so ảnh bằng các model

assert RUN_IDS and len(RUN_IDS) <= 4 and len(set(RUN_IDS)) == len(RUN_IDS)
for image_id in RUN_IDS:
    box = CASES[image_id]
    with Image.open(LR_DIR / f'{image_id}x4.png') as im:
        fig, ax = plt.subplots(figsize=(9,5)); ax.imshow(im.convert('RGB'))
        ax.add_patch(Rectangle(box[:2], box[2], box[3], fill=False, edgecolor='red', linewidth=2))
        ax.set_title(f'{image_id} | LR xywh={box}'); plt.show(); plt.close(fig)
if RUN_INFERENCE:
    OUT = ROOT / 'outputs/lesson_23_msrgan_preview' / uuid4().hex[:8]
    for image_id in RUN_IDS:
        preview_case(image_id, CASES[image_id])
else:
    print('Mới xem vị trí. Đổi RUN_INFERENCE=True và chạy lại cell này để inference.')
''')
cell('markdown', '''## Dừng và nhận xét trước bước tiếp

Sau tối đa bốn ảnh, ghi từng vùng: (1) có thêm chi tiết hữu ích so SRResNet không,
(2) sọc/vân lặp trên sơn, trời hay nền trơn, (3) lệch màu, halo, biến dạng chữ/biên.
Nêu model ưu tiên và lý do chấp nhận/loại, cùng đường dẫn `comparison.png`.

Đề xuất điều kiện xem xét K4: có lợi ích chi tiết ở ít nhất hai vùng texture;
không có sọc/biến dạng mà bạn đánh giá là gây mất tập trung trên bốn vùng đã chọn.
Đây là ngưỡng đề xuất chờ bạn đồng ý, chưa phải kết luận đạt K4.
Nếu ứng viên vẫn có lỗi khó chấp nhận, dừng phép xem và báo ảnh; không tự mở training.
K3 vẫn cần đối chiếu mã lịch sử/preprocessing và đường inference thực tế trước chốt tích hợp.
''')
nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name':'Python 3', 'language':'python', 'name':'python3'},
      'language_info': {'name':'python'}}, 'nbformat':4, 'nbformat_minor':5}
for i,c in enumerate(cells):
    c['id'] = f'lesson23-{i:03d}'
target = root / 'lesson_23_basicsr_msrgan_checkpoint_preview.ipynb'
assert not target.exists(), 'Không ghi đè notebook đã tồn tại.'
target.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print('Written', target.name, '| cells:', len(cells), '| code syntax checked, no cells executed')
