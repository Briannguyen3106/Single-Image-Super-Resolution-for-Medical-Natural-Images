import ast
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
cells = []
def add(kind, source):
    c = dict(cell_type=kind, metadata={}, source=dedent(source).strip()+'\n')
    if kind == 'code': c.update(execution_count=None, outputs=[])
    cells.append(c)
def classes(filename, names):
    nb = json.loads((ROOT/filename).read_text(encoding='utf-8'))
    found = {}
    for c in nb['cells']:
        if c['cell_type'] != 'code': continue
        s = ''.join(c['source']); lines = s.splitlines()
        for n in ast.parse(s).body:
            if isinstance(n, ast.ClassDef) and n.name in names:
                found[n.name] = '\n'.join(lines[n.lineno-1:n.end_lineno])
    return '\n\n'.join(found[n] for n in names)

add('markdown', '''
# Lesson 11 — SRGAN: kiểm tra loss và đường gradient

Mục tiêu: nạp G từ SRResNet batch32 epoch800 do bạn chọn, tạo D mới,
dùng VGG19 pretrained cố định và kiểm tra gradient trên **một patch training**.
Không optimizer, không cập nhật trọng số, không training dài, không dùng 100 ảnh final.
Bạn tự chạy tuần tự. Chạy lại mục2 sẽ nạp lại G và khởi tạo lại D.

G/D dùng eval trong bài kiểm tra này để BatchNorm không đổi running statistics.
Đây là bài kiểm tra đường tính toán, chưa phải chế độ train của vòng GAN.
Batch kiểm tra bằng1 để tiết kiệm VRAM, không đổi batch32 của lượt SRResNet gốc.
''')
add('code', r'''
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
import json, hashlib, math
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import vgg19, VGG19_Weights

ROOT = Path(r'F:\Downloads\khu lap trinh\DeepLearning\project')
CHECKPOINT = ROOT / 'outputs/kaggle_transfer/batch32_recovery/last.pt'
MANIFEST = ROOT / 'data/splits/div2k_750_50_seed42.json'
DATA_ROOT = ROOT / 'data/DIV2K'
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
LAMBDA_ADV = 1e-3
torch.manual_seed(42)
print('Thiết bị:', DEVICE)
print('Nếu OOM: restart kernel, đổi DEVICE thành torch.device("cpu"), rồi chạy lại.')
''')
add('markdown','''
## 2. G pretrained và D khởi tạo mới

Giữ nguyên class G từ lesson09 và D từ lesson08. Chỉ nạp model_state của checkpoint;
không nạp optimizer SRResNet vào SRGAN. Kiểm tra metadata đúng epoch800/batch32.
''')
add('code',classes('lesson_09_srresnet_kaggle_batch32.ipynb', ['ResidualBlock','UpsampleBlock','SRResNet'])+'\n\n'+classes('lesson_08_srgan_discriminator.ipynb',['DiscriminatorBlock','SRGANDiscriminator']))
add('code','''
assert CHECKPOINT.is_file(), CHECKPOINT
checkpoint_sha256 = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
print('Epoch:', ckpt['epoch'], '| Batch:', ckpt['config']['batch_size'],
      '| pending:', ckpt.get('pending_validation'))
assert ckpt['epoch'] == 800 and ckpt['config']['batch_size'] == 32
assert ckpt.get('pending_validation') is False
G = SRResNet()
G.load_state_dict(ckpt['model_state'], strict=True)
G = G.to(DEVICE).eval()
D = SRGANDiscriminator().to(DEVICE).eval()
source_config = ckpt['config']
del ckpt
print('Đã nạp G; D mới. Chưa cập nhật trọng số.')
''')
add('markdown','''
## 3. VGG54: bộ đo cố định

Lần đầu cell này có thể tải trọng số VGG19 chính thức (~548MB), cần mạng.
Không fallback sang VGG ngẫu nhiên nếu tải lỗi. Lấy features[:36]: sau ReLU5_4,
trước Pool5; chuẩn hóa RGB cùng mean/std, không resize224 hoặc crop ảnh.

SR dùng đầu ra thô của G (không clamp trong loss để tránh cắt gradient).
HR ở [0,1]. G pretrained cũng có thể tạo giá trị ngoài [0,1]; cell in khoảng để quan sát.
Content loss dùng mean trên B,C,H,W. Lambda1e-3 chỉ là lựa chọn khởi đầu minh bạch;
scale loss phụ thuộc chuẩn hóa/reduction, không tuyên bố tái hiện toàn bộ paper.
''')
add('code','''
class VGG54(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = vgg19(weights=VGG19_Weights.IMAGENET1K_V1)
        self.features = backbone.features[:36]
        self.features.requires_grad_(False)
        self.register_buffer('mean', torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('std', torch.tensor([.229,.224,.225]).view(1,3,1,1))
    def forward(self, image):
        return self.features((image-self.mean)/self.std)

VGG = VGG54().to(DEVICE).eval()
assert not any(p.requires_grad for p in VGG.parameters())
assert isinstance(VGG.features[-1], nn.ReLU)
bce = nn.BCEWithLogitsLoss()
''')
add('markdown','''
## 4. Một cặp LR24/HR96 từ split training

Center crop cố định cùng tọa độ ×4; không augmentation. Dự kiến VGG trả [1,512,6,6],
D trả [1,1]. Ảnh đầu tiên trong train_ids; không lấy ảnh final evaluation.
''')
add('code','''
split = json.loads(MANIFEST.read_text(encoding='utf-8'))
image_id = split['train_ids'][0]
lr_path = DATA_ROOT / 'DIV2K_train_LR_bicubic/X4' / f'{image_id}x4.png'
hr_path = DATA_ROOT / 'DIV2K_train_HR' / f'{image_id}.png'
with Image.open(lr_path) as im: lr_image = im.convert('RGB')
with Image.open(hr_path) as im: hr_image = im.convert('RGB')
w,h = lr_image.size
assert hr_image.size == (4*w,4*h) and min(w,h)>=24
x,y = (w-24)//2,(h-24)//2
def tensor(image):
    return torch.from_numpy(np.array(image, copy=True)).permute(2,0,1).float()[None].to(DEVICE)/255
lr = tensor(lr_image.crop((x,y,x+24,y+24)))
hr = tensor(hr_image.crop((4*x,4*y,4*(x+24),4*(y+24))))
assert tuple(lr.shape)==(1,3,24,24) and tuple(hr.shape)==(1,3,96,96)
print(image_id, lr.shape, hr.shape)

def snapshot(module):
    return {k:v.detach().cpu().clone() for k,v in module.state_dict().items()}
def assert_unchanged(module, before):
    assert all(torch.equal(v.detach().cpu(),before[k]) for k,v in module.state_dict().items())
def grad_norm(parameters):
    return math.sqrt(sum(float(p.grad.detach().double().square().sum())
                         for p in parameters if p.grad is not None))
def no_gradients(module):
    return all(p.grad is None for p in module.parameters())
before_G, before_D = snapshot(G), snapshot(D)
''')
add('markdown','''
## 5. Bước D: nhãn HR=1, SR=0; gradient chỉ về D

Để nhìn rõ detach, SR bên dưới có graph nối với G, nhưng D chỉ nhận sr.detach().
Backward chưa phải cập nhật trọng số: không có optimizer.step().
''')
add('code','''
G.zero_grad(set_to_none=True); D.zero_grad(set_to_none=True)
D.requires_grad_(True)
sr = G(lr)
real_logits, fake_logits = D(hr), D(sr.detach())
assert tuple(real_logits.shape)==tuple(fake_logits.shape)==(1,1)
loss_D = .5*(bce(real_logits, torch.ones_like(real_logits))
             + bce(fake_logits, torch.zeros_like(fake_logits)))
assert torch.isfinite(loss_D)
loss_D.backward()
norm_D = grad_norm(D.parameters())
assert norm_D > 0 and math.isfinite(norm_D)
assert no_gradients(G) and no_gradients(VGG)
assert_unchanged(G,before_G); assert_unchanged(D,before_D)
result_D = {'loss_D':loss_D.item(), 'D_grad_norm':norm_D, 'G_has_grad':False}
print(result_D)
del sr,real_logits,fake_logits,loss_D
D.zero_grad(set_to_none=True)
''')
add('markdown','''
## 6. Bước G: VGG/D cố định nhưng gradient truyền xuyên về G

Kiểm tra gradient của content và adversarial riêng, rồi backward tổng.
D dùng eval để cả BN buffers giữ nguyên. Không dùng no_grad quanh D(SR) hay VGG(SR).
HR feature tính no_grad vì chỉ làm đích. Có gradient không có nghĩa ảnh đã cải thiện.
''')
add('code','''
G.zero_grad(set_to_none=True); D.zero_grad(set_to_none=True)
D.requires_grad_(False)
try:
    sr = G(lr)
    features_sr = VGG(sr)
    with torch.no_grad():
        features_hr = VGG(hr)
    assert tuple(features_sr.shape)==tuple(features_hr.shape)==(1,512,6,6)
    assert features_sr.requires_grad and not features_hr.requires_grad
    loss_content = F.mse_loss(features_sr,features_hr)
    logits = D(sr)
    loss_adv = bce(logits,torch.ones_like(logits))
    loss_G = loss_content + LAMBDA_ADV*loss_adv
    assert all(torch.isfinite(v).item() for v in [loss_content,loss_adv,loss_G])
    # Chọn lớp output của G để kiểm tra từng đường gradient độc lập.
    probe = G.output.weight
    grad_content = torch.autograd.grad(loss_content,probe,retain_graph=True)[0]
    grad_adv = torch.autograd.grad(loss_adv,probe,retain_graph=True)[0]
    for grad in [grad_content,grad_adv]:
        assert torch.isfinite(grad).all() and grad.norm()>0
    loss_G.backward()
    assert torch.allclose(probe.grad,grad_content+LAMBDA_ADV*grad_adv,
                          atol=1e-5,rtol=1e-3), 'Kiểm tra lại tổng gradient.'
    assert no_gradients(D) and no_gradients(VGG)
    assert_unchanged(G,before_G); assert_unchanged(D,before_D)
    norm_G = grad_norm(G.parameters())
    assert norm_G>0 and math.isfinite(norm_G)
    report = {'image_id':image_id,'source_checkpoint':str(CHECKPOINT),
        'sha256':checkpoint_sha256,'source_epoch':800,'source_batch':32,
        'lambda_adv':LAMBDA_ADV,'mode':'eval_gradient_probe_no_updates',
        **result_D,'loss_content':loss_content.item(),'loss_adv':loss_adv.item(),
        'loss_G':loss_G.item(),'G_grad_norm':norm_G,
        'content_probe_grad_norm':grad_content.norm().item(),
        'adv_probe_grad_norm':grad_adv.norm().item(),
        'sr_min':sr.detach().min().item(),'sr_max':sr.detach().max().item(),
        'device':str(DEVICE),'torch_version':str(torch.__version__)}
    print(json.dumps(report,ensure_ascii=False,indent=2))
    out = ROOT/'outputs/lesson_11_srgan_gradient_check'/(
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8])
    out.mkdir(parents=True,exist_ok=False)
    (out/'gradient_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('PASS: gradient đúng nhánh; không cập nhật weights/BN. Báo cáo:',out)
finally:
    D.requires_grad_(True)
    G.zero_grad(set_to_none=True); D.zero_grad(set_to_none=True)
''')
add('markdown','''
## Đọc kết quả

Gửi output metadata mục2, loss/gradient mục5–6 hoặc traceback nếu lỗi.
PASS chỉ xác nhận đường gradient trên patch này; chưa xác nhận GAN training ổn định.
Tiếp theo mới chuẩn bị optimizer mới và vòng D→G có checkpoint riêng.

Nguồn: [Torchvision VGG19](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vgg19.html),
[SRGAN](https://openaccess.thecvf.com/content_cvpr_2017/html/Ledig_Photo-Realistic_Single_Image_CVPR_2017_paper.html).
''')
nb = dict(cells=cells, metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
    'language_info':{'name':'python','version':'3.11'}}, nbformat=4, nbformat_minor=5)
for i,c in enumerate(cells):
    c['id']=f'l11-{i:03}'
    if c['cell_type']=='code': ast.parse(c['source'])
import nbformat
nbformat.validate(nbformat.from_dict(nb))
path=ROOT/'lesson_11_srgan_loss_gradient_check.ipynb'
assert not path.exists()
path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
print('Created:',path,'| cells:',len(cells),'| syntax/schema PASS; no cells executed')
