import ast,json
from pathlib import Path
from textwrap import dedent
import nbformat
ROOT=Path(__file__).resolve().parents[1]
old=json.loads((ROOT/'lesson_14_srgan_kaggle_batch32.ipynb').read_text(encoding='utf-8'))
def get_class(name):
    for c in old['cells']:
        if c['cell_type']!='code':continue
        s=''.join(c['source']);lines=s.splitlines()
        for x in ast.parse(s).body:
            if isinstance(x,ast.ClassDef) and x.name==name:return '\n'.join(lines[x.lineno-1:x.end_lineno])
    raise KeyError(name)
cells=[]
def add(kind,s):
    c={'id':f'l15-{len(cells):03}','cell_type':kind,'metadata':{},'source':dedent(s).strip()+'\n'}
    if kind=='code':c.update(execution_count=None,outputs=[])
    cells.append(c)
add('markdown','''
# Lesson15 — Đo train/eval gap của G/D, không train

Mục tiêu: trên **cùng batch32 center crops training**, đo đầu ra G.train/G.eval và
đánh giá cùng SR bằng D.train/D.eval. Không có optimizer, backward hoặc sửa checkpoint.
Chuyển train mode chỉ để quan sát BatchNorm; buffers được chụp/phục hồi sau từng phép đo.

Đây là kiểm tra chẩn đoán, không phải validation hoặc cấu hình model sửa lỗi.
Nếu gap lớn, nó xác nhận sự khác nhau của hai phép tính, chưa chứng minh toàn bộ
nguyên nhân run63 hoặc rằng chỉ sửa mode là đủ.

Bạn tự chạy mục1–4 trong kernel mới. Local: ZIP đã được assistant giải nén an toàn vào
outputs/lesson_14_srgan. Kaggle: dùng khi thư mục run63 và DIV2K đã giải nén còn tồn tại;
nếu phiên mới, giải nén ZIP và dữ liệu bằng setup trước, rồi chỉnh RUN_ROOT/DATA_ROOT.
''')
add('markdown','## 1. Đường dẫn, imports và class giữ nguyên')
add('code',r'''
from pathlib import Path
from datetime import datetime,timezone
from uuid import uuid4
import json,copy
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F

ON_KAGGLE=Path('/kaggle/working').is_dir()
PROJECT=Path('/kaggle/working/sr_project') if ON_KAGGLE else Path(r'F:\Downloads\khu lap trinh\DeepLearning\project')
RUN_ROOT=PROJECT/'outputs/lesson_14_srgan/kaggle_srgan_b32_20261030T051225Z_05138741'
DATA_ROOT=Path('/kaggle/temp/srgan_data') if ON_KAGGLE else PROJECT/'data/DIV2K'
DEVICE=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
OUT=PROJECT/'outputs/lesson_15_mode_diagnostic'/(
    datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8])
OUT.mkdir(parents=True,exist_ok=False)
assert (RUN_ROOT/'last.pt').is_file(),f'Chỉnh RUN_ROOT: {RUN_ROOT}'
print('Device:',DEVICE,'| Outputs:',OUT)
''')
add('code','\n\n'.join(get_class(n) for n in ['ResidualBlock','UpsampleBlock','SRResNet','DiscriminatorBlock','SRGANDiscriminator']))
add('markdown','''
## 2. Một batch32 cố định từ training split

Mỗi ảnh một center crop LR24/HR96. Không augmentation, không validation/final.
Các checkpoint dùng chính xác cùng tensor đầu vào.
''')
add('code','''
split=json.loads((RUN_ROOT/'div2k_750_50_seed42.json').read_text(encoding='utf-8'))
ids=split['train_ids'][:32]
assert len(ids)==32 and set(ids).isdisjoint(split['val_ids'])
hr_dirs=sorted(p for p in DATA_ROOT.rglob('DIV2K_train_HR') if (p/'0001.png').is_file())
lr_dirs=sorted(p/'X4' for p in DATA_ROOT.rglob('DIV2K_train_LR_bicubic') if (p/'X4/0001x4.png').is_file())
assert len(hr_dirs)==len(lr_dirs)==1, 'Chỉnh DATA_ROOT tới dữ liệu đã giải nén.'
lrs=[];hrs=[]
def tensor(image):return torch.from_numpy(np.array(image,copy=True)).permute(2,0,1).float()/255
for image_id in ids:
    with Image.open(lr_dirs[0]/f'{image_id}x4.png') as im:low=im.convert('RGB')
    with Image.open(hr_dirs[0]/f'{image_id}.png') as im:high=im.convert('RGB')
    w,h=low.size;assert high.size==(4*w,4*h)
    x,y=(w-24)//2,(h-24)//2
    lrs.append(tensor(low.crop((x,y,x+24,y+24))))
    hrs.append(tensor(high.crop((4*x,4*y,4*(x+24),4*(y+24)))))
lr=torch.stack(lrs).to(DEVICE);hr=torch.stack(hrs).to(DEVICE)
print(lr.shape,hr.shape,'IDs:',ids)
''')
add('markdown','''
## 3. Đo hai chế độ trên cùng dữ liệu và phục hồi BN buffers

G eval/train ở đây đều không tạo graph. Với mỗi SR tạo ra, D được đo ở cả hai chế độ
trên cùng HR/SR. Đặc biệt chú ý hai tổ hợp notebook14 dùng: G.eval/D.train và G.train/D.eval.
MSE này đo trên crop training, không so trực tiếp với bảng full-image validation.
''')
add('code','''
@torch.no_grad()
def in_mode(net,training,*inputs):
    mode=net.training
    buffers={k:v.detach().clone() for k,v in net.named_buffers()}
    try:
        net.train(training)
        return [net(x).detach() for x in inputs]
    finally:
        for k,b in net.named_buffers():b.copy_(buffers[k])
        net.train(mode)
        assert all(torch.equal(b,buffers[k]) for k,b in net.named_buffers())

generator_rows=[];discriminator_rows=[];images={}
# IEEE/deterministic nhằm giảm sai khác số học trong phép so chế độ, không chỉnh weights.
old_flags=(torch.backends.cudnn.conv.fp32_precision,torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic)
try:
    torch.backends.cudnn.conv.fp32_precision='ieee'
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    for filename in ['best_psnr.pt','best_lpips.pt','last.pt']:
        print('Đang đo:',filename,flush=True)
        c=torch.load(RUN_ROOT/filename,map_location='cpu',weights_only=True)
        epoch=c['epoch']
        G=SRResNet().to(DEVICE);G.load_state_dict(c['G'],strict=True)
        D=SRGANDiscriminator().to(DEVICE);D.load_state_dict(c['D'],strict=True)
        G.requires_grad_(False);D.requires_grad_(False)
        G.eval();D.eval()
        del c
        sr_eval=in_mode(G,False,lr)[0]
        sr_train=in_mode(G,True,lr)[0]
        generator_rows.append({'epoch':epoch,'mean_abs_G_train_eval':(sr_eval-sr_train).abs().mean().item(),
            'MSE_G_eval_raw':F.mse_loss(sr_eval,hr).item(),
            'MSE_G_train_raw':F.mse_loss(sr_train,hr).item(),
            'MSE_G_eval_clamp':F.mse_loss(sr_eval.clamp(0,1),hr).item(),
            'MSE_G_train_clamp':F.mse_loss(sr_train.clamp(0,1),hr).item()})
        images[f'epoch{epoch}_eval']=sr_eval[:1].clamp(0,1).cpu()
        images[f'epoch{epoch}_train']=sr_train[:1].clamp(0,1).cpu()
        for g_mode,sr in [('eval',sr_eval),('train',sr_train)]:
            for d_mode in ['eval','train']:
                real,fake=in_mode(D,d_mode=='train',hr,sr)
                ld=.5*(F.binary_cross_entropy_with_logits(real,torch.ones_like(real))+
                    F.binary_cross_entropy_with_logits(fake,torch.zeros_like(fake)))
                adv=F.binary_cross_entropy_with_logits(fake,torch.ones_like(fake))
                discriminator_rows.append({'epoch':epoch,'G_mode':g_mode,'D_mode':d_mode,
                    'D_real_probability_mean':real.sigmoid().mean().item(),
                    'D_fake_probability_mean':fake.sigmoid().mean().item(),
                    'D_loss':ld.item(),'G_adv_loss':adv.item()})
                del real,fake
        del G,D,sr_eval,sr_train
        if DEVICE.type=='cuda':torch.cuda.empty_cache()
finally:
    torch.backends.cudnn.conv.fp32_precision,torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic=old_flags

report={'image_ids':ids,'device':str(DEVICE),'run_root':str(RUN_ROOT),
    'generator':generator_rows,'discriminator':discriminator_rows,
    'optimizer_updates':0,'BN_buffers_restored_after_each_mode':True}
(OUT/'mode_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
''')
add('markdown','''
## 4. Cùng crop đầu tiên để nhìn khác biệt chế độ

Hàng trên G.eval, hàng dưới G.train; cột0/33/63 và HR cùng một patch. Hai hàng chỉ khác
chế độ tính BN, không có training hay cập nhật trọng số giữa chúng. Gửi mode_report.json
và hình này để phân tích trước khi thay recipe.
''')
add('code','''
fig,axes=plt.subplots(2,4,figsize=(13,7))
for row,mode in enumerate(['eval','train']):
    for col,epoch in enumerate([0,33,63]):
        value=images[f'epoch{epoch}_{mode}'][0].permute(1,2,0).numpy()
        axes[row,col].imshow(value,interpolation='nearest')
        axes[row,col].set_title(f'G epoch{epoch} · {mode}')
    axes[row,3].imshow(hr[:1].cpu()[0].permute(1,2,0).numpy(),interpolation='nearest')
    axes[row,3].set_title('HR · '+ids[0])
for ax in axes.flat:ax.axis('off')
fig.tight_layout();fig.savefig(OUT/'mode_comparison.png',dpi=160);plt.show()
print('Kết quả:',OUT)
''')
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'nbformat':4,'nbformat_minor':5}
nbformat.validate(nbformat.from_dict(nb))
for c in cells:
    if c['cell_type']=='code':
        tree=ast.parse(c['source'])
        assert not any(isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr in ['backward','step'] for x in ast.walk(tree))
path=ROOT/'lesson_15_srgan_mode_diagnostic.ipynb'
assert not path.exists()
path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
print('Created',path,'schema/syntax PASS; no backward/optimizer step. No cells/forward executed.')
