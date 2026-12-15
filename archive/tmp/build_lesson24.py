"""Author notebook only. Never execute its cells during construction."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path.cwd()
TARGET = ROOT / 'lesson_24_msrresnet_baseline_kaggle.ipynb'
assert not TARGET.exists(), 'Refuse to overwrite an existing user notebook.'
SOURCE = ROOT / 'outputs/srgan_reference_basicsr/source_b638e0e'
SCHED = ROOT / 'outputs/research/srresnet_survey_20261116/basicsr_historical_lr_scheduler.py'
manifest_bytes = (ROOT / 'data/splits/div2k_750_50_seed42.json').read_bytes()
manifest = json.loads(manifest_bytes)
manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

def selected_source(path, names):
    source = path.read_text(encoding='utf-8')
    return '\n\n'.join(ast.get_source_segment(source, node) for node in ast.parse(source).body
                       if getattr(node, 'name', None) in names)

architecture = selected_source(SOURCE / 'basicsr/models/archs/arch_util.py',
                              {'default_init_weights', 'make_layer', 'ResidualBlockNoBN'})
architecture += '\n\n' + selected_source(SOURCE / 'basicsr/models/archs/srresnet_arch.py', {'MSRResNet'}).replace('arch_util.', '')
scheduler = selected_source(SCHED, {'get_position_from_periods', 'CosineAnnealingRestartLR'})
source_files = [SOURCE / p for p in ['basicsr/models/archs/arch_util.py', 'basicsr/models/archs/srresnet_arch.py',
    'basicsr/data/paired_image_dataset.py', 'basicsr/models/sr_model.py', 'basicsr/models/losses.py']]
source_files += [SCHED, ROOT / 'outputs/research/srresnet_survey_20261116/basicsr_001_train.log']
reference = {'repository': 'https://github.com/XPixelGroup/BasicSR',
    'commit': 'b638e0e09efa150293423adab6f47a335fb8cd1a',
    'experiment': '001_MSRResNet_x4_f64b16_DIV2K_1000k_B16G1_wandb',
    'loss_reduction_authority': 'published run log says mean; historical example YAML says sum',
    'files': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}}
license_text = (ROOT / 'docs/references/LICENSE.BasicSR.txt').read_text(encoding='utf-8')
cells = []

def add(kind, source):
    source = source.strip() + '\n'
    entry = {'cell_type': kind, 'id': f'lesson24-{len(cells):03d}', 'metadata': {},
             'source': source.splitlines(keepends=True)}
    if kind == 'code':
        ast.parse(source)
        entry.update(execution_count=None, outputs=[])
    cells.append(entry)

add('markdown', '''# Lesson24 · Baseline Modified SRResNet ×4 trên Kaggle T4

Ta đang xét lại cách xây dựng cả SRResNet và SRGAN. Bài này xây **baseline reconstruction mới**,
để có mốc trung thực trước khi thử cải tiến hoặc thiết kế SRGAN mới. Không nạp model cũ.

**Đã chốt:** MSRResNet noBN,16block/64feature, LR32/HR128,batch16, FP32, L1 mean;
Adam2e-4/betas(0.9,0.99), cosine restart4×250kupdate, eta_min1e-7, tổng1Mupdate.
Không EMA, VGG, adversarial, FFT loss hoặc AMP. Một update là một optimizer.step,
không phải epoch. Recipe theo log BasicSR001; loss mean không lấy từ YAML lịch sử ghi sum.

**Đây là adaptation:** nguồn dùng800ảnh/subimages; ta giữ750/50 và crop từ ảnh gốc,
lấy mẫu có hoàn lại. Không hứa đạt điểm model zoo hoặc tối ưu toàn cục.

Chạy từ trên xuống trong một kernel mới. Phần kiểm tra dùng model riêng và người dùng tự chạy.
Cell training dài mặc định **tắt**; chỉ bật sau khi preflight và validation0 thành công.
Assistant chỉ soạn và kiểm tra tĩnh, chưa chạy cell/model/training.
''')

add('markdown', '''## 1. Thiết lập phiên và phụ thuộc

Gắn DIV2K training HR và LR Bicubic×4 vào Kaggle. Có thể là thư mục đã giải nén hoặc ZIP DIV2K chuẩn.
Không cần official100 trong bài này. Bật GPU T4 và Internet lần đầu để tải LPIPS/AlexNet weights.
Nếu thiếu thư viện, chạy cell cài gói bên dưới rồi restart kernel trước setup.
`Save & Run All` tạo lượt chạy mới của notebook, không phải lưu nguyên RAM phiên hiện tại.
Checkpoint phải được xuất/lưu thành output trước khi phiên kết thúc.
''')
add('code', '''# Chỉ cài khi thiếu; không đổi torch/torchvision do Kaggle cung cấp.
INSTALL_MISSING = False
if INSTALL_MISSING:
    import subprocess, sys
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'lpips==0.1.4', 'scikit-image', 'Pillow', 'matplotlib'])
''')

setup = '''import copy
import csv
import hashlib
import io
import json
import math
import os
import random
import shutil
import stat
import time
import zipfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
import torch.nn.init as init
from torch.nn.modules.batchnorm import _BatchNorm
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import Dataset, DataLoader, Sampler
from skimage.metrics import structural_similarity
import lpips

SESSION_START = time.monotonic()
SESSION_HOURS = 10.5  # từ lúc chạy cell này, không phải từ lúc GPU được cấp
SESSION_DEADLINE = SESSION_START + SESSION_HOURS * 3600
DATA_ROOT_OVERRIDE = None  # thư mục chứa DIV2K_train_HR và DIV2K_train_LR_bicubic/X4
RESUME_FROM = None  # fresh: None; nối phiên: đường dẫn last.pt hoặc ZIP kết quả Lesson24
NUM_WORKERS = 2
TILE_CORE = 256
SAVE_EVERY = 1000
VAL_EVERY = 5000
RUN_LONG_TRAINING = False

assert Path('/kaggle/input').is_dir(), 'Notebook này dành cho Kaggle; không tự train local.'
assert torch.cuda.is_available(), 'Bật GPU trong Kaggle trước khi tiếp tục.'
DEVICE = torch.device('cuda:0')
assert 'T4' in torch.cuda.get_device_name(0), 'Cấu hình đã chốt cho T4; gửi lại thông tin nếu thiết bị khác.'
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
if hasattr(torch.backends.cudnn.conv, 'fp32_precision'):
    torch.backends.cudnn.conv.fp32_precision = 'ieee'
    torch.backends.cuda.matmul.fp32_precision = 'ieee'
else:
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

ROOT = Path('/kaggle/working/sr_project')
TEMP = Path('/kaggle/temp/lesson24')
TEMP.mkdir(parents=True, exist_ok=True)
'''
setup += '\nSPLIT = ' + repr(manifest) + '\nMANIFEST_SHA = ' + repr(manifest_sha)
setup += '\nREFERENCE = ' + repr(reference) + '\nBASICSR_LICENSE = ' + repr(license_text)
setup += '''
assert len(SPLIT['train_ids']) == 750 and len(SPLIT['val_ids']) == 50
assert not set(SPLIT['train_ids']) & set(SPLIT['val_ids'])
CONFIG = {
    'kind': 'lesson24_msrresnet_baseline_v1', 'scale': 4, 'features': 64, 'blocks': 16,
    'batch_size': 16, 'lr_patch': 32, 'hr_patch': 128, 'seed': 0,
    'train_loss': 'L1_mean_raw_RGB_0_1', 'lr': 2e-4, 'betas': [0.9, 0.99],
    'eps': 1e-8, 'weight_decay': 0.0, 'total_updates': 1000000,
    'scheduler': {'periods': [250000]*4, 'restart_weights': [1]*4, 'eta_min': 1e-7},
    'precision': 'IEEE_FP32', 'ema': False, 'manifest_sha256': MANIFEST_SHA,
    'sampling': 'uniform_image_with_replacement_stateless_sha256_sample_index_v1',
    'augmentation': 'paired_hflip_vflip_transpose_p0.5',
    'primary_protocol': 'RGB_float_clamp_full_PSNR_fullmapSSIM_LPIPS_Alex_v0.1',
    'secondary_protocol': 'RGB_uint8_crop4_PSNR_only', 'val_every': VAL_EVERY,
    'reference_commit': REFERENCE['commit'],
}
TOTAL = CONFIG['total_updates']

def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)

class SessionBudgetReached(RuntimeError):
    pass

def require_time(reserve=120):
    if time.monotonic() + reserve >= SESSION_DEADLINE:
        raise SessionBudgetReached('Đến mốc dừng chủ động; xuất checkpoint đã lưu, không học thêm.')

print('GPU:', torch.cuda.get_device_name(0), '| torch:', str(torch.__version__))
print('Chỉ dùng cuda:0; GPU thứ hai nếu có không tự gộp bộ nhớ.')
print('Nguồn:', REFERENCE['commit'], '| split:', MANIFEST_SHA)
'''
add('code', setup)

add('markdown', '''## 2. Dữ liệu và cách lấy mẫu có thể nối phiên

Giữ750ảnh train/50ảnh validation theo manifest đã có. Mỗi mẫu được xác định bởi
`seed + sample_index` qua SHA256: chọn ID, vị trí crop và flip/transpose.
Một batch chứa16mẫu, mỗi mẫu dùng crop riêng. Dataset không phụ thuộc RNG của worker,
nên prefetch không làm mất vị trí lấy mẫu khi dừng giữa phiên. Lấy mẫu từ ảnh gốc là
điều chỉnh so với subimages của nguồn. File catalog kiểm tên/kích thước/số byte;
không khẳng định đã hash toàn bộ nội dung800ảnh.
''')
add('code', '''def prepare_data():
    if DATA_ROOT_OVERRIDE is not None:
        bases = [Path(DATA_ROOT_OVERRIDE)]
    else:
        bases = sorted({p.parent for p in Path('/kaggle/input').rglob('DIV2K_train_HR') if p.is_dir()})
    paired = [(b/'DIV2K_train_HR', b/'DIV2K_train_LR_bicubic'/'X4') for b in bases
              if (b/'DIV2K_train_HR').is_dir() and (b/'DIV2K_train_LR_bicubic'/'X4').is_dir()]
    if len(paired) > 1:
        raise RuntimeError(f'Có nhiều bản dataset: {bases}. Chọn DATA_ROOT_OVERRIDE rồi restart setup.')
    if paired:
        return paired[0]
    assert DATA_ROOT_OVERRIDE is None, 'Không tìm thấy hai thư mục trong DATA_ROOT_OVERRIDE.'
    # Chỉ giải nén PNG train có tên DIV2K chuẩn, không unzip tùy ý toàn bộ input.
    dest = TEMP / ('data_' + uuid4().hex[:8])
    hr_dest, lr_dest = dest/'DIV2K_train_HR', dest/'DIV2K_train_LR_bicubic'/'X4'
    import re
    counts = {'hr': 0, 'lr': 0}
    for archive in sorted(Path('/kaggle/input').rglob('*.zip')):
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                name = member.filename.replace('\\\\', '/')
                parts = Path(name).parts
                base = Path(name).name
                kind = None
                if ('DIV2K_train_HR' in parts or archive.stem == 'DIV2K_train_HR') and re.fullmatch(r'\\d{4}\\.png', base):
                    kind, output = 'hr', hr_dest/base
                elif ('DIV2K_train_LR_bicubic' in parts or archive.stem == 'DIV2K_train_LR_bicubic_X4') and re.fullmatch(r'\\d{4}x4\\.png', base):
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
    assert counts == {'hr':800, 'lr':800}, f'Chưa có đủ800cặp: {counts}. Gắn dataset hoặc giải nén thư mục chuẩn.'
    return hr_dest, lr_dest

HR_DIR, LR_DIR = prepare_data()
catalog = []
for number in range(1, 801):
    image_id = f'{number:04d}'
    hp, lp = HR_DIR/f'{image_id}.png', LR_DIR/f'{image_id}x4.png'
    assert hp.is_file() and lp.is_file(), image_id
    with Image.open(hp) as h, Image.open(lp) as l:
        assert h.mode == l.mode == 'RGB', (image_id, h.mode, l.mode)
        assert h.size == (l.width*4, l.height*4)
        assert min(l.size) >= 32
        catalog.append([image_id, list(h.size), list(l.size), hp.stat().st_size, lp.stat().st_size])
CATALOG_SHA = hashlib.sha256(json.dumps(catalog, separators=(',',':')).encode()).hexdigest()

class PairedSamples(Dataset):
    def __len__(self):
        return TOTAL * CONFIG['batch_size']

    def __getitem__(self, sample_index):
        digest = hashlib.sha256(f"lesson24:{CONFIG['seed']}:{sample_index}".encode()).digest()
        rng = random.Random(int.from_bytes(digest[:16], 'little'))
        image_id = SPLIT['train_ids'][rng.randrange(len(SPLIT['train_ids']))]
        with Image.open(LR_DIR/f'{image_id}x4.png') as im:
            x, y = rng.randrange(im.width-31), rng.randrange(im.height-31)
            lr = np.array(im.crop((x,y,x+32,y+32)), dtype=np.float32)/255
        with Image.open(HR_DIR/f'{image_id}.png') as im:
            hr = np.array(im.crop((4*x,4*y,4*(x+32),4*(y+32))), dtype=np.float32)/255
        flips = [rng.random() < .5 for _ in range(3)]
        if flips[0]: lr,hr = lr[:,::-1],hr[:,::-1]
        if flips[1]: lr,hr = lr[::-1],hr[::-1]
        if flips[2]: lr,hr = lr.transpose(1,0,2),hr.transpose(1,0,2)
        return {'lr':torch.from_numpy(lr.transpose(2,0,1).copy()),
                'hr':torch.from_numpy(hr.transpose(2,0,1).copy()),
                'sample_index':sample_index, 'image_id':image_id}

class UpdateBatches(Sampler):
    def __init__(self, completed, target):
        self.completed, self.target = completed, target
    def __iter__(self):
        for update_index in range(self.completed, self.target):
            yield list(range(update_index*16, (update_index+1)*16))
    def __len__(self):
        return self.target-self.completed

TRAIN_DATA = PairedSamples()
print('Đã kiểm tra800cặp:', HR_DIR, LR_DIR, '| catalog:', CATALOG_SHA)
example = TRAIN_DATA[0]
print('Mẫu0:', example['image_id'], example['lr'].shape, example['hr'].shape)
fig, ax = plt.subplots(1,2,figsize=(7,3))
for a,key in zip(ax,['lr','hr']):
    a.imshow(example[key].permute(1,2,0));a.set_title(key);a.axis('off')
plt.show();plt.close(fig)
''')

add('markdown', '''## 3. Kiến trúc và scheduler đúng nguồn

Residual block học phần hiệu chỉnh bằng Conv–ReLU–Conv, không BN.
Hai tầng PixelShuffle×2 tạo đầu ra×4; G cộng phần dự đoán với nền bilinear.
Mã model/helper/scheduler dưới đây trích từ BasicSR tại commit đã ghi, chỉ bỏ namespace
`arch_util.` để đặt helper cùng cell. Giữ khởi tạo nguồn. License Apache-2.0 được xuất cùng run.

**Cell khởi tạo ở mục4 sẽ tạo model mới hoặc nạp last**, không chạy lại nó trong kernel đang học.
Lịch tính theo số update hoàn tất; gọi scheduler sau Adam, không reset khi nối phiên.
''')
add('code', '# BasicSR, Apache-2.0; commit '+reference['commit']+'\n'+architecture+'\n\n'+scheduler)

add('markdown', '''## 4. Tạo lượt mới hoặc nạp checkpoint

Fresh: để RESUME_FROM=None. Resume: đặt đường dẫn **last.pt của Lesson24 hoặc ZIP Lesson24**
được lưu từ phiên trước rồi chạy notebook từ đầu. Không dùng checkpoint bài09/21.
Last chứa cả bản best và history, nên tự phục hồi best/metadata từ last sau khi ngắt lưu file phụ.
Tên run vật lý mới mỗi phiên; logical_run_id giữ xuyên các phiên của cùng lượt.
''')
add('code', '''def pack_rng():
    state = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [state[0], state[1].tolist(), state[2], state[3], state[4]],
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}

def restore_rng(state):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.asarray(n[1],dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state['torch'])
    if len(state['cuda']) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state['cuda'])
    else:
        torch.cuda.manual_seed_all(CONFIG['seed'])
        print('Số GPU đổi: CUDA RNG reseed; sampler không đổi, không hứa bitwise giữa môi trường.')

def cpu_state(network):
    return {k:v.detach().cpu().clone() for k,v in network.state_dict().items()}

def atomic_torch_save(value, path):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f:
        torch.save(value, f)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp, path)

def resolve_resume(path):
    path = Path(path)
    assert path.is_file(), path
    if path.suffix.lower() != '.zip':
        return path
    dest = TEMP/('resume_'+uuid4().hex[:8])
    dest.mkdir()
    with zipfile.ZipFile(path) as z:
        for member in z.infolist():
            rel = Path(member.filename.replace('\\\\','/'))
            assert not rel.is_absolute() and '..' not in rel.parts and ':' not in str(rel)
            assert not stat.S_ISLNK(member.external_attr >> 16)
            target = dest/rel
            if member.is_dir(): target.mkdir(parents=True,exist_ok=True);continue
            target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(member) as src, target.open('wb') as out:
                shutil.copyfileobj(src,out)
    candidates = list(dest.rglob('last.pt'))
    assert len(candidates)==1, 'ZIP phải chứa đúng một last.pt của Lesson24.'
    return candidates[0]

def make_training_objects():
    network = MSRResNet().to(DEVICE)
    opt = torch.optim.Adam(network.parameters(), lr=CONFIG['lr'], betas=tuple(CONFIG['betas']),
                           eps=CONFIG['eps'], weight_decay=CONFIG['weight_decay'])
    sch = CosineAnnealingRestartLR(opt, **CONFIG['scheduler'])
    return network,opt,sch

random.seed(CONFIG['seed']);np.random.seed(CONFIG['seed']);torch.manual_seed(CONFIG['seed'])
torch.cuda.manual_seed_all(CONFIG['seed'])
G, OPT, SCHEDULER = make_training_objects()
assert sum(p.numel() for p in G.parameters()) == 1517571
assert not any(isinstance(m,nn.modules.batchnorm._BatchNorm) for m in G.modules())
STATE = {'step':0, 'pending_validation':True, 'history':[], 'best':None,
         'logical_run_id':uuid4().hex, 'resume_chain':[], 'train_seconds':0., 'training_loss_sum':0.,
         'training_loss_count':0}
resume_path = None
if RESUME_FROM is not None:
    resume_path = resolve_resume(RESUME_FROM)
    saved = torch.load(resume_path,map_location='cpu',weights_only=True)
    assert saved['kind']==CONFIG['kind'] and saved['config']==CONFIG, 'Không resume khác recipe.'
    assert saved['catalog_sha256']==CATALOG_SHA, 'Catalog ảnh khác nguồn; kiểm tra dataset.'
    assert saved['next_sample_index']==saved['state']['step']*16
    G.load_state_dict(saved['model'],strict=True)
    OPT.load_state_dict(saved['optimizer']);SCHEDULER.load_state_dict(saved['scheduler'])
    STATE = saved['state']
    restore_rng(saved['rng'])
    STATE['resume_chain'].append({'source':str(resume_path),'sha256':hashlib.sha256(resume_path.read_bytes()).hexdigest(),
                                  'step':STATE['step']})
    if saved['runtime']['torch'] != str(torch.__version__):
        print('Phiên bản PyTorch khác nguồn; ghi lại, không hứa bitwise qua môi trường.')
    del saved
assert 0 <= STATE['step'] <= TOTAL and SCHEDULER.last_epoch==STATE['step']
RUN = ROOT/'outputs/lesson_24_msrresnet'/(
    datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8])
RUN.mkdir(parents=True,exist_ok=False)
if resume_path is not None:
    for folder in ['metrics','previews','audits']:
        if (resume_path.parent/folder).is_dir():
            shutil.copytree(resume_path.parent/folder,RUN/folder)
RUNTIME = {'torch':str(torch.__version__),'torchvision':metadata.version('torchvision'),
           'gpu':torch.cuda.get_device_name(0),'device_count':torch.cuda.device_count(),
           'packages':{p:metadata.version(p) for p in ['numpy','Pillow','scikit-image','lpips']},
           'session_started_utc':datetime.now(timezone.utc).isoformat()}
TRAINING_DIRTY = False
PREFLIGHT_OK = False
METRICS_OK = False

def checkpoint_payload(state=None):
    return {'kind':CONFIG['kind'],'config':CONFIG,'catalog_sha256':CATALOG_SHA,
        'reference':REFERENCE,'model':cpu_state(G),'optimizer':OPT.state_dict(),
        'scheduler':SCHEDULER.state_dict(),'rng':pack_rng(),
        'state':STATE if state is None else state,
        'next_sample_index':(STATE if state is None else state)['step']*16,'runtime':RUNTIME}

def save_last(state=None):
    assert not TRAINING_DIRTY, 'RAM có update dở: nạp lại last, không lưu đè checkpoint tốt.'
    assert SCHEDULER.last_epoch == STATE['step']
    atomic_torch_save(checkpoint_payload(state),RUN/'last.pt')

def sync_metadata():
    json_write(RUN/'history.json',STATE['history'])
    json_write(RUN/'status.json',{'step':STATE['step'],'pending_validation':STATE['pending_validation'],
                                'logical_run_id':STATE['logical_run_id']})
    if STATE['best'] is not None:
        atomic_torch_save({'kind':'lesson24_G_inference','config':CONFIG,**STATE['best']},RUN/'best.pt')

json_write(RUN/'config.json',CONFIG);json_write(RUN/'reference.json',REFERENCE)
json_write(RUN/'split.json',SPLIT);json_write(RUN/'runtime.json',RUNTIME)
(RUN/'LICENSE.BasicSR.txt').write_text(BASICSR_LICENSE,encoding='utf-8')
save_last();sync_metadata()
print('Logical run:',STATE['logical_run_id'],'| đã hoàn tất:',STATE['step'],'update')
print('LR cho update tiếp:',OPT.param_groups[0]['lr'],'| pending validation:',STATE['pending_validation'])
print('Output phiên này:',RUN)
''')

add('markdown', '''## 5. Preflight: chỉ model riêng, không làm tiến lượt chính

Kiểm shape/gradient/bộ nhớ và một chuỗi4update: chạy liền so với chạy2update→save/load→2update.
Đây là kiểm tra resume thật khi **bạn chạy cell**, không phải kết quả assistant đã chạy.
Batch/crop/precision giữ đúng cấu hình. OOM hoặc sai số vượt ngưỡng thì dừng và gửi output,
không tự hạ batch hoặc tăng tolerance. Model/Adam/RNG của lượt chính được giữ nguyên.
''')
add('code', '''def fixed_batch(update_index):
    samples = [TRAIN_DATA[update_index*16+i] for i in range(16)]
    return torch.stack([s['lr'] for s in samples]).to(DEVICE), torch.stack([s['hr'] for s in samples]).to(DEVICE)

def probe_updates(network,opt,sch,start,end):
    network.train()
    for index in range(start,end):
        lr,hr = fixed_batch(index)
        opt.zero_grad(set_to_none=True)
        sr = network(lr)
        assert sr.shape == hr.shape == (16,3,128,128)
        loss = F.l1_loss(sr,hr,reduction='mean')
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in network.parameters())
        opt.step();sch.step()

def run_preflight():
    global PREFLIGHT_OK
    PREFLIGHT_OK = False
    initial_rng = pack_rng()
    main_weights = cpu_state(G)
    original_step = STATE['step']
    try:
        require_time(1800)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        a,oa,sa = make_training_objects()
        initial = cpu_state(a)
        probe_updates(a,oa,sa,0,4)
        expected, expected_opt = cpu_state(a),copy.deepcopy(oa.state_dict())
        del a,oa,sa
        b,ob,sb = make_training_objects();b.load_state_dict(initial,strict=True)
        probe_updates(b,ob,sb,0,2)
        buffer = io.BytesIO()
        torch.save({'model':cpu_state(b),'optimizer':ob.state_dict(),'scheduler':sb.state_dict(),
                    'step':2,'next_sample_index':32},buffer)
        del b,ob,sb
        buffer.seek(0)
        saved_probe = torch.load(buffer,map_location='cpu',weights_only=True)
        c,oc,sc = make_training_objects()
        c.load_state_dict(saved_probe['model'],strict=True)
        oc.load_state_dict(saved_probe['optimizer']);sc.load_state_dict(saved_probe['scheduler'])
        assert sc.last_epoch==saved_probe['step']==2 and saved_probe['next_sample_index']==32
        probe_updates(c,oc,sc,2,4)
        actual = cpu_state(c)
        error = max(float((actual[k]-expected[k]).abs().max()) for k in expected)
        for key in expected:
            torch.testing.assert_close(actual[key],expected[key],atol=1e-6,rtol=1e-5)
        assert sc.last_epoch==4
        for pid,values in oc.state_dict()['state'].items():
            for key,value in values.items():
                torch.testing.assert_close(value.cpu(),expected_opt['state'][pid][key].cpu(),atol=1e-6,rtol=1e-5)
        report = {'shape':[16,3,128,128],'resume_after_updates':2,'compared_at_updates':4,
                  'resume_max_abs':error,'elapsed_seconds':time.perf_counter()-start,
                  'peak_allocated_MB':torch.cuda.max_memory_allocated()/1024**2,
                  'main_step_unchanged':STATE['step']==original_step,'runtime':RUNTIME}
        del c,oc,sc
        json_write(RUN/'audits/preflight.json',report)
        PREFLIGHT_OK = True
        print(report)
    finally:
        restore_rng(initial_rng)
        assert STATE['step']==original_step
        assert all(torch.equal(v.cpu(),main_weights[k]) for k,v in G.state_dict().items())
        torch.cuda.empty_cache()

run_preflight()
''')

add('markdown', '''## 6. Inference/metrics và kiểm tra trước validation

Ảnh lớn suy luận bằng tile có halo48LR, kiểm core256/64 và direct/tiled trên input nhỏ.
Không tính LPIPS từng tile rồi trung bình. Primary: RGBfloat clamp toàn ảnh,
SSIM mean full Gaussian map như project cũ, LPIPS AlexNet0.1 toàn ảnh.
Secondary chỉ PSNR RGBuint8 crop4. Không so lẫn điểm của hai protocol.
Inference OOM được retry core64/ghépCPU; training OOM không tự đổi recipe.
LPIPS có CPU fallback toàn ảnh và kiểm backend trước khi dùng.
''')
add('code', '''CURRENT_CORE = TILE_CORE
LPIPS_FALLBACKS = 0
LP_CPU = lpips.LPIPS(net='alex',version='0.1').eval().requires_grad_(False)
LP_GPU = copy.deepcopy(LP_CPU).to(DEVICE).eval()

@torch.inference_mode()
def tiled(network,lr,core=None):
    core = CURRENT_CORE if core is None else core
    assert lr.device.type=='cpu' and not network.training
    H,W = lr.shape[-2:]
    result = torch.empty((1,3,H*4,W*4),dtype=torch.float32)
    for y in range(0,H,core):
        for x in range(0,W,core):
            ye,xe = min(y+core,H),min(x+core,W)
            y0,x0 = max(0,y-48),max(0,x-48)
            y1,x1 = min(H,ye+48),min(W,xe+48)
            patch = network(lr[:,:,y0:y1,x0:x1].to(DEVICE))
            result[:,:,y*4:ye*4,x*4:xe*4].copy_(patch[:,:,4*(y-y0):4*(ye-y0),4*(x-x0):4*(xe-x0)].cpu())
    assert torch.isfinite(result).all()
    return result

def tiled_with_fallback(network,lr):
    global CURRENT_CORE
    retry = False
    try:
        return tiled(network,lr)
    except torch.cuda.OutOfMemoryError:
        if CURRENT_CORE==64: raise
        retry = True
    if retry:
        torch.cuda.empty_cache();CURRENT_CORE=64
        print('Inference thiếu VRAM: dùng core64/CPU đến hết phiên, không đổi training batch.')
        return tiled(network,lr)

def bchw(rgb):
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).unsqueeze(0).float()

def read_pair(image_id):
    with Image.open(LR_DIR/f'{image_id}x4.png') as im: lr=np.array(im,dtype=np.float32)/255
    with Image.open(HR_DIR/f'{image_id}.png') as im: hr=np.array(im,dtype=np.float32)/255
    return lr,hr

@torch.inference_mode()
def lp_distance_on(network,hr,sr):
    device = next(network.parameters()).device
    return float(network(bchw(hr).to(device)*2-1,bchw(sr).to(device)*2-1).item())

def lp_distance(hr,sr):
    global LPIPS_FALLBACKS
    retry = False
    try:
        return lp_distance_on(LP_GPU,hr,sr)
    except torch.cuda.OutOfMemoryError:
        retry=True
    if retry:
        torch.cuda.empty_cache();LPIPS_FALLBACKS+=1
        return lp_distance_on(LP_CPU,hr,sr)

def psnr(hr,sr,data_range=1.):
    mse = float(np.mean((hr.astype(np.float64)-sr.astype(np.float64))**2))
    return float('inf') if mse==0 else float(10*math.log10(data_range**2/mse))

def image_metrics(hr,sr):
    _,mapping = structural_similarity(hr,sr,data_range=1.,channel_axis=-1,gaussian_weights=True,
        sigma=1.5,win_size=11,use_sample_covariance=False,K1=.01,K2=.03,full=True)
    h8,s8 = np.rint(hr*255).astype(np.uint8),np.rint(sr*255).astype(np.uint8)
    return {'PSNR_dB':psnr(hr,sr),'SSIM':float(np.mean(mapping,dtype=np.float64)),
            'LPIPS':lp_distance(hr,sr),'PSNR_RGB_u8_crop4_dB':psnr(h8[4:-4,4:-4],s8[4:-4,4:-4],255.)}

def verify_metrics():
    global METRICS_OK
    METRICS_OK=False
    assert PREFLIGHT_OK, 'Preflight chưa đạt.'
    rng = pack_rng()
    was_training = G.training
    try:
        G.eval()
        lr,hr = read_pair(SPLIT['val_ids'][0])
        small=bchw(lr[:127,:131])
        with torch.inference_mode(): direct=G(small.to(DEVICE)).cpu()
        tile=tiled(G,small,core=64)
        torch.testing.assert_close(direct,tile,atol=1e-4,rtol=1e-3)
        full64=tiled(G,bchw(lr),core=64)
        full256=tiled(G,bchw(lr),core=256)
        torch.testing.assert_close(full64,full256,atol=1e-4,rtol=1e-3)
        del direct,tile,full64,full256
        with Image.open(LR_DIR/f"{SPLIT['val_ids'][0]}x4.png") as im:
            bic=np.asarray(im.resize((hr.shape[1],hr.shape[0]),Image.Resampling.BICUBIC),dtype=np.float32)/255
        checks=[]
        for a,b,label in [(hr[:256,:256],bic[:256,:256],'crop256'),(hr,bic,'full_first_image')]:
            cpu,gpu=lp_distance_on(LP_CPU,a,b),lp_distance(a,b)
            assert np.isclose(cpu,gpu,atol=1e-4,rtol=1e-3),(label,cpu,gpu)
            checks.append({'case':label,'cpu':cpu,'selected':gpu,'abs_difference':abs(cpu-gpu)})
        assert math.isinf(psnr(hr,hr)) and abs(lp_distance_on(LP_CPU,hr[:64,:64],hr[:64,:64]))<1e-6
        json_write(RUN/'audits/inference_metrics.json',{'LPIPS':checks,'tile_core256_vs64_pass':True,
            'direct_tiled_pass':True,'atol':1e-4,'rtol':1e-3,'LPIPS_fallbacks':LPIPS_FALLBACKS})
        METRICS_OK=True
        print('PASS direct/tiled, core256/64, LPIPS CPU/selected backend; chưa có validation toàn50ảnh.')
    finally:
        G.train(was_training);restore_rng(rng)

verify_metrics()
''')

add('markdown', '''## 7. Validation có thể retry và baseline Bicubic

Mỗi validation hoàn tất đủ50ID mới commit history/best và checkpoint last.
Nếu bị ngắt giữa validation, pending_validation vẫn lưu: nối phiên hoặc chạy lại sẽ chấm lại,
không học update kế khi validation còn dở. Last là nguồn chuẩn để phục hồi file best phụ.
Các preview0007/0518/0575 là vùng cố định để xem màu/biên/texture, không phải mẫu ngẫu nhiên đại diện.
Baseline Bicubic tính một lần mỗi logical run rồi tái sử dụng khi resume có đủ metadata.
''')
add('code', '''def save_preview(image_id,hr,sr,bic,folder):
    # 0518 giữ crop HR đã dùng để xem sơn xe. Các ID khác dùng crop giữa192px.
    if image_id=='0518': x,y,w,h=924,384,192,192
    else:
        h=w=192;x=(hr.shape[1]-w)//2;y=(hr.shape[0]-h)//2
    fig,axes=plt.subplots(1,3,figsize=(10,3.5))
    for ax,(label,img) in zip(axes,[('Bicubic',bic),('MSRResNet',sr),('HR',hr)]):
        ax.imshow(img[y:y+h,x:x+w],interpolation='nearest');ax.set_title(label);ax.axis('off')
    fig.suptitle(image_id);fig.tight_layout()
    folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/f'{image_id}.png',dpi=120);plt.close(fig)

def evaluate_validation():
    assert PREFLIGHT_OK and METRICS_OK and STATE['pending_validation']
    require_time(900)
    step=STATE['step']
    folder=RUN/'metrics'/f'update_{step:07d}_{uuid4().hex[:8]}'
    folder.mkdir(parents=True,exist_ok=False)
    rows=[];bic_rows=[]
    cached_bic=RUN/'audits/bicubic.json'
    need_bic=not cached_bic.is_file()
    started=time.perf_counter();was_training=G.training
    try:
        G.eval()
        for image_id in SPLIT['val_ids']:
            require_time(120)
            lr,hr=read_pair(image_id)
            with Image.open(LR_DIR/f'{image_id}x4.png') as im:
                bic=np.asarray(im.resize((hr.shape[1],hr.shape[0]),Image.Resampling.BICUBIC),dtype=np.float32)/255
            raw=tiled_with_fallback(G,bchw(lr))
            sr=raw[0].clamp(0,1).permute(1,2,0).numpy()
            row={'image_id':image_id,**image_metrics(hr,sr),
                 'out_of_range_fraction':float(((raw<0)|(raw>1)).float().mean()),'tile_core':CURRENT_CORE}
            assert all(math.isfinite(row[k]) for k in ['PSNR_dB','SSIM','LPIPS','PSNR_RGB_u8_crop4_dB'])
            rows.append(row)
            if need_bic: bic_rows.append({'image_id':image_id,**image_metrics(hr,bic)})
            if image_id in ['0007','0518','0575']:
                save_preview(image_id,hr,sr,bic,RUN/'previews'/folder.name)
            print(f"{len(rows):02d}/50 {image_id}: PSNR={row['PSNR_dB']:.4f} LPIPS={row['LPIPS']:.5f}",flush=True)
        assert [r['image_id'] for r in rows]==SPLIT['val_ids']
        with (folder/'per_image.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        means={k:float(np.mean([r[k] for r in rows],dtype=np.float64))
               for k in ['PSNR_dB','SSIM','LPIPS','PSNR_RGB_u8_crop4_dB']}
        record={'step':step,**means,'validation_seconds':time.perf_counter()-started,
                'metrics_dir':folder.relative_to(RUN).as_posix(),'LPIPS_fallbacks_total':LPIPS_FALLBACKS,
                'training_seconds_total':STATE['train_seconds'],
                'mean_train_L1_since_validation':None if not STATE['training_loss_count'] else
                     STATE['training_loss_sum']/STATE['training_loss_count'],
                'next_lr':OPT.param_groups[0]['lr']}
        assert not STATE['history'] or STATE['history'][-1]['step']<step
        if need_bic:
            json_write(cached_bic,{'config_protocol':CONFIG['primary_protocol'],'manifest_sha256':MANIFEST_SHA,
                'catalog_sha256':CATALOG_SHA,'rows':bic_rows,
                'mean':{k:float(np.mean([r[k] for r in bic_rows])) for k in means}})
        best=STATE['best']
        if best is None or means['PSNR_dB']>best['metrics']['PSNR_dB']:
            best={'step':step,'metrics':means,'model':cpu_state(G)}
        proposed={**STATE,'history':STATE['history']+[record],'best':best,'pending_validation':False,
                  'training_loss_sum':0.,'training_loss_count':0}
        save_last(proposed)  # commit trước khi thay state RAM
        STATE.update(proposed)
        sync_metadata()
        print('Validation đã commit:',record,'| best tại',STATE['best']['step'])
        return record
    finally:
        G.train(was_training)

assert PREFLIGHT_OK and METRICS_OK
if STATE['pending_validation']:
    evaluate_validation()
else:
    print('Validation gần nhất đã hoàn tất tại',STATE['history'][-1]['step'])
''')

add('markdown', '''## 8. Training dài — bật riêng sau khi kiểm tra

Cell này tiếp tục object hiện tại. Không chạy lại cell khởi tạo khi đang học.
Đổi RUN_LONG_TRAINING=True để học tới1M hoặc mốc dừng phiên10,5giờ.
Mỗi1.000update lưu last; mỗi5.000update lưu pending rồi validation. Mỗi250k lưu G mốc chu kỳ.
Không early-stop theo0,02dB: đó chưa phải ngưỡng đã chốt. Training OOM/nonfinite hoặc
ngắt giữa update sẽ yêu cầu restart và resume last, không học tiếp từ RAM dở.
Khi dừng phiên, chạy mục9 và tải/lưu output. Không chờ đúng12giờ mới xuất file.
''')
add('code', '''def train_until_session_end():
    global TRAINING_DIRTY
    assert PREFLIGHT_OK and METRICS_OK and not TRAINING_DIRTY
    if STATE['pending_validation']:
        evaluate_validation()
    if STATE['step']==TOTAL:
        print('Đã đủ1Mupdate; không tự kéo dài.');return
    loader=DataLoader(TRAIN_DATA,batch_sampler=UpdateBatches(STATE['step'],TOTAL),
        num_workers=NUM_WORKERS,pin_memory=True,persistent_workers=False)
    G.train()
    try:
        for batch in loader:
            require_time(180)
            expected=list(range(STATE['step']*16,(STATE['step']+1)*16))
            assert batch['sample_index'].tolist()==expected, 'Vị trí sampler không khớp checkpoint.'
            started=time.perf_counter()
            TRAINING_DIRTY=True
            lr=batch['lr'].to(DEVICE,non_blocking=True)
            hr=batch['hr'].to(DEVICE,non_blocking=True)
            OPT.zero_grad(set_to_none=True)
            sr=G(lr)
            loss=F.l1_loss(sr,hr,reduction='mean')
            assert torch.isfinite(loss), 'Loss không hữu hạn; resume last và gửi output.'
            loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in G.parameters()), 'Gradient không hữu hạn.'
            OPT.step();SCHEDULER.step()
            STATE['step']+=1
            value=float(loss.detach())
            STATE['training_loss_sum']+=value
            STATE['training_loss_count']+=1
            STATE['train_seconds']+=time.perf_counter()-started
            TRAINING_DIRTY=False
            step=STATE['step']
            del lr,hr,sr,loss
            if step%100==0:
                print(f"update {step:,}/{TOTAL:,} | L1={value:.6f} | next LR={OPT.param_groups[0]['lr']:.8g}",flush=True)
            if step%VAL_EVERY==0 or step==TOTAL:
                STATE['pending_validation']=True
                save_last()
                evaluate_validation()
                if step%250000==0:
                    atomic_torch_save({'kind':'lesson24_G_inference','config':CONFIG,'step':step,'model':cpu_state(G)},
                                      RUN/f'G_cycle_{step:07d}.pt')
            elif step%SAVE_EVERY==0:
                save_last()
    except SessionBudgetReached as error:
        assert not TRAINING_DIRTY
        save_last();sync_metadata()
        print(error,'| đã lưu update',STATE['step'],'| pending',STATE['pending_validation'])
    except BaseException:
        print('Đã ngắt. Giữ last.pt đã commit. Nếu TRAINING_DIRTY=True phải restart/resume last; không ghi RAM đè last.')
        raise
    else:
        save_last();sync_metadata()

# Bạn đổi cờ này khi đã đọc kết quả preflight và validation0.
RUN_LONG_TRAINING = False
if RUN_LONG_TRAINING:
    train_until_session_end()
else:
    print('Training dài đang TẮT. Đổi RUN_LONG_TRAINING=True tại cell này để bắt đầu/tiếp tục.')
''')

add('markdown', '''## 9. Xuất gói nối phiên từ checkpoint đã commit

Cell này chỉ đọc last trên đĩa rồi xuất gói, không lưu RAM training dở vào last.
Tải ZIP về máy và kiểm file đã tải; hoặc lưu phiên bản Kaggle có output rồi xác nhận nhìn thấy file.
Phiên sau gắn ZIP/output đúng phiên mới nhất và đặt RESUME_FROM tại mục1.
Không dùng Save & Run All như một nút chụp RAM; nó chạy notebook lại từ đầu.
Chỉ có checkpoint/log/ảnh/nguồn trong ZIP, không có dataset DIV2K hoặc weights LPIPS.
''')
add('code', '''def export_committed_bundle():
    checkpoint=RUN/'last.pt'
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert saved['config']==CONFIG and saved['kind']==CONFIG['kind']
    state=saved['state']
    assert saved['scheduler']['last_epoch']==state['step']
    assert saved['next_sample_index']==state['step']*16
    # Khôi phục metadata từ bản đã commit, kể cả RAM đang có update dở.
    json_write(RUN/'history.json',state['history'])
    json_write(RUN/'status.json',{'step':state['step'],'pending_validation':state['pending_validation'],
                                'logical_run_id':state['logical_run_id']})
    if state['best'] is not None:
        atomic_torch_save({'kind':'lesson24_G_inference','config':CONFIG,**state['best']},RUN/'best.pt')
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    json_write(RUN/'bundle_manifest.json',{'kind':CONFIG['kind'],'last_sha256':digest,
        'logical_run_id':state['logical_run_id'],'step':state['step'],
        'pending_validation':state['pending_validation'],'next_sample_index':saved['next_sample_index']})
    exports=ROOT/'exports';exports.mkdir(parents=True,exist_ok=True)
    target=exports/f"lesson24_{state['logical_run_id'][:8]}_u{state['step']:07d}_{uuid4().hex[:8]}.zip"
    with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(RUN.rglob('*')):
            if p.is_file() and not p.name.endswith('.tmp'):
                z.write(p,p.relative_to(RUN).as_posix())
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        assert hashlib.sha256(z.read('last.pt')).hexdigest()==digest
    print('Gói nối phiên:',target,'| update:',state['step'],'| pending:',state['pending_validation'])
    print('ZIP SHA256:',hashlib.sha256(target.read_bytes()).hexdigest())
    from IPython.display import FileLink,display
    display(FileLink(str(target)))
    return target

BUNDLE_PATH=export_committed_bundle()
''')

add('markdown', '''## 10. Kết thúc baseline và quyết định sau đó

Đạt1Mupdate mới hoàn tất recipe nền. Đọc đường bestPSNR ở cuối các chu kỳ, SSIM/LPIPS,
ảnh vùng trơn/biên/texture, thời gian và bộ nhớ đã log; không gọi là tối ưu toàn cục.
Sau đó mới thống nhất refinement hữu hạn, một cải tiến có đối chứng hoặc bước SRGAN mới.
Không mở rộng ngân sách, đổi batch/crop/loss hoặc thêm EMA trong cùng logical run.

Khi báo kết quả, gửi update đã hoàn tất, best update/metrics, preflight, ảnh preview và gói ZIP.
Không gửi mỗi ảnh đồ thị rồi suy ra checkpoint đã lưu. Nếu interrupted, nói rõ pending/dirty.
''')

nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
    'language_info':{'name':'python'},'lesson24':{'status':'authored_static_checks_only','reference':reference,
    'manifest_sha256':manifest_sha}},'nbformat':4,'nbformat_minor':5}
TARGET.write_bytes((json.dumps(nb,ensure_ascii=False,indent=1)+'\n').encode('utf-8'))
print('Created',TARGET.name,'with',len(cells),'cells; parsed code cells without executing them.')
