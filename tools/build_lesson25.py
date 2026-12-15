"""Generate Lesson25 without executing notebook cells or constructing ML models."""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import tokenize


def definition(source, name):
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            return '\n'.join(source.splitlines()[start-1:node.end_lineno])
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.get_source_segment(source, node)
    raise ValueError(name)


def source_without_narration(source):
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    retained = [token for token in tokens if token.type != tokenize.COMMENT or
                any(marker in token.string for marker in ['BasicSR', 'Apache', 'np.load also recognizes'])]
    return tokenize.untokenize(retained)


DEPENDENCIES = '''
from importlib.util import find_spec
import subprocess
import sys

if find_spec('torch') is None or find_spec('torchvision') is None:
    raise RuntimeError('Chọn môi trường Kaggle GPU có Torch và torchvision. Notebook không cài lại hai gói này.')
packages = {'lpips':'lpips==0.1.4', 'skimage':'scikit-image',
            'PIL':'Pillow', 'matplotlib':'matplotlib', 'numpy':'numpy'}
missing = [package for module,package in packages.items() if find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable,'-m','pip','install','--no-deps',*missing])
else:
    print('Các thư viện cần thiết đã có. Giữ nguyên Torch và torchvision.')
'''


SETTINGS = '''
if globals().get('_LESSON25_INITIALIZED', False):
    raise RuntimeError('Kernel đã có lượt Lesson25. Xuất last đã commit rồi restart kernel để đổi setup.')
SESSION_START = time.monotonic()
SESSION_HOURS = 10.5
SESSION_DEADLINE = SESSION_START + SESSION_HOURS * 3600
DATA_ROOT_OVERRIDE = None
RESUME_FROM = None
EXPECTED_RUN_ID = None
G_PRETRAIN_FROM = 'auto'
VGG_WEIGHTS_FROM = 'auto'
NUM_WORKERS = 2
TRAIN_FALLBACK_MB = 512
TRAIN_MEMMAP_OPEN = 64
CACHE_RESERVE_MB = 1024
VAL_CACHE_MB = 1024
TILE_CORE = 256
PREVIEW_IDS = ['0007', '0518', '0575']
PREVIEW_CROPS_HR = {'0518': [924, 384, 192, 192]}
SAVE_EVERY = 1000
VAL_EVERY = 5000
PRETRAIN_SHA = 'be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664'
VGG_FEATURE_SHA = '89b9f3829dfc2d9ec1938a8c6f66f62f5b9f9e68cec903b4c3beb853d711f3b8'
BICUBIC_SHA = '9cea7bdf78660c577c37f6862057ded6f5baf6ec5e58ec1a159132ed831fde9b'
BASELINE_METRICS_SHA = 'a75b89808753d615fe1bf3760242cfc0902ad616c2cac478df87e8c08028c740'
ROOT = Path('/kaggle/working/sr_project')
TEMP = Path('/kaggle/temp/lesson25')
TEMP.mkdir(parents=True, exist_ok=True)

def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def choose_source(value, input_root, role):
    if value != 'auto':
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(f'Không thấy nguồn {role}: {path}')
        return path
    candidates = []
    for path in Path(input_root).rglob('*'):
        if not path.is_file():
            continue
        if role == 'resume':
            accept = (path.match('lesson25_*_u[0-9]*_*.zip') or
                      path.name == 'last.pt' and 'lesson25' in str(path).lower())
        else:
            accept = path.name == 'best.pt' or path.match('lesson25_*pretrain*.zip')
        if accept:
            candidates.append(path)
    if len(candidates) != 1:
        listing = '\\n'.join(str(p) for p in sorted(candidates)) or '(không có)'
        raise ValueError(f'Cần đúng một nguồn {role}. Đặt đường dẫn cụ thể nếu thiếu hoặc nhiều bản.\\n{listing}')
    return candidates[0]

def unpack_source(source, role):
    if source.suffix.lower() != '.zip':
        return source
    destination = TEMP / (role + '_' + uuid4().hex[:8])
    destination.mkdir()
    with zipfile.ZipFile(source) as archive:
        for member in archive.infolist():
            normalized = member.filename.replace('\\\\', '/')
            rel = Path(normalized)
            if normalized.startswith('/') or rel.is_absolute() or '..' in rel.parts or ':' in str(rel) or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f'Đường dẫn ZIP không hợp lệ: {member.filename}')
            if role == 'pretrain' and rel.name not in {'best.pt', 'pretrain_manifest.json', 'baseline_metrics.json', 'bicubic.json', 'baseline_per_image.csv', 'split.json', 'vgg19_conv5_4.pt'}:
                continue
            target = destination / rel
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError(f'Đường dẫn ZIP vượt thư mục đích: {member.filename}')
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, target.open('wb') as out:
                    shutil.copyfileobj(src, out, length=1024 * 1024)
    name = 'last.pt' if role == 'resume' else 'best.pt'
    found = list(destination.rglob(name))
    if len(found) != 1:
        raise ValueError(f'ZIP {role} phải chứa đúng một {name}.')
    return found[0]

def resolve_vgg_source(value, source_checkpoint, input_root):
    if value != 'auto':
        source = Path(value)
        if not source.is_file():
            raise FileNotFoundError(f'Không thấy VGG feature weights: {source}')
    elif (source_checkpoint.parent/'vgg19_conv5_4.pt').is_file():
        source = source_checkpoint.parent/'vgg19_conv5_4.pt'
    else:
        candidates = sorted(path for path in Path(input_root).rglob('*')
            if path.is_file() and (path.name == 'vgg19_conv5_4.pt' or path.match('lesson25_*pretrain*.zip')))
        if len(candidates) > 1:
            raise ValueError('Có nhiều nguồn VGG. Đặt VGG_WEIGHTS_FROM thành file vgg19_conv5_4.pt cụ thể.')
        if not candidates:
            return None
        source = candidates[0]
        if source.suffix.lower() == '.zip':
            destination = TEMP/('vgg_'+uuid4().hex[:8])
            destination.mkdir()
            with zipfile.ZipFile(source) as archive:
                members = [member for member in archive.infolist()
                           if member.filename == 'vgg19_conv5_4.pt']
                if len(members) != 1:
                    raise ValueError('Gói pretrain phải có đúng một vgg19_conv5_4.pt tại root.')
                source = destination/'vgg19_conv5_4.pt'
                with archive.open(members[0]) as src, source.open('wb') as out:
                    shutil.copyfileobj(src,out,length=1024*1024)
    if file_sha256(source) != VGG_FEATURE_SHA:
        raise ValueError('VGG feature weights không khớp bản ImageNet đã bàn giao.')
    return source

def validate_resume_payload(saved):
    required = {'kind','config','catalog_sha256','model','discriminator','optimizer_g','optimizer_d',
                'scheduler_g','scheduler_d','rng','state','runtime','next_sample_index'}
    if not required.issubset(saved) or saved['kind'] != CONFIG['kind'] or saved['config'] != CONFIG:
        raise ValueError('Resume phải là last đầy đủ của Lesson25 cùng recipe.')
    if saved['catalog_sha256'] != CATALOG_SHA:
        raise ValueError('Catalog resume khác dữ liệu đã chốt.')
    state = saved['state']
    step = state.get('step')
    if type(step) is not int or not 0 <= step <= CONFIG['total_updates']:
        raise ValueError('Mốc GAN update không hợp lệ.')
    if type(state.get('pending_validation')) is not bool:
        raise ValueError('Thiếu trạng thái validation đã commit.')
    if saved['next_sample_index'] != step*CONFIG['batch_size']:
        raise ValueError('Sampler cursor không khớp GAN update.')
    if state['pending_validation'] and step % VAL_EVERY:
        raise ValueError('Validation pending phải ở mốc validation.')
    end = step if state['pending_validation'] else step//VAL_EVERY*VAL_EVERY+1
    expected_history = list(range(0,end,VAL_EVERY))
    history = state.get('history',[])
    if [row.get('step') for row in history] != expected_history:
        raise ValueError('History thiếu, trùng hoặc vượt mốc validation đã commit.')
    if history:
        minimum = min(float(row['LPIPS']) for row in history)
        best = state.get('best')
        if best is None or best['step'] not in expected_history or abs(float(best['metrics']['LPIPS'])-minimum) > 1e-12:
            raise ValueError('BestLPIPS không khớp history đã commit.')
    elif state.get('best') is not None:
        raise ValueError('Không thể có best trước validation đầu.')
    expected_lr = CONFIG['lr']*CONFIG['gamma']**sum(step >= mark for mark in CONFIG['milestones'])
    for suffix in ['g','d']:
        scheduler = saved['scheduler_'+suffix]
        optimizer = saved['optimizer_'+suffix]
        if (scheduler.get('last_epoch') != step or scheduler.get('gamma') != CONFIG['gamma']
                or dict(scheduler.get('milestones',{})) != dict.fromkeys(CONFIG['milestones'],1)):
            raise ValueError(f'Scheduler{suffix} không khớp recipe/update.')
        groups = optimizer.get('param_groups',[])
        if len(groups) != 1 or not math.isclose(groups[0]['lr'],expected_lr,rel_tol=1e-12):
            raise ValueError(f'LR optimizer{suffix} không khớp lịch đã commit.')
        group = groups[0]
        if (tuple(group['betas']) != tuple(CONFIG['betas']) or group['eps'] != CONFIG['eps']
                or group['weight_decay'] != CONFIG['weight_decay']):
            raise ValueError(f'Adam{suffix} khác cấu hình đã chốt.')
    if EXPECTED_RUN_ID is not None and state.get('logical_run_id') != EXPECTED_RUN_ID:
        raise ValueError('Nguồn resume thuộc logical run khác.')
    return state

assert Path('/kaggle/input').is_dir(), 'Notebook dành cho Kaggle, không chạy training local.'
assert torch.cuda.is_available(), 'Bật GPU T4 trong Kaggle.'
assert 'T4' in torch.cuda.get_device_name(0), 'Recipe đã chốt cho Kaggle T4.'
torch.set_default_dtype(torch.float32)
DEVICE = torch.device('cuda:0')
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
if hasattr(torch.backends.cudnn.conv, 'fp32_precision'):
    torch.backends.cudnn.conv.fp32_precision = 'ieee'
    torch.backends.cuda.matmul.fp32_precision = 'ieee'
else:
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
'''

CONFIGURATION = '''
CONFIG = {
    'kind': 'lesson25_msrgan_v1', 'scale': 4, 'features': 64, 'blocks': 16,
    'batch_size': 16, 'lr_patch': 32, 'hr_patch': 128, 'seed': 0,
    'pixel_weight': .01, 'perceptual_weight': 1., 'gan_weight': .005,
    'pixel_loss': 'L1_mean_raw_RGB_0_1', 'perceptual_loss': 'VGG19_conv5_4_preReLU_L1_mean_ImageNet_norm',
    'adversarial_loss': 'vanilla_BCEWithLogits_mean', 'discriminator': 'VGGStyleDiscriminator128',
    'lr': 1e-4, 'betas': [.9, .99], 'eps': 1e-8, 'weight_decay': 0.,
    'total_updates': 400000, 'milestones': [50000, 100000, 200000, 300000], 'gamma': .5,
    'precision': 'IEEE_FP32', 'ema': False, 'manifest_sha256': MANIFEST_SHA,
    'pretrain_sha256': PRETRAIN_SHA, 'sampling_namespace': 'lesson24',
    'sampling': 'uniform_image_with_replacement_stateless_sha256_sample_index_v1',
    'augmentation': 'paired_hflip_vflip_transpose_p0.5',
    'primary_protocol': 'RGB_float_clamp_full_PSNR_fullmapSSIM_LPIPS_Alex_v0.1',
    'secondary_protocol': 'RGB_uint8_crop4_PSNR_only', 'val_every': VAL_EVERY,
    'best_metric': 'min_mean_LPIPS', 'reference_commit': REFERENCE['commit'],
}
TOTAL = CONFIG['total_updates']
SOURCE_CHECKPOINT = None
SAVED_PAYLOAD = None
if RESUME_FROM is not None:
    SOURCE_CHECKPOINT = unpack_source(choose_source(RESUME_FROM, '/kaggle/input', 'resume'), 'resume')
    SAVED_PAYLOAD = torch.load(SOURCE_CHECKPOINT, map_location='cpu', weights_only=True)
    validate_resume_payload(SAVED_PAYLOAD)
else:
    SOURCE_CHECKPOINT = unpack_source(choose_source(G_PRETRAIN_FROM, '/kaggle/input', 'pretrain'), 'pretrain')
    if file_sha256(SOURCE_CHECKPOINT) != PRETRAIN_SHA:
        raise ValueError('Pretrain không khớp best995k đã chốt.')
    SAVED_PAYLOAD = torch.load(SOURCE_CHECKPOINT, map_location='cpu', weights_only=True)
    if SAVED_PAYLOAD.get('kind') != 'lesson24_G_inference' or SAVED_PAYLOAD.get('step') != 995000:
        raise ValueError('Cần best995k inference của Lesson24.')
VGG_SOURCE = resolve_vgg_source(VGG_WEIGHTS_FROM,SOURCE_CHECKPOINT,'/kaggle/input')
print('Nguồn đã chọn:', SOURCE_CHECKPOINT, '| chế độ:', 'resume GAN' if RESUME_FROM is not None else 'fresh GAN từ best995k')
print('VGG:', VGG_SOURCE if VGG_SOURCE is not None else 'tải ImageNet chính thức khi khởi tạo; cần Internet')
'''

VGG = '''
class PerceptualVGG19(nn.Module):
    def __init__(self):
        super().__init__()
        if VGG_SOURCE is not None:
            from torchvision.models.vgg import make_layers, cfgs
            self.features = make_layers(cfgs['E'])[:35]
            weights = torch.load(VGG_SOURCE,map_location='cpu',weights_only=True)
            self.features.load_state_dict(weights,strict=True)
            del weights
        else:
            from torchvision.models import vgg19, VGG19_Weights
            self.features = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:35]
        self.features.requires_grad_(False).eval()
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1,3,1,1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1,3,1,1))

    def forward(self, image):
        return self.features((image-self.mean)/self.std)
'''

CHECKPOINT = '''
if globals().get('_LESSON25_INITIALIZED', False):
    raise RuntimeError('Không khởi tạo lại G/D trong kernel đang dùng. Xuất last rồi restart và resume.')
random.seed(CONFIG['seed'])
np.random.seed(CONFIG['seed'])
torch.manual_seed(CONFIG['seed'])
torch.cuda.manual_seed_all(CONFIG['seed'])
G = MSRResNet().to(DEVICE)
D = VGGStyleDiscriminator(num_in_ch=3, num_feat=64, input_size=128).to(DEVICE)
OPT_G = torch.optim.Adam(G.parameters(), lr=CONFIG['lr'], betas=tuple(CONFIG['betas']), eps=CONFIG['eps'], weight_decay=0)
OPT_D = torch.optim.Adam(D.parameters(), lr=CONFIG['lr'], betas=tuple(CONFIG['betas']), eps=CONFIG['eps'], weight_decay=0)
SCH_G = torch.optim.lr_scheduler.MultiStepLR(OPT_G, CONFIG['milestones'], gamma=CONFIG['gamma'])
SCH_D = torch.optim.lr_scheduler.MultiStepLR(OPT_D, CONFIG['milestones'], gamma=CONFIG['gamma'])
VGG = PerceptualVGG19().eval().requires_grad_(False).to(DEVICE)
BCE = nn.BCEWithLogitsLoss()
STATE = {'step': 0, 'pending_validation': True, 'history': [], 'best': None,
         'logical_run_id': uuid4().hex, 'resume_chain': [], 'train_seconds': 0.,
         'training_loss_sum': 0., 'training_loss_count': 0, 'data_wait_seconds': 0.,
         'baseline': None}
if RESUME_FROM is None:
    G.load_state_dict(SAVED_PAYLOAD['model'], strict=True)
else:
    if SAVED_PAYLOAD['catalog_sha256'] != CATALOG_SHA:
        raise ValueError('Catalog nguồn khác recipe hiện tại.')
    STATE = SAVED_PAYLOAD['state']
    if SAVED_PAYLOAD['next_sample_index'] != STATE['step'] * CONFIG['batch_size']:
        raise ValueError('Sampler cursor không khớp update đã commit.')
    G.load_state_dict(SAVED_PAYLOAD['model'], strict=True)
    D.load_state_dict(SAVED_PAYLOAD['discriminator'], strict=True)
    OPT_G.load_state_dict(SAVED_PAYLOAD['optimizer_g'])
    OPT_D.load_state_dict(SAVED_PAYLOAD['optimizer_d'])
    SCH_G.load_state_dict(SAVED_PAYLOAD['scheduler_g'])
    SCH_D.load_state_dict(SAVED_PAYLOAD['scheduler_d'])
    restore_rng(SAVED_PAYLOAD['rng'])
    STATE['resume_chain'].append({'source':str(SOURCE_CHECKPOINT), 'sha256':file_sha256(SOURCE_CHECKPOINT), 'step':STATE['step']})
del SAVED_PAYLOAD
assert 0 <= STATE['step'] <= TOTAL
assert SCH_G.last_epoch == SCH_D.last_epoch == STATE['step']
RUN = ROOT/'outputs/lesson25_msrgan'/(
    datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8])
RUN.mkdir(parents=True, exist_ok=False)
if RESUME_FROM is not None:
    for name in ['metrics', 'previews', 'audits', 'milestones']:
        previous = SOURCE_CHECKPOINT.parent/name
        if previous.is_dir():
            shutil.copytree(previous, RUN/name)
else:
    cached = SOURCE_CHECKPOINT.parent/'bicubic.json'
    if cached.is_file() and file_sha256(cached) == BICUBIC_SHA:
        record = json.loads(cached.read_text(encoding='utf-8'))
        if (record.get('manifest_sha256') == MANIFEST_SHA and record.get('catalog_sha256') == CATALOG_SHA
                and record.get('config_protocol') == CONFIG['primary_protocol']
                and [row['image_id'] for row in record.get('rows', [])] == SPLIT['val_ids']):
            json_write(RUN/'audits/bicubic.json', record)
    baseline_path = SOURCE_CHECKPOINT.parent/'baseline_metrics.json'
    if baseline_path.is_file() and file_sha256(baseline_path) == BASELINE_METRICS_SHA:
        baseline_reference = json.loads(baseline_path.read_text(encoding='utf-8'))
        json_write(RUN/'audits/pretrain_baseline.json',baseline_reference)
RUNTIME = {'torch':str(torch.__version__), 'torchvision':metadata.version('torchvision'),
    'gpu':torch.cuda.get_device_name(0), 'device_count':torch.cuda.device_count(),
    'session_started_utc':datetime.now(timezone.utc).isoformat(),
    'precision':CONFIG['precision'], 'cudnn_benchmark':False, 'cudnn_deterministic':True,
    'reader':'lossless_uint8_npy_mmap_on_demand', 'num_workers':NUM_WORKERS, 'prefetch_factor':2,
    'packages':{name:metadata.version(name) for name in ['numpy','Pillow','scikit-image','lpips']},
    'vgg_source':None if VGG_SOURCE is None else str(VGG_SOURCE),
    'vgg_weights_id':'torchvision_VGG19_IMAGENET1K_V1_dcbb9e9d',
    'vgg_feature_sha256':None if VGG_SOURCE is None else VGG_FEATURE_SHA,
    'pretrain_sha256':PRETRAIN_SHA,
    'pretrain_step':995000}
SESSION_COUNTER_START = session_counter_baseline(STATE)
SESSION_INPUT_TOTALS = {key:0. for key in READER_FIELDS}
TRAINING_DIRTY = False
BEST_FILE_STEP = None
_LESSON25_INITIALIZED = True
torch.cuda.reset_peak_memory_stats(DEVICE)

def checkpoint_payload(state=None):
    current = STATE if state is None else state
    return {'kind':CONFIG['kind'], 'config':CONFIG, 'catalog_sha256':CATALOG_SHA,
        'reference':REFERENCE, 'model':cpu_state(G), 'discriminator':cpu_state(D),
        'optimizer_g':OPT_G.state_dict(), 'optimizer_d':OPT_D.state_dict(),
        'scheduler_g':SCH_G.state_dict(), 'scheduler_d':SCH_D.state_dict(),
        'rng':pack_rng(), 'state':current, 'runtime':RUNTIME,
        'next_sample_index':current['step']*CONFIG['batch_size'],
        'session_wall_seconds':time.monotonic()-SESSION_START,
        'session_counters':session_counter_snapshot(current,SESSION_COUNTER_START,SESSION_INPUT_TOTALS)}

def save_last(state=None):
    if TRAINING_DIRTY:
        raise RuntimeError('RAM có update G/D dở. Chỉ dùng last đã commit trên đĩa.')
    current = STATE if state is None else state
    assert SCH_G.last_epoch == SCH_D.last_epoch == current['step']
    RUNTIME['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated(DEVICE)
    RUNTIME['cuda_peak_reserved_bytes'] = torch.cuda.max_memory_reserved(DEVICE)
    atomic_torch_save(checkpoint_payload(current), RUN/'last.pt')

def sync_metadata(state=None):
    global BEST_FILE_STEP
    current = STATE if state is None else state
    json_write(RUN/'history.json', current['history'])
    json_write(RUN/'status.json', {key:current[key] for key in ['step','pending_validation','logical_run_id']})
    best = current['best']
    if best is not None and (BEST_FILE_STEP != best['step'] or not (RUN/'best.pt').is_file()):
        atomic_torch_save({'kind':'lesson25_G_inference','config':CONFIG,**best}, RUN/'best.pt')
        BEST_FILE_STEP = best['step']

json_write(RUN/'config.json', CONFIG)
json_write(RUN/'reference.json', REFERENCE)
json_write(RUN/'split.json', SPLIT)
json_write(RUN/'data_source.json', DATA_SOURCE)
(RUN/'LICENSE.BasicSR.txt').write_text(BASICSR_LICENSE, encoding='utf-8')
(RUN/'source_training_reader.py').write_text(TRAINING_READER_SOURCE, encoding='utf-8')
(RUN/'source_models.py').write_text(MODEL_SOURCE, encoding='utf-8')
(RUN/'source_execution.py').write_text(EXECUTION_SOURCE, encoding='utf-8')
for filename, source in SOURCE_SNAPSHOTS.items():
    (RUN/filename).write_text(source,encoding='utf-8')
RUNTIME['reader_source_sha256'] = hashlib.sha256(TRAINING_READER_SOURCE.encode()).hexdigest()
RUNTIME['model_source_sha256'] = hashlib.sha256(MODEL_SOURCE.encode()).hexdigest()
RUNTIME['execution_source_sha256'] = hashlib.sha256(EXECUTION_SOURCE.encode()).hexdigest()
RUNTIME['source_snapshot_sha256'] = {name:hashlib.sha256(source.encode()).hexdigest()
                                    for name,source in SOURCE_SNAPSHOTS.items()}
RUNTIME['source_snapshot_scope'] = 'Complete semantic cell bodies. Only source-carrying string assignments omitted from state cell.'
json_write(RUN/'runtime.json', RUNTIME)
save_last()
sync_metadata()
print('Logical run:', STATE['logical_run_id'], '| GAN update:', STATE['step'], '| pending:', STATE['pending_validation'])
print('Output phiên:', RUN)
'''

TRAINING = '''
def train_until_session_end():
    global TRAINING_DIRTY
    if TRAINING_DIRTY:
        raise RuntimeError('Nạp last đã commit trong kernel mới, không nối RAM có G/D update dở.')
    try:
        if STATE['pending_validation']:
            evaluate_validation()
        if STATE['step'] == TOTAL:
            print('Đã hoàn tất400k GAN update và validation cuối.')
            return
        require_time(180)
        loader = DataLoader(TRAIN_DATA, batch_sampler=UpdateBatches(STATE['step'],TOTAL),
                            **training_loader_options(NUM_WORKERS,CONFIG['seed']))
        G.train()
        D.train()
        VGG.eval()
        waited_from = time.perf_counter()
        window_wait = 0.
        window_updates = 0
        window_profile = dict.fromkeys(READER_FIELDS, 0.)
        first = True
        for batch in loader:
            waited = time.perf_counter()-waited_from
            require_time(180)
            started = time.perf_counter()
            TRAINING_DIRTY = True
            lr = batch['lr'].to(DEVICE, non_blocking=True)
            hr = batch['hr'].to(DEVICE, non_blocking=True)
            OPT_G.zero_grad(set_to_none=True)
            OPT_D.zero_grad(set_to_none=True)
            D.requires_grad_(False)
            sr = G(lr)
            pixel_loss = F.l1_loss(sr,hr,reduction='mean')
            with torch.no_grad():
                features_hr = VGG(hr)
            features_sr = VGG(sr)
            perceptual_loss = F.l1_loss(features_sr,features_hr,reduction='mean')
            fake_logits_g = D(sr)
            gan_loss = BCE(fake_logits_g,torch.ones_like(fake_logits_g))
            total_g = .01*pixel_loss + perceptual_loss + .005*gan_loss
            total_g.backward()
            OPT_G.step()
            fake_detached = sr.detach()
            loss_values = [pixel_loss.detach(),perceptual_loss.detach(),gan_loss.detach(),total_g.detach()]
            del sr,features_hr,features_sr,pixel_loss,perceptual_loss,gan_loss,total_g,fake_logits_g
            OPT_G.zero_grad(set_to_none=True)
            D.requires_grad_(True)
            real_logits = D(hr)
            real_loss = BCE(real_logits,torch.ones_like(real_logits))
            real_loss.backward()
            fake_logits = D(fake_detached)
            fake_loss = BCE(fake_logits,torch.zeros_like(fake_logits))
            fake_loss.backward()
            OPT_D.step()
            SCH_G.step()
            SCH_D.step()
            profile = batch['input_profile'].sum(dim=0).tolist()
            loss_values += [real_loss.detach(),fake_loss.detach()]
            values = torch.stack(loss_values).cpu().tolist()
            if not all(math.isfinite(value) for value in values):
                raise RuntimeError('Loss không hữu hạn. Giữ last đã commit, restart kernel rồi resume.')
            STATE['step'] += 1
            STATE['training_loss_sum'] += values[3]
            STATE['training_loss_count'] += 1
            STATE['train_seconds'] += time.perf_counter()-started
            STATE['data_wait_seconds'] += waited
            for name,value in zip(READER_FIELDS,profile):
                SESSION_INPUT_TOTALS[name] += value
                window_profile[name] += value
            TRAINING_DIRTY = False
            OPT_D.zero_grad(set_to_none=True)
            del lr,hr,fake_detached,real_logits,fake_logits,real_loss,fake_loss,loss_values
            window_wait += waited
            window_updates += 1
            step = STATE['step']
            if first or step % 100 == 0:
                hits = window_profile['disk_cache_reads']+window_profile['memory_hits']
                reads = hits+window_profile['png_decodes']
                print(f"update {step:,}/{TOTAL:,} | pixel {values[0]:.5f} VGG {values[1]:.5f} GAN {values[2]:.5f} "
                      f"Dreal {values[4]:.5f} Dfake {values[5]:.5f} | LR G/D {OPT_G.param_groups[0]['lr']:.7g}/{OPT_D.param_groups[0]['lr']:.7g} "
                      f"| chờ batch TB {window_wait/window_updates:.3f}s | cache {100*hits/reads if reads else 0:.1f}% "
                      f"| PNG {int(window_profile['png_decodes'])} | lỗi cache {int(window_profile['cache_errors'])}",flush=True)
                first = False
                window_wait = 0.
                window_updates = 0
                window_profile = dict.fromkeys(READER_FIELDS,0.)
            if step % VAL_EVERY == 0 or step == TOTAL:
                STATE['pending_validation'] = True
                save_last()
                evaluate_validation()
                if step in CONFIG['milestones'] or step == TOTAL:
                    atomic_torch_save({'kind':'lesson25_G_inference','config':CONFIG,'step':step,'model':cpu_state(G)},
                                      RUN/'milestones'/f'G_{step:07d}.pt')
            elif step % SAVE_EVERY == 0:
                save_last()
            waited_from = time.perf_counter()
    except SessionBudgetReached as error:
        if not TRAINING_DIRTY:
            save_last()
            sync_metadata()
        print(error, '| Xuất gói last đã commit ở cell cuối.')
    except BaseException:
        TRAINING_DIRTY = True
        print('Đã ngắt. Xuất checkpoint trên đĩa, rồi restart kernel và resume. Không lưu RAM dở.')
        raise
    else:
        save_last()
        sync_metadata()

RUN_LONG_TRAINING = False
if RUN_LONG_TRAINING:
    train_until_session_end()
else:
    print('Đặt RUN_LONG_TRAINING=True rồi chạy cell này để train hoặc nối phiên.')
'''

EXPORT = '''
def export_committed_bundle():
    checkpoint = RUN/'last.pt'
    saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
    if saved['kind'] != CONFIG['kind'] or saved['config'] != CONFIG:
        raise ValueError('last.pt trên đĩa khác recipe.')
    committed = saved['state']
    assert saved['scheduler_g']['last_epoch'] == saved['scheduler_d']['last_epoch'] == committed['step']
    assert saved['next_sample_index'] == committed['step']*CONFIG['batch_size']
    sync_metadata(committed)
    json_write(RUN/'runtime.json', saved['runtime'])
    json_write(RUN/'bundle_manifest.json', {'kind':CONFIG['kind'], 'last_sha256':file_sha256(checkpoint),
        'logical_run_id':committed['logical_run_id'], 'step':committed['step'],
        'pending_validation':committed['pending_validation'], 'next_sample_index':saved['next_sample_index']})
    exports = ROOT/'exports'
    exports.mkdir(parents=True, exist_ok=True)
    destination = exports/f"lesson25_{committed['logical_run_id'][:8]}_u{committed['step']:07d}_{uuid4().hex[:8]}.zip"
    del saved
    with zipfile.ZipFile(destination,'x',compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(RUN.rglob('*')):
            if path.is_file() and not path.name.endswith(('.tmp','.part')):
                archive.write(path,path.relative_to(RUN).as_posix())
    print('Gói Output:',destination,'| update:',committed['step'],'| pending:',committed['pending_validation'])
    print('Tải ZIP từ Output. Không dùng best.pt inference để resume.')
    from IPython.display import FileLink,display
    display(FileLink(str(destination)))
    return destination

BUNDLE_PATH = export_committed_bundle()
'''


def build(root):
    base = json.loads((root/'lesson_24_msrresnet_baseline_kaggle.ipynb').read_text(encoding='utf-8'))
    cell = lambda index: ''.join(base['cells'][index]['source'])
    setup0, state0, model0 = cell(3), cell(9), cell(7)
    imports = '\n'.join(ast.get_source_segment(setup0,n) for n in ast.parse(setup0).body
                        if isinstance(n,(ast.Import,ast.ImportFrom)))
    reference = {'repository':'https://github.com/XPixelGroup/BasicSR',
        'commit':'b638e0e09efa150293423adab6f47a335fb8cd1a',
        'experiment':'004_MSRGAN_x4_f64b16_DIV2K_400k_B16G1_wandb',
        'discriminator_commit':'8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a',
        'adaptation':'project750_50_original_image_sampler_best995k_noEMA',
        'source_files':{},
        'vgg_weights':{'id':'VGG19_IMAGENET1K_V1',
            'original_url':'https://download.pytorch.org/models/vgg19-dcbb9e9d.pth',
            'original_sha256':'dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44',
            'feature_sha256':'89b9f3829dfc2d9ec1938a8c6f66f62f5b9f9e68cec903b4c3beb853d711f3b8'}}
    paths = ['tools/lesson24_reader.py','archive/outputs/srgan_reference_basicsr/source_b638e0e/basicsr/models/archs/srresnet_arch.py',
        'archive/outputs/srgan_reference_basicsr/source_b638e0e/basicsr/models/archs/vgg_arch.py',
        'archive/outputs/srgan_reference_basicsr/source_b638e0e/basicsr/models/losses.py',
        'archive/outputs/srgan_reference_basicsr/source_b638e0e/basicsr/models/srgan_model.py',
        'archive/outputs/srgan_reference_basicsr/train_004_MSRGAN_20200711_154512.log',
        'archive/outputs/code_audit/lesson18_reference/basicsr/archs/discriminator_arch.py']
    for path in paths:
        reference['source_files'][path] = hashlib.sha256((root/path).read_bytes()).hexdigest()
    setup = imports+'\n'+SETTINGS+'\n'+definition(setup0,'SPLIT')+'\n'+definition(setup0,'MANIFEST_SHA')+'\n'
    setup += definition(cell(5),'CATALOG_SHA')+'\n'
    setup += 'REFERENCE = '+repr(reference)+'\n'+definition(setup0,'BASICSR_LICENSE')+'\n'
    setup += '\n\n'.join(definition(setup0,n) for n in ['json_write','SessionBudgetReached','require_time'])+'\n'+CONFIGURATION
    data = source_without_narration(cell(5).replace('Notebook24.','Notebook25.'))
    tree = ast.parse(data)
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='TRAINING_READER_SOURCE' for t in node.targets):
            lines=data.splitlines();lines[node.lineno-1:node.end_lineno]=[];data='\n'.join(lines)+'\n';break
    reader_snapshot = (root/'tools/lesson24_reader.py').read_text(encoding='utf-8')+'\n'
    reader_snapshot += 'import random\nimport torch\nfrom torch.utils.data import Dataset, Sampler\n'
    reader_snapshot += '\n\n'.join(definition(data,n) for n in ['PairedSamples','UpdateBatches'])+'\n'
    data += '\nTRAINING_READER_SOURCE = '+repr(reader_snapshot)+'\n'
    model = '\n\n'.join(definition(model0,n) for n in ['default_init_weights','make_layer','ResidualBlockNoBN','MSRResNet'])+'\n'
    dsource = (root/paths[-1]).read_text(encoding='utf-8')
    dclass = definition(dsource,'VGGStyleDiscriminator')
    if dclass.startswith('@'):
        dclass=dclass[dclass.index('class VGGStyleDiscriminator'):]
    model += '\n# BasicSR discriminator adapter, Apache-2.0, commit '+reference['discriminator_commit']+'\n'+dclass+'\n'+VGG
    model = source_without_narration(model)
    model += '\nMODEL_SOURCE = '+repr(model)+'\n'
    helpers = '\n\n'.join(definition(state0,n) for n in ['training_loader_options','session_counter_baseline',
        'session_counter_snapshot','pack_rng','restore_rng','cpu_state','atomic_torch_save'])+'\n'
    helpers = helpers.replace('    path = Path(path)\n    tmp =', '    path = Path(path)\n    path.parent.mkdir(parents=True, exist_ok=True)\n    tmp =')
    validation = cell(13).replace("('MSRResNet',sr)","('MSRGAN',sr)")
    validation = validation.replace("'next_lr':OPT.param_groups[0]['lr']",
        "'next_lr_g':OPT_G.param_groups[0]['lr'], 'next_lr_d':OPT_D.param_groups[0]['lr']")
    validation = validation.replace('mean_train_L1_since_validation','mean_train_G_total_since_validation')
    validation = validation.replace("        record={'step':step,**means,",
        "        baseline = dict(means) if step == 0 else STATE['baseline']\n        record={'step':step,**means,'baseline_metrics':baseline,")
    validation = validation.replace("means['PSNR_dB']>best['metrics']['PSNR_dB']", "means['LPIPS']<best['metrics']['LPIPS']")
    validation = validation.replace("        proposed={**STATE,", "        proposed={**STATE,'baseline':baseline,")
    validation = validation.replace("        G.eval()", "        G.eval()\n        VGG.to('cpu')\n        OPT_G.zero_grad(set_to_none=True)\n        OPT_D.zero_grad(set_to_none=True)\n        torch.cuda.empty_cache()")
    validation = validation.replace("        G.train(was_training)", "        G.train(was_training)\n        VGG.to(DEVICE).eval()")
    metrics = source_without_narration(cell(11))
    validation = source_without_narration(validation)
    snapshots = {'source_dependencies.py':DEPENDENCIES, 'source_setup.py':setup, 'source_data.py':data, 'source_model_cell.py':model,
                 'source_state.py':helpers+'\n'+CHECKPOINT, 'source_metrics.py':metrics,
                 'source_validation.py':validation, 'source_training.py':TRAINING,
                 'source_export.py':EXPORT}
    snapshots = {name:source.strip()+'\n' for name,source in snapshots.items()}
    execution = '\n\n'.join(snapshots.values())+'\n'
    state = ('SOURCE_SNAPSHOTS = '+repr(snapshots)+'\nEXECUTION_SOURCE = '+repr(execution)+'\n'
             + helpers+'\n'+CHECKPOINT)
    sources=[setup,data,model,state,metrics,validation,TRAINING,EXPORT]
    markdown=[
        '# Lesson25. Train MSRGAN ×4 từ best995k trên Kaggle T4\n\nBạn tiếp tục học texture từ generator đã train. G và D cùng cập nhật trong 400k GAN iteration. VGG19 cố định đo đặc trưng. Một iteration có một bước G và một bước D.\n\nĐây là notebook đã soạn và kiểm tra tĩnh. Chưa thực thi model, training hoặc benchmark. Recipe thích nghi BasicSR004, giữ split 750/50 và G noBN của project. Không phải tái lập toàn bộ số điểm nguồn.\n\nGắn ZIP ảnh DIV2K của Lesson24 và gói `lesson25_best995k_pretrain_input.zip`. Gói mới có best995k, VGG feature weights và các metric baseline đã đo. GPU chỉ dùng `cuda:0`. Chưa đo thời gian hoặc bộ nhớ của toàn G+D+VGG trên T4.',
        '## 1. Chọn fresh hoặc resume trước khi chuẩn bị dữ liệu\n\nPhiên đầu giữ `RESUME_FROM=None` và `G_PRETRAIN_FROM="auto"`. Phiên sau gắn ZIP Output Lesson25 mới nhất và đặt `RESUME_FROM="auto"`. Có nhiều nguồn thì chỉ định đường dẫn. Ghi logical_run_id vào `EXPECTED_RUN_ID` khi đã có phiên01.\n\nLR có shape `[16,3,32,32]`, HR và SR có `[16,3,128,128]`. D trả logits `[16,1]`. Chạy setup một lần trong mỗi kernel. Sau khi đã học, xuất last và restart kernel trước khi đổi nguồn.\n\nGiữ gói pretrain Input ở cả các phiên resume để dùng VGG feature weights cục bộ. `VGG_WEIGHTS_FROM="auto"` tìm weights trong gói này. Có thể chỉ định file `vgg19_conv5_4.pt`. Nếu không có file này, VGG tải ImageNet từ nguồn chính thức. LPIPS có thể cần Internet ở lần đầu.',
        '## 2. Dùng lại reader lossless đã sửa ở Lesson24\n\nẢnh chỉ giải mã khi sampler cần. Cache `.npy` uint8 được dùng qua memory map, giữ nguyên pixel và crop. Không quét 800 header, giải mã trước toàn dataset hoặc chạy preflight. Cache nằm ở TEMP và không vào Output. Hai worker với prefetch2 chuẩn bị batch kế tiếp. Số liệu chờ batch và cache được ghi trong training thực tế.',
        '## 3. G giữ nguyên, thêm D và VGG cố định\n\nG khớp keys và shape best995k. D VGG-style128 học phân biệt HR và SR, khởi tạo mới. VGG19 ImageNet lấy conv5_4 trước ReLU, có output `[16,512,8,8]`. Weights VGG không cập nhật.\n\nPixel L1 giữ giá trị ảnh gần HR. VGG L1 so sánh đặc trưng. Adversarial BCE hướng tới texture phù hợp ảnh thật. Loss G lần lượt nhân các hệ số 0,01, 1 và 0,005. D dùng BCE real cộng BCE fake. G học trước D trên cùng fake forward. G không clamp trước loss. Nguồn G b638e0e, D adapter8d56e3a. Notebook giữ Apache License và source hashes.',
        '## 4. Tạo lượt GAN hoặc nạp checkpoint đầy đủ\n\nFresh chỉ nạp weights G best995k. Adam G/D bắt đầu mới với LR1e-4, betas0,9/0,99. Hai scheduler giảm LR một nửa tại 50k, 100k, 200k và 300k. Dùng FP32, không EMA, AMP, FFT hoặc warmup D.\n\nResume nạp cả G/D, hai optimizer/scheduler, RNG và sampler cursor. Một cặp update chưa xong làm RAM dirty, không được ghi đè last tốt. Checkpoint pending validation được chấm xong trước bước học kế. Cell này khởi tạo weights. Không chạy lại trong kernel đã có lượt.',
        '## 5. Inference và metric\n\nValidation dùng 50 ảnh nội bộ với protocol RGB full-image của Lesson24. PSNR/SSIM chấm CPU trong khi GPU xử lý ảnh kế. LPIPS dùng SR tensor đã có, tránh truyền lại toàn ảnh. Tiling có halo48 và fallback core64 ghép CPU. Metric và cache Bicubic chỉ tính khi cần. Đây không phải benchmark latency.',
        '## 6. Validation và chọn ứng viên\n\nFresh chấm update0 một lần, ghi mốc generator trước GAN. Resume bỏ các validation đã commit. Chấm mỗi 5k và ở 400k. Bicubic dùng cache đã xác minh nếu có. Nếu thiếu cache, tính một lần mỗi lượt. `best.pt` chọn mean LPIPS nhỏ nhất. Bạn vẫn cần xem màu, biên và sọc hoặc texture giả trước khi chốt model cuối. PSNR/SSIM có thể giảm khi texture thay đổi.',
        '## 7. Training chính\n\nĐặt `RUN_LONG_TRAINING=True` ở cell dưới. Notebook chạy tiếp đến 400k hoặc mốc phiên 10,5 giờ tính từ setup. Last lưu mỗi 1k và trước/sau validation. Log ngay bước đầu rồi mỗi 100 bước gồm loss components, LR G/D, chờ batch và cache. Không có vòng train thử trước lượt chính.\n\nOOM hoặc lỗi giữa G/D cần xuất last trên đĩa, restart kernel và resume. Không tự giảm batch hoặc đổi recipe. Kernel bị ngắt không đồng nghĩa weights trong RAM đã được lưu. Tải Output sau mỗi phiên.',
        '## 8. Xuất Output để nối phiên\n\nCell xuất chỉ đọc last đã commit, kể cả RAM dirty sau ngắt. ZIP_STORED không nén lại tensor hoặc PNG. Gói không chứa ảnh DIV2K, cache giải mã hoặc weights VGG/LPIPS. Tải ZIP và cung cấp cho assistant sau mỗi phiên. `best.pt` chỉ để inference, không thay last resume. Khi đủ 400k và validation cuối đã commit, dừng lượt này. Chưa có kết quả GAN mới chỉ từ việc soạn notebook.'
    ]
    cells=[]
    def md(s): return {'cell_type':'markdown','metadata':{},'source':(s+'\n').splitlines(keepends=True)}
    def code(s): return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':(s.strip()+'\n').splitlines(keepends=True)}
    cells.extend([md(markdown[0]),md(markdown[1]),code(DEPENDENCIES)])
    for i,source in enumerate(sources):
        if i: cells.append(md(markdown[i+1]))
        cells.append(code(source))
    result={'cells':cells,'metadata':{'kernelspec':base['metadata']['kernelspec'],'language_info':{'name':'python'},
        'lesson25':{'status':'authored_static_checks_only','reference':reference,'pretrain_sha256':'be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664'}},'nbformat':4,'nbformat_minor':5}
    for i,c in enumerate(cells):
        c['id']=f'lesson25-{i:02d}'
        if c['cell_type']=='code': compile(''.join(c['source']),f'lesson25_cell_{i}','exec')
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    rendered=json.dumps(build(args.root.resolve()),ensure_ascii=False,indent=1)+'\n'
    if args.check:
        if args.output.read_text(encoding='utf-8') != rendered: raise SystemExit('Generated notebook differs')
        print('Notebook matches deterministic generator; code cells compile. No cells executed.')
    else:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(rendered,encoding='utf-8')
        print(args.output)


if __name__=='__main__': main()
