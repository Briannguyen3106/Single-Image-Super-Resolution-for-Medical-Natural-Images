"""Build a self-contained Lesson25 without executing notebook cells."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path


def definitions(source, names):
    tree = ast.parse(source)
    found = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            found[node.name] = ast.get_source_segment(source, node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    found[target.id] = ast.get_source_segment(source, node)
    missing = set(names) - found.keys()
    if missing:
        raise ValueError(f'Missing source definitions: {missing}')
    return '\n\n'.join(found[name] for name in names) + '\n'


SETUP = r'''
if globals().get('LESSON25_ACTIVE', False):
    raise RuntimeError('Kernel đã khởi tạo Lesson25. Xuất last đã commit, restart kernel rồi nạp Output để nối.')
SESSION_START = time.monotonic()
SESSION_HOURS = 10.5
SESSION_DEADLINE = SESSION_START + SESSION_HOURS * 3600
RESUME_FROM = None
EXPECTED_RUN_ID = None
G_PRETRAIN_FROM = 'auto'
VGG_WEIGHTS_FROM = 'auto'
DATA_ROOT_OVERRIDE = None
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
G_PRETRAIN_SHA = 'be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664'
VGG_FEATURE_SHA = '89b9f3829dfc2d9ec1938a8c6f66f62f5b9f9e68cec903b4c3beb853d711f3b8'
VGG_ORIGINAL_SHA = 'dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44'
ROOT = Path('/kaggle/working/sr_project')
TEMP = Path('/kaggle/temp/lesson25')
TEMP.mkdir(parents=True, exist_ok=True)
assert Path('/kaggle/input').is_dir(), 'Dùng notebook trên Kaggle, không khởi tạo train local.'
assert torch.cuda.is_available(), 'Bật GPU T4 trong Kaggle.'
DEVICE = torch.device('cuda:0')
assert 'T4' in torch.cuda.get_device_name(0), 'Recipe đã chốt cho T4.'
torch.set_default_dtype(torch.float32)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
if hasattr(torch.backends.cudnn.conv, 'fp32_precision'):
    torch.backends.cudnn.conv.fp32_precision = 'ieee'
    torch.backends.cuda.matmul.fp32_precision = 'ieee'
else:
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def select_source(value, paths, purpose):
    if value != 'auto':
        source = Path(value)
        if not source.is_file():
            raise FileNotFoundError(f'{purpose}: không thấy {source}')
        return source
    choices = sorted(set(paths), key=str)
    if len(choices) != 1:
        listing = '\n'.join(str(path) for path in choices) or '(không có)'
        raise ValueError(f'{purpose}: cần đúng một nguồn, đang có {len(choices)}. Chỉ định đường dẫn cụ thể.\n{listing}')
    return choices[0]

def unpack_source(path, members=None):
    path = Path(path)
    if path.suffix.lower() != '.zip':
        return path.parent
    destination = TEMP / ('input_' + uuid4().hex[:10])
    destination.mkdir()
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            relative = Path(info.filename.replace('\\', '/'))
            if relative.anchor or '..' in relative.parts or ':' in str(relative) or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError('ZIP có đường dẫn hoặc liên kết không hợp lệ.')
            if info.is_dir() or members is not None and relative.name not in members:
                continue
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + '.part')
            with archive.open(info) as source, partial.open('wb') as output:
                shutil.copyfileobj(source, output, 1024 * 1024)
            os.replace(partial, target)
    return destination

INPUT_FILES = [path for path in Path('/kaggle/input').rglob('*') if path.is_file()]
PRETRAIN_CANDIDATES = [path for path in INPUT_FILES if path.name == 'best.pt' or
                       path.name.startswith('lesson25_') and 'pretrain' in path.name and path.suffix.lower() == '.zip']
PRETRAIN_FOLDER = None
PRETRAIN_PATH = None
SAVED_RESUME = None
RESUME_PATH = None
if RESUME_FROM is None:
    selected = select_source(G_PRETRAIN_FROM, PRETRAIN_CANDIDATES, 'G_PRETRAIN_FROM')
    PRETRAIN_FOLDER = unpack_source(selected, {'best.pt', 'pretrain_manifest.json', 'baseline_metrics.json',
                                              'baseline_per_image.csv', 'bicubic.json', 'split.json', 'vgg19_conv5_4.pt'})
    choices = list(PRETRAIN_FOLDER.rglob('best.pt')) if selected.suffix.lower() == '.zip' else [selected]
    if len(choices) != 1:
        raise ValueError('Gói pretrain phải chứa đúng một best.pt.')
    PRETRAIN_PATH = choices[0]
    if file_sha256(PRETRAIN_PATH) != G_PRETRAIN_SHA:
        raise ValueError('Pretrain không đúng best995k đã chọn.')
else:
    candidates = [path for path in INPUT_FILES if path.name.startswith('lesson25_') and
                  path.suffix.lower() == '.zip' and 'pretrain' not in path.name]
    candidates += [path for path in INPUT_FILES if path.name == 'last.pt' and
                   any('lesson25' in part.lower() or 'lesson_25' in part.lower() for part in path.parts)]
    selected = select_source(RESUME_FROM, candidates, 'RESUME_FROM Lesson25')
    folder = unpack_source(selected)
    choices = list(folder.rglob('last.pt')) if selected.suffix.lower() == '.zip' else [selected]
    if len(choices) != 1:
        raise ValueError('Gói nối phiên phải chứa đúng một last.pt.')
    RESUME_PATH = choices[0]
    SAVED_RESUME = torch.load(RESUME_PATH, map_location='cpu', weights_only=True)
    if SAVED_RESUME.get('kind') != 'lesson25_msrgan_v1':
        raise ValueError('Đây không phải checkpoint nối GAN của Lesson25.')
    if EXPECTED_RUN_ID is not None and SAVED_RESUME['state']['logical_run_id'] != EXPECTED_RUN_ID:
        raise ValueError('Output thuộc logical run khác.')
    if len(PRETRAIN_CANDIDATES) == 1 or G_PRETRAIN_FROM != 'auto':
        selected_pretrain = select_source(G_PRETRAIN_FROM, PRETRAIN_CANDIDATES, 'G_PRETRAIN_FROM cho VGG')
        PRETRAIN_FOLDER = unpack_source(selected_pretrain, {'vgg19_conv5_4.pt', 'pretrain_manifest.json'})
VGG_PATH = None
if VGG_WEIGHTS_FROM != 'auto':
    VGG_PATH = select_source(VGG_WEIGHTS_FROM, [], 'VGG_WEIGHTS_FROM')
else:
    choices = list(PRETRAIN_FOLDER.rglob('vgg19_conv5_4.pt')) if PRETRAIN_FOLDER is not None else []
    choices += [path for path in INPUT_FILES if path.name == 'vgg19_conv5_4.pt']
    choices = sorted(set(choices), key=str)
    if len(choices) > 1:
        raise ValueError('Có nhiều weights VGG. Chỉ định VGG_WEIGHTS_FROM.')
    if choices:
        VGG_PATH = choices[0]
if VGG_PATH is not None and file_sha256(VGG_PATH) != VGG_FEATURE_SHA:
    raise ValueError('VGG features không khớp bản trích từ weights ImageNet đã xác minh.')
print('Nguồn sẵn sàng. GAN fresh' if RESUME_FROM is None else 'Nguồn nối GAN đã kiểm kind và run ID.', flush=True)
'''

CONFIG = r'''
CONFIG = {
    'kind': 'lesson25_msrgan_v1', 'scale': 4, 'features': 64, 'blocks': 16,
    'batch_size': 16, 'lr_patch': 32, 'hr_patch': 128, 'seed': 0,
    'pixel_weight': 0.01, 'perceptual_weight': 1.0, 'gan_weight': 0.005,
    'perceptual': 'VGG19_ImageNet_conv5_4_before_ReLU_L1_mean',
    'gan_type': 'vanilla_BCEWithLogits', 'discriminator': 'VGGStyleDiscriminator128',
    'lr': 1e-4, 'betas': [0.9, 0.99], 'eps': 1e-8, 'weight_decay': 0.0,
    'total_updates': 400000, 'milestones': [50000, 100000, 200000, 300000], 'gamma': 0.5,
    'precision': 'IEEE_FP32', 'ema': False, 'manifest_sha256': MANIFEST_SHA,
    'sampling': 'uniform_image_with_replacement_stateless_sha256_sample_index_v1',
    'augmentation': 'paired_hflip_vflip_transpose_p0.5',
    'primary_protocol': 'RGB_float_clamp_full_PSNR_fullmapSSIM_LPIPS_Alex_v0.1',
    'secondary_protocol': 'RGB_uint8_crop4_PSNR_only', 'val_every': VAL_EVERY,
    'reference_commit': 'b638e0e09efa150293423adab6f47a335fb8cd1a',
    'pretrain_sha256': G_PRETRAIN_SHA,
    'vgg_original_sha256': VGG_ORIGINAL_SHA,
}
TOTAL = CONFIG['total_updates']
if SAVED_RESUME is not None and SAVED_RESUME['config'] != CONFIG:
    raise ValueError('Không nối checkpoint khác recipe.')
'''

PERCEPTUAL = r'''
class VGGPerceptual(nn.Module):
    def __init__(self, path=None):
        super().__init__()
        from torchvision.models.vgg import make_layers, cfgs
        if path is not None:
            self.features = make_layers(cfgs['E'])[:35]
            weights = torch.load(path, map_location='cpu', weights_only=True)
            self.features.load_state_dict(weights, strict=True)
            del weights
        else:
            from torchvision.models import vgg19, VGG19_Weights
            print('Không thấy VGG Input. Tải weights ImageNet, cần Internet Kaggle.', flush=True)
            self.features = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:35]
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.requires_grad_(False)
        self.eval()

    def forward(self, rgb):
        return self.features((rgb - self.mean) / self.std)
'''

LIFECYCLE = r'''
if globals().get('LESSON25_OBJECTS_READY', False):
    raise RuntimeError('Cell này có thể reset weights. Restart kernel và resume Output để nối.')
random.seed(CONFIG['seed'])
np.random.seed(CONFIG['seed'])
torch.manual_seed(CONFIG['seed'])
torch.cuda.manual_seed_all(CONFIG['seed'])
G = MSRResNet().to(DEVICE)
D = VGGStyleDiscriminator(3, 64, input_size=128).to(DEVICE)
VGG = VGGPerceptual(VGG_PATH).to(DEVICE)
OPT_G = torch.optim.Adam(G.parameters(), lr=CONFIG['lr'], betas=tuple(CONFIG['betas']),
                         eps=CONFIG['eps'], weight_decay=CONFIG['weight_decay'])
OPT_D = torch.optim.Adam(D.parameters(), lr=CONFIG['lr'], betas=tuple(CONFIG['betas']),
                         eps=CONFIG['eps'], weight_decay=CONFIG['weight_decay'])
SCH_G = torch.optim.lr_scheduler.MultiStepLR(OPT_G, milestones=CONFIG['milestones'], gamma=CONFIG['gamma'])
SCH_D = torch.optim.lr_scheduler.MultiStepLR(OPT_D, milestones=CONFIG['milestones'], gamma=CONFIG['gamma'])
OPT, SCHEDULER = OPT_G, SCH_G
STATE = {'step': 0, 'pending_validation': True, 'history': [], 'best': None,
         'logical_run_id': uuid4().hex, 'resume_chain': [], 'train_seconds': 0.,
         'training_loss_sum': 0., 'training_loss_count': 0, 'data_wait_seconds': 0.}
PRETRAIN_PROVENANCE = {'step': 995000, 'sha256': G_PRETRAIN_SHA,
                      'source_run_id': '2a65e9aa59954cc4adfb4c6f0f0973e7'}
if SAVED_RESUME is None:
    initial = torch.load(PRETRAIN_PATH, map_location='cpu', weights_only=True)
    if initial.get('kind') != 'lesson24_G_inference' or initial.get('step') != 995000:
        raise ValueError('Pretrain cần đúng best995k inference.')
    G.load_state_dict(initial['model'], strict=True)
    BASELINE_METRICS = dict(initial['metrics'])
    del initial
else:
    saved = SAVED_RESUME
    if saved['catalog_sha256'] != CATALOG_SHA or saved['next_sample_index'] != saved['state']['step'] * CONFIG['batch_size']:
        raise ValueError('Dataset hoặc cursor không khớp checkpoint.')
    G.load_state_dict(saved['model'], strict=True)
    D.load_state_dict(saved['discriminator'], strict=True)
    OPT_G.load_state_dict(saved['optimizer_g'])
    OPT_D.load_state_dict(saved['optimizer_d'])
    SCH_G.load_state_dict(saved['scheduler_g'])
    SCH_D.load_state_dict(saved['scheduler_d'])
    STATE = saved['state']
    BASELINE_METRICS = saved['baseline_metrics']
    PRETRAIN_PROVENANCE = saved['pretrain_provenance']
    if PRETRAIN_PROVENANCE['sha256'] != G_PRETRAIN_SHA:
        raise ValueError('Nguồn generator không phải best995k đã chốt.')
    restore_rng(saved['rng'])
    STATE['resume_chain'].append({'source': str(RESUME_PATH), 'sha256': file_sha256(RESUME_PATH), 'step': STATE['step']})
    del saved
SAVED_RESUME = None
assert 0 <= STATE['step'] <= TOTAL and SCH_G.last_epoch == SCH_D.last_epoch == STATE['step']
RUN = ROOT / 'outputs/lesson25_msrgan' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8])
RUN.mkdir(parents=True, exist_ok=False)
if RESUME_PATH is not None:
    for name in ['metrics', 'previews', 'audits', 'candidates']:
        source = RESUME_PATH.parent / name
        if source.is_dir():
            shutil.copytree(source, RUN / name)
elif PRETRAIN_FOLDER is not None:
    caches = list(PRETRAIN_FOLDER.rglob('bicubic.json'))
    if len(caches) == 1:
        cache = json.loads(caches[0].read_text(encoding='utf-8'))
        if cache['manifest_sha256'] != MANIFEST_SHA or cache['catalog_sha256'] != CATALOG_SHA or cache['config_protocol'] != CONFIG['primary_protocol']:
            raise ValueError('Bicubic Input không khớp protocol/dataset.')
        (RUN / 'audits').mkdir(exist_ok=True)
        shutil.copyfile(caches[0], RUN / 'audits/bicubic.json')
RUNTIME = {'torch': str(torch.__version__), 'torchvision': metadata.version('torchvision'),
           'gpu': torch.cuda.get_device_name(0), 'device_count': torch.cuda.device_count(),
           'session_started_utc': datetime.now(timezone.utc).isoformat(),
           'reader': 'lossless_uint8_npy_mmap_on_demand', 'num_workers': NUM_WORKERS,
           'prefetch_factor': 2, 'precision': CONFIG['precision'],
           'vgg_source': str(VGG_PATH) if VGG_PATH is not None else 'torchvision_ImageNet_download',
           'vgg_feature_sha256': VGG_FEATURE_SHA if VGG_PATH is not None else None,
           'cudnn_benchmark': torch.backends.cudnn.benchmark,
           'cudnn_deterministic': torch.backends.cudnn.deterministic}
SESSION_COUNTER_START = session_counter_baseline(STATE)
SESSION_INPUT_TOTALS = {key: 0. for key in READER_FIELDS}
TRAINING_DIRTY = False
BEST_FILE_STEP = None
LESSON25_ACTIVE = True
LESSON25_OBJECTS_READY = True
torch.cuda.reset_peak_memory_stats(DEVICE)

def checkpoint_payload(state=None):
    current = STATE if state is None else state
    return {'kind': CONFIG['kind'], 'config': CONFIG, 'catalog_sha256': CATALOG_SHA,
            'reference': REFERENCE, 'model': cpu_state(G), 'discriminator': cpu_state(D),
            'optimizer_g': OPT_G.state_dict(), 'optimizer_d': OPT_D.state_dict(),
            'scheduler_g': SCH_G.state_dict(), 'scheduler_d': SCH_D.state_dict(),
            'rng': pack_rng(), 'state': current, 'baseline_metrics': BASELINE_METRICS,
            'pretrain_provenance': PRETRAIN_PROVENANCE,
            'next_sample_index': current['step'] * CONFIG['batch_size'],
            'runtime': RUNTIME, 'session_wall_seconds': time.monotonic() - SESSION_START,
            'session_counters': session_counter_snapshot(current, SESSION_COUNTER_START, SESSION_INPUT_TOTALS),
            'cuda_max_allocated_bytes': torch.cuda.max_memory_allocated(DEVICE),
            'cuda_max_reserved_bytes': torch.cuda.max_memory_reserved(DEVICE)}

def save_last(state=None):
    if TRAINING_DIRTY:
        raise RuntimeError('RAM có cập nhật G/D dở. Không ghi đè last đã commit.')
    proposed = STATE if state is None else state
    if SCH_G.last_epoch != proposed['step'] or SCH_D.last_epoch != proposed['step']:
        raise RuntimeError('Scheduler và step không khớp.')
    atomic_torch_save(checkpoint_payload(proposed), RUN / 'last.pt')

def sync_metadata():
    global BEST_FILE_STEP
    json_write(RUN / 'history.json', STATE['history'])
    json_write(RUN / 'status.json', {'step': STATE['step'], 'pending_validation': STATE['pending_validation'],
                                   'logical_run_id': STATE['logical_run_id']})
    best = STATE['best']
    if best is not None and (BEST_FILE_STEP != best['step'] or not (RUN / 'best.pt').is_file()):
        atomic_torch_save({'kind': 'lesson25_G_inference', 'config': CONFIG,
                           'pretrain_provenance': PRETRAIN_PROVENANCE, **best}, RUN / 'best.pt')
        BEST_FILE_STEP = best['step']

json_write(RUN / 'config.json', CONFIG)
json_write(RUN / 'reference.json', REFERENCE)
json_write(RUN / 'runtime.json', RUNTIME)
json_write(RUN / 'split.json', SPLIT)
json_write(RUN / 'data_source.json', DATA_SOURCE)
json_write(RUN / 'baseline_metrics.json', BASELINE_METRICS)
(RUN / 'LICENSE.BasicSR.txt').write_text(BASICSR_LICENSE, encoding='utf-8')
(RUN / 'source_training_reader.py').write_text(TRAINING_READER_SOURCE, encoding='utf-8')
(RUN / 'source_architecture.py').write_text(ARCHITECTURE_SOURCE, encoding='utf-8')
(RUN / 'source_execution.py').write_text(EXECUTION_SOURCE, encoding='utf-8')
RUNTIME['source_execution_sha256'] = hashlib.sha256(EXECUTION_SOURCE.encode()).hexdigest()
RUNTIME['source_architecture_sha256'] = hashlib.sha256(ARCHITECTURE_SOURCE.encode()).hexdigest()
RUNTIME['source_reader_sha256'] = hashlib.sha256(TRAINING_READER_SOURCE.encode()).hexdigest()
json_write(RUN / 'runtime.json', RUNTIME)
save_last()
sync_metadata()
print('GAN logical run', STATE['logical_run_id'], '| step', STATE['step'], '| pending', STATE['pending_validation'])
print('Output', RUN, flush=True)
'''

TRAINING = r'''
def train_until_session_end():
    global TRAINING_DIRTY
    if TRAINING_DIRTY:
        raise RuntimeError('Kernel có cặp G/D dở. Restart và nạp last đã commit.')
    if STATE['pending_validation']:
        evaluate_validation()
    if STATE['step'] == TOTAL:
        print('Đã hoàn tất400k GAN update.')
        return
    loader = DataLoader(TRAIN_DATA, batch_sampler=UpdateBatches(STATE['step'], TOTAL),
                        **training_loader_options(NUM_WORKERS, CONFIG['seed']))
    G.train()
    D.train()
    VGG.eval()
    wait_started = time.perf_counter()
    window_wait = 0.
    window_count = 0
    window_reads = dict.fromkeys(READER_FIELDS, 0.)
    first_update = True
    try:
        for batch in loader:
            waited = time.perf_counter() - wait_started
            require_time(180)
            started = time.perf_counter()
            TRAINING_DIRTY = True
            low = batch['lr'].to(DEVICE, non_blocking=True)
            high = batch['hr'].to(DEVICE, non_blocking=True)
            D.requires_grad_(False)
            OPT_G.zero_grad(set_to_none=True)
            prediction = G(low)
            pixel = F.l1_loss(prediction, high, reduction='mean')
            with torch.no_grad():
                target_feature = VGG(high)
            feature = F.l1_loss(VGG(prediction), target_feature, reduction='mean')
            fake_logit = D(prediction)
            adversarial = F.binary_cross_entropy_with_logits(fake_logit, torch.ones_like(fake_logit))
            loss_g = CONFIG['pixel_weight'] * pixel + CONFIG['perceptual_weight'] * feature + CONFIG['gan_weight'] * adversarial
            loss_g.backward()
            OPT_G.step()
            old_fake = prediction.detach()
            values = [loss_g.detach(), pixel.detach(), feature.detach(), adversarial.detach()]
            del prediction, target_feature, fake_logit, pixel, feature, adversarial, loss_g
            D.requires_grad_(True)
            OPT_D.zero_grad(set_to_none=True)
            real_logit = D(high)
            loss_real = F.binary_cross_entropy_with_logits(real_logit, torch.ones_like(real_logit))
            loss_real.backward()
            fake_logit = D(old_fake)
            loss_fake = F.binary_cross_entropy_with_logits(fake_logit, torch.zeros_like(fake_logit))
            loss_fake.backward()
            OPT_D.step()
            values += [loss_real.detach(), loss_fake.detach(), real_logit.detach().mean(), fake_logit.detach().mean()]
            numbers = torch.stack(values).cpu().tolist()
            if not all(math.isfinite(value) for value in numbers):
                raise RuntimeError('Loss/logit không hữu hạn. Nạp lại last đã commit.')
            SCH_G.step()
            SCH_D.step()
            STATE['step'] += 1
            STATE['training_loss_sum'] += numbers[0]
            STATE['training_loss_count'] += 1
            STATE['train_seconds'] += time.perf_counter() - started
            STATE['data_wait_seconds'] += waited
            profile = batch['input_profile'].sum(dim=0).tolist()
            for key, value in zip(READER_FIELDS, profile):
                SESSION_INPUT_TOTALS[key] += value
                window_reads[key] += value
            window_wait += waited
            window_count += 1
            TRAINING_DIRTY = False
            step = STATE['step']
            del low, high, old_fake, loss_real, loss_fake, real_logit, fake_logit, values
            if first_update or step % 100 == 0:
                hits = window_reads['disk_cache_reads'] + window_reads['memory_hits']
                reads = hits + window_reads['png_decodes']
                print(f"GAN {step:,}/{TOTAL:,} | G={numbers[0]:.5f} pixel={numbers[1]:.5f} VGG={numbers[2]:.5f} adv={numbers[3]:.5f} "
                      f"Dreal={numbers[4]:.5f} Dfake={numbers[5]:.5f} | LR G/D={OPT_G.param_groups[0]['lr']:.7g}/{OPT_D.param_groups[0]['lr']:.7g} "
                      f"| cho batch TB {window_wait/window_count:.3f}s | cache {100*hits/reads if reads else 0:.1f}% "
                      f"| PNG {int(window_reads['png_decodes'])} skip {int(window_reads['cache_write_skips'])} error {int(window_reads['cache_errors'])}", flush=True)
                first_update = False
                window_wait = 0.
                window_count = 0
                window_reads = dict.fromkeys(READER_FIELDS, 0.)
            if step % VAL_EVERY == 0 or step == TOTAL:
                STATE['pending_validation'] = True
                save_last()
                evaluate_validation()
                if step in CONFIG['milestones'] or step == TOTAL:
                    target = RUN / 'candidates' / f'G_{step:07d}.pt'
                    target.parent.mkdir(exist_ok=True)
                    atomic_torch_save({'kind': 'lesson25_G_inference', 'config': CONFIG,
                                       'step': step, 'model': cpu_state(G), 'pretrain_provenance': PRETRAIN_PROVENANCE}, target)
            elif step % SAVE_EVERY == 0:
                save_last()
            wait_started = time.perf_counter()
    except SessionBudgetReached as error:
        if TRAINING_DIRTY:
            raise RuntimeError('Hết phiên trong cặp update chưa commit.') from error
        save_last()
        sync_metadata()
        print(error, '| đã lưu GAN step', STATE['step'], '| pending', STATE['pending_validation'])
    except BaseException:
        TRAINING_DIRTY = True
        print('Gián đoạn. Giữ last.pt trên đĩa, không lưu RAM đang dở. Chạy cell xuất gói rồi restart để resume.')
        raise
    else:
        save_last()
        sync_metadata()

RUN_LONG_TRAINING = False
if RUN_LONG_TRAINING:
    train_until_session_end()
else:
    print('Đặt RUN_LONG_TRAINING=True tại cell này để học hoặc tiếp tục GAN.')
'''

EXPORT = r'''
def export_committed_bundle():
    checkpoint = RUN / 'last.pt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved['kind'] != CONFIG['kind'] or saved['config'] != CONFIG:
        raise ValueError('last.pt trên đĩa khác recipe.')
    state = saved['state']
    if saved['scheduler_g']['last_epoch'] != state['step'] or saved['scheduler_d']['last_epoch'] != state['step']:
        raise ValueError('Scheduler và GAN step không khớp.')
    if saved['next_sample_index'] != state['step'] * CONFIG['batch_size']:
        raise ValueError('Cursor không khớp GAN step.')
    json_write(RUN / 'history.json', state['history'])
    json_write(RUN / 'status.json', {'step': state['step'], 'pending_validation': state['pending_validation'],
                                   'logical_run_id': state['logical_run_id']})
    if state['best'] is not None:
        atomic_torch_save({'kind': 'lesson25_G_inference', 'config': CONFIG,
                           'pretrain_provenance': saved['pretrain_provenance'], **state['best']}, RUN / 'best.pt')
    json_write(RUN / 'bundle_manifest.json', {'kind': CONFIG['kind'], 'last_sha256': file_sha256(checkpoint),
               'logical_run_id': state['logical_run_id'], 'step': state['step'],
               'pending_validation': state['pending_validation'], 'next_sample_index': saved['next_sample_index'],
               'pretrain_sha256': saved['pretrain_provenance']['sha256']})
    del saved
    exports = ROOT / 'exports'
    exports.mkdir(parents=True, exist_ok=True)
    target = exports / f"lesson25_{state['logical_run_id'][:8]}_u{state['step']:07d}_{uuid4().hex[:8]}.zip"
    with zipfile.ZipFile(target, 'x', compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(RUN.rglob('*')):
            if path.is_file() and not path.name.endswith(('.tmp', '.part')):
                archive.write(path, path.relative_to(RUN).as_posix())
    print('Tải Output này để nối phiên:', target, '| GAN step', state['step'], '| pending', state['pending_validation'])
    from IPython.display import FileLink, display
    display(FileLink(str(target)))
    return target

BUNDLE_PATH = export_committed_bundle()
'''


def build(root):
    original = json.loads((root / 'lesson_24_msrresnet_baseline_kaggle.ipynb').read_text(encoding='utf-8'))
    codes = {i: ''.join(cell['source']) for i, cell in enumerate(original['cells']) if cell['cell_type'] == 'code'}
    result = copy.deepcopy(original)
    setup_imports = codes[3][:codes[3].index('def select_resume_source')]
    setup = setup_imports + SETUP
    setup += definitions(codes[3], ['SPLIT', 'MANIFEST_SHA', 'BASICSR_LICENSE', 'json_write', 'SessionBudgetReached', 'require_time'])
    old_reference = ast.literal_eval(next(node.value for node in ast.parse(codes[3]).body if isinstance(node, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == 'REFERENCE' for t in node.targets)))
    old_reference['experiment'] = '004_MSRGAN_x4_f64b16_DIV2K_400k_B16G1_wandb'
    old_reference['recipe_authority'] = 'published train_004_MSRGAN_20200711_154512.log; no EMA'
    old_reference.pop('loss_reduction_authority', None)
    for relative in ['outputs/srgan_reference_basicsr/train_004_MSRGAN_20200711_154512.log',
                     'outputs/srgan_reference_basicsr/source_b638e0e/basicsr/models/srgan_model.py']:
        old_reference['files'][relative] = hashlib.sha256((root / relative).read_bytes()).hexdigest()
    discriminator_path = root / 'outputs/code_audit/lesson18_reference/basicsr/archs/discriminator_arch.py'
    old_reference['discriminator_source'] = {'commit': '8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a',
        'path': 'basicsr/archs/discriminator_arch.py', 'sha256': hashlib.sha256(discriminator_path.read_bytes()).hexdigest(),
        'adaptation': 'unregistered class, input_size fixed128 when constructed; historical log128 architecture'}
    setup += '\nREFERENCE = ' + repr(old_reference) + '\n' + CONFIG
    data = codes[5].replace('Notebook24', 'Notebook25')
    g = definitions(codes[7], ['default_init_weights', 'make_layer', 'ResidualBlockNoBN', 'MSRResNet'])
    d = definitions(discriminator_path.read_text(encoding='utf-8'), ['VGGStyleDiscriminator'])
    architecture = '# BasicSR Apache-2.0, source commits in REFERENCE.\n' + g + '\n' + d + '\n' + PERCEPTUAL
    lifecycle_helpers = definitions(codes[9], ['training_loader_options', 'session_counter_baseline',
        'session_counter_snapshot', 'pack_rng', 'restore_rng', 'cpu_state', 'atomic_torch_save'])
    lifecycle = lifecycle_helpers + '\n' + LIFECYCLE
    metric = codes[11]
    validation = codes[13].replace("('MSRResNet',sr)", "('MSRGAN',sr)")
    validation = validation.replace("means['PSNR_dB']>best['metrics']['PSNR_dB']", "means['LPIPS']<best['metrics']['LPIPS']")
    validation = validation.replace("'next_lr':OPT.param_groups[0]['lr']", "'next_lr_g':OPT_G.param_groups[0]['lr'],'next_lr_d':OPT_D.param_groups[0]['lr'],'baseline_metrics':BASELINE_METRICS")
    validation = validation.replace("mean_train_L1_since_validation", "mean_train_G_total_since_validation")
    reader_source = (root / 'tools/lesson24_reader.py').read_text(encoding='utf-8')
    reader_source += '\n' + definitions(codes[5], ['PairedSamples', 'UpdateBatches'])
    execution_source = '\n\n'.join([lifecycle_helpers, LIFECYCLE, metric, validation, TRAINING, EXPORT])
    lifecycle = 'ARCHITECTURE_SOURCE = ' + repr(architecture) + '\n'
    lifecycle += 'TRAINING_READER_SOURCE = ' + repr(reader_source) + '\n'
    lifecycle += 'EXECUTION_SOURCE = ' + repr(execution_source) + '\n' + lifecycle_helpers + '\n' + LIFECYCLE
    replacements = {3: setup, 5: data, 7: architecture, 9: lifecycle, 11: metric, 13: validation, 15: TRAINING, 17: EXPORT}
    for index, source in replacements.items():
        ast.parse(source)
        result['cells'][index]['source'] = source.strip().splitlines(keepends=True)
        result['cells'][index]['source'][-1] += '\n'
    markdown = {
        0: '# Lesson25 · MSRGAN ×4 từ best995k trên Kaggle T4\n\nMục tiêu là thêm texture hữu ích bằng GAN, giữ baseline best995k để đối chiếu. Ngân sách400k GAN update, không train lại SRResNet.\n\nG nhận RGB[B,3,32,32], trả SR[B,3,128,128]. D trả logits[B,1]. VGG19 conv5_4 trả feature[B,512,8,8].\n\nNguồn chính BasicSR b638e0e, log004, noEMA. D lấy từ mã BasicSR8d56e3a với input128. Đây là recipe thích nghi cho split750/50 của project.\n\nNotebook mới được soạn và kiểm tra tĩnh. Chưa chạy model hoặc xác nhận thời gian, bộ nhớ và chất lượng trên T4.\n',
        1: '## 1. Chọn nguồn và bắt đầu phiên\n\nGắn bộ DIV2K Input đã dùng cho Lesson24 và lesson25_best995k_pretrain_input.zip. Gói nhỏ chứa best995k và VGG features, không chứa dataset.\n\nPhiên đầu giữ RESUME_FROM=None. Phiên sau đặt RESUME_FROM="auto" hoặc đường dẫn Output Lesson25 mới nhất. Giữ gói pretrain Input để dùng VGG. EXPECTED_RUN_ID có thể khóa vào lượt GAN đã chạy.\n\nBật T4. LPIPS có thể cần tải AlexNet lần đầu, nên bật Internet nếu weights chưa có. Cell thiết lập từ chối nguồn thiếu hoặc mơ hồ trước khi giải nén dataset.\n',
        4: '## 2. Dữ liệu và cache lossless\n\nReader lấy crop từ PNG khi gặp ảnh lần đầu và lưu uint8 dạng .npy trong TEMP. Các lượt sau dùng mmap. Không quét nội dung800ảnh và không cache trước toàn dataset. Sampling giữ seed và sample_index như Lesson24.\n',
        6: '## 3. Generator, discriminator và perceptual features\n\nG giữ nguyên MSRResNet noBN. D học phân biệt crop HR128 thật và ảnh G tạo. VGG19 ImageNet đóng băng weights nhưng vẫn truyền gradient qua nhánh SR. Feature lấy trước ReLU conv5_4.\n\nG loss là0.01pixelL1 +1VGGfeatureL1 +0.005GAN. D dùng BCE real và fake không nhân0.005. Loss dùng rawG, clamp chỉ khi chấm hoặc xuất ảnh.\n',
        8: '## 4. Khởi tạo hoặc nối đầy đủ trạng thái GAN\n\nCell này tạo G/D, haiAdam và haiMultiStepLR. Phiên đầu nạp đúng weights best995k rồi tính GANstep từ0. Phiên sau nạp G/D, optimizer, scheduler, RNG, cursor và pendingvalidation. Không nạp last củaLesson24 làm resumeGAN.\n\nKhông chạy lại cell khi đang học. Notebook chặn reset trong cùng kernel. Nếu gián đoạn, xuất Output đãcommit, restart và resume.\n',
        10: '## 5. Inference và metric\n\nGiữ protocolRGBfloat clamp toànảnh, PSNR/SSIM/LPIPS nhưLesson24. Inference chuyển LR lênGPU một lần, ghép tilehalo48 và tái dùngSRtensor choLPIPS. CPUmetric chồngGPU với sốảnh chờ hữu hạn. Chỉ nạpLPIPS khi validation cần dùng.\n',
        12: '## 6. Validation và chọn ứng viên\n\nChấm50ảnh mỗi5k và mốc0/cuối. Fresh chấm0 một lần để có preview trướcGAN. Resume không chấm lại mốc đãcommit. Bicubic dùng cache đúngprotocol từ Input hoặc tính một lần nếu thiếu.\n\nBest xếp theo meanLPIPS thấp nhất. PSNR/SSIM và crop vẫn cần xem để tránh chọn ảnh có texture giả. Chưa tự kết luận model cuối chỉ từLPIPS.\n',
        14: '## 7. Training400k GAN update\n\nAdamG/D LR1e-4, betas0.9/0.99. GiảmLR một nửa ở50k/100k/200k/300k. Mộtiteration gồm mộtG rồi mộtD. Batch16, cropLR32/HR128, FP32, khôngEMA/AMP.\n\nĐặt RUN_LONG_TRAINING=True rồi chạy cell. Notebook lưu last mỗi1k và trướcvalidation. Đến400k thì dừng. Phiên tối đa10.5giờ từsetup, có dự phòng lưu và xuấtOutput.\n\nLog gồm từngloss, LR, chờbatch và cache. Thời gian host đo được không phải GPUactive. OOMtraining hoặc loss không hữu hạn sẽ dừng, không tự đổi recipe.\n',
        16: '## 8. Xuất Output đãcommit\n\nChạy cell này sau khi dừng hoặc gián đoạn. Cell đọc last trênđĩa, không lưu RAM có cặpG/D dở. ZIP_STORED chỉ chứa checkpoint/log/preview/source, không gồm dataset/cache/VGG/LPIPSweights. TảiZIP trong Output sau mỗi phiên để bảo toàn tiến độ.\n',
        18: '## 9. Kết thúc recipe\n\nKhi step400000 và pending=False, giữ bestLPIPS, last và các mốcG. Đối chiếu với best995k bằng metric và crop. Không kéo dài training hoặc đổi hệ số khi chưa thống nhất câu hỏi và ngân sách tiếp.\n',
    }
    for index, source in markdown.items():
        result['cells'][index]['source'] = source.splitlines(keepends=True)
    for cell in result['cells']:
        cell['metadata'] = {}
        if cell['cell_type'] == 'code':
            cell['execution_count'] = None
            cell['outputs'] = []
    result['metadata'].pop('lesson24', None)
    result['metadata']['lesson25'] = {'status': 'authored_static_checks_only', 'recipe': 'BasicSR004_adapted_best995k_400k_noEMA',
        'reference': old_reference, 'pretrain_sha256': 'be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664',
        'source_notebook_sha256': hashlib.sha256((root / 'lesson_24_msrresnet_baseline_kaggle.ipynb').read_bytes()).hexdigest()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    payload = (json.dumps(build(args.root), ensure_ascii=False, indent=1) + '\n').encode('utf-8')
    if args.check:
        if args.output.read_bytes() != payload:
            raise SystemExit('Notebook differs from deterministic generator.')
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(payload)
    print(json.dumps({'output': str(args.output), 'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}))


if __name__ == '__main__':
    main()
