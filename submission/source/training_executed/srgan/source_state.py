def training_loader_options(num_workers, seed, prefetch_factor=2):
    """Keep DataLoader iterator seeds separate from the main Torch CPU RNG."""
    import torch

    if num_workers < 0:
        raise ValueError('num_workers phải không âm.')
    if prefetch_factor <= 0:
        raise ValueError('prefetch_factor phải dương.')
    options = dict(num_workers=num_workers, pin_memory=True, persistent_workers=False,
                   generator=torch.Generator(device='cpu').manual_seed(seed))
    if num_workers > 0:
        options['prefetch_factor'] = prefetch_factor
    return options

def session_counter_baseline(state):
    return {'step': state['step'], 'pending_validation': state['pending_validation'],
            'train_seconds': state['train_seconds'],
            'data_wait_seconds': state.get('data_wait_seconds', 0.)}

def session_counter_snapshot(state, baseline, input_totals):
    return {'start_step': baseline['step'],
            'start_validation_pending': baseline['pending_validation'],
            'updates': state['step'] - baseline['step'],
            'training_seconds': state['train_seconds'] - baseline['train_seconds'],
            'data_wait_seconds': state.get('data_wait_seconds', 0.) - baseline['data_wait_seconds'],
            'input_pipeline_worker_totals': dict(input_totals)}

def pack_rng():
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
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f:
        torch.save(value, f)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp, path)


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
