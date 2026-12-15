"""Build the Kaggle continuation notebook from the verified lesson20 run."""

import ast
import hashlib
import json
from pathlib import Path
from textwrap import dedent

import nbformat

ROOT = Path(__file__).resolve().parents[1]
PARENT_ID = 'kaggle_srgan_ablation20_b32_20261106T070018Z_74d34bb4'
PARENT = ROOT / 'outputs/lesson_20_srgan_ablation_extension' / PARENT_ID
TARGET = ROOT / 'lesson_21_srgan_B_continue_20k_kaggle_b32.ipynb'
assert not TARGET.exists()


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


parent_config = json.loads((PARENT / 'arms/B/config.json').read_text(encoding='utf8'))
parent_marker = json.loads((PARENT / 'lesson20_extension.json').read_text(encoding='utf8'))
parent_hashes = {name: checksum(PARENT / 'arms/B' / name)
                 for name in ('last.pt', 'best_lpips.pt', 'best_psnr.pt')}
notebook = nbformat.read(ROOT / 'lesson_20_srgan_paired_continue_to30_kaggle_b32.ipynb', as_version=4)
for index, cell in enumerate(notebook.cells):
    cell.id = f'l21-{index:03d}'
    if cell.cell_type == 'code':
        cell.execution_count = None
        cell.outputs = []


def put(index, source):
    notebook.cells[index].source = dedent(source).strip() + '\n'


put(0, '''
# Lesson21 · SRGAN B từ 720 đến 19.992 bước

B30 là checkpoint đầu vào để tiếp tục huấn luyện GAN trên cấu hình của nhóm. Bài SRGAN gốc
dùng 200.000 bước cập nhật. Phụ lục A.2 minh họa quá trình thay đổi ảnh từ 20.000 bước.
Ta lấy đó làm mốc kiểm tra tiến độ. Lịch paper dùng dữ liệu, batch và loss khác.
[Bài SRGAN gốc, mục 3.2 và A.2](https://arxiv.org/html/1609.04802v5)

Mỗi epoch của nhóm có 24 cặp bước G/D. Epoch 833 kết thúc ở 19.992 bước G và 19.992 bước D.
Đây là lượt huấn luyện nhánh B. Các kết luận đối chứng A/B tiếp tục dựa trên các mốc chung của lesson20.
Weights, BN, Adam, scheduler, RNG và lịch sử của B30 được nạp từ `last.pt`.

Validation chạy trên 50 ảnh nội bộ ở mỗi 10 epoch mới và tại epoch 833. Ảnh preview dùng các ID
0007, 0518 và 0575. Tập 100 ảnh được dành cho đánh giá sau khi chọn checkpoint.
`last.pt` dùng để resume. File trong `candidates/` chứa G để so sánh và chọn cho inference.

Gắn DIV2K và ZIP kết quả20 `srgan_result_ablation20_kaggle_srgan_ablation20_b32_20261106T070018Z_74d34bb4.zip`.
Lần sau gắn ZIP kết quả21 mới nhất. Chọn `INPUT_STATE_PATH` ở mục 1 nếu có nhiều gói.
Bật GPU và Internet. Chạy mục 1–7 để nạp và kiểm tra, mục 8 để học, mục 9 để xem, mục 10 để xuất ZIP.

Ngân sách mặc định là 11 giờ 30 phút tính từ lần chạy mục 1, gồm 30 phút để xem và xuất ZIP.
Kaggle công bố giới hạn 12 giờ mỗi phiên GPU. Bắt đầu chạy mục 1 ngay khi phiên GPU sẵn sàng.
[Tài liệu Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)
Theo log T4, toàn bộ đoạn còn lại khoảng 18,2 giờ train và 2,3 giờ validation, cộng thời gian I/O và setup.
''')
put(1, '''
## 1. Chọn gói kết quả để tiếp tục

Lần đầu chọn ZIP lesson20 đã kiểm tra. Sau mỗi phiên chọn ZIP lesson21 gần nhất để nạp `last.pt`.
''')
notebook.cells[2].source = notebook.cells[2].source.replace(
    "state_zips = sorted(INPUT_ROOT.rglob('srgan_result_*.zip'))",
    "state_zips = sorted(p for p in INPUT_ROOT.rglob('srgan_result_*.zip')\n"
    "                        if p.name.startswith(('srgan_result_ablation20_', 'srgan_result_long21_')))"
)
notebook.cells[2].source = notebook.cells[2].source.replace(
    'import importlib.metadata as metadata\n',
    'import importlib.metadata as metadata\n\nif "session_started" not in globals():\n    session_started = time.monotonic()\n'
)
put(5, '''
## 3. Ngân sách một phiên và nhịp validation

`SESSION_BUDGET_HOURS` tính từ lần chạy mục 1. Với mặc định, notebook tạm dừng ở ranh giới epoch
trước mốc 11 giờ để dành thời gian xuất ZIP. Mục tiêu của cả lượt là 833 epoch.
Validation chạy mỗi 10 epoch và ở mốc cuối. Patience của lesson20 được lưu như lịch sử, vì
nhịp validation đã thay đổi. Mốc 19.992 bước dùng để xem lại ảnh và chỉ số trước khi chọn checkpoint.
''')
source = notebook.cells[6].source.split('EARLY_PATIENCE=')[0]
notebook.cells[6].source = source.replace('BATCH_SIZE = 32  # Nơi duy nhất đổi batch cho một lượt mới.', 'BATCH_SIZE = 32') + dedent('''
SESSION_BUDGET_HOURS = 11.5
EXPORT_RESERVE_MINUTES = 30

START_EPOCH = 30
TARGET_EPOCH = 833
UPDATES_PER_EPOCH = 24
VALIDATE_EVERY = 10
SAVE_EVERY = 5
PREVIEW_IDS = ['0007', '0518', '0575']
''')
put(10, '''
## 5. Phục hồi trạng thái B

Checkpoint đầu vào quyết định epoch và số bước tiếp theo. Bắt đầu từ 720 bước trong ZIP lesson20.
Khi nạp ZIP lesson21, lịch validation và trạng thái chờ validation được lấy từ checkpoint đã lưu.
''')
helpers = notebook.cells[11].source.split('bundle_paths=')[0]
setup = dedent('''
PARENT_ID = __PARENT_ID__
PARENT_CONFIG = __PARENT_CONFIG__
PARENT_MARKER = __PARENT_MARKER__
PARENT_HASHES = __PARENT_HASHES__
SOURCE_EPOCH = PARENT_CONFIG['source_epoch']
SOURCE_SHA256 = PARENT_CONFIG['source_sha256']
LAMBDA_PIXEL = PARENT_CONFIG['lambda_pixel']
LAMBDA_CONTENT = PARENT_CONFIG['lambda_content']
ARM = 'B'

assert BATCH_SIZE == PARENT_CONFIG['batch_size'] == 32
assert (START_EPOCH, TARGET_EPOCH, UPDATES_PER_EPOCH, VALIDATE_EVERY, SAVE_EVERY) == (30, 833, 24, 10, 5)
config = dict(PARENT_CONFIG)
for key in ('patience', 'min_delta', 'pilot_epochs'):
    config.pop(key)
config.update(kind='srgan_long21_v1', revision_scope='continue_B30_to_19992',
              best='Track LPIPS and PSNR on internal validation', target_epoch=TARGET_EPOCH,
              updates_per_epoch=UPDATES_PER_EPOCH, validate_every=VALIDATE_EVERY,
              save_every=SAVE_EVERY, parent_B_last_sha256=PARENT_HASHES['last.pt'])


def validation_due(at_epoch):
    return at_epoch > START_EPOCH and (at_epoch % VALIDATE_EVERY == 0 or at_epoch == TARGET_EPOCH)


def expected_history_epochs(at_epoch, pending):
    prior_epochs = list(range(START_EPOCH + 1))
    last_validated = at_epoch - int(pending)
    return prior_epochs + [e for e in range(START_EPOCH + 1, last_validated + 1) if validation_due(e)]


def candidate_relpath(at_epoch):
    return Path('candidates') / f'epoch_{at_epoch:04d}_G.pt'


def atomic_torch_save(payload, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(target)


def save_candidate(generator_state, record):
    at_epoch = record['epoch']
    payload = {'kind': 'srgan_inference_G', 'epoch': at_epoch, 'updates': at_epoch * UPDATES_PER_EPOCH,
               'source_sha256': SOURCE_SHA256, 'G': cpu_tree(generator_state), 'validation': record}
    atomic_torch_save(payload, run_dir / candidate_relpath(at_epoch))


def best_records(records):
    return min(records, key=lambda r: r['LPIPS']), max(records, key=lambda r: r['PSNR_dB'])


def migrate_parent(saved):
    assert saved['kind'] == 'srgan_checkpoint' and saved['config'] == PARENT_CONFIG
    assert saved['epoch'] == START_EPOCH and saved['pending_validation'] is False
    assert [r['epoch'] for r in saved['history']] == list(range(START_EPOCH + 1))
    migrated = dict(saved)
    migrated['config'] = config
    migrated['lesson20_early'] = migrated.pop('early')
    migrated['train_history'] = [{'epoch': r['epoch'], **r['training']} for r in saved['history'][1:]]
    return migrated


def check_resume(saved):
    assert saved['kind'] == 'srgan_checkpoint' and saved['config'] == config
    at_epoch = saved['epoch']
    assert START_EPOCH <= at_epoch <= TARGET_EPOCH
    pending = saved['pending_validation']
    assert not pending or validation_due(at_epoch)
    assert [r['epoch'] for r in saved['history']] == expected_history_epochs(at_epoch, pending)
    assert [r['epoch'] for r in saved['train_history']] == list(range(1, at_epoch + 1))
    assert saved['pending_train']['optimizer_updates_total'] == at_epoch * UPDATES_PER_EPOCH
    for scheduler in ('scheduler_G', 'scheduler_D'):
        assert saved[scheduler]['last_epoch'] == at_epoch * UPDATES_PER_EPOCH
    best_lp, best_ps = best_records(saved['history'])
    assert saved['best_lpips'] == best_lp['LPIPS'] and saved['best_psnr'] == best_ps['PSNR_dB']


bundle_paths = sorted(STATE_ROOT.rglob('lesson19_bundle.json'))
assert len(bundle_paths) == 1, 'Chọn ZIP kết quả lesson20 hoặc lesson21 tại mục 1.'
bundle_root = bundle_paths[0].parent
bundle = json.loads(bundle_paths[0].read_text(encoding='utf8'))
assert bundle['kind'] == 'srgan_ablation19_input_v1' and bundle['source_sha256'] == SOURCE_SHA256
assert hashlib.sha256(manifest_bytes).hexdigest() == PARENT_CONFIG['manifest_sha256']
for name, expected_hash in bundle['files_sha256'].items():
    path = (bundle_root / name).resolve()
    assert path.is_relative_to(bundle_root.resolve()) and sha256(path) == expected_hash, name
assert bundle['files_sha256']['pixel_calibration.json'] == PARENT_CONFIG['pixel_calibration_sha256']
source_metadata = json.loads((bundle_root / 'source_metadata.json').read_text(encoding='utf8'))
expected_source_metrics = source_metadata['history_row'][0]
source_run = bundle_root / 'arms/B'
source_last = source_run / 'last.pt'
assert source_last.is_file(), 'Cần last.pt của nhánh B trong ZIP kết quả.'
marker = {'kind': 'lesson21_long_v1', 'parent_pair': PARENT_ID,
          'parent_checkpoint_sha256': PARENT_HASHES, 'target_epoch': TARGET_EPOCH}
marker_path = bundle_root / 'lesson21_long.json'
from_lesson20 = not marker_path.is_file()
if from_lesson20:
    assert json.loads((bundle_root / 'lesson20_extension.json').read_text()) == PARENT_MARKER
    for filename, expected_hash in PARENT_HASHES.items():
        assert sha256(source_run / filename) == expected_hash, filename
else:
    assert json.loads(marker_path.read_text()) == marker

saved = torch.load(source_last, map_location='cpu', weights_only=True)
if from_lesson20:
    saved = migrate_parent(saved)
check_resume(saved)

run_id = 'kaggle_srgan_long21_b32_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8]
output_dir = ROOT / 'outputs/lesson_21_srgan_long' / run_id
output_dir.mkdir(parents=True, exist_ok=False)
for name in [*bundle['files_sha256'], 'lesson19_bundle.json', 'lesson20_extension.json']:
    destination = output_dir / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bundle_root / name, destination)
run_dir = output_dir / 'arms/B'
ignore = shutil.ignore_patterns('*.pt', '*.tmp') if from_lesson20 else shutil.ignore_patterns('*.tmp')
shutil.copytree(source_run, run_dir, ignore=ignore)
if from_lesson20:
    records = dict(zip(('best_lpips.pt', 'best_psnr.pt'), best_records(saved['history'])))
    for filename, record in records.items():
        candidate = torch.load(source_run / filename, map_location='cpu', weights_only=True)
        assert candidate['epoch'] == record['epoch'] and candidate['config'] == PARENT_CONFIG
        save_candidate(candidate['G'], record)
        del candidate
    atomic_torch_save(saved, run_dir / 'last.pt')
for record in best_records(saved['history']):
    assert (run_dir / candidate_relpath(record['epoch'])).is_file()
write_json_atomic(output_dir / 'lesson21_long.json', marker)


def activate_checkpoint(saved):
    global G, D, VGG, bce, model, optimizer_G, optimizer_D, scheduler_G, scheduler_D
    global epoch, history, train_history, lesson20_early, best_lpips, best_psnr
    global pending_validation, pending_train, training_incomplete, preflight_ready
    check_resume(saved)
    G = SRResNet().to(DEVICE)
    D = SRGANDiscriminator().to(DEVICE)
    VGG = VGG54().to(DEVICE).eval().requires_grad_(False)
    bce = nn.BCEWithLogitsLoss(reduction='mean')
    G.load_state_dict(saved['G'], strict=True)
    D.load_state_dict(saved['D'], strict=True)
    optimizer_G = torch.optim.Adam(G.parameters(), lr=config['lr_G'], betas=tuple(config['betas']))
    optimizer_D = torch.optim.Adam(D.parameters(), lr=config['lr_D'], betas=tuple(config['betas']))
    scheduler_options = {'milestones': config['scheduler']['milestones'], 'gamma': config['scheduler']['gamma']}
    scheduler_G = torch.optim.lr_scheduler.MultiStepLR(optimizer_G, **scheduler_options)
    scheduler_D = torch.optim.lr_scheduler.MultiStepLR(optimizer_D, **scheduler_options)
    optimizer_G.load_state_dict(saved['optimizer_G'])
    optimizer_D.load_state_dict(saved['optimizer_D'])
    scheduler_G.load_state_dict(saved['scheduler_G'])
    scheduler_D.load_state_dict(saved['scheduler_D'])
    epoch = saved['epoch']
    history = saved['history']
    train_history = saved['train_history']
    lesson20_early = saved['lesson20_early']
    best_lpips = saved['best_lpips']
    best_psnr = saved['best_psnr']
    pending_validation = saved['pending_validation']
    pending_train = saved['pending_train']
    training_incomplete = False
    preflight_ready = False
    G.eval()
    D.eval()
    model = G
    restore_rng(saved['rng'])


activate_checkpoint(saved)
del saved
runtime = {'torch': str(torch.__version__), 'torchvision': metadata.version('torchvision'),
           'gpu': torch.cuda.get_device_name(0), 'device_count': torch.cuda.device_count(),
           'resumed_epoch': epoch, 'precision': 'FP32'}
write_json_atomic(run_dir / 'config.json', config)
write_json_atomic(run_dir / 'runtime.json', runtime)
write_json_atomic(run_dir / 'history.json', history)
print('Đã phục hồi epoch', epoch, '| bước G/D', epoch * UPDATES_PER_EPOCH,
      '| validation chờ', pending_validation, '| output', output_dir)
''').strip() + '\n'
for placeholder, value in [('__PARENT_ID__', PARENT_ID), ('__PARENT_CONFIG__', parent_config),
                           ('__PARENT_MARKER__', parent_marker), ('__PARENT_HASHES__', parent_hashes)]:
    setup = setup.replace(placeholder, repr(value))
notebook.cells[11].source = helpers + setup

put(15, '''
## 7. Kiểm tra batch 32 và phục hồi trạng thái sau preflight

Một cặp bước thử kiểm tra bộ nhớ và gradient. Sau phép thử, notebook nạp lại weights, Adam,
scheduler, BN và RNG trước khi bắt đầu huấn luyện ở mục 8.
''')
put(18, '''
## 8. Tiếp tục huấn luyện SRGAN B

Notebook lưu `last.pt` mỗi 5 epoch, trước validation và khi tạm dừng theo ngân sách.
Nếu validation bị lỗi, chạy lại mục 8 để hoàn thành validation đang chờ. Nếu lỗi giữa epoch train,
tạo lại phiên từ `last.pt` đã lưu và học tiếp từ ranh giới checkpoint.
''')

old_training = notebook.cells[19].source
epoch_code = old_training[old_training.index('def train_epoch'):old_training.index('def validate_epoch')]
epoch_code = epoch_code[:epoch_code.index("    if ARM=='B':")]
epoch_code = epoch_code.replace("assert scheduler_G.last_epoch==24*(epoch+1)",
                                'assert scheduler_G.last_epoch == UPDATES_PER_EPOCH * (epoch + 1)')
epoch_code = epoch_code.replace("assert scheduler_D.last_epoch==(24*(epoch+1) if ARM=='B' else 0)",
                                'assert scheduler_D.last_epoch == UPDATES_PER_EPOCH * (epoch + 1)')
epoch_code += dedent('''
    epoch += 1
    pending_train = {key: value / count for key, value in totals.items()}
    pending_train.update(train_seconds=time.perf_counter() - started, images=count,
                         D_steps=UPDATES_PER_EPOCH, G_steps=UPDATES_PER_EPOCH,
                         crop_trace_sha256=trace.hexdigest(), optimizer_updates_total=UPDATES_PER_EPOCH * epoch,
                         next_lr_G=optimizer_G.param_groups[0]['lr'], next_lr_D=optimizer_D.param_groups[0]['lr'])
    train_history.append({'epoch': epoch, **pending_train})
    pending_validation = validation_due(epoch)
    if pending_validation or epoch % SAVE_EVERY == 0:
        save_last()
    training_incomplete = False
''').strip('\n') + '\n\n'
# The added lines belong to train_epoch.
end = epoch_code.index('epoch += 1')
epoch_code = epoch_code[:end] + ''.join('    ' + line if line.strip() else line
                                         for line in epoch_code[end:].splitlines(keepends=True))

validation = old_training[old_training.index('def validate_epoch'):old_training.index('assert metrics_setup_ready')]
validation = validation.replace('global history,early,best_lpips,best_psnr,pending_validation',
                                'global history, best_lpips, best_psnr, pending_validation')
validation = validation[:validation.index('    if epoch==0:\n        tolerances=')] + validation[validation.index("    record={'epoch':"):]
validation = validation[:validation.index("    assert [r['epoch'] for r in history]")] + '''
    assert [r['epoch'] for r in history] == expected_history_epochs(epoch, pending=True)
    next_history = history + [record]
    next_lpips = min(best_lpips, means['LPIPS'])
    next_psnr = max(best_psnr, means['PSNR_dB'])
    write_json_atomic(val_dir / 'summary.json', record)
    if next_lpips < best_lpips or next_psnr > best_psnr:
        save_candidate(G.state_dict(), record)
    save_last(next_history, next_lpips, next_psnr, pending=False)
    history = next_history
    best_lpips = next_lpips
    best_psnr = next_psnr
    pending_validation = False
    write_json_atomic(run_dir / 'history.json', history)
    print('Epoch', epoch, '| bước G/D', epoch * UPDATES_PER_EPOCH, '|', means, flush=True)


'''
checkpoint_code = dedent('''
def save_last(records=None, lpips=None, psnr=None, pending=None):
    state = {'kind': 'srgan_checkpoint', 'config': config, 'runtime': runtime,
             'G': G.state_dict(), 'D': D.state_dict(),
             'optimizer_G': optimizer_G.state_dict(), 'optimizer_D': optimizer_D.state_dict(),
             'scheduler_G': scheduler_G.state_dict(), 'scheduler_D': scheduler_D.state_dict(),
             'epoch': epoch, 'history': history if records is None else records,
             'train_history': train_history, 'lesson20_early': lesson20_early,
             'best_lpips': best_lpips if lpips is None else lpips,
             'best_psnr': best_psnr if psnr is None else psnr,
             'pending_validation': pending_validation if pending is None else pending,
             'pending_train': pending_train, 'rng': rng_state()}
    check_resume(state)
    atomic_torch_save(cpu_tree(state), run_dir / 'last.pt')


''').lstrip()
driver = dedent('''
def run_session():
    assert metrics_setup_ready and inference_setup_ready and preflight_ready
    assert not training_incomplete, 'Phục hồi last.pt trước khi chạy tiếp.'
    deadline = session_started + SESSION_BUDGET_HOURS * 3600 - EXPORT_RESERVE_MINUTES * 60
    while pending_validation or epoch < TARGET_EPOCH:
        if pending_validation:
            estimated_seconds = max(105, history[-1]['validation_seconds'])
        else:
            estimated_seconds = max(90, pending_train['train_seconds'])
        if time.monotonic() + estimated_seconds >= deadline:
            save_last()
            print('Đã lưu epoch', epoch, '| validation chờ', pending_validation, '| xuất ZIP ở mục 10.')
            return
        if pending_validation:
            validate_epoch()
        else:
            train_epoch()
    print('Đã đến mốc', epoch * UPDATES_PER_EPOCH, 'bước. Xem mục 9 và xuất ZIP ở mục 10.')


run_session()
''').lstrip()
notebook.cells[19].source = checkpoint_code + epoch_code + validation + driver

put(20, '''
## 9. Xem validation và checkpoint có chỉ số tốt nhất

Đặt `VIEW_EPOCH` bằng một epoch đã validation hoặc để `None` để xem lần gần nhất.
`VIEW_IMAGE_ID` nhận 0007, 0518 hoặc 0575.
''')
put(21, '''
VIEW_EPOCH = None
VIEW_IMAGE_ID = '0518'
assert VIEW_IMAGE_ID in PREVIEW_IDS
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for axis, metric in zip(axes, ['PSNR_dB', 'SSIM', 'LPIPS']):
    axis.plot([r['epoch'] * UPDATES_PER_EPOCH for r in history], [r[metric] for r in history],
              marker='.', label='SRGAN B')
    axis.axhline(expected_source_metrics[metric], ls=':', label='SRResNet best792')
    axis.axhline(baseline_mean[metric], ls='--', label='Bicubic')
    axis.set(xlabel='G updates', ylabel=metric)
    axis.legend(fontsize=8)
fig.tight_layout()
fig.savefig(output_dir / 'validation_curves.png', dpi=150)
plt.show()
lpips_record, psnr_record = best_records(history)
print('Best LPIPS', lpips_record['LPIPS'], '| epoch', lpips_record['epoch'])
print('Best PSNR', psnr_record['PSNR_dB'], '| epoch', psnr_record['epoch'])
record = history[-1] if VIEW_EPOCH is None else next((r for r in history if r['epoch'] == VIEW_EPOCH), None)
assert record is not None, 'Chọn một epoch đã validation.'
from IPython.display import display
display(Image.open(run_dir / record['validation_dir'] / f'comparison_{VIEW_IMAGE_ID}.png'))
''')
put(22, '''
## 10. Xuất ZIP và tiếp tục ở phiên sau

Tải ZIP chứa `last.pt` và `selection.json`. Phiên sau gắn ZIP này cùng DIV2K và chạy lại từ mục 1.
`selection.json` ghi mốc đã lưu và vị trí các checkpoint G có LPIPS/PSNR tốt nhất.
Nếu vừa gặp lỗi khi train, ZIP dựa trên checkpoint đã lưu gần nhất.
''')
put(23, '''
last = torch.load(run_dir / 'last.pt', map_location='cpu', weights_only=True)
check_resume(last)
lpips_record, psnr_record = best_records(last['history'])
selection = {'epoch': last['epoch'], 'updates': last['epoch'] * UPDATES_PER_EPOCH,
             'pending_validation': last['pending_validation'], 'target_epoch': TARGET_EPOCH}
for role, record in [('best_lpips', lpips_record), ('best_psnr', psnr_record)]:
    candidate = run_dir / candidate_relpath(record['epoch'])
    assert candidate.is_file()
    selection[role] = {'path': candidate.relative_to(output_dir).as_posix(), 'validation': record}
write_json_atomic(output_dir / 'selection.json', selection)
write_json_atomic(run_dir / 'history.json', last['history'])
write_json_atomic(run_dir / 'train_history.json', last['train_history'])
del last
archive = Path('/kaggle/working') / f'srgan_result_long21_{run_id}_e{selection["epoch"]:04d}.zip'
temporary = archive.with_suffix('.zip.tmp')
with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as bundle_zip:
    for path in sorted(output_dir.rglob('*')):
        if path.is_file() and not path.name.endswith('.tmp'):
            bundle_zip.write(path, Path(run_id) / path.relative_to(output_dir))
with zipfile.ZipFile(temporary) as bundle_zip:
    assert bundle_zip.testzip() is None
temporary.replace(archive)
from IPython.display import FileLink, display
print('Đã lưu epoch', selection['epoch'], '| bước G/D', selection['updates'], '| ZIP', archive)
display(FileLink(str(archive)))
''')
put(24, '''
## 11. Nguồn tham chiếu và phạm vi đánh giá

Ledig và cộng sự huấn luyện GAN 200.000 bước. Phụ lục A.2 dùng 20.000 bước là mốc hình minh họa đầu tiên.
[SRGAN, mục 3.2 và phụ lục A.2](https://arxiv.org/html/1609.04802v5)

Lesson21 tiếp tục nhánh B của lesson20, gồm G có BN, pixel L1 54.198932140226525, VGG conv5_4 L1,
GAN 0.005, batch 32 và Adam. Scheduler đã lưu có milestone đầu ở 50.000 bước, nên LR hiện tại
giữ ở 1e-4 đến mốc kiểm tra. Phiên bản tham chiếu của cấu hình loss là commit BasicSR 8d56e3a.
[BasicSR Modified SRGAN x4](https://github.com/XPixelGroup/BasicSR/blob/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a/options/train/SRResNet_SRGAN/train_MSRGAN_x4.yml)

Đọc đường LPIPS cùng PSNR, SSIM và ảnh ở từng lần validation. Các checkpoint ứng viên chỉ dùng 50 ảnh
nội bộ để chọn. Tập 100 ảnh được dùng ở đánh giá cuối sau khi đã chọn checkpoint.
''')
for index, cell in enumerate(notebook.cells):
    if cell.cell_type == 'code':
        ast.parse(cell.source, filename=f'lesson21-cell{index}')
nbformat.validate(notebook)
nbformat.write(notebook, TARGET)
print('Created', TARGET)
