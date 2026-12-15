"""Audit the supplied lesson21 ZIP and saved tensors without model execution."""

import csv
import hashlib
import json
import math
import shutil
import statistics
import sys
import zipfile
import zlib
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r'F:\Downloads\srgan_result_long21_kaggle_srgan_long21_b32_20261108T125543Z_d72d5625_e0460.zip')
END_EPOCH = int(ARCHIVE.stem.rsplit('_e', 1)[1])
DESTINATION = ROOT / 'outputs/lesson_21_srgan_long'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


with zipfile.ZipFile(ARCHIVE) as archive:
    members = archive.infolist()
    roots = {PurePosixPath(member.filename).parts[0] for member in members}
    assert len(roots) == 1 and len({member.filename for member in members}) == len(members)
    for member in members:
        target = (DESTINATION / member.filename).resolve()
        assert target.is_relative_to(DESTINATION.resolve())
        assert (member.external_attr >> 16) & 0o170000 != 0o120000
        if member.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                crc = 0
                with target.open('rb') as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b''):
                        crc = zlib.crc32(block, crc)
                assert target.stat().st_size == member.file_size and crc & 0xffffffff == member.CRC
            else:
                temporary = target.with_suffix(target.suffix + '.extracting')
                with archive.open(member) as source, temporary.open('wb') as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)
                temporary.replace(target)

run = DESTINATION / roots.pop()
arm = run / 'arms/B'
bundle = read(run / 'lesson19_bundle.json')
for name, checksum in bundle['files_sha256'].items():
    path = (run / name).resolve()
    assert path.is_relative_to(run.resolve()) and sha(path) == checksum

marker = read(run / 'lesson21_long.json')
parent = ROOT / 'outputs/lesson_20_srgan_ablation_extension' / marker['parent_pair'] / 'arms/B'
for name, checksum in marker['parent_checkpoint_sha256'].items():
    assert sha(parent / name) == checksum
config = read(arm / 'config.json')
expected_config = read(parent / 'config.json')
for name in ('patience', 'min_delta', 'pilot_epochs'):
    del expected_config[name]
expected_config.update(kind='srgan_long21_v1', revision_scope='continue_B30_to_19992',
                       best='Track LPIPS and PSNR on internal validation', target_epoch=833,
                       updates_per_epoch=24, validate_every=10, save_every=5,
                       parent_B_last_sha256=marker['parent_checkpoint_sha256']['last.pt'])
assert config == expected_config

selection = read(run / 'selection.json')
history = read(arm / 'history.json')
training = read(arm / 'train_history.json')
end_updates = END_EPOCH * 24
assert selection['epoch'] == END_EPOCH and selection['updates'] == end_updates
assert selection['target_epoch'] == 833 and not selection['pending_validation']
assert [r['epoch'] for r in training] == list(range(1, END_EPOCH + 1))
expected_epochs = list(range(31)) + list(range(40, END_EPOCH + 1, 10))
if END_EPOCH == 833:
    expected_epochs.append(833)
assert [r['epoch'] for r in history] == expected_epochs
assert history[:31] == read(parent / 'history.json')
runtime = read(arm / 'runtime.json')
session_start = runtime['resumed_epoch']
if session_start == 460:
    prior_run = DESTINATION / 'kaggle_srgan_long21_b32_20261108T125543Z_d72d5625'
    prior_arm = prior_run / 'arms/B'
    prior_history = read(prior_arm / 'history.json')
    assert history[:len(prior_history)] == prior_history
    assert training[:session_start] == read(prior_arm / 'train_history.json')
    candidate_rel = read(prior_run / 'selection.json')['best_lpips']['path']
    assert sha(run / candidate_rel) == sha(prior_run / candidate_rel)
for row in training:
    assert row['images'] == 750 and row['D_steps'] == row['G_steps'] == 24
    assert row['optimizer_updates_total'] == row['epoch'] * 24
    assert row['next_lr_G'] == row['next_lr_D'] == 0.0001
    assert all(math.isfinite(v) for k, v in row.items() if k != 'crop_trace_sha256')

ids = read(run / 'div2k_750_50_seed42.json')['val_ids']
assert len(set(ids)) == 50
metrics = ('PSNR_dB', 'SSIM', 'LPIPS', 'clamp_mse')
rows_by_epoch = {}
for row in history:
    folder = arm / row['validation_dir']
    assert read(folder / 'summary.json') == row
    with (folder / 'per_image.csv').open(encoding='utf8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert [r['image_id'] for r in rows] == ids
    rows_by_epoch[row['epoch']] = [{key: float(r[key]) for key in metrics} for r in rows]
    for key in metrics:
        assert math.isclose(statistics.mean(r[key] for r in rows_by_epoch[row['epoch']]), row[key],
                            rel_tol=1e-12, abs_tol=1e-12)
    if row['epoch']:
        assert training[row['epoch'] - 1] == {'epoch': row['epoch'], **row['training']}

best_lpips = min(history, key=lambda r: r['LPIPS'])
best_psnr = max(history, key=lambda r: r['PSNR_dB'])
assert selection['best_lpips']['validation'] == best_lpips
assert selection['best_psnr']['validation'] == best_psnr
print('Archive, config, all CSV means and selection verified. Reading saved tensors on CPU.', flush=True)

import torch
torch.set_num_threads(4)
last = torch.load(arm / 'last.pt', map_location='cpu', weights_only=True)
assert last['kind'] == 'srgan_checkpoint' and last['config'] == config
assert last['epoch'] == selection['epoch'] and not last['pending_validation']
assert last['history'] == history and last['train_history'] == training and last['pending_train'] == history[-1]['training']
assert last['best_lpips'] == best_lpips['LPIPS'] and last['best_psnr'] == best_psnr['PSNR_dB']
for key in ('G', 'D'):
    assert all(torch.isfinite(t).all().item() for t in last[key].values())
    optimizer = last['optimizer_' + key]
    assert optimizer['state'] and last['scheduler_' + key]['last_epoch'] == end_updates
    for state in optimizer['state'].values():
        assert int(state['step'].item()) == end_updates
        assert all(torch.isfinite(t).all().item() for t in state.values() if torch.is_tensor(t))

initial = torch.load(parent / 'last.pt', map_location='cpu', weights_only=True)
for key, expected in [('G', (END_EPOCH - 30) * 24), ('D', (END_EPOCH - 30) * 24 * 3)]:
    deltas = {int(t.item()) - int(initial[key][name].item()) for name, t in last[key].items()
              if name.endswith('num_batches_tracked')}
    assert deltas == {expected}, (key, deltas)
assert isinstance(last['rng']['cpu'], torch.Tensor) and last['rng']['cpu'].numel() > 0
del initial

for role in ('best_lpips', 'best_psnr'):
    record = selection[role]['validation']
    path = (run / selection[role]['path']).resolve()
    assert path.is_relative_to(arm.resolve())
    candidate = torch.load(path, map_location='cpu', weights_only=True)
    assert candidate['kind'] == 'srgan_inference_G' and candidate['epoch'] == record['epoch']
    assert candidate['updates'] == record['epoch'] * 24 and candidate['validation'] == record
    assert candidate['G'].keys() == last['G'].keys()
    for name, tensor in candidate['G'].items():
        assert tensor.shape == last['G'][name].shape and tensor.dtype == last['G'][name].dtype
        assert torch.isfinite(tensor).all().item()
    if role == 'best_psnr':
        parent_best = torch.load(parent / 'best_psnr.pt', map_location='cpu', weights_only=True)
        assert all(torch.equal(t, parent_best['G'][k]) for k, t in candidate['G'].items())
        del parent_best
    del candidate

with (run / 'bicubic_baseline/per_image.csv').open(encoding='utf8', newline='') as stream:
    bicubic = list(csv.DictReader(stream))
assert [r['image_id'] for r in bicubic] == ids
comparison_epochs = sorted({0, 30, 260, 460, END_EPOCH, best_lpips['epoch']})
reference_rows = {str(k): rows_by_epoch[k] for k in comparison_epochs}
reference_rows['bicubic'] = [{k: float(row[k]) for k in metrics[:3]} for row in bicubic]


def improvements(candidate_epoch, reference):
    return {k: sum((a[k] < b[k] if k == 'LPIPS' else a[k] > b[k])
                   for a, b in zip(rows_by_epoch[candidate_epoch], reference_rows[reference]))
            for k in metrics[:3]}


new_training = training[session_start:]
new_validation = [r for r in history if r['epoch'] > session_start]
train_median = statistics.median(r['train_seconds'] for r in new_training)
val_median = statistics.median(r['validation_seconds'] for r in new_validation)
remaining_epochs = 833 - END_EPOCH
remaining_validations = sum(e % 10 == 0 or e == 833 for e in range(END_EPOCH + 1, 834))
report = {
    'archive': str(ARCHIVE), 'archive_bytes': ARCHIVE.stat().st_size, 'entries': len(members),
    'run_dir': str(run), 'runtime': runtime, 'integrity_and_cpu_state_pass': True,
    'selection': selection, 'validation_count': len(history), 'new_validation_count': len(new_validation),
    'selected_metrics': {str(r['epoch']): {k: r[k] for k in metrics} for r in history
                         if r['epoch'] in comparison_epochs},
    'bicubic': {k: statistics.mean(r[k] for r in reference_rows['bicubic']) for k in metrics[:3]},
    'paired_improvements_260': {ref: improvements(260, ref) for ref in reference_rows if ref != '260'},
    f'paired_improvements_{END_EPOCH}': {ref: improvements(END_EPOCH, ref) for ref in reference_rows
                                        if ref != str(END_EPOCH)},
    'tail': [{k: r[k] for k in ('epoch', *metrics[:3])} for r in history[-10:]],
    'new_training_seconds': sum(r['train_seconds'] for r in new_training),
    'new_validation_seconds': sum(r['validation_seconds'] for r in new_validation),
    'train_median_seconds': train_median, 'validation_median_seconds': val_median,
    'remaining_updates': remaining_epochs * 24, 'remaining_validation_count': remaining_validations,
    'estimated_remaining_train_and_validation_hours': (remaining_epochs * train_median + remaining_validations * val_median) / 3600,
    'model_forward_backward': 0, 'optimizer_updates': 0,
}
out = ROOT / f'outputs/code_audit/lesson21_e{END_EPOCH:04d}_result_audit.json'
out.write_text(json.dumps(report, indent=2), encoding='utf8')
print(json.dumps({k: v for k, v in report.items() if k != 'selection'}, indent=2), flush=True)
