"""Inspect the supplied lesson18 archive; no model execution or weight changes."""
import csv
import hashlib
import json
import math
import shutil
import zipfile
import zlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
archive = ROOT / 'outputs/kaggle_transfer/srgan_result_epoch_101_kaggle_srgan_basicsr_best_b32_20261031T170354Z_7348d6aa.zip'
base = ROOT / 'outputs/lesson_18_srgan_basicsr_best'
base.mkdir(parents=True, exist_ok=True)
print('Checking ZIP paths and extracting with CRC validation...', flush=True)
with zipfile.ZipFile(archive) as z:
    roots = {Path(n).parts[0] for n in z.namelist()}
    assert len(roots) == 1
    members = len(z.infolist())
    for member in z.infolist():
        dest = (base / member.filename).resolve()
        assert dest.is_relative_to(base.resolve())
        assert (member.external_attr >> 16) & 0o170000 != 0o120000
        if member.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            crc = 0
            with dest.open('rb') as f:
                for b in iter(lambda: f.read(1024*1024), b''):
                    crc = zlib.crc32(b, crc)
            assert dest.stat().st_size == member.file_size and crc & 0xffffffff == member.CRC
        else:
            tmp = dest.with_name(dest.name + '.extracting')
            with z.open(member) as src, tmp.open('wb') as out:
                shutil.copyfileobj(src, out, 1024*1024)
            tmp.replace(dest)
run = base / next(iter(roots))
read = lambda p: json.loads(p.read_text(encoding='utf8'))
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
config = read(run / 'config.json')
history = read(run / 'history.json')
split = read(run / 'div2k_750_50_seed42.json')
ids = split['val_ids']
assert [r['epoch'] for r in history] == list(range(102))
assert len(ids) == 50 and len(split['train_ids']) == 750 and set(ids).isdisjoint(split['train_ids'])
assert config['kind'] == 'srgan_basicsr_loss_best_v4'
assert config['source_epoch'] == 792
assert config['source_sha256'] == sha(run / 'source_srresnet.pt') == '6cf2b7b67509ae730aa975e3b6e91701b0724e94e5b451072ed77a189b292219'
assert config['manifest_sha256'] == sha(run / 'div2k_750_50_seed42.json')
assert (config['lambda_pixel'], config['lambda_content'], config['lambda_adv']) == (.01, 1., .005)
assert config['betas'] == [.9, .99] and config['batch_size'] == 32
assert config['D_reduction'] == 'sum_real_fake_means' and '[:35]' in config['vgg']
bundle = read(run / 'lesson18_bundle.json')
for name, expected in bundle['files_sha256'].items():
    p = (run / name).resolve()
    assert p.is_relative_to(run.resolve()) and sha(p) == expected
gate = read(run / 'source_epoch0_check.json')
assert gate['passed'] and gate['images'] == 50
by_epoch = {}
for record in history:
    with (run / record['validation_dir'] / 'per_image.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert [r['image_id'] for r in rows] == ids
    for key in ['PSNR_dB', 'SSIM', 'LPIPS', 'clamp_mse']:
        assert np.isclose(np.mean([float(r[key]) for r in rows]), record[key], atol=1e-12, rtol=1e-12)
    by_epoch[record['epoch']] = {r['image_id']: {k: float(r[k]) for k in ['PSNR_dB','SSIM','LPIPS','clamp_mse']} for r in rows}
    if record['epoch']:
        t = record['training']
        assert t['images'] == 750 and t['G_steps'] == t['D_steps'] == 24
        assert t['optimizer_updates_total'] == record['epoch'] * 24
        assert t['next_lr_G'] == t['next_lr_D'] == .0001
        assert all(math.isfinite(float(v)) for v in t.values())
        assert math.isclose(t['loss_G'], t['weighted_pixel'] + t['weighted_content'] + t['weighted_adv'], rel_tol=1e-5, abs_tol=1e-6)
        assert math.isclose(t['loss_D'], t['loss_D_real'] + t['loss_D_fake'], rel_tol=1e-6, abs_tol=1e-7)
initial = history[0]
best = min(history, key=lambda r: r['LPIPS'])
last = history[-1]
anchor = None; bad = 0; first_stop = None; resets = []
for r in history:
    if anchor is None or r['LPIPS'] < anchor-config['min_delta']:
        anchor = r['LPIPS']; bad = 0; resets.append(r['epoch'])
    else:
        bad += 1
    if bad >= config['patience'] and first_stop is None:
        first_stop = r['epoch']
assert best['epoch'] == 71 and first_stop == 101
with (run / 'bicubic_baseline/per_image.csv').open(encoding='utf8', newline='') as f:
    baseline = list(csv.DictReader(f))
assert [r['image_id'] for r in baseline] == ids
bc = {r['image_id']: {k: float(r[k]) for k in ['PSNR_dB','SSIM','LPIPS']} for r in baseline}
def compare(epoch, reference):
    return {key: {'improved': sum((by_epoch[epoch][i][key] < reference[i][key] if key=='LPIPS' else by_epoch[epoch][i][key] > reference[i][key]) for i in ids),
                  'worsened': sum((by_epoch[epoch][i][key] > reference[i][key] if key=='LPIPS' else by_epoch[epoch][i][key] < reference[i][key]) for i in ids)}
            for key in ['PSNR_dB','SSIM','LPIPS']}
ranked = sorted(ids, key=lambda i: by_epoch[71][i]['PSNR_dB']-by_epoch[0][i]['PSNR_dB'])
chosen = list(dict.fromkeys([ids[0], ranked[0], ranked[-1], min(ids, key=lambda i: by_epoch[71][i]['LPIPS']-by_epoch[0][i]['LPIPS'])]))
checks = [read(p) for p in (run/'inference_checks').glob('*.json')]
selected = sorted({0, 1, 5, 10, 18, 25, 50, 71, 100, 101, min(history, key=lambda r:r['PSNR_dB'])['epoch']})
report = {'archive': str(archive), 'archive_bytes': archive.stat().st_size, 'zip_members': members, 'CRC_paths_and_bundle_hashes_pass': True,
          'run_dir': str(run), 'history_and_CSV_all_102_epochs_pass': True,
          'config': config, 'runtime': read(run/'runtime.json'), 'source_epoch0_check': gate,
          'initial': initial, 'best': best, 'last': last,
          'bicubic': {k: float(np.mean([v[k] for v in bc.values()])) for k in ['PSNR_dB','SSIM','LPIPS']},
          'best_psnr_epoch': max(history,key=lambda r:r['PSNR_dB'])['epoch'],
          'early_stop': {'first_stop':first_stop,'last_significant_improvement':resets[-1],'bad_epochs':bad,'anchor':anchor},
          'best_vs_source': compare(71,by_epoch[0]), 'best_vs_bicubic': compare(71,bc), 'last_vs_source': compare(101,by_epoch[0]),
          'best_lpips_relative_improvement': (initial['LPIPS']-best['LPIPS'])/initial['LPIPS'],
          'mean_clamp_mse_ratio_best_vs_source': best['clamp_mse']/initial['clamp_mse'],
          'selected_epochs': {str(e):history[e] for e in selected},
          'inference_checks': {'count': len(checks), 'max_abs_error':max(r['max_abs_error'] for r in checks),
                               'SR_fallbacks':sum(r['sr_oom_fallbacks'] for r in history), 'LPIPS_fallbacks':sum(r['lpips_cpu_fallbacks'] for r in history)},
          'representative_ids_for_visuals': chosen,
          'representative_image_metrics': {i: {'source':by_epoch[0][i],'best71':by_epoch[71][i],'last101':by_epoch[101][i]} for i in chosen},
          'model_executed':False, 'optimizer_updates':0}
out = ROOT/'outputs/code_audit/srgan_run101_audit.json'
out.write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps({k:v for k,v in report.items() if k not in ['config','selected_epochs','representative_image_metrics']},indent=2),flush=True)
print('REPORT',out,flush=True)
