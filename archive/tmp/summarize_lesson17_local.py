"""Summarize observed local pilot artifacts; does not run a model."""
import csv,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
state=json.loads((ROOT/'outputs/code_audit/lesson17_local_execution_status.json').read_text())
run=Path(state['run_dir']);history=json.loads((run/'history.json').read_text())
control=json.loads((run/'control_history.json').read_text())
config=json.loads((run/'config.json').read_text())
runtime=json.loads((run/'runtime.json').read_text())
assert [r['epoch'] for r in history]==list(range(len(history)))
def read_csv(path):
    with path.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
ids=json.loads((run/'div2k_750_50_seed42.json').read_text())['val_ids']
def verified_rows(record,base):
    rows=read_csv(base/record['validation_dir']/'per_image.csv')
    assert [r['image_id'] for r in rows]==ids
    for key in ['PSNR_dB','SSIM','LPIPS','clamp_mse']:
        assert math.isclose(sum(float(r[key]) for r in rows)/len(rows),record[key],abs_tol=1e-11,rel_tol=1e-11)
    return {r['image_id']:r for r in rows}
b_rows={r['epoch']:verified_rows(r,run) for r in history}
a_rows={r['epoch']:verified_rows(r,run/'control') for r in control}
def change(new,old):
    return {k:{'better':sum((float(new[i][k])<float(old[i][k]) if k=='LPIPS' else float(new[i][k])>float(old[i][k])) for i in ids),
        'worse':sum((float(new[i][k])>float(old[i][k]) if k=='LPIPS' else float(new[i][k])<float(old[i][k])) for i in ids)} for k in ['PSNR_dB','SSIM','LPIPS']}
paired=[]
for b in history:
    a=control[b['epoch']]
    paired.append({'epoch':b['epoch'],'A':{k:a[k] for k in ['PSNR_dB','SSIM','LPIPS']},
        'B':{k:b[k] for k in ['PSNR_dB','SSIM','LPIPS']},
        'B_minus_A':{k:b[k]-a[k] for k in ['PSNR_dB','SSIM','LPIPS']}})
last=history[-1];best_lp=min(history,key=lambda r:r['LPIPS']);best_ps=max(history,key=lambda r:r['PSNR_dB'])
report={'execution_status':state['status'],'run_dir':str(run),'config':config,'runtime':runtime,
    'epoch0_checks':json.loads((run/'control_epoch0_check.json').read_text()),
    'pixel_calibration':json.loads((run/'pixel_calibration.json').read_text()),
    'epochs_complete':[r['epoch'] for r in history],'paired_metrics':paired,
    'best_lpips_epoch':best_lp['epoch'],'best_psnr_epoch':best_ps['epoch'],
    'last_vs_control_same_epoch_per_image':change(b_rows[last['epoch']],a_rows[last['epoch']]),
    'last_vs_initial_per_image':change(b_rows[last['epoch']],b_rows[0]),
    'last_comparison_png':str(run/last['validation_dir']/'comparison.png'),
    'optimizer_updates_expected_each':sum((r.get('training') or {}).get('G_steps',0) for r in history),
    'all_validation_csv_means':'PASS',
    'limitations':'Pilot5, historical control ran T4/PyTorch2.11 versus local RTX2050/PyTorch2.9. Epoch0 parity checked, but training not bitwise identical; no convergence/generalization conclusion.'}
out=ROOT/'outputs/code_audit/lesson17_local_results.json';out.write_text(json.dumps(report,indent=2),encoding='utf8')
lines=['# Kết quả pilot pixel anchor local — 31/10/2026','',
    f"Trạng thái thực thi: **{state['status']}**. Batch32, FP32, tối đa5epoch. Lambda pixel đo từ3training batches32: **{config['lambda_pixel']:.6g}**, sau đó cố định.",
    '', '| Epoch | A PSNR | B PSNR | A SSIM | B SSIM | A LPIPS | B LPIPS |',
    '|---:|---:|---:|---:|---:|---:|---:|']
for r in paired:
    a,b=r['A'],r['B'];lines.append(f"|{r['epoch']}|{a['PSNR_dB']:.4f}|{b['PSNR_dB']:.4f}|{a['SSIM']:.5f}|{b['SSIM']:.5f}|{a['LPIPS']:.5f}|{b['LPIPS']:.5f}|")
lines+=['','A: loss VGG+GAN của run16 đã có. B: cùng trạng thái khởi đầu, thêm pixel L1. Không nối weights148/178.',
    '',f"BestLPIPS của B: epoch{best_lp['epoch']}; bestPSNR: epoch{best_ps['epoch']}. Kết quả last là epoch{last['epoch']}.",
    '', '## Giới hạn', '',report['limitations'],'',
    'Phải xét cả ảnh/artifact, fidelity và LPIPS; không quyết định train dài chỉ vì một chỉ số tốt hơn. Không dùng100ảnh final evaluation.',
    '',f"Run: `{run}`",'',f"![So sánh nguồn/B/HR]({report['last_comparison_png']})"]
(out.with_suffix('.md')).write_text('\n'.join(lines)+'\n',encoding='utf8')
print(json.dumps({k:report[k] for k in ['execution_status','epochs_complete','paired_metrics','best_lpips_epoch','best_psnr_epoch','last_vs_control_same_epoch_per_image','last_vs_initial_per_image']},indent=2),flush=True)
print('REPORT',out,flush=True)
