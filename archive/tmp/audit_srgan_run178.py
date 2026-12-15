import csv,hashlib,io,json,math,shutil,zipfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
archive=Path(r'F:\Downloads\srgan_result_epoch_178_kaggle_srgan_bnfix_b32_20261030T100437Z_c9e07b38.zip')
base=ROOT/'outputs/lesson_16_srgan_bnfix'
base.mkdir(parents=True,exist_ok=True)
resolved=base.resolve()
print('Checking/extracting ZIP with CRC on every member...',flush=True)
with zipfile.ZipFile(archive) as z:
    roots={Path(n).parts[0] for n in z.namelist()}
    assert len(roots)==1
    for member in z.infolist():
        dest=(base/member.filename).resolve()
        assert dest.is_relative_to(resolved)
        assert (member.external_attr>>16)&0o170000!=0o120000
        if member.is_dir():dest.mkdir(parents=True,exist_ok=True);continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            # Preserve existing files. Validate identical CRC before reuse.
            import zlib
            crc=0
            with dest.open('rb') as f:
                for chunk in iter(lambda:f.read(1024*1024),b''):crc=zlib.crc32(chunk,crc)
            assert dest.stat().st_size==member.file_size and crc&0xffffffff==member.CRC,dest
            continue
        tmp=dest.with_name(dest.name+'.extracting')
        with z.open(member) as src,tmp.open('wb') as out:shutil.copyfileobj(src,out,1024*1024)
        tmp.replace(dest)
run=base/next(iter(roots))
history=json.loads((run/'history.json').read_text(encoding='utf-8'))
config=json.loads((run/'config.json').read_text(encoding='utf-8'))
assert [r['epoch'] for r in history]==list(range(179))
ids=json.loads((run/'div2k_750_50_seed42.json').read_text(encoding='utf-8'))['val_ids']
by_epoch={}
for record in history:
    folder=run/record['validation_dir']
    with (folder/'per_image.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    assert [r['image_id'] for r in rows]==ids
    for key in ['PSNR_dB','SSIM','LPIPS','clamp_mse']:
        assert np.isclose(np.mean([float(r[key]) for r in rows]),record[key],atol=1e-12,rtol=1e-12),(record['epoch'],key)
    by_epoch[record['epoch']]={r['image_id']:{k:float(r[k]) for k in ['PSNR_dB','SSIM','LPIPS','clamp_mse']} for r in rows}
    if record['epoch']:
        assert record['training']['images']==750
        assert record['training']['D_steps']==record['training']['G_steps']==24
        assert all(math.isfinite(float(v)) for v in record['training'].values())
initial,best,last=history[0],min(history,key=lambda r:r['LPIPS']),history[-1]
anchor=None;bad=0;first_stop=None;resets=[]
for r in history:
    if anchor is None or r['LPIPS']<anchor-config['min_delta']:
        anchor=r['LPIPS'];bad=0;resets.append(r['epoch'])
    else:bad+=1
    if bad>=config['patience'] and first_stop is None:first_stop=r['epoch']
assert first_stop is None or first_stop==history[-1]['epoch']
def per_image_change(epoch):
    return {metric:{'improved':sum((by_epoch[epoch][i][metric]<by_epoch[0][i][metric] if metric=='LPIPS' else by_epoch[epoch][i][metric]>by_epoch[0][i][metric]) for i in ids),
        'worsened':sum((by_epoch[epoch][i][metric]>by_epoch[0][i][metric] if metric=='LPIPS' else by_epoch[epoch][i][metric]<by_epoch[0][i][metric]) for i in ids)} for metric in ['PSNR_dB','SSIM','LPIPS']}
def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()
source_hash=sha(run/'source_srresnet.pt')
assert source_hash==config['source_sha256']
checks=[json.loads(p.read_text(encoding='utf-8')) for p in (run/'inference_checks').glob('*.json')]
report={'archive':str(archive),'run_dir':str(run),'zip_members_crc':'PASS (all extracted/read)',
    'history_contiguous':'0..178','validation_per_epoch':'50 exact manifest IDs; CSV means match every history row',
    'source_hash_matches_config':True,'source_sha256':source_hash,
    'best_lpips_epoch':best['epoch'],'best_psnr_epoch':max(history,key=lambda r:r['PSNR_dB'])['epoch'],
    'early_stop':{'first_stop':first_stop,'last_significant_improvement':resets[-1],'bad_epochs':bad,'anchor':anchor},
    'selected_epochs':{str(i):history[i] for i in sorted(set([0,1,10,25,50,100,150,178,best['epoch'],min(history,key=lambda r:r['PSNR_dB'])['epoch']]))},
    'best_metrics':best,'last_metrics':last,'initial_metrics':initial,
    'config':config,'runtime':json.loads((run/'runtime.json').read_text()),
    'best_vs_initial_per_image':per_image_change(best['epoch']),
    'last_vs_initial_per_image':per_image_change(178),
    'all_epoch_sr_fallbacks':sum(r['sr_oom_fallbacks'] for r in history),
    'all_epoch_lpips_fallbacks':sum(r['lpips_cpu_fallbacks'] for r in history),
    'max_tiling_error':max((r['max_abs_error'] for r in checks),default=None),
    'inference_check_count':len(checks),
    'lpips_backend_checks':json.loads((run/'lpips_backend_check.json').read_text(encoding='utf-8')),
    'model_forward_or_training_executed':False}
out=ROOT/'outputs/code_audit/srgan_run178_audit.json'
out.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k not in ['selected_epochs','lpips_backend_checks']},indent=2),flush=True)
print('REPORT',out,flush=True)
