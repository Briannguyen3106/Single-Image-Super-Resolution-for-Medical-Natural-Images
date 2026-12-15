"""Read/extract the user's paired result; no model execution or training."""
import csv,hashlib,json,math,shutil,zipfile,zlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
archive=Path(r'F:\Downloads\srgan_result_ablation20_kaggle_srgan_ablation20_b32_20261106T070018Z_74d34bb4.zip')
base=ROOT/'outputs/lesson_20_srgan_ablation_extension';base.mkdir(parents=True,exist_ok=True)
print('Checking paths and extracting with CRC validation...',flush=True)
with zipfile.ZipFile(archive) as z:
    roots={Path(n).parts[0] for n in z.namelist()};assert len(roots)==1
    members=len(z.infolist())
    for item in z.infolist():
        p=(base/item.filename).resolve()
        assert p.is_relative_to(base.resolve()) and (item.external_attr>>16)&0o170000!=0o120000
        if item.is_dir():p.mkdir(parents=True,exist_ok=True);continue
        p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists():
            crc=0
            with p.open('rb') as f:
                for b in iter(lambda:f.read(1024*1024),b''):crc=zlib.crc32(b,crc)
            assert p.stat().st_size==item.file_size and crc&0xffffffff==item.CRC
        else:
            tmp=p.with_name(p.name+'.extracting')
            with z.open(item) as inp,tmp.open('wb') as out:shutil.copyfileobj(inp,out,1024*1024)
            tmp.replace(p)
run=base/next(iter(roots))
read=lambda p:json.loads(p.read_text(encoding='utf8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
bundle=read(run/'lesson19_bundle.json')
for name,expected in bundle['files_sha256'].items():
    p=(run/name).resolve();assert p.is_relative_to(run.resolve()) and sha(p)==expected,name
assert bundle['source_sha256']=='6cf2b7b67509ae730aa975e3b6e91701b0724e94e5b451072ed77a189b292219'
split=read(run/'div2k_750_50_seed42.json');ids=split['val_ids']
assert len(ids)==50 and len(split['train_ids'])==750 and set(ids).isdisjoint(split['train_ids'])
calibration=read(run/'pixel_calibration.json')
assert not calibration['validation_used'] and calibration['optimizer_updates']==0
with (run/'bicubic_baseline/per_image.csv').open(encoding='utf8',newline='') as f:bcrows=list(csv.DictReader(f))
assert [r['image_id'] for r in bcrows]==ids
bc={r['image_id']:{k:float(r[k]) for k in ['PSNR_dB','SSIM','LPIPS']} for r in bcrows}
hist={};configs={};by={};stats={}
for arm in ['A','B']:
    root=run/'arms'/arm;c=read(root/'config.json');h=read(root/'history.json')
    assert c['kind']=='srgan_ablation20_extension_v1' and c['arm']==arm and c['pilot_epochs']==30
    assert c['lambda_pixel']==calibration['lambda_pixel'] and c['lambda_content']==1.
    assert c['lambda_adv']==(.005 if arm=='B' else 0.)
    assert c['batch_size']==32 and c['source_epoch']==792 and c['betas']==[.9,.99]
    assert c['source_sha256']==bundle['source_sha256']
    assert c['manifest_sha256']==sha(run/'div2k_750_50_seed42.json')
    assert [r['epoch'] for r in h]==list(range(31))
    for r in h:
        with (root/r['validation_dir']/'per_image.csv').open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
        assert [x['image_id'] for x in rows]==ids
        by[arm,r['epoch']]={x['image_id']:{k:float(x[k]) for k in ['PSNR_dB','SSIM','LPIPS','clamp_mse']} for x in rows}
        for k in ['PSNR_dB','SSIM','LPIPS','clamp_mse']:
            assert np.isclose(np.mean([float(x[k]) for x in rows]),r[k],atol=1e-12,rtol=1e-12)
        if r['epoch']:
            t=r['training'];assert t['images']==750 and t['G_steps']==24 and t['D_steps']==(24 if arm=='B' else 0)
            assert t['optimizer_updates_total']==24*r['epoch']
            assert math.isclose(t['loss_G'],t['weighted_pixel']+t['weighted_content']+t['weighted_adv'],rel_tol=1e-5,abs_tol=1e-6)
            assert t['next_lr_G']==t['next_lr_D']==1e-4
            assert all(math.isfinite(v) for k,v in t.items() if k!='crop_trace_sha256')
            if arm=='A':assert t['loss_D']==t['weighted_adv']==t['D_grad_norm']==0
    checks=[read(p) for p in (root/'inference_checks').glob('*.json')]
    gate=read(root/'source_epoch0_check.json');assert gate['passed'] and gate['images']==50
    hist[arm]=h;configs[arm]=c
    best=min(h,key=lambda r:r['LPIPS'])
    stats[arm]={'initial':h[0],'last':h[-1],'best_lpips':best,'best_psnr_epoch':max(h,key=lambda r:r['PSNR_dB'])['epoch'],
        'runtime':read(root/'runtime.json'),'inference_checks':len(checks),'max_tiling_error':max(x['max_abs_error'] for x in checks),
        'SR_fallbacks':sum(x['sr_oom_fallbacks'] for x in h),'LPIPS_fallbacks':sum(x['lpips_cpu_fallbacks'] for x in h)}
diff={k:[configs['A'][k],configs['B'][k]] for k in configs['A'] if configs['A'][k]!=configs['B'][k]}
assert set(diff)=={'arm','lambda_adv'}
assert by['A',0]==by['B',0]
for e in range(1,31):assert hist['A'][e]['training']['crop_trace_sha256']==hist['B'][e]['training']['crop_trace_sha256']
with (run/'paired_metrics.csv').open(encoding='utf8',newline='') as f:paired=list(csv.DictReader(f))
assert [int(r['epoch']) for r in paired]==list(range(31))
for row in paired:
    for arm in ['A','B']:
        for k in ['PSNR_dB','SSIM','LPIPS']:assert abs(float(row[arm+'_'+k])-hist[arm][int(row['epoch'])][k])<1e-12
def compare(a,b):
    out={}
    for k in ['PSNR_dB','SSIM','LPIPS']:
        ds=np.array([a[i][k]-b[i][k] for i in ids]);sgn=-1 if k=='LPIPS' else 1
        out[k]={'improved':int(np.sum(sgn*ds>0)),'worsened':int(np.sum(sgn*ds<0)),
                'mean_delta':float(ds.mean()),'median_delta':float(np.median(ds)),
                'min_delta':float(ds.min()),'max_delta':float(ds.max())}
    return out
comparisons={}
for arm in ['A','B']:
    comparisons[arm+'_last_vs_source']=compare(by[arm,30],by['A',0])
    comparisons[arm+'_last_vs_bicubic']=compare(by[arm,30],bc)
    e=stats[arm]['best_lpips']['epoch']
    comparisons[arm+'_best_vs_source']=compare(by[arm,e],by['A',0])
comparisons['B30_vs_A30']=compare(by['B',30],by['A',30])
report={'archive':str(archive),'archive_bytes':archive.stat().st_size,'members':members,
    'run_dir':str(run),'CRC_paths_bundle_hashes':'PASS','history_all_CSV_and_paired_CSV':'PASS',
    'config_only_differences':diff,'same_epoch0_all50_per_image':True,'same_data_trace_all30epochs':True,
    'source_SHA256':bundle['source_sha256'],'lambda_pixel':calibration['lambda_pixel'],
    'arms':stats,'comparisons':comparisons,
    'bicubic':{k:float(np.mean([x[k] for x in bc.values()])) for k in ['PSNR_dB','SSIM','LPIPS']},
    'paired_trajectory':[{k:float(v) if k!='epoch' else int(v) for k,v in r.items()} for r in paired],
    'preview_ids':['0007','0518','0575'],'preview_full_image_metrics':{
        i:{'source':by['A',0][i],'A10':by['A',10][i],'B10':by['B',10][i],
           'A30':by['A',30][i],'B30':by['B',30][i],
           'B_best':by['B',stats['B']['best_lpips']['epoch']][i]} for i in ['0007','0518','0575']},
    'model_executed':False,'optimizer_updates':0}
provenance=read(ROOT/'outputs/code_audit/lesson20_parent_provenance.json')
parent=Path(provenance['parent_run'])
marker=read(run/'lesson20_extension.json')
assert marker['parent_pair']==parent.name and marker['start_epoch']==10 and marker['target_epoch']==30
assert marker['parent_checkpoint_sha256']==provenance['parent_checkpoint_sha256']
for arm in ['A','B']:
    assert hist[arm][:11]==read(parent/'arms'/arm/'history.json')
    expected=dict(provenance['parent_configs'][arm])
    expected.update(kind='srgan_ablation20_extension_v1',pilot_epochs=30,
        revision_scope='continue_paired19_same_recipe_epoch10_to30',extension_parent_pair=parent.name,
        extension_start_epoch=10,extension_parent_last_sha256={a:marker['parent_checkpoint_sha256'][a]['last.pt'] for a in ['A','B']})
    assert configs[arm]==expected
report['parent_history_0_10_matches']=True
report['B_lpips_wins_epochs_11_30']=[e for e in range(11,31) if hist['B'][e]['LPIPS']<hist['A'][e]['LPIPS']]
report['B_lpips_last5_mean_delta']=float(np.mean([hist['B'][e]['LPIPS']-hist['A'][e]['LPIPS'] for e in range(26,31)]))
report['B20_vs_A20']=compare(by['B',20],by['A',20])
report['new_training_and_validation_seconds']=sum(r['training']['train_seconds']+r['validation_seconds'] for a in ['A','B'] for r in hist[a][11:])
out=ROOT/'outputs/code_audit/lesson20_result_audit.json' 
out.write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps({k:v for k,v in report.items() if k not in ['paired_trajectory','preview_full_image_metrics']},indent=2),flush=True)
print('REPORT',out,flush=True)
