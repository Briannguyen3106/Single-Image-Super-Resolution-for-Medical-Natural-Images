"""CPU tensor/checkpoint inspection only; no network forward or training."""
import json
from pathlib import Path
print('Importing torch for CPU checkpoint inspection...',flush=True)
import torch
torch.set_num_threads(4)
ROOT=Path(__file__).resolve().parents[1]
run=ROOT/'outputs/lesson_18_srgan_basicsr_best/kaggle_srgan_basicsr_best_b32_20261031T170354Z_7348d6aa'
source=torch.load(run/'source_srresnet.pt',map_location='cpu',weights_only=True)
assert source['epoch']==792
g0=source['model_state'];del source
finite=lambda d:all(torch.isfinite(t).all().item() for t in d.values())
def optimizer_check(d,expected):
    steps=[]
    for state in d['state'].values():
        for v in state.values():
            if torch.is_tensor(v):assert torch.isfinite(v).all().item()
        steps.append(float(state['step']))
    assert not steps if expected==0 else min(steps)==max(steps)==expected
    return {'entries':len(steps),'steps_min':min(steps,default=0),'steps_max':max(steps,default=0),'all_finite':True,
            'lr':d['param_groups'][0]['lr'],'betas':d['param_groups'][0]['betas']}
report={};d0=None
for filename,expected_epoch in [('best_psnr.pt',0),('best_lpips.pt',71),('last.pt',101)]:
    print('Reading',filename,flush=True)
    c=torch.load(run/filename,map_location='cpu',weights_only=True)
    e=c['epoch'];assert e==expected_epoch and not c['pending_validation']
    assert len(c['history'])==e+1 and finite(c['G']) and finite(c['D'])
    assert c['scheduler_G']['last_epoch']==c['scheduler_D']['last_epoch']==24*e
    assert len(c['history'])==e+1
    if e==0:
        assert all(torch.equal(v,g0[k]) for k,v in c['G'].items());d0=c['D']
    g_counters={k:int(v)-int(g0[k]) for k,v in c['G'].items() if k.endswith('num_batches_tracked')}
    d_counters={k:int(v)-int(d0[k]) for k,v in c['D'].items() if k.endswith('num_batches_tracked')}
    assert set(g_counters.values())=={24*e}
    assert set(d_counters.values())=={72*e}
    row={'epoch':e,'pending_validation':c['pending_validation'],'early':c['early'],
         'G_D_all_finite':True,'G_tensors_changed_from_source':sum(not torch.equal(v,g0[k]) for k,v in c['G'].items()),
         'G_BN_counter_delta':sorted(set(g_counters.values())),'D_BN_counter_delta':sorted(set(d_counters.values())),
         'optimizer_G':optimizer_check(c['optimizer_G'],24*e),'optimizer_D':optimizer_check(c['optimizer_D'],24*e),
         'scheduler_G':c['scheduler_G'],'scheduler_D':c['scheduler_D'],
         'metrics':{k:c['history'][-1][k] for k in ['PSNR_dB','SSIM','LPIPS','clamp_mse']}}
    report[filename]=row
    print(json.dumps(row,indent=2),flush=True)
    del c
assert report['last.pt']['early']['stopped'] and report['last.pt']['early']['bad_epochs']==30
out=ROOT/'outputs/code_audit/srgan_run101_tensor_audit.json'
out.write_text(json.dumps({'passed':True,'source_epoch':792,'checkpoints':report,'models_executed':False,'optimizer_updates':0},indent=2),encoding='utf8')
print('Saved',out,flush=True)
