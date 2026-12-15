"""CPU checkpoint inspection; no models or optimizer updates."""
import json
from pathlib import Path
print('Importing torch for CPU tensor inspection...',flush=True)
import torch
torch.set_num_threads(4)
ROOT=Path(__file__).resolve().parents[1]
run=ROOT/'outputs/lesson_20_srgan_ablation_extension/kaggle_srgan_ablation20_b32_20261106T070018Z_74d34bb4'
initial=torch.load(run/'initial_control.pt',map_location='cpu',weights_only=True)
source=torch.load(run/'source_srresnet.pt',map_location='cpu',weights_only=True)
assert source['epoch']==792 and all(torch.equal(v,source['model_state'][k]) for k,v in initial['G'].items())
del source
finite=lambda sd:all(torch.isfinite(v).all().item() for v in sd.values())
def opt(opt,steps):
    actual=[]
    for state in opt['state'].values():
        for v in state.values():
            if torch.is_tensor(v):assert torch.isfinite(v).all().item()
        actual.append(float(state['step']))
    assert not actual if steps==0 else min(actual)==max(actual)==steps
    return {'entries':len(actual),'steps_min':min(actual,default=0),'steps_max':max(actual,default=0),'finite':True}
report={};end_rng={}
for arm in ['A','B']:
    root=run/'arms'/arm
    history=json.loads((root/'history.json').read_text())
    best_epoch=min(history,key=lambda r:r['LPIPS'])['epoch']
    rows={}
    for filename,expected in [('best_psnr.pt',0),('best_lpips.pt',best_epoch),('last.pt',30)]:
        print(arm,filename,flush=True)
        c=torch.load(root/filename,map_location='cpu',weights_only=True)
        e=c['epoch'];assert e==expected and len(c['history'])==e+1 and not c['pending_validation']
        assert c['config']['arm']==arm and finite(c['G'])
        g_delta={int(v)-int(initial['G'][k]) for k,v in c['G'].items() if k.endswith('num_batches_tracked')}
        assert g_delta=={24*e}
        assert c['scheduler_G']['last_epoch']==24*e
        assert c['scheduler_D']['last_epoch']==(24*e if arm=='B' else 0)
        row={'epoch':e,'G_finite':True,'G_BN_counter_delta':list(g_delta),'pending_validation':False,
             'optimizer_G':opt(c['optimizer_G'],24*e),'optimizer_D':opt(c['optimizer_D'],24*e if arm=='B' else 0),
             'early':c['early'],'scheduler_G_updates':c['scheduler_G']['last_epoch'],
             'scheduler_D_updates':c['scheduler_D']['last_epoch']}
        if arm=='A':assert c['D'] is None
        else:
            assert finite(c['D'])
            d_delta={int(v)-int(initial['D'][k]) for k,v in c['D'].items() if k.endswith('num_batches_tracked')}
            assert d_delta=={72*e};row['D_BN_counter_delta']=list(d_delta);row['D_finite']=True
        if e==0:
            assert all(torch.equal(v,initial['G'][k]) for k,v in c['G'].items())
            if arm=='B':assert all(torch.equal(v,initial['D'][k]) for k,v in c['D'].items())
            row['G_matches_initial_control']=True
            row['CPU_RNG_matches_initial']=torch.equal(c['rng']['cpu'],initial['rng']['cpu'])
        if filename=='last.pt':end_rng[arm]=c['rng']['cpu'].clone()
        for k in ['PSNR_dB','SSIM','LPIPS','clamp_mse']:assert c['history'][-1][k]==history[e][k]
        rows[filename]=row;del c
    report[arm]=rows
assert torch.equal(end_rng['A'],end_rng['B'])
out=ROOT/'outputs/code_audit/lesson20_result_tensor_audit.json'
out.write_text(json.dumps({'passed':True,'arms':report,'final_CPU_RNG_A_B_equal':True,'models_executed':False,'optimizer_updates':0},indent=2),encoding='utf8')
print('PASS CPU checkpoint inspection:',out,flush=True)
