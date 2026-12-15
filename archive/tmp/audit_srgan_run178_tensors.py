import json,math
from pathlib import Path
print('Import torch (CPU checkpoint inspection only)...',flush=True)
import torch

ROOT=Path(__file__).resolve().parents[1]
run=ROOT/'outputs/lesson_16_srgan_bnfix/kaggle_srgan_bnfix_b32_20261030T100437Z_c9e07b38'
source=torch.load(run/'source_srresnet.pt',map_location='cpu',weights_only=True)
base=source['model_state'];del source
report={}
def finite_check(sd):
    return all(torch.isfinite(t).all().item() for t in sd.values())
def delta(sd,reference):
    out={}
    for family,predicate in [('weights',lambda k: not any(t in k for t in ['running_mean','running_var','num_batches_tracked'])),
        ('BN_running',lambda k:'running_' in k)]:
        names=[k for k in sd if predicate(k)]
        num=den=0.;changed=0;maxabs=0.
        for k in names:
            a,b=sd[k],reference[k]
            changed+=int(not torch.equal(a,b))
            diff=(a.double()-b.double())
            num+=diff.square().sum().item();den+=b.double().square().sum().item()
            maxabs=max(maxabs,diff.abs().max().item())
        out[family]={'tensors_changed':changed,'tensors':len(names),
            'relative_l2_change':math.sqrt(num/den) if den else None,'max_abs_change':maxabs}
    return out
def optimizer_info(opt):
    steps=[];finite=True
    for state in opt['state'].values():
        for key,v in state.items():
            if torch.is_tensor(v):finite &= torch.isfinite(v).all().item()
        if 'step' in state:steps.append(float(state['step']))
    return {'entries':len(opt['state']),'steps_min':min(steps,default=0),
            'steps_max':max(steps,default=0),'all_finite':bool(finite)}
D0=None
for file in ['best_psnr.pt','best_lpips.pt','last.pt']:
    print('Reading',file,flush=True)
    c=torch.load(run/file,map_location='cpu',weights_only=True)
    assert c['kind']=='srgan_checkpoint'
    g,d=c['G'],c['D']
    r={'epoch':c['epoch'],'pending_validation':c['pending_validation'],
        'early':c['early'],'history_length':len(c['history']),
        'metrics':{k:c['history'][-1][k] for k in ['PSNR_dB','SSIM','LPIPS','clamp_mse']},
        'G_all_finite':finite_check(g),'D_all_finite':finite_check(d),
        'G_vs_source':delta(g,base),
        'optimizer_G':optimizer_info(c['optimizer_G']),
        'optimizer_D':optimizer_info(c['optimizer_D'])}
    if file=='best_psnr.pt':
        assert c['epoch']==0 and all(torch.equal(g[k],base[k]) for k in base)
        D0=d
    else:
        r['D_vs_epoch0']=delta(d,D0)
        r['G_selected']={k:{'before_mean':base[k].double().mean().item(),
            'after_mean':g[k].double().mean().item(),
            'delta_max':(g[k]-base[k]).abs().max().item()} for k in ['head.0.weight','output.weight','output.bias']}
        r['G_BN_variance_ratios']={k:(g[k].double()/base[k].double()).mean().item() for k in g if 'running_var' in k}
    report[file]=r
    del c,g,d
out=ROOT/'outputs/code_audit/srgan_run178_tensor_audit.json'
out.write_text(json.dumps(report,indent=2),encoding='utf-8')
for name,r in report.items():print(name,json.dumps({k:v for k,v in r.items() if k!='G_BN_variance_ratios'}),flush=True)
print('REPORT',out,'No models instantiated, no forward/backward/training.',flush=True)
