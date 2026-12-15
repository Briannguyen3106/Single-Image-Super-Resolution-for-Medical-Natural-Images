"""Exercise actual validation/checkpoint control flow using fake inference/metrics.
No notebook cells, model forward/backward, or optimizer updates are executed.
"""
import ast,csv,json,math,tempfile,time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
nb=json.loads((ROOT/'lesson_16_srgan_kaggle_batch32_bnfix.ipynb').read_text(encoding='utf-8'))
defs={x.name:x for c in nb['cells'] if c['cell_type']=='code' for x in ast.parse(''.join(c['source'])).body if isinstance(x,ast.FunctionDef)}
def install(name,s):exec(compile(ast.Module(body=[defs[name]],type_ignores=[]),'<isolated_validation_commit>', 'exec'),s)
class Ax:
    def imshow(self,*a):pass
    def set_title(self,*a):pass
    def axis(self,*a):pass
class Fig:
    def tight_layout(self):pass
    def savefig(self,*a,**kw):pass
plt=SimpleNamespace(subplots=lambda *a,**kw:(Fig(),[Ax(),Ax(),Ax()]),close=lambda *a:None)
class EmptyOptimizer:
    def state_dict(self):return {'state':{},'param_groups':[]}
with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as temp:
    folder=Path(temp);payload_calls=[];writes=[]
    def cpu_tree(v):
        if torch.is_tensor(v):return v.detach().cpu()
        if isinstance(v,dict):return {k:cpu_tree(x) for k,x in v.items()}
        if isinstance(v,list):return [cpu_tree(x) for x in v]
        if isinstance(v,tuple):return tuple(cpu_tree(x) for x in v)
        return v
    def counted_cpu(v):payload_calls.append(1);return cpu_tree(v)
    s=dict(torch=torch,np=np,time=time,math=math,csv=csv,uuid4=uuid4,plt=plt,json=json,Path=Path,
        run_dir=folder,G=torch.nn.Linear(1,1),D=torch.nn.Linear(1,1),VGG=torch.nn.Identity(),
        config={'kind':'test'},runtime={},optimizer_G=EmptyOptimizer(),optimizer_D=EmptyOptimizer(),
        epoch=0,history=[],early={'anchor':None,'bad_epochs':0,'stopped':False},
        best_lpips=float('inf'),best_psnr=-float('inf'),pending_validation=True,pending_train=None,
        rng_state=lambda:{'cpu':torch.get_rng_state()},cpu_tree=counted_cpu,
        verify_tiling=lambda *a:None,val_ids=[f'{i:04d}' for i in range(50)],
        LR_DIR=folder/'lr',HR_DIR=folder/'hr',lpips_oom_fallbacks=0,sr_oom_fallbacks=0,
        val_core_in_use=256,val_output_device=torch.device('cuda:0'),last_clamp_mse=0.,
        EARLY_PATIENCE=30,EARLY_MIN_DELTA=1e-4,baseline_mean={},
        infer_validation=lambda *a:torch.zeros(1,3,192,192),
        verify_validation_core=lambda *a:torch.zeros(1,3,192,192))
    scores={'PSNR_dB':27.,'SSIM':.8,'LPIPS':.3}
    def measure(ref,sr,return_prediction=False):
        return (dict(scores),sr[0].permute(1,2,0).numpy()) if return_prediction else dict(scores)
    s['measure_rgb_full']=measure
    s['read_cached_eval_rgb']=lambda path:np.zeros((48,48,3) if path.parent.name=='lr' else (192,192,3),np.float32)
    for name in ['write_json_atomic','early_next','make_gan_payload','save_gan','validate_epoch']:install(name,s)
    save=s['save_gan']
    save('last.pt');initial=(folder/'last.pt').read_bytes();payload_calls.clear()
    def failing_save(name,*a,**kw):
        if name=='last.pt':raise OSError('simulated final commit failure')
        save(name,*a,**kw)
    s['save_gan']=failing_save
    try:s['validate_epoch']()
    except OSError:pass
    else:raise AssertionError('Expected failed commit')
    assert s['pending_validation'] and s['history']==[] and s['early']['anchor'] is None
    assert (folder/'last.pt').read_bytes()==initial and len(payload_calls)==1
    def tracking_save(name,*a,**kw):writes.append((name,id(kw['payload'])));save(name,*a,**kw)
    s['save_gan']=tracking_save
    for epoch,lp,ps,count in [(0,.3,27.,3),(1,.4,26.,1),(2,.2,28.,3)]:
        s['epoch']=epoch;s['pending_validation']=True;scores.update(LPIPS=lp,PSNR_dB=ps)
        before=len(payload_calls);writes.clear();s['validate_epoch']()
        assert len(payload_calls)==before+1 and len(writes)==count
        assert len({identity for _,identity in writes})==1
        assert [r['epoch'] for r in s['history']]==list(range(epoch+1))
        assert not s['pending_validation']
        saved=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
        assert saved['history']==s['history'] and saved['early']==s['early']
        assert saved['pending_validation'] is False
    assert math.isclose(s['early']['anchor'],.2,abs_tol=1e-15)
    assert s['early']['bad_epochs']==0 and s['early']['stopped'] is False
report={'validation_commit_real_control_flow':'PASS','failed_last_keeps_pending_and_old_checkpoint':'PASS',
    'retry_no_duplicate_epoch':'PASS','one_shared_payload_per_validation':'PASS',
    'best_last_files_and_early_state':'PASS','validation_images_per_call':50,
    'inference_and_metrics':'stubbed; no quality/speed inference','optimizer_updates':0}
(ROOT/'outputs/code_audit/lesson16_validation_commit_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2),flush=True)
