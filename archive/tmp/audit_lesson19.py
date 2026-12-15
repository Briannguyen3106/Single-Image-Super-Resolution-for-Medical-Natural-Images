"""Static checks plus isolated no-update graph/control tests; no notebook execution."""
import ast,copy,hashlib,io,json,math,os,tempfile,time,zipfile,sys,random,shutil
from pathlib import Path
import nbformat
sys.stdout.reconfigure(encoding='utf8')
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'lesson_19_srgan_paired_ablation_kaggle_b32.ipynb'
n=json.loads(p.read_text(encoding='utf8'))
old=json.loads((ROOT/'lesson_18_srgan_basicsr_loss_best_b32.ipynb').read_text(encoding='utf8'))
src=lambda book,i:''.join(book['cells'][i]['source'])
checks={}
def check(k,v):
    assert v,k
    checks[k]=True
nbformat.validate(nbformat.from_dict(n))
for i,c in enumerate(n['cells']):
    if c['cell_type']=='code':
        compile(c['source'],f'cell{i}','exec')
        check(f'cell_{i}_unexecuted',c['execution_count'] is None and not c['outputs'])
for i in [4,8,9,13,14,16]:check(f'data_models_metrics_inference_unchanged_cell{i}',src(n,i)==src(old,i))
check('cap10_no_auto_longtrain','while epoch<PILOT_EPOCHS' in src(n,19) and 'PILOT_EPOCHS=10' in src(n,6))
check('paired_order',['A','B']==ast.literal_eval(next(x.value for x in ast.parse(src(n,6)).body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ARM_ORDER' for t in x.targets))))
check('data_trace_enforced',"trace.hexdigest()==a_history[epoch+1]['training']['crop_trace_sha256']" in src(n,19))
check('fresh_common_G_D_rng',"G.load_state_dict(initial_control['G'],strict=True);D.load_state_dict(initial_control['D'],strict=True)" in src(n,11) and "restored_rng=initial_control['rng']" in src(n,11))
check('resume_own_config',"saved['config']==config" in src(n,11))
check('resume_per_arm_scheduler',"scheduler_D.last_epoch==(24*epoch if name=='B' else 0)" in src(n,11))
check('three_preview_images',"PREVIEW_IDS=['0007','0518','0575']" in src(n,6))
check('epoch0_parity_gate',"assert check['passed']" in src(n,19))
check('validation_commit_atomic',src(n,19).index("save_gan('last.pt',payload=payload)")<src(n,19).index('history=next_history'))
check('D_optional_payload_A',"'D':(D.state_dict() if ARM=='B' else None)" in src(n,19))
with zipfile.ZipFile(ROOT/'outputs/kaggle_transfer/srgan_start_ablation19_best792_b32.zip') as z:
    check('input_zip_CRC',z.testzip() is None)
    prefix='srgan_ablation19_start/'
    bundle=json.loads(z.read(prefix+'lesson19_bundle.json'))
    for name,expected in bundle['files_sha256'].items():
        check('input_hash_'+name,hashlib.sha256(z.read(prefix+name)).hexdigest()==expected)
    calibration=json.loads(z.read(prefix+'pixel_calibration.json'))
    split=json.loads(z.read(prefix+'div2k_750_50_seed42.json'))
    check('calibration_training_only',not calibration['validation_used'] and set(i for r in calibration['rows'] for i in r['image_ids']).issubset(split['train_ids']))
    check('calibration_no_updates',calibration['optimizer_updates']==0 and calibration['weights_BN_RNG_restored'])

# Exercise the actual paired driver with model-independent epoch/validation stubs.
body=ast.parse(src(n,19)).body
start=next(i for i,x in enumerate(body) if isinstance(x,ast.Assert) and 'metrics_setup_ready' in ast.unparse(x))
driver=compile(ast.Module(body=body[start:],type_ignores=[]),'<actual_paired_driver>','exec')
with tempfile.TemporaryDirectory(dir=ROOT/'outputs/code_audit',prefix='lesson19_flow_') as td:
    def scenario(budget,fail_b=False):
        ns={'metrics_setup_ready':True,'inference_setup_ready':True,'training_incomplete':False,
            'ARM_ORDER':['A','B'],'PILOT_EPOCHS':10,'SESSION_BUDGET_HOURS':budget,
            'session_started':time.monotonic(),'PAIR_DIR':Path(td),'time':time,'train_calls':[],
            'validation_calls':[],'fail_b_once':fail_b,'did_fail':False}
        def activate(name):
            ns.update(ARM=name,epoch=0,history=[],early={'stopped':False},pending_validation=True,preflight_ready=False,run_dir=Path(td)/name)
            ns['run_dir'].mkdir(exist_ok=True)
        def preflight():ns['preflight_ready']=True
        def save(name): (ns['run_dir']/name).write_text('stub')
        def train():
            ns['train_calls'].append((ns['ARM'],ns['epoch']+1));ns['epoch']+=1;ns['pending_validation']=True
        def validate():
            if ns['fail_b_once'] and not ns['did_fail'] and ns['ARM']=='B' and ns['epoch']==2:
                ns['did_fail']=True;raise RuntimeError('intentional validation failure')
            ns['validation_calls'].append((ns['ARM'],ns['epoch']))
            ns['history'].append({'epoch':ns['epoch'],'validation_seconds':0,'training':{'train_seconds':0}})
            ns['pending_validation']=False
        ns.update(activate_arm=activate,preflight_arm=preflight,save_gan=save,train_epoch=train,validate_epoch=validate)
        activate('A');return ns
    ns=scenario(10,True)
    try:exec(driver,ns)
    except RuntimeError:pass
    else:raise AssertionError('Validation failure did not propagate.')
    check('B_validation_failure_retains_pending',ns['ARM']=='B' and ns['epoch']==2 and ns['pending_validation'])
    exec(driver,ns)
    check('retry_B_does_not_retrain_A_or_repeat_B_updates',ns['train_calls']==[(arm,e) for arm in ['A','B'] for e in range(1,11)])
    check('validation_each_epoch_exactly_once_after_retry',ns['validation_calls']==[(arm,e) for arm in ['A','B'] for e in range(11)])
    before=list(ns['train_calls']);exec(driver,ns)
    check('completed_pilot_no_more_training',ns['train_calls']==before)
    ns=scenario(0)
    exec(driver,ns)
    check('budget_pause_does_not_start_B',ns['ARM']=='A' and ns['epoch']==0 and not ns['train_calls'])

print('Static/archive/paired control tests PASS; testing real gradients without optimizer updates...',flush=True)
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import vgg19,VGG19_Weights
torch.set_num_threads(4)
dev=torch.device('cuda:0')
torch.backends.cudnn.conv.fp32_precision='ieee'
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
env={'torch':torch,'nn':nn,'F':F,'math':math,'vgg19':vgg19,'VGG19_Weights':VGG19_Weights}
nodes=[x for x in ast.parse(src(n,8)).body if isinstance(x,ast.ClassDef) and x.name!='DIV2KPatchDataset']
exec(compile(ast.Module(body=nodes,type_ignores=[]),'<architecture_only>','exec'),env)
nodes=[x for x in ast.parse(src(n,17)).body if isinstance(x,ast.FunctionDef) and x.name in ['train_pair','grad_norm_finite']]
exec(compile(ast.Module(body=nodes,type_ignores=[]),'<pair_functions_only>','exec'),env)
initial=torch.load(ROOT/'outputs/lesson_18_srgan_basicsr_best/kaggle_srgan_basicsr_best_b32_20261031T170354Z_7348d6aa/best_psnr.pt',map_location='cpu',weights_only=True)
g=env['SRResNet']().to(dev);d=env['SRGANDiscriminator']().to(dev);v=env['VGG54']().to(dev).eval().requires_grad_(False)
class NoUpdate:
    def __init__(self,model,capture=False):self.model=model;self.capture=capture;self.steps=0;self.grads=None
    def zero_grad(self,set_to_none=True):self.model.zero_grad(set_to_none=set_to_none)
    def step(self):
        self.steps+=1
        if self.capture:self.grads=[p.grad.detach().cpu().clone() for p in self.model.parameters()]
class NoSchedule:
    def __init__(self):self.steps=0
    def step(self):self.steps+=1
torch.manual_seed(9);lr=torch.rand(2,3,24,24,device=dev);hr=F.interpolate(lr,scale_factor=4,mode='bilinear',align_corners=False)
env.update(G=g,D=d,VGG=v,bce=nn.BCEWithLogitsLoss(),LAMBDA_PIXEL=calibration['lambda_pixel'],LAMBDA_CONTENT=1.)
d_calls=[];hook=d.register_forward_hook(lambda *args:d_calls.append(1))
def run(arm,adv):
    g.load_state_dict(initial['G']);d.load_state_dict(initial['D']);d_calls.clear()
    og,od=NoUpdate(g,True),NoUpdate(d)
    sg,sd=NoSchedule(),NoSchedule()
    env.update(ARM=arm,config={'lambda_adv':adv},optimizer_G=og,optimizer_D=od,scheduler_G=sg,scheduler_D=sd)
    values=env['train_pair'](lr,hr)
    for name,p in g.named_parameters():assert torch.equal(p.detach().cpu(),initial['G'][name])
    for name,p in d.named_parameters():assert torch.equal(p.detach().cpu(),initial['D'][name])
    assert all(p.grad is None for m in [g,d,v] for p in m.parameters())
    return values,og.grads,len(d_calls),od.steps,sg.steps,sd.steps
a,ga,calls,ds,sg,sd=run('A',0.)
check('A_no_D_forward_or_updates',calls==ds==sd==0 and sg==1 and a['weighted_adv']==0.)
check('A_entire_D_state_unchanged',all(torch.equal(t.detach().cpu(),initial['D'][k]) for k,t in d.state_dict().items()))
b0,gb0,calls,ds,sg,sd=run('B',0.)
err=max((x-y).abs().max().item() for x,y in zip(ga,gb0))
check('B_zero_adv_recovers_A_G_gradient',all(torch.allclose(x,y,atol=1e-6,rtol=1e-5) for x,y in zip(ga,gb0)))
b,gb,calls,ds,sg,sd=run('B',.005)
check('B_three_D_forwards_one_D_step',calls==3 and ds==sg==sd==1)
check('B_adv_changes_G_gradient',max((x-y).abs().max().item() for x,y in zip(ga,gb))>1e-8)
check('weighted_loss_values_consistent',all(math.isclose(row['loss_G'],row['weighted_pixel']+row['weighted_content']+row['weighted_adv'],rel_tol=1e-5,abs_tol=1e-6) for row in [a,b0,b]))
hook.remove();g.load_state_dict(initial['G']);d.load_state_dict(initial['D'])
with tempfile.TemporaryDirectory(dir=ROOT/'outputs/code_audit',prefix='lesson19_resume_') as td:
    env.update(np=np,random=random,Path=Path,json=json,copy=copy,initial_control=initial,
        PAIR_DIR=Path(td),base_config={'kind':'srgan_ablation19_v1','pilot_epochs':10},
        runtime={'isolated_resume_test':True},PILOT_EPOCHS=10,ADAM_BETAS=(.9,.99),
        LR_MILESTONES=[50000,100000,200000,300000],LR_GAMMA=.5)
    defs=[x for x in ast.parse(src(n,11)).body if isinstance(x,ast.FunctionDef)]
    defs += [x for x in ast.parse(src(n,19)).body if isinstance(x,ast.FunctionDef) and x.name in ['make_gan_payload','save_gan']]
    exec(compile(ast.Module(body=defs,type_ignores=[]),'<actual_resume_functions>','exec'),env)
    for arm in ['A','B']:
        env['activate_arm'](arm);env['save_gan']('last.pt')
        with torch.no_grad():
            next(g.parameters()).add_(.5);next(d.parameters()).add_(.5)
        env['activate_arm'](arm)
        check(arm+'_actual_checkpoint_roundtrip_G_D',all(torch.equal(t.detach().cpu(),initial['G'][k]) for k,t in g.state_dict().items()) and all(torch.equal(t.detach().cpu(),initial['D'][k]) for k,t in d.state_dict().items()))
        check(arm+'_actual_resume_pending_no_steps',env['pending_validation'] and not env['history'] and not env['optimizer_G'].state and not env['optimizer_D'].state and env['scheduler_G'].last_epoch==env['scheduler_D'].last_epoch==0)
    shutil.copy2(Path(td)/'arms/B/last.pt',Path(td)/'arms/A/last.pt')
    try:env['activate_arm']('A')
    except AssertionError:checks['cross_arm_checkpoint_rejected']=True
    else:raise AssertionError('Accepted wrong-arm checkpoint.')
report={'passed':True,'checks':checks,'check_count':len(checks),'notebook':str(p),
        'notebook_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'lambda_pixel':calibration['lambda_pixel'],
        'B_zero_adv_vs_A_G_gradient_maxabs':err,'notebook_cells_executed':0,'optimizer_weight_updates':0,
        'graph_probe_batch':2,'paired_control_test':'Actual driver with stubbed epoch/validation functions',
        'limitations':'Not full Kaggle execution. Batch32 preflight/epoch0 parity/paired traces and 10epoch quality await user run.'}
(ROOT/'outputs/code_audit/lesson19_delivery_audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print('PASS',len(checks),'checks; no notebook cells or optimizer weight updates.',flush=True)
