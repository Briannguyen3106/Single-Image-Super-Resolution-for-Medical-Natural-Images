import ast,copy,json,math,tempfile,time
from pathlib import Path
from unittest.mock import patch
import nbformat
ROOT=Path(__file__).resolve().parents[1]
edit=json.loads((ROOT/'outputs/code_audit/lesson16_optimization_edit.json').read_text())
old=json.loads(Path(edit['backup']).read_text(encoding='utf-8'))
new=json.loads((ROOT/'lesson_16_srgan_kaggle_batch32_bnfix.ipynb').read_text(encoding='utf-8'))
def defs(n):return {x.name:x for c in n['cells'] if c['cell_type']=='code' for x in ast.parse(''.join(c['source'])).body if isinstance(x,(ast.FunctionDef,ast.ClassDef))}
od,nd=defs(old),defs(new)
for name,node in od.items():
    if isinstance(node,ast.ClassDef) or name in ['early_next','infer_tiled','cpu_reference_metrics','lpips_distance','lpips_distance_on','rng_state','restore_rng','cpu_tree','as_bchw','as_hwc_numpy','full_fp32_convolution','forward_eval_fp32','verify_lpips_backend']:
        assert ast.dump(node,include_attributes=False)==ast.dump(nd[name],include_attributes=False),name
nbformat.validate(nbformat.from_dict(new))
assert [(c.get('execution_count'),c.get('outputs')) for c in old['cells']]==[(c.get('execution_count'),c.get('outputs')) for c in new['cells']]
print('Static architecture/metric/RNG/early-stop/output checks PASS. Loading torch...',flush=True)
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision.models import vgg19,VGG19_Weights
from concurrent.futures import ThreadPoolExecutor
from skimage.metrics import peak_signal_noise_ratio,structural_similarity
def install(name,nodes,namespace):
    exec(compile(ast.Module(body=[nodes[name]],type_ignores=[]),'<isolated_performance_audit>','exec'),namespace)
for name in ['ResidualBlock','UpsampleBlock','SRResNet','DiscriminatorBlock','SRGANDiscriminator','VGG54']:
    install(name,nd,globals())
device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
torch.backends.cudnn.conv.fp32_precision='ieee';torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
c=torch.load(ROOT/'outputs/lesson_14_srgan/kaggle_srgan_b32_20261030T051225Z_05138741/best_psnr.pt',map_location='cpu',weights_only=True)
G=SRResNet().to(device);G.load_state_dict(c['G'])
D=SRGANDiscriminator().to(device);D.load_state_dict(c['D']);del c
VGG=VGG54().to(device).eval().requires_grad_(False)
bg={k:v.detach().cpu().clone() for k,v in G.state_dict().items()}
bd={k:v.detach().cpu().clone() for k,v in D.state_dict().items()}
lrs=[];hrs=[]
for image_id in ['0001','0002']:
    with Image.open(ROOT/'data/DIV2K/DIV2K_train_LR_bicubic/X4'/f'{image_id}x4.png') as im:lr_image=im.convert('RGB')
    with Image.open(ROOT/'data/DIV2K/DIV2K_train_HR'/f'{image_id}.png') as im:hr_image=im.convert('RGB')
    w,h=lr_image.size;x,y=(w-24)//2,(h-24)//2
    def tensor(im):return torch.from_numpy(np.array(im,copy=True)).permute(2,0,1).float()/255
    lrs.append(tensor(lr_image.crop((x,y,x+24,y+24))))
    hrs.append(tensor(hr_image.crop((4*x,4*y,4*(x+24),4*(y+24)))))
lr=torch.stack(lrs).to(device);hr=torch.stack(hrs).to(device)
class NoUpdate:
    def __init__(self,net,name,capture):self.net=net;self.name=name;self.capture=capture
    def zero_grad(self,set_to_none=True):self.net.zero_grad(set_to_none=set_to_none)
    def step(self):
        self.capture[self.name]={k:p.grad.detach().cpu().clone() for k,p in self.net.named_parameters() if p.grad is not None}
def run_pair(nodes):
    G.load_state_dict(bg);D.load_state_dict(bd)
    capture={}
    namespace={'torch':torch,'math':math,'F':F,'G':G,'D':D,'VGG':VGG,
        'optimizer_G':NoUpdate(G,'G',capture),'optimizer_D':NoUpdate(D,'D',capture),'bce':nn.BCEWithLogitsLoss()}
    install('grad_norm_finite',nodes,namespace);install('train_pair',nodes,namespace)
    torch.cuda.synchronize();start=time.perf_counter()
    result=namespace['train_pair'](lr,hr)
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    buffers={'G':{k:v.detach().cpu().clone() for k,v in G.named_buffers()},'D':{k:v.detach().cpu().clone() for k,v in D.named_buffers()}}
    assert all(torch.equal(p.detach().cpu(),bg[k]) for k,p in G.named_parameters())
    assert all(torch.equal(p.detach().cpu(),bd[k]) for k,p in D.named_parameters())
    return result,capture,buffers,elapsed
before,grads0,buffers0,elapsed0=run_pair(od)
after,grads1,buffers1,elapsed1=run_pair(nd)
assert before.keys()==after.keys()
for k in before:assert math.isclose(before[k],after[k],rel_tol=1e-6,abs_tol=1e-7),(k,before[k],after[k])
max_error={};bit_equal={}
for net in ['G','D']:
    assert grads0[net].keys()==grads1[net].keys()
    max_error[net]=0.;bit_equal[net]=True
    for k in grads0[net]:
        torch.testing.assert_close(grads0[net][k],grads1[net][k],rtol=1e-5,atol=1e-7)
        max_error[net]=max(max_error[net],(grads0[net][k]-grads1[net][k]).abs().max().item())
        bit_equal[net] &= torch.equal(grads0[net][k],grads1[net][k])
    assert all(torch.equal(v,buffers1[net][k]) for k,v in buffers0[net].items())
G.load_state_dict(bg);D.load_state_dict(bd)
print('Loss/gradient/BN parity PASS:',max_error,flush=True)

# Consolidated checks must still reject NaN and zero gradients.
space={'torch':torch,'math':math};install('grad_norm_finite',nd,space)
tiny=nn.Linear(2,1).to(device)
for kind in ['nan','zero']:
    for p in tiny.parameters():p.grad=torch.full_like(p,float('nan') if kind=='nan' else 0.)
    try:space['grad_norm_finite'](tiny)
    except AssertionError:pass
    else:raise AssertionError('Did not reject '+kind)

# CPU checkpoint snapshot is reused for all files; serialization failure preserves last.
fakeG=nn.Linear(2,2).to(device);fakeD=nn.Linear(2,1).to(device)
class EmptyOptimizer:
    def state_dict(self):return {'state':{},'param_groups':[]}
with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as temp:
    folder=Path(temp);calls=[]
    def cpu_tree(v):
        if torch.is_tensor(v):return v.detach().cpu()
        if isinstance(v,dict):return {k:cpu_tree(x) for k,x in v.items()}
        if isinstance(v,list):return [cpu_tree(x) for x in v]
        if isinstance(v,tuple):return tuple(cpu_tree(x) for x in v)
        return v
    def counted_cpu(v):calls.append(1);return cpu_tree(v)
    s={'torch':torch,'config':{'test':1},'runtime':{},'G':fakeG,'D':fakeD,
       'optimizer_G':EmptyOptimizer(),'optimizer_D':EmptyOptimizer(),
       'epoch':1,'history':[],'early':{'bad_epochs':0},'best_lpips':.3,'best_psnr':27.,
       'pending_validation':True,'pending_train':{},'rng_state':lambda:{'cpu':torch.get_rng_state()},
       'cpu_tree':counted_cpu,'run_dir':folder}
    install('make_gan_payload',nd,s);install('save_gan',nd,s)
    payload=s['make_gan_payload']([{'epoch':1}],{'bad_epochs':0},.2,28.,False)
    for name in ['best_lpips.pt','best_psnr.pt','last.pt']:s['save_gan'](name,payload=payload)
    assert len(calls)==1
    for name in ['best_lpips.pt','best_psnr.pt','last.pt']:
        saved=torch.load(folder/name,map_location='cpu',weights_only=True)
        assert saved['history']==[{'epoch':1}] and saved['pending_validation'] is False
        assert all(torch.equal(saved['G'][k],payload['G'][k]) for k in payload['G'])
    previous=(folder/'last.pt').read_bytes()
    with patch.object(torch,'save',side_effect=OSError('simulated disk error')):
        try:s['save_gan']('last.pt',payload=payload)
        except OSError:pass
        else:raise AssertionError('Expected save failure')
    assert (folder/'last.pt').read_bytes()==previous and s['pending_validation'] is True

# Preview return shares the single CPU prediction; PSNR/SSIM computations unchanged.
space={'torch':torch,'np':np,'time':time,'peak_signal_noise_ratio':peak_signal_noise_ratio,
    'structural_similarity':structural_similarity,'lpips_backend_verified':True,
    'lpips_distance':lambda ref,pred:float(((space['as_hwc_numpy'](ref)-space['as_hwc_numpy'](pred))**2).mean()),
    '_cpu_metric_worker':ThreadPoolExecutor(max_workers=1)}
for name in ['as_bchw','as_hwc_numpy','cpu_reference_metrics','measure_rgb_full']:install(name,nd,space)
reference=np.random.default_rng(42).random((64,64,3),dtype=np.float32)
prediction=reference*.9
scores=space['measure_rgb_full'](reference,prediction)
scores2,reused=space['measure_rgb_full'](reference,prediction,return_prediction=True)
assert scores==scores2 and reused is prediction
space['_cpu_metric_worker'].shutdown(wait=True)

# OOM fallback should be sticky, so later images do not repeat failing allocation.
attempts=[]
def fake_infer(network,image,core,halo,output_device):
    attempts.append((core,str(output_device)))
    if len(attempts)==1:raise torch.cuda.OutOfMemoryError('simulated')
    return 'ok'
space={'torch':torch,'DEVICE':torch.device('cuda:0'),'val_core_in_use':256,
    'val_output_device':torch.device('cuda:0'),'sr_oom_fallbacks':0,'infer_tiled':fake_infer}
install('infer_validation',nd,space)
assert space['infer_validation'](None,None)=='ok'
assert space['infer_validation'](None,None)=='ok'
assert attempts==[(256,'cuda:0'),(64,'cpu'),(64,'cpu')] and space['sr_oom_fallbacks']==1

report={'backup':edit['backup'],'schema_syntax_outputs':'PASS',
    'architecture_loss_early_stopping':'unchanged','runtime_loss_gradient_BN_parity':'PASS',
    'gradient_max_abs_error':max_error,'gradients_bitwise_equal':bit_equal,
    'NaN_zero_gradient_guard':'PASS','CPU_payload_builds_for_three_checkpoints':1,
    'serialization_failure_atomicity':'PASS','metric_preview_reuse':'PASS; actual skimage metrics, stub LPIPS plumbing',
    'OOM_sticky_fallback':'PASS (simulated)','device':str(device),'probe_batch':2,
    'timing_warning':'Cold first pass then warm second pass: not comparable; no speedup inference.',
    'optimizer_updates':0,'Kaggle_T4_speedup_measured':False}
(ROOT/'outputs/code_audit/lesson16_optimization_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2),flush=True)
