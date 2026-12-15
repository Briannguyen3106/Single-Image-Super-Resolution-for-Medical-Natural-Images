import ast,csv,json,math,random,tempfile,time
from pathlib import Path
from statistics import median
import nbformat
ROOT=Path(__file__).resolve().parents[1]
def read(name):return json.loads((ROOT/name).read_text(encoding='utf8'))
old=read('lesson_16_srgan_kaggle_batch32_bnfix.ipynb');new=read('lesson_17_srgan_pixel_anchor_pilot.ipynb')
def definitions(n):return {x.name:x for c in n['cells'] if c['cell_type']=='code' for x in ast.parse(''.join(c['source'])).body if isinstance(x,(ast.FunctionDef,ast.ClassDef))}
od,nd=definitions(old),definitions(new)
unchanged=['early_next','make_gan_payload','save_gan','validate_epoch','cpu_reference_metrics',
    'measure_rgb_full','infer_tiled','infer_validation','verify_validation_core','verify_tiling',
    'rng_state','restore_rng','safe_extract']
for name,node in od.items():
    if isinstance(node,ast.ClassDef) or name in unchanged:assert ast.dump(node,include_attributes=False)==ast.dump(nd[name],include_attributes=False),name
nbformat.validate(nbformat.from_dict(new))
assert all(c.get('outputs',[])==[] and c.get('execution_count') is None for c in new['cells'] if c['cell_type']=='code')
assert 'while epoch<PILOT_EPOCHS and not early' in ''.join(new['cells'][19]['source'])
print('Static schema/classes/metrics/checkpoint/5epoch-cap checks PASS; loading GPU probe...',flush=True)
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision.models import vgg19,VGG19_Weights
torch.set_num_threads(4)
torch.backends.cudnn.conv.fp32_precision='ieee';torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
def install(name,nodes,ns):exec(compile(ast.Module(body=[nodes[name]],type_ignores=[]),'<isolated_l17_audit>','exec'),ns)
for name in ['ResidualBlock','UpsampleBlock','SRResNet','DiscriminatorBlock','SRGANDiscriminator','VGG54','rng_state','restore_rng']:install(name,nd,globals())
DEVICE=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
run=ROOT/'outputs/lesson_16_srgan_bnfix/kaggle_srgan_bnfix_b32_20261030T100437Z_c9e07b38'
c=torch.load(run/'best_psnr.pt',map_location='cpu',weights_only=True)
G=SRResNet().to(DEVICE);G.load_state_dict(c['G'])
D=SRGANDiscriminator().to(DEVICE);D.load_state_dict(c['D']);del c
VGG=VGG54().to(DEVICE).eval().requires_grad_(False)
bg={k:v.detach().cpu().clone() for k,v in G.state_dict().items()}
bd={k:v.detach().cpu().clone() for k,v in D.state_dict().items()}
lrs=[];hrs=[]
for i in ['0001','0002']:
    with Image.open(ROOT/'data/DIV2K/DIV2K_train_LR_bicubic/X4'/f'{i}x4.png') as im:lo=im.convert('RGB')
    with Image.open(ROOT/'data/DIV2K/DIV2K_train_HR'/f'{i}.png') as im:hi=im.convert('RGB')
    x,y=(lo.width-24)//2,(lo.height-24)//2
    def t(im):return torch.from_numpy(np.array(im,copy=True)).permute(2,0,1).float()/255
    lrs.append(t(lo.crop((x,y,x+24,y+24))));hrs.append(t(hi.crop((4*x,4*y,4*(x+24),4*(y+24)))))
lr=torch.stack(lrs).to(DEVICE);hr=torch.stack(hrs).to(DEVICE)
class NoUpdate:
    def __init__(self,net,name,capture):self.net=net;self.name=name;self.capture=capture
    def zero_grad(self,set_to_none=True):self.net.zero_grad(set_to_none=set_to_none)
    def step(self):self.capture[self.name]={k:p.grad.detach().cpu().clone() for k,p in self.net.named_parameters() if p.grad is not None}
def pair(nodes,weight):
    G.load_state_dict(bg);D.load_state_dict(bd);capture={}
    ns={'torch':torch,'F':F,'math':math,'G':G,'D':D,'VGG':VGG,'bce':nn.BCEWithLogitsLoss(),
        'optimizer_G':NoUpdate(G,'G',capture),'optimizer_D':NoUpdate(D,'D',capture),'pixel_weight':weight}
    install('grad_norm_finite',nodes,ns);install('train_pair',nodes,ns)
    result=ns['train_pair'](lr,hr)
    assert list(capture)==['G','D']
    assert all(torch.equal(p.detach().cpu(),bg[k]) for k,p in G.named_parameters())
    assert all(torch.equal(p.detach().cpu(),bd[k]) for k,p in D.named_parameters())
    return result,capture
a,ga=pair(od,0.);b,gb=pair(nd,0.)
for key in a:assert math.isclose(a[key],b[key],abs_tol=1e-7,rel_tol=1e-6),(key,a[key],b[key])
for net in ['G','D']:
    for key in ga[net]:torch.testing.assert_close(ga[net][key],gb[net][key],rtol=1e-5,atol=1e-7)
print('Lambda0 recovers control losses/gradients PASS.',flush=True)
G.load_state_dict(bg);D.load_state_dict(bd);G.eval();D.eval()
class ProbeLoader:
    def __iter__(self):
        # Exercise all RNG restore paths, in addition to BatchNorm restoration.
        random.random();np.random.rand();torch.rand(3)
        yield {'lr':lr.cpu(),'hr':hr.cpu()}
        yield {'lr':lr.flip(-1).cpu(),'hr':hr.flip(-1).cpu()}
ns={'torch':torch,'F':F,'G':G,'VGG':VGG,'train_loader':ProbeLoader(),'DEVICE':DEVICE,
    'CALIBRATION_BATCHES':2,'rng_state':rng_state,'restore_rng':restore_rng}
install('calibrate_pixel_weight',nd,ns)
before=rng_state();cal=ns['calibrate_pixel_weight']();after=rng_state()
assert torch.equal(before['cpu'],after['cpu']) and before['python']==after['python'] and before['numpy']==after['numpy']
assert all(torch.equal(a,b) for a,b in zip(before['cuda'],after['cuda']))
assert all(torch.equal(v.detach().cpu(),bg[k]) for k,v in G.state_dict().items())
assert G.training is False and all(p.grad is None for p in G.parameters())
weight=median(r['ratio'] for r in cal);assert math.isfinite(weight) and weight>0
result,actual=pair(nd,weight)
# Independently differentiate the three terms and verify the full G gradient sum.
G.load_state_dict(bg);D.load_state_dict(bd);G.train();D.train();D.requires_grad_(False)
sr=G(lr)
with torch.no_grad():target=VGG(hr)
content=F.mse_loss(VGG(sr),target);pixel=F.l1_loss(sr,hr)
logits=D(sr);adv=F.binary_cross_entropy_with_logits(logits,torch.ones_like(logits))
parameters=list(G.parameters())
gc=torch.autograd.grad(content,parameters,retain_graph=True)
gp=torch.autograd.grad(pixel,parameters,retain_graph=True)
gv=torch.autograd.grad(adv,parameters)
max_error=0.
for (name,_),c,p,v in zip(G.named_parameters(),gc,gp,gv):
    expected=(c+weight*p+.001*v).detach().cpu()
    torch.testing.assert_close(actual['G'][name],expected,rtol=1e-4,atol=2e-6)
    max_error=max(max_error,(actual['G'][name]-expected).abs().max().item())
assert math.isclose(result['loss_G'],result['loss_content']+.001*result['loss_adv']+result['weighted_pixel'],rel_tol=1e-6)
G.load_state_dict(bg);D.load_state_dict(bd);D.requires_grad_(True)
assert all(torch.equal(v.detach().cpu(),bg[k]) for k,v in G.state_dict().items())
assert all(torch.equal(v.detach().cpu(),bd[k]) for k,v in D.state_dict().items())
print('Calibration restoration and independent gradient-sum checks PASS.',flush=True)

# Epoch0 parity must accept identical inputs and reject a mismatched image score.
with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as temp:
    folder=Path(temp);ids=['0001','0002'];paths=[folder/'control/a/per_image.csv',folder/'b/per_image.csv']
    def write(path,offset=0):
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=['image_id','PSNR_dB','SSIM','LPIPS']);w.writeheader()
            for i in ids:w.writerow(dict(image_id=i,PSNR_dB=27+offset,SSIM=.8,LPIPS=.3))
    for p in paths:write(p)
    torch.save({'rng':rng_state()},folder/'initial_control.pt')
    s={'torch':torch,'np':np,'csv':csv,'json':json,'Path':Path,'run_dir':folder,'epoch':0,'val_ids':ids,
        'history':[{'epoch':0,'validation_dir':'b'}],'control_history':[{'epoch':0,'validation_dir':'a'}],'rng_state':rng_state}
    install('write_json_atomic',nd,s);install('verify_control_epoch0',nd,s)
    s['verify_control_epoch0']()
    write(paths[1],1.)
    try:s['verify_control_epoch0']()
    except AssertionError:pass
    else:raise AssertionError('Must reject epoch0 mismatch')
report={'static_schema_architecture_metrics_checkpoint':'PASS','lambda0_control_gradient_parity':'PASS',
    'calibration_RNG_BN_mode_restoration':'PASS','calibration_optimizer_updates':0,
    'nonzero_pixel_independent_full_G_gradient_sum':'PASS','max_abs_gradient_error':max_error,
    'epoch0_parity_accept_reject':'PASS','probe_device':str(DEVICE),'probe_batch':2,
    'actual_optimizer_updates':0,'notebook_cells_executed':False,
    'scope':'Local batch2 no-update plumbing test only; not the Kaggle batch32 calibration, speed, or quality validation.'}
(ROOT/'outputs/code_audit/lesson17_no_update_audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps(report,indent=2),flush=True)
