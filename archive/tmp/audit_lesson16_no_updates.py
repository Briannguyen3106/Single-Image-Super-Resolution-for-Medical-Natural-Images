import ast,json,hashlib
from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'lesson_16_srgan_kaggle_batch32_bnfix.ipynb'
new=json.loads(path.read_text(encoding='utf-8'))
old=json.loads((ROOT/'lesson_14_srgan_kaggle_batch32.ipynb').read_text(encoding='utf-8'))
def definitions(n):return {x.name:x for c in n['cells'] if c['cell_type']=='code'
    for x in ast.parse(''.join(c['source'])).body if isinstance(x,(ast.FunctionDef,ast.ClassDef))}
defs=definitions(new);prior=definitions(old)
for name,node in prior.items():
    if isinstance(node,ast.ClassDef):assert ast.dump(node,include_attributes=False)==ast.dump(defs[name],include_attributes=False)
for name in ['cpu_reference_metrics','measure_rgb_full','infer_tiled','early_next','save_gan','train_epoch','validate_epoch']:
    assert ast.dump(prior[name],include_attributes=False)==ast.dump(defs[name],include_attributes=False),name
nbformat.validate(nbformat.from_dict(new))
code=ast.unparse(defs['train_pair'])
assert code.index('optimizer_G.step()')<code.index('optimizer_D.step()')
assert not any(isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='eval'
    and isinstance(x.func.value,ast.Name) and x.func.value.id in ['G','D'] for x in ast.walk(defs['train_pair']))
assert code.count('G(lr)')==1 and 'D(sr.detach())' in code
print('Static checks PASS. Loading small diagnostic batch; optimizer updates disabled.',flush=True)
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision.models import vgg19,VGG19_Weights
torch.backends.cudnn.conv.fp32_precision='ieee'
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
import math
for name in ['ResidualBlock','UpsampleBlock','SRResNet','DiscriminatorBlock','SRGANDiscriminator','VGG54','grad_norm_finite','train_pair']:
    exec(compile(ast.Module(body=[defs[name]],type_ignores=[]),'<isolated_no_update_check>','exec'),globals())
device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
c=torch.load(ROOT/'outputs/lesson_14_srgan/kaggle_srgan_b32_20261030T051225Z_05138741/best_psnr.pt',map_location='cpu',weights_only=True)
G=SRResNet().to(device);G.load_state_dict(c['G'])
D=SRGANDiscriminator().to(device);D.load_state_dict(c['D']);del c
VGG=VGG54().to(device).eval().requires_grad_(False)
beforeG={k:v.detach().cpu().clone() for k,v in G.state_dict().items()}
beforeD={k:v.detach().cpu().clone() for k,v in D.state_dict().items()}
lr_list=[];hr_list=[]
for image_id in ['0001','0002']:
    with Image.open(ROOT/'data/DIV2K/DIV2K_train_LR_bicubic/X4'/f'{image_id}x4.png') as im:low=im.convert('RGB')
    with Image.open(ROOT/'data/DIV2K/DIV2K_train_HR'/f'{image_id}.png') as im:high=im.convert('RGB')
    w,h=low.size;x,y=(w-24)//2,(h-24)//2
    def tensor(im):return torch.from_numpy(np.array(im,copy=True)).permute(2,0,1).float()/255
    lr_list.append(tensor(low.crop((x,y,x+24,y+24))))
    hr_list.append(tensor(high.crop((4*x,4*y,4*(x+24),4*(y+24)))))
lr=torch.stack(lr_list).to(device);hr=torch.stack(hr_list).to(device)
events=[];step_order=[]
G.register_forward_pre_hook(lambda m,args:events.append({'network':'G','training':m.training}))
D.register_forward_pre_hook(lambda m,args:events.append({'network':'D','training':m.training,
    'all_parameters_require_grad':all(p.requires_grad for p in m.parameters()),
    'any_parameters_require_grad':any(p.requires_grad for p in m.parameters()),
    'input_requires_grad':args[0].requires_grad}))
class NoUpdateOptimizer:
    def __init__(self,net,name):self.net=net;self.name=name
    def zero_grad(self,set_to_none=True):self.net.zero_grad(set_to_none=set_to_none)
    def step(self):
        assert any(p.grad is not None for p in self.net.parameters())
        step_order.append(self.name) # Deliberately no parameter mutation.
optimizer_G=NoUpdateOptimizer(G,'G');optimizer_D=NoUpdateOptimizer(D,'D')
bce=nn.BCEWithLogitsLoss()
result=train_pair(lr,hr)
assert step_order==['G','D']
assert [e['network'] for e in events]==['G','D','D','D']
assert all(e['training'] for e in events)
devents=[e for e in events if e['network']=='D']
assert not devents[0]['any_parameters_require_grad'] and devents[0]['input_requires_grad']
assert all(e['all_parameters_require_grad'] and not e['input_requires_grad'] for e in devents[1:])
assert all(torch.equal(p.detach().cpu(),beforeG[k]) for k,p in G.named_parameters())
assert all(torch.equal(p.detach().cpu(),beforeD[k]) for k,p in D.named_parameters())
buffer_changes={}
for name,net,before in [('G',G,beforeG),('D',D,beforeD)]:
    buffer_changes[name]=sum(not torch.equal(v.detach().cpu(),before[k]) for k,v in net.named_buffers())
    assert buffer_changes[name]>0
G.load_state_dict(beforeG);D.load_state_dict(beforeD)
assert all(torch.equal(v.detach().cpu(),beforeG[k]) for k,v in G.state_dict().items())
assert all(torch.equal(v.detach().cpu(),beforeD[k]) for k,v in D.state_dict().items())
report={'static_checks':'PASS: unchanged architectures/loss/metrics/early stopping; G_then_D single_SR',
    'runtime_no_update_check':'PASS','device':str(device),'probe_batch':2,
    'optimizer_calls_order':step_order,'actual_optimizer_updates':0,'events':events,
    'all_weights_unchanged':True,'BN_buffer_changes_expected':buffer_changes,
    'full_state_restored_after_test':True,'result':result,
    'batch32_memory_or_training_quality_verified':False,
    'reference':'BasicSR v1.4.2 651835a1b9d38dbbdaf45750f56906be2364f01a'}
out=ROOT/'outputs/code_audit/lesson16_no_update_audit.json'
out.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2),flush=True)
