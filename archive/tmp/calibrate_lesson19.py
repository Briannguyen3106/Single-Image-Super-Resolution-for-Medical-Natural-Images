"""Training-only gradient measurement at best792; no optimizer or training updates."""
import ast,json,random,time
from pathlib import Path
from statistics import median
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from PIL import Image
from torchvision.models import vgg19,VGG19_Weights

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs/code_audit/lesson19_pixel_calibration.json'
assert not out.exists(),'Preserve an existing calibration; inspect before rerunning.'
n=json.loads((ROOT/'lesson_18_srgan_basicsr_loss_best_b32.ipynb').read_text(encoding='utf8'))
names={'DIV2KPatchDataset','ResidualBlock','UpsampleBlock','SRResNet','VGG54'}
nodes=[node for c in n['cells'] if c['cell_type']=='code' for node in ast.parse(''.join(c['source'])).body
       if isinstance(node,ast.ClassDef) and node.name in names]
exec(compile(ast.Module(body=nodes,type_ignores=[]),'<architecture_dataset_definitions>','exec'),globals())
torch.set_num_threads(4)
torch.backends.cudnn.conv.fp32_precision='ieee'
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
dev=torch.device('cuda:0');started=time.perf_counter()
source_path=ROOT/'outputs/kaggle_transfer/batch32_recovery/best.pt'
c=torch.load(source_path,map_location='cpu',weights_only=True)
g=SRResNet().to(dev);g.load_state_dict(c['model_state']);del c
vgg=VGG54().to(dev).eval().requires_grad_(False)
split=json.loads((ROOT/'data/splits/div2k_750_50_seed42.json').read_text()) if (ROOT/'data/splits/div2k_750_50_seed42.json').is_file() else json.loads((ROOT/'outputs/kaggle_transfer/batch32_recovery/div2k_750_50_seed42.json').read_text())
data=DIV2KPatchDataset(split['train_ids'],ROOT/'data/DIV2K/DIV2K_train_HR',ROOT/'data/DIV2K/DIV2K_train_LR_bicubic/X4',training=True,augment=True)
loader=DataLoader(data,batch_size=32,shuffle=True,num_workers=0,pin_memory=True)
backup={k:v.detach().cpu().clone() for k,v in g.state_dict().items()}
before_cpu=torch.get_rng_state().clone();before_cuda=[v.clone() for v in torch.cuda.get_rng_state_all()]
before_py=random.getstate();before_np=np.random.get_state();rows=[]
try:
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        torch.manual_seed(4242)
        g.train()
        it=iter(loader)
        for i in range(3):
            batch=next(it);lr=batch['lr'].to(dev,non_blocking=True);hr=batch['hr'].to(dev,non_blocking=True)
            sr=g(lr)
            with torch.no_grad():target=vgg(hr)
            pixel=F.l1_loss(sr,hr);content=F.l1_loss(vgg(sr),target)
            params=list(g.parameters())
            gc=torch.autograd.grad(content,params,retain_graph=True)
            gp=torch.autograd.grad(pixel,params)
            norms=torch.stack([torch.stack([v.detach().norm() for v in gradients]).norm() for gradients in [gc,gp]])
            nc,npix=norms.cpu().tolist()
            assert nc>0 and npix>0 and all(np.isfinite(v) for v in [nc,npix])
            row={'batch':i+1,'images':len(lr),'image_ids':batch['image_id'],'crop_xy':batch['crop_xy'].tolist(),
                 'flip_h':batch['flip_h'].tolist(),'flip_v':batch['flip_v'].tolist(),
                 'pixel_L1':pixel.item(),'VGG_L1':content.item(),'VGG_gradient_norm':nc,
                 'pixel_gradient_norm':npix,'ratio':nc/npix}
            rows.append(row);print('Batch',i+1,'ratio',row['ratio'],flush=True)
            del lr,hr,sr,target,pixel,content,gc,gp,norms,params
finally:
    g.load_state_dict(backup);g.eval();random.setstate(before_py);np.random.set_state(before_np)
assert all(torch.equal(v.detach().cpu(),backup[k]) for k,v in g.state_dict().items())
assert all(p.grad is None for m in [g,vgg] for p in m.parameters())
assert torch.equal(torch.get_rng_state(),before_cpu)
assert all(torch.equal(a,b) for a,b in zip(torch.cuda.get_rng_state_all(),before_cuda))
value=float(median(r['ratio'] for r in rows))
report={'kind':'lesson19_training_only_pixel_calibration_v1','source_epoch':792,
        'source_sha256':'6cf2b7b67509ae730aa975e3b6e91701b0724e94e5b451072ed77a189b292219',
        'seed':4242,'training_batches':3,'batch_size':32,'rows':rows,'lambda_pixel':value,
        'lambda_content':1.,'lambda_adv_B':.005,'lambda_adv_A':0.,
        'policy':'Median full-G norm(grad VGG L1)/norm(grad pixel L1) at source; initial scale heuristic, not optimum.',
        'validation_used':False,'optimizer_updates':0,'weights_BN_RNG_restored':True,
        'device':str(dev),'torch':str(torch.__version__),'GPU':torch.cuda.get_device_name(0),
        'elapsed_seconds':time.perf_counter()-started}
out.write_text(json.dumps(report,indent=2),encoding='utf8')
print('Fixed lambda_pixel:',value,'Saved',out,'seconds',report['elapsed_seconds'],flush=True)
