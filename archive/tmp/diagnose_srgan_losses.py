import os,json,ast,math
from pathlib import Path
os.environ['MPLBACKEND']='Agg'
print('Loading diagnostic dependencies...',flush=True)
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision.models import vgg19,VGG19_Weights

ROOT=Path(__file__).resolve().parents[1]
run=ROOT/'outputs/lesson_14_srgan/kaggle_srgan_b32_20261030T051225Z_05138741'
out=ROOT/'outputs/code_audit/srgan_run63_loss_diagnostic.json'
nb=json.loads((ROOT/'lesson_14_srgan_kaggle_batch32.ipynb').read_text(encoding='utf-8'))
space=globals()
for name in ['ResidualBlock','UpsampleBlock','SRResNet','DiscriminatorBlock','SRGANDiscriminator','VGG54']:
    for c in nb['cells']:
        if c['cell_type']!='code':continue
        for node in ast.parse(''.join(c['source'])).body:
            if isinstance(node,ast.ClassDef) and node.name==name:
                exec(compile(ast.Module(body=[node],type_ignores=[]),'<class_only>','exec'),space)
device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
torch.backends.cudnn.conv.fp32_precision='ieee'
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
ids=json.loads((run/'div2k_750_50_seed42.json').read_text(encoding='utf-8'))['train_ids'][:32]
lr_batch=[];hr_batch=[]
for image_id in ids:
    with Image.open(ROOT/'data/DIV2K/DIV2K_train_HR'/f'{image_id}.png') as im:hr=im.convert('RGB')
    with Image.open(ROOT/'data/DIV2K/DIV2K_train_LR_bicubic/X4'/f'{image_id}x4.png') as im:lr=im.convert('RGB')
    w,h=lr.size;x,y=(w-24)//2,(h-24)//2
    def t(im):return torch.from_numpy(np.array(im,copy=True)).permute(2,0,1).float()/255
    lr_batch.append(t(lr.crop((x,y,x+24,y+24))))
    hr_batch.append(t(hr.crop((4*x,4*y,4*(x+24),4*(y+24)))))
lr=torch.stack(lr_batch).to(device);hr=torch.stack(hr_batch).to(device)
vgg=VGG54().to(device).eval().requires_grad_(False)
results=[]
def norm(t):return t.double().norm().item()
def cosine(a,b):return (a.double().flatten()@b.double().flatten()).item()/max(norm(a)*norm(b),1e-30)
def buffer_snapshot(net):return {k:v.detach().clone() for k,v in net.named_buffers()}
def restore(net,buffers):
    with torch.no_grad():
        for k,v in net.named_buffers():v.copy_(buffers[k])

for filename in ['best_psnr.pt','best_lpips.pt','last.pt']:
    print('Diagnostic:',filename,flush=True)
    c=torch.load(run/filename,map_location='cpu',weights_only=True)
    epoch=c['epoch'];G=SRResNet().to(device);G.load_state_dict(c['G'])
    D=SRGANDiscriminator().to(device);D.load_state_dict(c['D']);del c
    G.eval().requires_grad_(False);D.eval().requires_grad_(False)
    buffers=buffer_snapshot(D)
    with torch.no_grad():sr_all=G(lr)
    # Test split real/fake BN versus a mixed batch, holding all weights/buffers fixed.
    mixed={}
    for dmode in ['train','eval']:
        restore(D,buffers);D.train(dmode=='train')
        with torch.no_grad():
            logits=D(torch.cat([hr,sr_all],dim=0))
            real,fake=logits[:32],logits[32:]
            mixed[dmode]={'real_prob':real.sigmoid().mean().item(),
                'fake_prob':fake.sigmoid().mean().item(),
                'D_loss':(.5*(F.binary_cross_entropy_with_logits(real,torch.ones_like(real))+
                    F.binary_cross_entropy_with_logits(fake,torch.zeros_like(fake)))).item()}
        del logits,real,fake
    restore(D,buffers)
    # Gradients with respect to SR pixels only. No G/D/VGG parameter updates.
    sr=sr_all[:4].detach().clone().requires_grad_(True)
    target=hr[:4]
    with torch.no_grad():
        target_pre=vgg.features[:-1]((target-vgg.mean)/vgg.std)
        target_post=F.relu(target_pre)
    pre=vgg.features[:-1]((sr-vgg.mean)/vgg.std)
    post=F.relu(pre)
    content=F.mse_loss(post,target_post)
    content_value=content.item()
    gc=torch.autograd.grad(content,sr)[0]
    del pre,post,content
    pre=vgg.features[:-1]((sr-vgg.mean)/vgg.std)
    reference_l1=F.l1_loss(pre,target_pre)
    reference_l1_value=reference_l1.item()
    gl1=torch.autograd.grad(reference_l1,sr)[0]
    pixel=F.mse_loss(sr,target);pixel_value=pixel.item()
    gp=torch.autograd.grad(pixel,sr)[0]
    adv={}
    for dmode in ['train','eval']:
        restore(D,buffers);D.train(dmode=='train')
        score=D(sr)
        la=F.binary_cross_entropy_with_logits(score,torch.ones_like(score))
        ga=torch.autograd.grad(la,sr)[0]
        adv[dmode]={'loss':la.item(),'SR_gradient_norm_unweighted':norm(ga),
            'weighted_adv_over_content_grad_norm':.001*norm(ga)/norm(gc),
            'cosine_with_pixel_MSE_gradient':cosine(ga,gp)}
        del score,la,ga
    restore(D,buffers)
    assert all(torch.equal(v,buffers[k]) for k,v in D.named_buffers())
    assert all(p.grad is None for net in [G,D,vgg] for p in net.parameters())
    results.append({'epoch':epoch,'mixed_real_fake_batch32plus32':mixed,
        'gradient_probe_ids':ids[:4],'SR_raw_min':sr.min().item(),'SR_raw_max':sr.max().item(),
        'SR_fraction_outside_0_1':((sr<0)|(sr>1)).float().mean().item(),
        'pixel_MSE':pixel_value,'current_content_loss':content_value,'current_content_SR_grad_norm':norm(gc),
        'current_content_pixel_gradient_cosine':cosine(gc,gp),
        'alternative_before_relu_L1_value':reference_l1_value,'alternative_before_relu_L1_SR_grad_norm':norm(gl1),
        'alternative_L1_pixel_gradient_cosine':cosine(gl1,gp),'adversarial':adv})
    print(json.dumps(results[-1],indent=2),flush=True)
    del G,D,buffers,sr,sr_all,target_pre,target_post,pre,reference_l1,pixel,gc,gl1,gp
    if device.type=='cuda':torch.cuda.empty_cache()
report={'device':str(device),'image_ids':ids,'gradient_wrt':'SR tensor, not G parameters',
    'optimizer_steps':0,'BN_buffers_restored':True,'results':results}
out.write_text(json.dumps(report,indent=2),encoding='utf-8')
print('SAVED',out,flush=True)
