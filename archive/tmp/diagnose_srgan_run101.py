"""Read-only checkpoint diagnosis: forward/autograd, zero optimizer updates."""
import ast,json,os
from pathlib import Path
os.environ['MPLBACKEND']='Agg'
print('Loading diagnosis dependencies...',flush=True)
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision.models import vgg19,VGG19_Weights
ROOT=Path(__file__).resolve().parents[1]
run=ROOT/'outputs/lesson_18_srgan_basicsr_best/kaggle_srgan_basicsr_best_b32_20261031T170354Z_7348d6aa'
nb=json.loads((ROOT/'lesson_18_srgan_basicsr_loss_best_b32.ipynb').read_text(encoding='utf8'))
for c in nb['cells']:
    if c['cell_type']!='code':continue
    for node in ast.parse(''.join(c['source'])).body:
        if isinstance(node,ast.ClassDef) and node.name in ['ResidualBlock','UpsampleBlock','SRResNet','DiscriminatorBlock','SRGANDiscriminator','VGG54']:
            exec(compile(ast.Module(body=[node],type_ignores=[]),'<class_only>','exec'),globals())
torch.set_num_threads(4)
torch.backends.cudnn.conv.fp32_precision='ieee'
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
ids=json.loads((run/'div2k_750_50_seed42.json').read_text())['train_ids'][:32]
lr_batch=[];hr_batch=[]
for image_id in ids:
    with Image.open(ROOT/'data/DIV2K/DIV2K_train_LR_bicubic/X4'/f'{image_id}x4.png') as im:lo=im.convert('RGB')
    with Image.open(ROOT/'data/DIV2K/DIV2K_train_HR'/f'{image_id}.png') as im:hi=im.convert('RGB')
    x,y=(lo.width-24)//2,(lo.height-24)//2
    def t(image):return torch.from_numpy(np.array(image,copy=True)).permute(2,0,1).float()/255
    lr_batch.append(t(lo.crop((x,y,x+24,y+24))))
    hr_batch.append(t(hi.crop((4*x,4*y,4*(x+24),4*(y+24)))))
lr=torch.stack(lr_batch).to(device);hr=torch.stack(hr_batch).to(device)
vgg=VGG54().to(device).eval().requires_grad_(False)
with torch.no_grad():features_hr=vgg(hr)
def snapshot(net):return {k:v.detach().clone() for k,v in net.named_buffers()}
def restore(net,values):
    with torch.no_grad():
        for k,v in net.named_buffers():v.copy_(values[k])
def norm(x):return float(x.double().norm())
def cosine(a,b):return float(a.double()@b.double())/max(norm(a)*norm(b),1e-30)
def flat(grads):return torch.cat([g.detach().flatten().cpu() for g in grads])
rows=[]
for filename in ['best_psnr.pt','best_lpips.pt','last.pt']:
    print('Diagnosing',filename,flush=True)
    saved=torch.load(run/filename,map_location='cpu',weights_only=True)
    G=SRResNet().to(device);G.load_state_dict(saved['G'])
    D=SRGANDiscriminator().to(device);D.load_state_dict(saved['D'])
    epoch=saved['epoch'];del saved
    D.requires_grad_(False);G.requires_grad_(False)
    bg,bd=snapshot(G),snapshot(D)
    mode_stats={};outputs={}
    with torch.no_grad():
        for mode in ['eval','train']:
            restore(G,bg);G.train(mode=='train');sr=G(lr);outputs[mode]=sr
            residual=sr-hr;bias=residual.mean(dim=(2,3),keepdim=True)
            mode_stats[mode]={'pixel_mse':F.mse_loss(sr,hr).item(),
                'VGG_content_L1':F.l1_loss(vgg(sr),features_hr).item(),
                'pixel_L1':F.l1_loss(sr,hr).item(),
                'fraction_outside_0_1':((sr<0)|(sr>1)).float().mean().item(),
                'mean_color_bias_mse':bias.square().mean().item(),
                'residual_after_per_image_color_bias_removal_mse':(residual-bias).square().mean().item()}
        mode_gap=(outputs['train']-outputs['eval']).abs().mean().item()
        d_stats={}
        for mode in ['train','eval']:
            restore(D,bd);D.train(mode=='train')
            real=D(hr);fake=D(outputs['eval'])
            d_stats[mode]={'real_probability':real.sigmoid().mean().item(),
                'fake_probability':fake.sigmoid().mean().item(),
                'loss_D':((F.binary_cross_entropy_with_logits(real,torch.ones_like(real))+
                    F.binary_cross_entropy_with_logits(fake,torch.zeros_like(fake)))).item()}
            del real,fake
    del outputs,sr,residual,bias
    restore(G,bg);restore(D,bd)
    G.requires_grad_(True);G.train();D.train()
    parameters=list(G.parameters());names=[k for k,_ in G.named_parameters()]
    sr=G(lr[:4]);pixel=F.l1_loss(sr,hr[:4]);content=F.l1_loss(vgg(sr),features_hr[:4])
    gc_raw=torch.autograd.grad(content,parameters,retain_graph=True)
    gp_raw=torch.autograd.grad(pixel,parameters,retain_graph=True)
    logits=D(sr);adv=F.binary_cross_entropy_with_logits(logits,torch.ones_like(logits))
    ga_raw=torch.autograd.grad(adv,parameters)
    gc,gp,ga=flat(gc_raw),flat(gp_raw),flat(ga_raw)
    j=names.index('output.weight')
    gradients={'batch':4,'parameter_tensors':len(parameters),'parameter_scalars':gc.numel(),
        'content_loss':content.item(),'pixel_L1':pixel.item(),'adversarial_loss':adv.item(),
        'content_gradient_norm':norm(gc),
        'weighted_pixel_gradient_norm':.01*norm(gp),
        'weighted_pixel_over_content_gradient_norm':.01*norm(gp)/max(norm(gc),1e-30),'weighted_adv_gradient_norm':.005*norm(ga),
        'weighted_adv_over_content_gradient_norm':.005*norm(ga)/max(norm(gc),1e-30),
        'cosine_content_vs_pixel':cosine(gc,gp),
        'cosine_adv_vs_pixel':cosine(ga,gp),
        'cosine_combined_vs_pixel':cosine(gc+.005*ga+.01*gp,gp),
        'output_weight_adv_over_content':.005*norm(ga_raw[j])/max(norm(gc_raw[j]),1e-30)}
    restore(G,bg);restore(D,bd)
    assert all(torch.equal(v,bg[k]) for k,v in G.named_buffers())
    assert all(torch.equal(v,bd[k]) for k,v in D.named_buffers())
    assert all(p.grad is None for net in [G,D,vgg] for p in net.parameters())
    row={'checkpoint':filename,'epoch':epoch,'fixed_32_training_crops':mode_stats,
        'G_train_eval_mean_abs_gap':mode_gap,'D_modes_on_same_HR_and_G_eval_SR':d_stats,
        'gradient_probe_G_train_D_train':gradients}
    rows.append(row);print(json.dumps(row,indent=2),flush=True)
    del G,D,bg,bd,sr,parameters,content,pixel,adv,logits,gc,gp,ga,gc_raw,gp_raw,ga_raw
    if device.type=='cuda':torch.cuda.empty_cache()
report={'device':str(device),'training_ids':ids,'gradient_ids':ids[:4],
    'optimizer_updates':0,'BN_buffers_restored':True,'parameter_grad_fields_untouched':True,
    'lambda_pixel':.01,'lambda_content':1.,'lambda_adv':.005,
    'scope':'Fixed center crops, batch32 mode comparison and batch4 full G gradients. Not all training batches; no causal attribution from this probe alone.',
    'results':rows}
out=ROOT/'outputs/code_audit/srgan_run101_gradient_diagnostic.json'
out.write_text(json.dumps(report,indent=2),encoding='utf8')
print('SAVED',out,flush=True)
