"""Read-only visual diagnosis on three selected validation center regions."""
import ast,json,os
from pathlib import Path
os.environ['MPLBACKEND']='Agg'
import numpy as np
import torch
from torch import nn
from PIL import Image
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
audit=json.loads((ROOT/'outputs/code_audit/srgan_run101_audit.json').read_text())
run=Path(audit['run_dir'])
nb=json.loads((ROOT/'lesson_18_srgan_basicsr_loss_best_b32.ipynb').read_text(encoding='utf8'))
classes=[]
for c in nb['cells']:
    if c['cell_type']=='code':
        classes += [node for node in ast.parse(''.join(c['source'])).body
                    if isinstance(node,ast.ClassDef) and node.name in ['ResidualBlock','UpsampleBlock','SRResNet']]
exec(compile(ast.Module(body=classes,type_ignores=[]),'<architecture_definitions>','exec'),globals())
torch.set_num_threads(4)
torch.backends.cudnn.conv.fp32_precision='ieee'
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
models=[]
for filename in ['best_psnr.pt','best_lpips.pt','last.pt']:
    c=torch.load(run/filename,map_location='cpu',weights_only=True)
    g=SRResNet().to(device).eval().requires_grad_(False);g.load_state_dict(c['G'],strict=True)
    models.append(g);del c
ids=audit['representative_ids_for_visuals']
fig,axes=plt.subplots(len(ids),4,figsize=(12,3.5*len(ids)),squeeze=False)
rows=[]
for row,image_id in enumerate(ids):
    print('Visual region',image_id,flush=True)
    with Image.open(ROOT/'data/DIV2K/DIV2K_train_LR_bicubic/X4'/f'{image_id}x4.png') as im:
        lr=np.array(im.convert('RGB'),copy=True)
    with Image.open(ROOT/'data/DIV2K/DIV2K_train_HR'/f'{image_id}.png') as im:
        hr=np.array(im.convert('RGB'),copy=True)
    h,w=lr.shape[:2];x,y=(w-48)//2,(h-48)//2
    def context_tensor(halo):
        left,top=max(0,x-halo),max(0,y-halo)
        right,bottom=min(w,x+48+halo),min(h,y+48+halo)
        t=torch.from_numpy(lr[top:bottom,left:right]).permute(2,0,1)[None].float().to(device)/255
        return t,(4*(y-top),4*(x-left))
    images=[];errors=[]
    with torch.inference_mode():
        a,offset_a=context_tensor(48);b,offset_b=context_tensor(64)
        for g in models:
            ya,xa=offset_a;yb,xb=offset_b
            first=g(a)[:,:,ya:ya+192,xa:xa+192].cpu()
            second=g(b)[:,:,yb:yb+192,xb:xb+192].cpu()
            error=(first-second).abs().max().item();errors.append(error)
            assert torch.allclose(first,second,atol=1e-4,rtol=1e-3), (image_id,error)
            images.append(first.clamp(0,1)[0].permute(1,2,0).numpy())
        del a,b,first,second
    images.append(hr[4*y:4*y+192,4*x:4*x+192].astype(np.float32)/255)
    for col,(im,title) in enumerate(zip(images,['SRResNet best792','SRGAN best71','SRGAN last101','HR'])):
        ax=axes[row,col];ax.imshow(im,interpolation='nearest');ax.set_title(title);ax.set_xticks([]);ax.set_yticks([])
        if col==0:ax.set_ylabel('Image '+image_id,fontsize=12)
    rows.append({'image_id':image_id,'crop_xy_LR':[x,y],'crop_size_HR':192,'context_parity_maxabs_by_model':errors})
fig.suptitle('Validation center crops with context; representative cases, not a full-set visual rating',fontsize=12)
fig.tight_layout(rect=[0,0,1,.97])
out=ROOT/'outputs/code_audit/srgan_run101_representative_crops.png'
fig.savefig(out,dpi=140);plt.close(fig)
(ROOT/'outputs/code_audit/srgan_run101_visual_audit.json').write_text(json.dumps({
    'device':str(device),'selection':'0007 common preview; largest/smallest PSNR loss vs source; largest LPIPS gain, deduplicated',
    'scope':'Selected 192x192 HR center regions, LR context48 checked against64; not a new full-image benchmark.',
    'models_eval':True,'optimizer_updates':0,'rows':rows,'image':str(out)},indent=2),encoding='utf8')
print('Saved',out,flush=True)
