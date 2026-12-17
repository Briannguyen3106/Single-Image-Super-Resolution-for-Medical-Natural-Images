"""Frozen differentiable guidance and independent WFLW evaluation. No execution on import."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def frozen(model):
    return model.eval().requires_grad_(False)


class Guidance(nn.Module):
    def __init__(self, weights):
        super().__init__()
        from .fan68_arch import FAN
        self.net=frozen(FAN(4))
        self.net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)

    def forward(self, image):
        # Native FAN RGB[0,1], input256. No NumPy, detection, argmax or detach on SR.
        image=F.interpolate(image.float().clamp(0,1),size=(256,256),mode='bilinear',align_corners=False)
        return self.net(image)[-1]


def heatmap_loss(predicted,target,minimum_peak=.15):
    """Relative heatmap energy keeps the coefficient meaningful across landmark channels.

    Confidence comes ONLY from HR. The SR branch cannot opt out by predicting low confidence.
    This normalization is our adaptation, not the original paper's loss scale.
    """
    target=target.detach().float()
    predicted=predicted.float()
    good=(target.flatten(2).amax(-1)>=minimum_peak).float()
    if not good.any():raise RuntimeError('HR không có landmark đủ tin cậy trong batch; dừng để kiểm tra dữ liệu.')
    relative=(predicted-target).square().sum((-1,-2))/target.square().sum((-1,-2)).clamp_min(1e-6)
    return (relative*good).sum()/good.sum(),float(good.mean().detach())


class VGGFeatures(nn.Module):
    def __init__(self,weights):
        super().__init__()
        from torchvision.models.vgg import make_layers,cfgs
        self.net=frozen(make_layers(cfgs['E'])[:17])
        self.net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1))

    def forward(self,image):
        output=[];x=(image.float().clamp(0,1)-self.mean)/self.std
        for i,layer in enumerate(self.net):
            x=layer(x)
            if i in (2,7,16):output.append(x.clone())  # BEFORE each following in-place ReLU
        return output


def perceptual_loss(sr_features,hr_features):
    return sum(F.l1_loss(x,y.detach()) for x,y in zip(sr_features,hr_features))/len(sr_features)


class IndependentLandmarks(nn.Module):
    """Different architecture/weights (98-point Adaptive Wing FAN); never used as training loss."""
    def __init__(self,weights):
        super().__init__()
        from .fan98_arch import FAN
        self.net=frozen(FAN(num_modules=4,num_landmarks=98,device='cpu'))
        state=torch.load(weights,map_location='cpu',weights_only=True)['state_dict']
        self.net.load_state_dict(state,strict=True)

    def forward(self,image):
        x=F.interpolate(image.float().clamp(0,1),size=(256,256),mode='bilinear',align_corners=False)
        outputs,_=self.net(x)
        return outputs[-1][:,:98]


def heatmap_points(m):
    flat=m.float().flatten(2);scores,idx=flat.max(-1)
    h,w=m.shape[-2:]
    xy=torch.stack((idx%w,idx//w),-1).float()+.5
    dx=flat.gather(2,(idx+1).clamp(max=h*w-1).unsqueeze(-1)).squeeze(-1)-flat.gather(2,(idx-1).clamp(min=0).unsqueeze(-1)).squeeze(-1)
    dy=flat.gather(2,(idx+w).clamp(max=h*w-1).unsqueeze(-1)).squeeze(-1)-flat.gather(2,(idx-w).clamp(min=0).unsqueeze(-1)).squeeze(-1)
    xy=xy+torch.stack((dx.sign(),dy.sign()),-1)*.25
    scores=torch.where(torch.isfinite(flat).all(-1),scores,torch.full_like(scores,-1))
    return xy,scores


def point_errors(hr,hc,sr,sc,side=64,threshold=.15):
    """Width-normalized errors; failed SR points get penalty1 instead of being omitted."""
    valid=(hc>=threshold)&(hr[...,0]>1)&(hr[...,0]<side-1)&(hr[...,1]>1)&(hr[...,1]<side-1)
    sr_valid=(sc>=threshold)&torch.isfinite(sr).all(-1)
    width=(hr[:,:33,0].amax(1)-hr[:,:33,0].amin(1)).clamp_min(side*.25)
    error=(sr-hr).norm(dim=-1)/width[:,None]
    error=torch.where(sr_valid,error.clamp(max=1),torch.ones_like(error))
    groups={'eyes':slice(60,76),'nose':slice(51,60),'mouth':slice(76,96)}
    rows=[]
    for i in range(hr.shape[0]):
        row={};all_values=[];failures=[]
        for name,indices in groups.items():
            mask=valid[i,indices];values=error[i,indices][mask]
            row[name+'_nme']=float(values.mean()) if len(values) else None
            row[name+'_hr_points']=int(mask.sum())
            all_values.extend(values.cpu().tolist())
            failures.extend((~sr_valid[i,indices][mask]).cpu().tolist())
        row['face_nme']=float(np.mean(all_values)) if all_values else None
        row['sr_point_failure_rate']=float(np.mean(failures)) if failures else None
        row['hr_point_coverage']=sum(row[n+'_hr_points'] for n in groups)/45
        rows.append(row)
    return rows


def landmark_errors(hr_map,sr_map,threshold=.15):
    hr,hc=heatmap_points(hr_map);sr,sc=heatmap_points(sr_map)
    return point_errors(hr,hc,sr,sc,side=hr_map.shape[-1],threshold=threshold)


def load_lpips(weights):
    import lpips
    model=lpips.LPIPS(net='alex',version='0.1',pnet_rand=True,pretrained=True,
                     model_path=str(weights/'lpips_alex_v01.pth'),verbose=False)
    trunk=torch.load(weights/'alexnet_features.pt',map_location='cpu',weights_only=True)
    model.net.load_state_dict({key:trunk[key.split('.',1)[1]] for key in model.net.state_dict()},strict=True)
    return frozen(model)


def cpu_quality(hr,sr):
    from skimage.metrics import structural_similarity
    hr=hr.astype(np.float32);sr=sr.astype(np.float32)
    mse=float(np.mean((hr.astype(np.float64)-sr.astype(np.float64))**2))
    _,mapping=structural_similarity(hr,sr,data_range=1.,channel_axis=-1,gaussian_weights=True,
        sigma=1.5,win_size=11,use_sample_covariance=False,K1=.01,K2=.03,full=True)
    return {'PSNR_dB':-10*math.log10(max(mse,1e-12)),'SSIM':float(np.mean(mapping,dtype=np.float64))}


@torch.inference_mode()
def tiled(model,low,device,core=192,halo=48):
    h,w=low.shape[:2];output=np.empty((h*4,w*4,3),np.float32)
    for y in range(0,h,core):
        for x in range(0,w,core):
            bottom,right=min(h,y+core),min(w,x+core)
            y0,x0=max(0,y-halo),max(0,x-halo);y1,x1=min(h,bottom+halo),min(w,right+halo)
            tensor=torch.from_numpy(np.ascontiguousarray(low[y0:y1,x0:x1].transpose(2,0,1))).unsqueeze(0).float().to(device)/255
            pred=model(tensor)[0,:,4*(y-y0):4*(bottom-y0),4*(x-x0):4*(right-x0)]
            output[y*4:bottom*4,x*4:right*4]=pred.clamp(0,1).permute(1,2,0).cpu().numpy()
    return output


def acceptance(baseline,candidate,best):
    checks={'complete':candidate.get('complete',False),
        'same_cases':candidate.get('coverage')==baseline.get('coverage'),
        'hr_targets_reliable':candidate['face']['hr_point_coverage']>=.80,
        'face_structure_improved':candidate['face']['face_nme']<baseline['face']['face_nme'],
        'nose_improved':candidate['face']['nose_nme']<baseline['face']['nose_nme'],
        'eyes_preserved':candidate['face']['eyes_nme']<=baseline['face']['eyes_nme']+1e-6,
        'mouth_preserved':candidate['face']['mouth_nme']<=baseline['face']['mouth_nme']+1e-6,
        'failures_preserved':candidate['face']['sr_point_failure_rate']<=baseline['face']['sr_point_failure_rate']+1e-6,
        'face_lpips_preserved':candidate['face']['LPIPS']<=baseline['face']['LPIPS']+1e-6,
        'natural_lpips_preserved':candidate['natural']['LPIPS']<=baseline['natural']['LPIPS']+1e-6,
        'best_structure_so_far':candidate['face']['face_nme']<best['face']['face_nme']}
    for size,base in baseline['face_by_lr_size'].items():
        checks['structure_lr'+size]=candidate['face_by_lr_size'][size]['face_nme']<=base['face_nme']+1e-6
    return all(checks.values()),checks
