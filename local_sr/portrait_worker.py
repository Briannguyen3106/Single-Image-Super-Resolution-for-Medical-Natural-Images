"""Isolated pretrained RestoreFormer++ inference. No training or dependency installation."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import types

import numpy as np
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]


def main(source,target,metadata):
    started = perf_counter()
    import cv2
    import torchvision.transforms.functional as functional
    compat=types.ModuleType('torchvision.transforms.functional_tensor')
    compat.rgb_to_grayscale=functional.rgb_to_grayscale
    sys.modules.setdefault(compat.__name__,compat)
    from facexlib.utils.face_restoration_helper import FaceRestoreHelper
    from local_sr.vendor.restoreformerpp import VQVAEGANMultiHeadTransformer
    assets=ROOT/'outputs/pretrained/restoreformerpp'
    manifest=json.loads((assets/'manifest.json').read_text('utf-8'))
    architecture = ROOT/'local_sr/vendor/restoreformerpp.py'
    with architecture.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest() == manifest['assets']['architecture']['sha256']
    for name in ['generator.pth','detection_Resnet50_Final.pth','parsing_parsenet.pth']:
        with (assets/name).open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        assert digest==manifest['assets'][name]['sha256'],name
    torch.set_num_threads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    pixels=np.array(Image.open(source).convert('RGB'));bgr=np.ascontiguousarray(pixels[:,:,::-1])
    helper=FaceRestoreHelper(1,face_size=512,crop_ratio=(1,1),det_model='retinaface_resnet50',
                             save_ext='png',use_parse=True,device=device,model_rootpath=str(assets))
    helper.read_image(bgr)
    h,w=pixels.shape[:2]
    resize=int(min(h,w)*min(1.,1600/max(h,w)))
    helper.get_face_landmarks_5(resize=max(32,resize),eye_dist_threshold=5)
    helper.align_warp_face()
    count=len(helper.cropped_faces)
    if not count:
        Image.fromarray(pixels).save(target)
        metadata.write_text(json.dumps({'faces_restored':0,'notice':'Không tìm thấy mặt đủ rõ; giữ nguyên ảnh SRGAN.','device':str(device),'regions':[],
            'outside_regions_exact_SR':True,'restoration_seconds':round(perf_counter()-started,3),
            'checkpoint_sha256':manifest['assets']['generator.pth']['sha256']},ensure_ascii=False),encoding='utf-8')
        return
    # The detector is no longer needed. Release its GPU memory before the face generator.
    helper.face_det.cpu();gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    model=VQVAEGANMultiHeadTransformer(head_size=4,ex_multi_scale_num=1)
    model.load_state_dict(torch.load(assets/'generator.pth',map_location='cpu',weights_only=True),strict=True)
    model.eval().requires_grad_(False).to(device)
    evidence=target.parent/'portrait_faces';evidence.mkdir(exist_ok=True)
    with torch.inference_mode():
        for index,crop in enumerate(helper.cropped_faces):
            tensor=torch.from_numpy(np.ascontiguousarray(crop[:,:,::-1].transpose(2,0,1))).float().div_(255).sub_(.5).div_(.5).unsqueeze(0).to(device)
            output=model(tensor)[0]
            if not torch.isfinite(output).all():raise RuntimeError('Model phục hồi mặt trả giá trị không hợp lệ.')
            rgb=np.rint(output[0].float().cpu().permute(1,2,0).clamp(-1,1).add(1).mul(127.5).numpy()).clip(0,255).astype(np.uint8)
            restored=np.ascontiguousarray(rgb[:,:,::-1])
            helper.add_restored_face(restored)
            Image.fromarray(np.ascontiguousarray(crop[:,:,::-1])).save(evidence/f'{index:02d}_source.png')
            Image.fromarray(rgb).save(evidence/f'{index:02d}_restored.png')
    model.cpu();del model;gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    helper.get_inverse_affine(None)
    # Paste only parsed facial regions onto the existing SRGAN output.
    output=helper.paste_faces_to_input_image(upsample_img=bgr.copy())
    rgb=np.ascontiguousarray(output[:,:,::-1]).astype(np.uint8)
    assert rgb.shape==pixels.shape
    regions=[];support=np.zeros((h,w),dtype=bool)
    corners=np.array([[[0.,0.],[512.,0.],[512.,512.],[0.,512.]]],dtype=np.float32)
    for inverse in helper.inverse_affine_matrices:
        points=cv2.transform(corners,inverse)[0]
        x0,y0=np.floor(points.min(0)-2).astype(int);x1,y1=np.ceil(points.max(0)+2).astype(int)
        x0,y0=max(0,x0),max(0,y0);x1,y1=min(w,x1),min(h,y1)
        support[y0:y1,x0:x1]=True;regions.append([int(x0),int(y0),int(x1),int(y1)])
    rgb[~support]=pixels[~support]
    Image.fromarray(rgb).save(target)
    result={'faces_restored':count,'device':str(device),'regions':regions,
            'outside_regions_exact_SR':bool(np.array_equal(rgb[~support],pixels[~support])),
            'notice':f'Đã phục hồi {count} khuôn mặt bằng RestoreFormer++.',
            'source':'SRGAN145k RGB x4; FFHQ-aligned512; normalize[-1,1]; original authors generator',
            'restoration_seconds':round(perf_counter()-started,3),
            'peak_cuda_allocated_MiB':round(torch.cuda.max_memory_allocated()/1024**2,1) if device.type=='cuda' else 0,
            'architecture_commit':manifest['assets']['architecture']['commit'],
            'checkpoint_sha256':manifest['assets']['generator.pth']['sha256']}
    metadata.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--metadata',type=Path,required=True)
    args=parser.parse_args()
    try:main(args.source,args.output,args.metadata)
    except Exception as error:
        args.metadata.write_text(json.dumps({'error':str(error)},ensure_ascii=False),encoding='utf-8');raise
