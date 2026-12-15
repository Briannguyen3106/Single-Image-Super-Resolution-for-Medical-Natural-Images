"""Prepare offline Kaggle inputs; no model forward or training."""
import hashlib
from io import BytesIO
import importlib.util
import json
from pathlib import Path
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile, ZIP_STORED

import torch

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).parent
ASSETS=ROOT/'outputs/pretrained/face_sr'
G_SHA='3f3902404cb7a3667b046097901f7de8de1d371f877a7cc67f5151e971229d33'
URLS={
    'fan68.pth':'https://www.adrianbulat.com/downloads/python-fan/2DFAN4-11f355bf06.pth.tar',
    'fan98.pth':'https://github.com/xinntao/facexlib/releases/download/v0.1.0/alignment_WFLW_4HG.pth',
}


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def download(item):
    name,url=item;target=ASSETS/name
    if not target.exists():
        request=urllib.request.Request(url,headers={'User-Agent':'SRGAN-face-project/1.0'})
        partial=target.with_suffix('.part')
        with urllib.request.urlopen(request,timeout=60) as response,partial.open('wb') as f:
            shutil.copyfileobj(response,f,1024**2)
        partial.replace(target)
    return {'name':name,'url':url,'sha256':sha(target),'bytes':target.stat().st_size}


def load_class(path,name):
    spec=importlib.util.spec_from_file_location(path.stem,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return getattr(module,name)


def main():
    torch.set_num_threads(2)
    HERE.mkdir(parents=True,exist_ok=True);ASSETS.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:downloads=list(pool.map(download,URLS.items()))
    cache=ROOT/'outputs/research/face_structure_20261211'
    fan68=cache/'FAN/face_alignment/models/fan.py'
    shutil.copy2(fan68,HERE/'fan68_arch.py')
    shutil.copy2(cache/'FAN/LICENSE',HERE/'LICENSE.FAN.txt')
    installed=ROOT/'.venv-gfpgan/Lib/site-packages'
    # cv2 is used only by the convenience get_landmarks wrapper, never by native forward.
    awing=(installed/'facexlib/alignment/awing_arch.py').read_text('utf-8')
    (HERE/'fan98_arch.py').write_text(awing.replace('import cv2\n',''),encoding='utf-8')
    shutil.copy2(installed/'facexlib-0.3.0.dist-info/LICENSE',HERE/'LICENSE.FaceXLib.txt')
    shutil.copy2(ROOT/'local_sr/model_arch.py',HERE/'model_arch.py')
    shutil.copy2(ROOT/'local_sr/LICENSE.BasicSR.txt',HERE/'LICENSE.BasicSR.txt')
    # Strict deserialization/architecture checks only; no forward pass.
    for name,arch,kwargs in [('fan68.pth','fan68_arch.py',{'num_modules':4}),
                             ('fan98.pth','fan98_arch.py',{'num_modules':4,'num_landmarks':98,'device':'cpu'})]:
        state=torch.load(ASSETS/name,map_location='cpu',weights_only=True)
        if name=='fan98.pth':state=state['state_dict']
        model=load_class(HERE/arch,'FAN')(**kwargs)
        model.load_state_dict(state,strict=True)
        assert all(torch.isfinite(t).all() for t in state.values())
        del model,state
    g=ROOT/'outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261123T030650Z_u0169957/payload/best.pt'
    assert sha(g)==G_SHA
    with ZipFile(ROOT/'deliverables/kaggle/lesson25_best995k_pretrain_input.zip') as z:
        vgg=torch.load(BytesIO(z.read('vgg19_conv5_4.pt')),map_location='cpu',weights_only=True)
        vgg={k:v for k,v in vgg.items() if int(k.split('.')[0])<=16}
        torch.save(vgg,ASSETS/'vgg19_block3.pth')
    old=ROOT/'archive/deliverables/kaggle/text_sr_v2_inputs.zip'
    extra={}
    with ZipFile(old) as z:
        for name in z.namelist():
            if name in ('alexnet_features.pt','lpips_alex_v01.pth') or name.startswith('vendor/'):
                if name.startswith('vendor/') or 'alex' in name:extra[name]=z.read(name)
    files={'srgan145k.pt':g,'fan68.pth':ASSETS/'fan68.pth','fan98.pth':ASSETS/'fan98.pth',
           'vgg19_block3.pth':ASSETS/'vgg19_block3.pth',
           'split.json':ROOT/'data/splits/div2k_750_50_seed42.json'}
    split=json.loads(files['split.json'].read_text('utf-8'));inventory={}
    for identifier in split['train_ids']+split['val_ids']:
        filename=identifier+'x4.png'
        path=ROOT/'data/DIV2K/DIV2K_train_LR_bicubic/X4'/filename
        inventory[filename]={'sha256':sha(path),'bytes':path.stat().st_size}
    for identifier in split['val_ids']:
        filename=identifier+'.png';path=ROOT/'data/DIV2K/DIV2K_train_HR'/filename
        inventory[filename]={'sha256':sha(path),'bytes':path.stat().st_size}
    save_json(HERE/'div2k_inventory.json',inventory)
    files['div2k_inventory.json']=HERE/'div2k_inventory.json'
    reference=ROOT/'outputs/evaluation/final_20261210/quality_summary.json'
    files['recorded_official100.json']=reference
    # Include the existing official100 images to avoid a fourth Kaggle Input/download.
    for directory in ['DIV2K_valid_HR','DIV2K_valid_LR_bicubic/X4']:
        for p in sorted((ROOT/'data/DIV2K'/directory).glob('*.png')):
            files['evaluation/'+directory+'/'+p.name]=p
    assert sum(k.startswith('evaluation/') for k in files)==200
    descriptions={name:{'sha256':sha(path),'bytes':path.stat().st_size} for name,path in files.items()}
    descriptions.update({name:{'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)} for name,data in extra.items()})
    manifest={'kind':'face_sr_inputs_v1','source_G_sha256':G_SHA,'files':descriptions,'downloads':downloads,
        'FAN68_commit':'608505febb47082eb83c2e54254294b3044d976f','FAN98_source':'facexlib0.3.0 installed wheel; original class bodies unchanged; unused cv2 import omitted',
        'strict_model_loads_passed':True,'forward_executed':False,'training_executed':False,
        'dataset_reference':'https://data.vision.ee.ethz.ch/cvl/DIV2K/; evaluation images copied unchanged',
        'perceptual':'Official VGG19 convolution tensors indices0..16; unchanged values; RGB ImageNet normalization',
        'lpips':'Official LPIPS0.1.4/Alex0.1 calibration and original AlexNet feature tensors from verified project input'}
    save_json(HERE/'asset_manifest.json',manifest)
    target=ROOT/'deliverables/kaggle/face_sr_inputs.zip'
    target.parent.mkdir(exist_ok=True,parents=True)
    temporary=target.with_suffix('.zip.part')
    with ZipFile(temporary,'w',ZIP_STORED) as z:
        for name,path in sorted(files.items()):z.write(path,name)
        for name,data in sorted(extra.items()):z.writestr(name,data)
        z.writestr('face_sr_manifest.json',json.dumps(manifest,indent=2))
        for name in ['LICENSE.FAN.txt','LICENSE.FaceXLib.txt','LICENSE.BasicSR.txt']:
            z.write(HERE/name,name)
    with ZipFile(temporary) as z:
        assert z.testzip() is None
        for name,info in descriptions.items():
            assert hashlib.sha256(z.read(name)).hexdigest()==info['sha256'],name
    temporary.replace(target)
    summary={'input_zip':str(target.relative_to(ROOT)),'bytes':target.stat().st_size,'sha256':sha(target),
             'strict_loads':True,'training':False,'inference':False}
    save_json(HERE/'assets_ready.json',summary)
    print(json.dumps(summary))


if __name__=='__main__':main()
