"""Prepare the authors' pretrained RestoreFormer++ generator and existing face helpers."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import urllib.request
from time import sleep

import torch

ROOT=Path(__file__).resolve().parents[1]
COMMIT='59d250f45d6b11a3e620d62e6e067ca1288f93a9'
ASSETS=ROOT/'outputs/pretrained/restoreformerpp'
VENDOR=ROOT/'local_sr/vendor'
URL='https://github.com/wzhouxiff/RestoreFormerPlusPlus/releases/download/v1.0.0/RestoreFormer++.ckpt'
HELPERS = {
    'detection_Resnet50_Final.pth': ('https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth', '6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d'),
    'parsing_parsenet.pth': ('https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth', '3d558d8d0e42c20224f13cf5a29c79eba2d59913419f945545d8cf7b72920de2'),
}


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def fetch(url,target):
    if target.exists():return
    target.parent.mkdir(parents=True,exist_ok=True)
    partial=target.with_suffix(target.suffix+'.part')
    request=urllib.request.Request(url,headers={'User-Agent':'SRGAN-project/1.0'})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request,timeout=45) as response,partial.open('wb') as out:
                shutil.copyfileobj(response,out,1024**2)
            partial.replace(target)
            return
        except OSError:
            if attempt == 2: raise
            sleep(attempt + 1)


def main():
    ASSETS.mkdir(parents=True,exist_ok=True);VENDOR.mkdir(parents=True,exist_ok=True)
    (VENDOR/'__init__.py').touch(exist_ok=True)
    base=f'https://raw.githubusercontent.com/wzhouxiff/RestoreFormerPlusPlus/{COMMIT}/'
    fetch(base+'RestoreFormer/modules/vqvae/vqvae_arch.py',VENDOR/'restoreformerpp.py')
    fetch(base+'LICENSE',VENDOR/'LICENSE.RestoreFormerPlusPlus.txt')
    raw=ASSETS/'RestoreFormerPlusPlus.ckpt';fetch(URL,raw)
    assert sha(raw)=='613fe52805f86bf8c2bffff08ae9f7a0b99f408be1bf221767af6183038be3a2', 'Original checkpoint hash mismatch'
    assert sha(VENDOR/'restoreformerpp.py')=='ba4a1275d938a416ea5ce848d7c5418d34cc82ca8d6f1dfb1998a8ed225aa138', 'Architecture hash mismatch'
    original=torch.load(raw,map_location='cpu',weights_only=True)
    assert isinstance(original,dict) and 'state_dict' in original
    state={k.removeprefix('vqvae.'):v for k,v in original['state_dict'].items() if k.startswith('vqvae.')}
    assert state and all(torch.is_tensor(v) and torch.isfinite(v).all() for v in state.values())
    spec=importlib.util.spec_from_file_location('rf_arch',(VENDOR/'restoreformerpp.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    model=module.VQVAEGANMultiHeadTransformer(head_size=4,ex_multi_scale_num=1)
    model.load_state_dict(state,strict=True)
    target=ASSETS/'generator.pth'
    if not target.exists():torch.save(state,target)
    restored=torch.load(target,map_location='cpu',weights_only=True)
    assert all(torch.equal(v,restored[k]) for k,v in state.items())
    helper_root=ROOT/'archive/outputs/pretrained/gfpgan-v1.4'
    entries={}
    for name,(url,digest) in HELPERS.items():
        source=helper_root/name
        destination=ASSETS/name
        if not destination.exists() and source.is_file() and sha(source)==digest:
            shutil.copy2(source,destination)
        fetch(url,destination)
        assert sha(destination)==digest, name
        entries[name]={'sha256':digest,'bytes':destination.stat().st_size,'url':url}
    entries['generator.pth']={'sha256':sha(target),'bytes':target.stat().st_size,'url':URL,
        'source_checkpoint_sha256':sha(raw),'conversion':'vqvae prefix removed; generator tensors unchanged; strict-load complete'}
    entries['architecture']={'sha256':sha(VENDOR/'restoreformerpp.py'),'commit':COMMIT,'source':base+'RestoreFormer/modules/vqvae/vqvae_arch.py'}
    manifest={'model':'RestoreFormer++','origin':'authors pretrained','assets':entries,'tensor_count':len(state),
              'parameters':sum(v.numel() for v in model.parameters()),'hash_policy':'Pinned original checkpoint, architecture and helper SHA256; generator export tensors verified unchanged.',
              'training_executed':False,'model_forward_executed':False}
    (ASSETS/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'ready':True,'tensor_count':len(state),'generator_bytes':target.stat().st_size,'parameters':manifest['parameters'],'assets':str(ASSETS)},ensure_ascii=False))


if __name__=='__main__':main()
