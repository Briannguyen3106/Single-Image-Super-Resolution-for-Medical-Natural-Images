"""Input verification, fixed splits and deterministic sampling for Kaggle."""
import hashlib
import json
from pathlib import Path
import re
from time import monotonic
from zipfile import ZipFile

import numpy as np
from PIL import Image,ImageOps
import torch
from torch.utils.data import Dataset,Sampler


class BudgetExpired(Exception):pass


def check_time(deadline):
    if monotonic()>deadline:raise BudgetExpired()


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(path)


def read(path):return json.loads(Path(path).read_text('utf-8'))


def image(path):
    with Image.open(path) as im:
        im.load()
        return im.convert('RGB')


def tensor(im):
    return torch.from_numpy(np.array(im,dtype=np.uint8).transpose(2,0,1).copy()).float()/255


def safe_extract(archive,destination):
    root=Path(destination).resolve();root.mkdir(parents=True,exist_ok=True)
    with ZipFile(archive) as z:
        for entry in z.infolist():
            target=(root/entry.filename).resolve()
            if not target.is_relative_to(root) or (entry.external_attr>>16)&0o170000==0o120000:
                raise ValueError('Unsafe ZIP member: '+entry.filename)
        z.extractall(root)


def prepare_inputs(input_root,workspace,overrides,progress):
    input_root=Path(input_root);workspace=Path(workspace)
    manifests=list(input_root.rglob('face_sr_manifest.json'))
    if overrides.get('assets'):manifests=[Path(overrides['assets'])/'face_sr_manifest.json']
    if not manifests:
        for path in input_root.rglob('*.zip'):
            with ZipFile(path) as z:
                if 'face_sr_manifest.json' in z.namelist():
                    target=workspace/'assets';safe_extract(path,target)
                    manifests.append(target/'face_sr_manifest.json')
    if len(manifests)!=1:raise RuntimeError('Gắn đúng một face_sr_inputs.zip (hoặc dataset đã giải nén gói đó).')
    assets=manifests[0].parent;manifest=read(manifests[0])
    for n,(name,info) in enumerate(manifest['files'].items()):
        path=assets/name
        if not path.is_file() or path.stat().st_size!=info['bytes'] or sha(path)!=info['sha256']:
            raise ValueError('Input asset không khớp SHA256: '+name)
        if n%25==0:progress(stage='verify_assets',completed=n,total=len(manifest['files']))
    # LPIPS code lives in the verified offline bundle.
    import sys
    sys.path.insert(0,str(assets/'vendor'))
    for name in list(sys.modules):
        if name=='lpips' or name.startswith('lpips.'):sys.modules.pop(name,None)
    roots=[Path(overrides['ffhq'])] if overrides.get('ffhq') else []
    if not roots:
        for first in input_root.rglob('00000.png'):
            for parent in first.parents:
                if parent==input_root:break
                if any(parent.rglob('69999.png')):
                    roots.append(parent);break
    unique=list(dict.fromkeys(p.resolve() for p in roots))
    if len(unique)!=1:raise RuntimeError('Gắn FFHQ128 greatgamedota/ffhq-face-data-set; hoặc đặt INPUT_PATHS["ffhq"].')
    ffroot=unique[0];faces={}
    for p in ffroot.rglob('*.png'):
        if re.fullmatch(r'\d{5}',p.stem):
            identifier=int(p.stem)
            if identifier in faces:raise ValueError('Trùng FFHQ ID: '+p.stem)
            faces[identifier]=p
    if set(faces)!=set(range(70000)):raise ValueError('FFHQ phải đủ70000ID gốc00000..69999; không dùng subset đã đổi tên.')
    index=workspace/'ffhq_index.json'
    # Re-hash each session: do not silently trust a changed mirror or attached version.
    records=[];seen={};hash_all=hashlib.sha256()
    for i in range(70000):
        im=image(faces[i])
        if im.size!=(128,128):raise ValueError('FFHQ input phải128×128: '+str(faces[i]))
        digest=hashlib.sha256(np.asarray(im).tobytes()).hexdigest()
        group='train' if i<60000 else 'validation' if i<65000 else 'test'
        if digest in seen and seen[digest][1]!=group:
            raise ValueError(f'Ảnh trùng xuyên split FFHQ: {seen[digest][0]} và {i}.')
        seen[digest]=(i,group);hash_all.update(f'{i}:{digest}\n'.encode())
        records.append({'id':i,'sha256_rgb':digest,'relative_path':faces[i].relative_to(ffroot).as_posix()})
        if i%1000==0:progress(stage='verify_ffhq',completed=i,total=70000)
    save(index,{'signature':hash_all.hexdigest(),'records':records,'counts':{'train':60000,'validation':5000,'test':5000},
                'unique_pixels':len(seen),'identity_disjoint_claim':False})
    inv=read(assets/'div2k_inventory.json');candidates={name:[] for name in inv}
    natural_root=Path(overrides.get('div2k',input_root))
    for p in natural_root.rglob('*.png'):
        if p.name in candidates:candidates[p.name].append(p)
    natural={}
    for n,(name,info) in enumerate(inv.items()):
        found=[p for p in candidates[name] if p.stat().st_size==info['bytes'] and sha(p)==info['sha256']]
        if not found:raise RuntimeError('Thiếu/sai DIV2K train HR/LR gốc: '+name+'. Gắn dataset DIV2K đang dùng.')
        natural[name]=found[0]
        if n%50==0:progress(stage='verify_div2k',completed=n,total=len(inv))
    split=read(assets/'split.json')
    # Only LR is needed for G0-output retention. Small fixed patches avoid decoding full HR during training.
    patch_file=workspace/'natural_lr32.npy'
    rng=np.random.default_rng(42);patches=[]
    for identifier in split['train_ids']:
        im=np.asarray(image(natural[identifier+'x4.png']))
        h,w=im.shape[:2]
        for _ in range(16):
            y=int(rng.integers(h-31));x=int(rng.integers(w-31))
            patches.append(im[y:y+32,x:x+32].copy())
    np.save(patch_file,np.stack(patches));del patches
    identity={'ffhq_rgb_signature':hash_all.hexdigest(),'assets_manifest':sha(manifests[0]),
              'natural_inventory':sha(assets/'div2k_inventory.json'),'split':sha(assets/'split.json')}
    return {'assets':assets,'manifest':manifest,'faces':faces,'natural':natural,'split':split,
            'patches':patch_file,'identity':identity}


def face_pair(path,size,flip=False):
    source=image(path)
    if flip:source=ImageOps.mirror(source)
    hr=source.resize((size*4,size*4),Image.Resampling.BICUBIC)
    lr=hr.resize((size,size),Image.Resampling.BICUBIC)
    return tensor(lr),tensor(hr)


class FaceTraining(Dataset):
    def __init__(self,paths,seed):self.paths=paths;self.seed=seed
    def __len__(self):return 60000
    def __getitem__(self,key):
        attempt,micro,index,size=key
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,attempt,micro,index]))
        identifier=int(rng.integers(60000))
        return face_pair(self.paths[identifier],size,flip=bool(rng.integers(2)))


class FaceBatches(Sampler):
    def __init__(self,start,stop,microbatches,batch,sizes):
        self.start,self.stop,self.microbatches,self.batch,self.sizes=start,stop,microbatches,batch,sizes
    def __iter__(self):
        for attempt in range(self.start,self.stop):
            for micro in range(self.microbatches):
                size=self.sizes[(attempt*self.microbatches+micro)%len(self.sizes)]
                yield [(attempt,micro,i,size) for i in range(self.batch)]
    def __len__(self):return (self.stop-self.start)*self.microbatches


def validation_cases(start,stop,sizes):
    # All5000 IDs, exactly1250 cases per size. Variants of one ID never cross splits.
    return sorted([{'id':i,'size':sizes[(i-start)%len(sizes)]} for i in range(start,stop)],key=lambda r:(r['size'],r['id']))
