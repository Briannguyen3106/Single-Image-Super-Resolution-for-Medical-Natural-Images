"""Cache small primary-source implementation evidence. No images, weights or inference."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'outputs/research/face_structure_20261211'
REPOS = {
    'DIC': 'Maclory/Deep-Iterative-Collaboration',
    'FSRNet': 'tyshiwo/FSRNet',
    'FAN': '1adrianb/face-alignment',
    'FFHQ': 'NVlabs/ffhq-dataset',
}
FALLBACK = {
    'DIC': ['README.md','LICENSE','code/models/DIC_model.py','code/models/DICGAN_model.py',
        'code/models/networks.py','code/models/modules/architecture.py','code/models/modules/loss.py',
        'code/models/base_model.py','code/data/LRHR_dataset.py','code/data/LRHR_Meta_dataset.py',
        'code/data/util.py','code/options/train/train_DIC_CelebA.json',
        'code/options/train/train_DICGAN_CelebA.json','code/train.py'],
    'FSRNet': ['README.md','test_CelebA_8x.lua','test_Helen_8x.lua'],
    'FAN': ['README.md','LICENSE','face_alignment/api.py','face_alignment/models.py','face_alignment/utils.py'],
    'FFHQ': ['README.md','LICENSE.txt','download_ffhq.py'],
}


def fetch(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'DeepLearning-project-source-review'})
    with urllib.request.urlopen(request, timeout=35) as response:
        return response.read()


def review(item):
    label, repo = item
    folder = OUTPUT/label
    folder.mkdir(parents=True, exist_ok=True)
    api_error = None
    try:
        commit = json.loads(fetch(f'https://api.github.com/repos/{repo}/commits/HEAD'))['sha']
        tree = json.loads(fetch(f'https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1'))
        (folder/'tree.json').write_text(json.dumps(tree, indent=2), encoding='utf-8')
        paths = [entry['path'] for entry in tree['tree'] if entry['type']=='blob']
    except Exception as error:
        # Read raw source over verified HTTPS when unauthenticated API quota is exhausted.
        commit = 'master'
        api_error = str(error)
        paths = FALLBACK[label]
    selected = []
    for path in paths:
        lower = path.lower()
        if lower.rsplit('/',1)[-1] in ('readme.md', 'license', 'license.txt'):
            selected.append(path)
        elif label=='DIC' and path.endswith(('.py','.json')) and any(word in lower for word in
                ['model','loss','train_dic','lrhr','dataset','util.py','solvers','dic_arch']):
            selected.append(path)
        elif label=='FSRNet' and path.endswith('.lua'):
            selected.append(path)
        elif label=='FAN' and path in ('face_alignment/api.py','face_alignment/models.py','face_alignment/utils.py',
                                      'face_alignment/models/fan.py','face_alignment/models/__init__.py'):
            selected.append(path)
        elif label=='FFHQ' and path=='download_ffhq.py':
            selected.append(path)
    if api_error: selected=paths
    records=[];missing=[]
    for path in selected:
        url=f'https://raw.githubusercontent.com/{repo}/{commit}/{path}'
        try:data=fetch(url)
        except urllib.error.HTTPError as error:
            if error.code==404:
                missing.append(path)
                continue
            raise
        target=folder/path
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(data)
        records.append({'path':path,'url':url,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    return {'label':label,'repo':repo,'commit':commit,'files':records,
            'api_error':api_error,'missing_paths':missing,
            'pin_status':'content hashes only; branch snapshot' if api_error else 'commit pinned'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--extend',action='store_true')
    parser.add_argument('--check-downloads',action='store_true')
    args=parser.parse_args()
    if args.check_downloads:
        return check_downloads()
    if args.extend:
        return extend()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    records=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for item, result in zip(REPOS.items(), pool.map(safe_review, REPOS.items())):
            records.append(result)
    manifest={'scope':'Static source review; no training, inference, checkpoint download or dataset download',
              'sources':records}
    (OUTPUT/'sources.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'sources':[{'label':r.get('label'),'commit':r.get('commit'),
        'files':len(r.get('files',[])),'error':r.get('error')} for r in records]}))


def safe_review(item):
    try:return review(item)
    except Exception as error:return {'label':item[0],'error':str(error)}


def extend():
    manifest=json.loads((OUTPUT/'sources.json').read_text('utf-8'))
    extra={'DIC':['code/solvers/SRLandmarkSolver.py','code/solvers/SRLandmarkGANSolver.py',
                  'code/networks/dic_arch.py','code/eval_landmark.py'],
           'FAN':['face_alignment/models/fan.py','face_alignment/models/__init__.py']}
    tasks=[]
    for record in manifest['sources']:
        for path in extra.get(record['label'],[]):
            tasks.append((record,path))
    def download(task):
        record,path=task
        url=f"https://raw.githubusercontent.com/{record['repo']}/{record['commit']}/{path}"
        content=fetch(url)
        target=OUTPUT/record['label']/path
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(content)
        return record,{'path':path,'url':url,'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for record,file in pool.map(download,tasks):
            record['files']=[f for f in record['files'] if f['path']!=file['path']]+[file]
    (OUTPUT/'sources.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'additional_files':len(tasks),'training':False,'inference':False}))


def check_downloads():
    endpoints=[
        ('FAN-2D','https://www.adrianbulat.com/downloads/python-fan/2DFAN4-11f355bf06.pth.tar','HEAD'),
        ('Kaggle-FFHQ','https://www.kaggle.com/api/v1/datasets/view/greatgamedota/ffhq-face-data-set','GET'),
        ('Kaggle-FFHQ-alt','https://www.kaggle.com/api/v1/datasets/view/arnaud58/flickrfaceshq-dataset-ffhq','GET')]
    def inspect(item):
        label,url,method=item
        request=urllib.request.Request(url,method=method,headers={'User-Agent':'DeepLearning-project-source-review'})
        try:
            with urllib.request.urlopen(request,timeout=25) as response:
                result={'label':label,'url':url,'status':response.status,
                    'type':response.headers.get('content-type'),'bytes':response.headers.get('content-length')}
                if method=='GET':
                    data=json.loads(response.read(2_000_000))
                    (OUTPUT/(label+'.json')).write_text(json.dumps(data,indent=2),encoding='utf-8')
                    result['data']={k:data.get(k) for k in ['title','totalBytes','totalFiles','ref','licenseName']}
                return result
        except Exception as error:return {'label':label,'url':url,'error':str(error)}
    with ThreadPoolExecutor(max_workers=3) as pool:records=list(pool.map(inspect,endpoints))
    (OUTPUT/'endpoint_check.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(records))


if __name__=='__main__':main()
