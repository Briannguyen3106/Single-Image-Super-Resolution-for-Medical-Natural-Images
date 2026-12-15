"""Bounded real HTTP/model verification. Print only final summary; no training."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter, sleep

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from local_sr.app import create_app


def main():
    output = ROOT/'outputs/research/current_gan_improvement/http_check'
    output.mkdir(parents=True, exist_ok=True)
    records = []
    with TestClient(create_app(output, enable_portrait=True), base_url='http://127.0.0.1:8765') as client:
        health = client.get('/api/health').json()
        assert health['portrait']['ready']
        for name, source, methods in [
            ('0860', ROOT/'data/DIV2K/DIV2K_valid_LR_bicubic/X4/0860x4.png', ['srgan','srgan_portrait']),
            ('no_face', ROOT/'local_sr/static/assets/div2k_0518_crop.png', ['srgan_portrait'])]:
            started = perf_counter()
            response = client.post('/api/jobs', params=[('methods',m) for m in methods]+[('filename',source.name)],
                                   content=source.read_bytes(), headers={'content-type':'application/octet-stream'})
            assert response.status_code == 202, response.text
            job = response.json()
            deadline = perf_counter()+300
            while job['status'] not in ('done','error'):
                assert perf_counter()<deadline, 'Timed out'
                sleep(.2)
                job = client.get('/api/jobs/'+job['id']).json()
            assert job['status']=='done', job
            result = next(r for r in job['results'] if r['method']=='srgan_portrait')
            asset = client.get(result['url'])
            assert asset.status_code==200 and asset.headers['content-type']=='image/png'
            folder=output/job['id']
            original=np.array(Image.open(folder/'portrait_source.png'))
            restored=np.array(Image.open(folder/'srgan_portrait.png'))
            assert restored.shape == original.shape
            mask=np.zeros(original.shape[:2],dtype=bool)
            for x0,y0,x1,y1 in result['regions']: mask[y0:y1,x0:x1]=True
            assert np.array_equal(original[~mask],restored[~mask])
            if name=='no_face':
                assert result['faces_restored']==0
                assert np.array_equal(original,restored)
            else:
                assert result['faces_restored']>0
                assert job['reference']['image_id']=='0860'
                assert client.get(job['reference']['url']).status_code==200
            records.append({'image':name,'job':job['id'],'faces':result['faces_restored'],
                'device':result['device'],'output_size':[result['width'],result['height']],
                'seconds':round(perf_counter()-started,2),'outside_faces_unchanged':True,
                'peak_cuda_allocated_MiB':result.get('peak_cuda_allocated_MiB'),
                'output_sha256':hashlib.sha256(asset.content).hexdigest()})
    summary={'ok':True,'records':records,'training_executed':False,
             'scope':'One face image plus one no-face image; integration check, not dataset benchmark.'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary))


if __name__=='__main__': main()
