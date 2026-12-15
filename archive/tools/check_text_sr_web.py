"""Bounded real checkpoint inference and HTTP job/PNG check for the requested optional trial."""
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from local_sr.app import create_app
from local_sr.inference import SRRunner, MODEL_SPECS


def main():
    output=ROOT/'outputs/local_web_validation/text_trial_20261211'
    output.mkdir(parents=True,exist_ok=True)
    source=Image.open(ROOT/'local_sr/static/assets/div2k_0518_crop.png').convert('RGB').crop((16,16,80,64))
    stream=BytesIO();source.save(stream,format='PNG')
    runner=SRRunner(method='srgan_text')
    with tempfile.TemporaryDirectory(prefix='sr-text-trial-http-') as temp:
        app=create_app(Path(temp),text_runner=runner)
        with TestClient(app,base_url='http://127.0.0.1') as client:
            health=client.get('/api/health').json()
            assert not health['models']['srgan_text']['model_loaded']
            response=client.post('/api/jobs?methods=srgan_text',content=stream.getvalue(),headers={'content-type':'application/octet-stream'})
            assert response.status_code==202,response.text
            job_id=response.json()['id'];deadline=time.monotonic()+60
            while time.monotonic()<deadline:
                job=client.get('/api/jobs/'+job_id).json()
                if job['status'] in {'done','error'}:break
                time.sleep(.05)
            assert job['status']=='done',job
            assert [r['method'] for r in job['results']]==['srgan_text']
            result=job['results'][0];assert result['checkpoint_step']==20000 and result['checkpoint_sha256']==MODEL_SPECS['srgan_text']['sha256']
            response=client.get(result['download_url']);assert response.status_code==200 and 'attachment' in response.headers['content-disposition']
            image=Image.open(BytesIO(response.content));assert image.size==(256,192) and image.mode=='RGB' and image.format=='PNG'
            direct=runner.predict_patch(np.asarray(source));assert np.isfinite(direct).all()
            np.testing.assert_array_equal(np.asarray(image),np.rint(direct.clip(0,1)*255).astype(np.uint8))
            tiled=runner.tiled(np.asarray(source),core=32,halo=48,float_output=True)
            delta=float(np.max(np.abs(direct-tiled)));assert delta<3e-5,delta
            health=client.get('/api/health').json();assert health['models']['srgan_text']['model_loaded'] and not health['models']['srgan']['model_loaded']
            app.state.jobs.executor.submit(lambda:None).result(timeout=5)
            metadata=json.loads((Path(temp)/job_id/'metadata.json').read_text('utf-8'))
            assert metadata['provenance']['models']['srgan_text']['logical_run_id']=='cd769562ded56654083a6c1b'
            assert set(metadata['provenance']['models'])=={'srgan_text'}
            (output/'srgan_text20k.png').write_bytes(response.content);source.save(output/'input.png')
    report={'ok':True,'device':runner.device,'method':'srgan_text','checkpoint_step':20000,'checkpoint_sha256':MODEL_SPECS['srgan_text']['sha256'],
            'source':'last.pt at20k, not best0','HTTP_status':202,'download_PNG_size':[256,192],'PNG_matches_direct_inference':True,
            'full_tiled_max_float_delta':delta,'baseline_stayed_unloaded':True,'scope':'One bounded 64x48 natural LR crop; integration verification, not a quality benchmark.'}
    (output/'real_inference.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
