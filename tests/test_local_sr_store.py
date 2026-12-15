"""Job pipeline checks without an HTTP/event-loop socket (works in restricted Windows sessions)."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from local_sr.app import JobStore, Mode, create_app
from local_sr.inference import SRRunner, MODEL_SPECS


class ColorRunner:
    device = 'cpu'
    model = None

    def __init__(self, color):
        self.color = color

    def run(self, image, progress):
        progress(1, 'fixture')
        return Image.new('RGB', (image.width*4, image.height*4), self.color)


class JobPipelineTests(unittest.TestCase):
    def test_modes_dispatch_and_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Image.fromarray(np.random.default_rng(8).integers(0,256,(5,7,3),dtype=np.uint8))
            for mode, methods in [(Mode.srresnet,['srresnet']), (Mode.srgan,['srgan']),
                                  (Mode.bicubic,['bicubic']), (Mode.both,['srresnet','bicubic']),
                                  (Mode.all,['srresnet','srgan','bicubic'])]:
                store = JobStore(Path(folder), ColorRunner('red'), ColorRunner('blue'))
                job = store.submit(source,mode)
                store.close()
                result=store.get(job['id'])
                self.assertEqual(result['status'],'done',result)
                self.assertEqual([r['method'] for r in result['results']],methods)
                metadata=json.loads((store.jobs[job['id']].folder/'metadata.json').read_text(encoding='utf-8'))
                self.assertEqual(set(metadata['provenance']['models']),set(methods)-{'bicubic'})
                for method in methods:
                    with Image.open(store.jobs[job['id']].folder/f'{method}.png') as image:
                        self.assertEqual(image.size,(28,20))
                        expected = source.resize((28,20),Image.Resampling.BICUBIC) if method=='bicubic' else Image.new('RGB',(28,20),'red' if method=='srresnet' else 'blue')
                        np.testing.assert_array_equal(np.asarray(image),np.asarray(expected))
                    if method in MODEL_SPECS:
                        self.assertEqual(metadata['provenance']['models'][method]['checkpoint_sha256'],MODEL_SPECS[method]['sha256'])

    def test_health_lists_both_models_without_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            app=create_app(Path(folder))
            try:
                health=next(r for r in app.routes if r.path=='/api/health').endpoint()
                self.assertEqual(set(health['models']),{'srresnet','srgan','srgan_face50k','srresnet_mri','srgan_mri'})
                self.assertTrue(all(v['checkpoint_exists'] and not v['model_loaded'] for v in health['models'].values()))
                schema=app.openapi()
                self.assertEqual(set(schema['components']['schemas']['Mode']['enum']),{'srresnet','srgan','srgan_face50k','srresnet_mri','srgan_mri','bicubic','both','all'})
            finally:
                app.state.jobs.close()

    @unittest.skipUnless(os.environ.get('LOCAL_SR_REAL')=='1','Bounded inference opt-in')
    def test_real_srgan_tiled_job_png_and_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            source=Image.fromarray(np.random.default_rng(44).integers(0,256,(263,251,3),dtype=np.uint8))
            runner=SRRunner(method='srgan')
            store=JobStore(Path(folder),ColorRunner('red'),runner)
            job=store.submit(source,Mode.srgan)
            store.close()
            result=store.get(job['id'])
            self.assertEqual(result['status'],'done',result)
            with Image.open(store.jobs[job['id']].folder/'srgan.png') as image:
                self.assertEqual(image.size,(1004,1052))
                self.assertEqual(image.mode,'RGB')
                self.assertEqual(image.format,'PNG')
            metadata=json.loads((store.jobs[job['id']].folder/'metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(metadata['provenance']['models']['srgan']['checkpoint_step'],145000)
            self.assertTrue(result['results'][0]['device'] in {'cpu','cuda'})
            print('SRGAN real tiled job:',result['results'][0],flush=True)


if __name__=='__main__':
    unittest.main(verbosity=2)
