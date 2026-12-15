"""Offline data/metric regression checks; never execute cells, ML models or training."""
import ast
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
import types
import unittest
from unittest import mock
import zipfile
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.lesson24_reader import READER_FIELDS, TrainingImageStore

NOTEBOOK = ROOT/'lesson_24_msrresnet_baseline_kaggle.ipynb'
N = json.loads(NOTEBOOK.read_text(encoding='utf-8'))

# Golden crop hashes from the PIL sampler in commit d202fae; fixed synthetic RGB fixture.
EXPECTED_SAMPLES = {0: ('0002',
     '4fcf7a6b0771455ed69fd220d4e863c3e03a28e2125ed7897cf69099e7ca59fa',
     '2e82683f6e46a1cff6e91430521b85afb95e8305b8136e618f8e6d11177cf3e9'),
 1: ('0003',
     '49de7830dca5c883d3495a728d79cbb75e49219451bdc82113e6ccfb8aab1bcd',
     'fed534f94e2c66bbec61b8e6508aaf908b3eda8dfcb2deba198a73c6c8211ddd'),
 2: ('0001',
     'e0804f07c0a631aa2d925920f4bb8a6368c6275a3390634bff43b0671d0a8df7',
     '357f95c8d835ffbd7bb097f7ccf75e7011808afcc2e6e73b1427c23bf56daab4'),
 15: ('0002',
      '85ea49a80d5b5e88d8141720f9c20cd5511ec3fb8ee0f188de672bbf50acb1c3',
      'abc7bcb53c27f22b82dd9094a40db8527fcc30a31940b5f69108fc66d9012e32'),
 16: ('0002',
      '22227b9bd2efc5c83de9f6cace5d7131bdaed2f6d4cd441fd13933c0e1aac712',
      '5ae6c5db7cf46740451d003c30cad5c17af8993d06db8905ea5c59565a09bc6a'),
 31: ('0003',
      '6595e4b28332887d8355cce7e1d3a62f0872f6a71a2ee54b0d4213c1f3d3a2c5',
      'bb3401000278c85a45a8375dff44a35f3c3009789f23e4ff76356311290e6b38'),
 100: ('0002',
       'd0e6a5b70a31e712b48df3bb5026f04814eed54c2620fb151a4a36c72f128142',
       '45f9c3d5ad5c00b2a578c11b5c3f472f76d28e92099cbc138680c4ae7d777ae2'),
 101: ('0003',
       '1a2112ce224e9e1b41db6fb94d8c538b6045b3e3fa8b5b3e87ea5a727c9f7250',
       '6473c4a81577d009afa7932cbb438783579e1300c10d11d4191d65435808dba2'),
 1000: ('0002',
        '93fecb3f42b9a47e64bb339d92b651297ad487c8402eb09435d1655d7415e936',
        'cd31bc6e0a3e910a2e281ea11cec10baa4b6b10b2786041a46e11079dee81e3e'),
 8765: ('0001',
        'fa7335344ff394d9c8214ddd17ca7140dc1e1a41065d8951db83c6c21b551653',
        '1f1193e5da8dd72d70f53553479d602cc155d54e5b8f1d6c4d797f50df4c21cb'),
 9999: ('0001',
        '7696281c6ed480b7e1ea303a6d369526d4b97a0811b61cede690cfdc3737d047',
        '5f44aa72381f6fb7b3fefc815626379f30a20850e19492e82c37c68f9fe39293')}

def load_definitions(source, namespace, names=None):
    tree = ast.parse(source)
    nodes = [node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef))
             and (names is None or node.name in names)]
    for node in nodes:
        node.decorator_list=[]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'isolated_helpers','exec'),namespace)

class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='lesson24_fast_')
        self.root=Path(self.temp.name).resolve()
        assert self.root.is_relative_to(Path(tempfile.gettempdir()).resolve())
        self.source=self.root/'source';self.source.mkdir()
        self.cache=self.root/'cache';self.cache.mkdir()
        self.ns={'Path':Path,'os':os,'json':json,'hashlib':hashlib,'zipfile':zipfile,'shutil':shutil,
            'time':time,'random':random,'Image':Image,'np':np,'OrderedDict':__import__('collections').OrderedDict,
            'Dataset':object,'Sampler':object,'torch':types.SimpleNamespace(from_numpy=lambda x:x),
            'require_time':lambda reserve:None,'DATA_ROOT_OVERRIDE':self.source,'TEMP':self.cache,
            'TRAIN_FALLBACK_MB':1,'TRAIN_MEMMAP_OPEN':4,'CACHE_RESERVE_MB':0,
            'TRAIN_STORE_PATH':self.cache/'decoded','TrainingImageStore':TrainingImageStore,
            'READER_FIELDS':READER_FIELDS,'TOTAL':1000000,'CONFIG':{'seed':0,'batch_size':16},
            'SPLIT':{'train_ids':['0001','0002','0003']}}
        load_definitions(''.join(N['cells'][5]['source']),self.ns,
                         names={'prepare_data','ImageCache','PairedSamples','UpdateBatches'})
        self.output=io.StringIO();self.redirect=contextlib.redirect_stdout(self.output);self.redirect.__enter__()

    def tearDown(self):
        self.redirect.__exit__(None,None,None)
        self.temp.cleanup()

    def fixtures(self):
        hr=self.source/'DIV2K_train_HR';lr=self.source/'DIV2K_train_LR_bicubic/X4'
        hr.mkdir(parents=True,exist_ok=True);lr.mkdir(parents=True,exist_ok=True)
        for i in range(1,4):
            for folder,side,suffix in [(hr,256,''),(lr,64,'x4')]:
                y,x=np.indices((side,side))
                pixels=np.stack([(x+i)%256,(y*3+i)%256,(x+y+i)%256],axis=-1).astype(np.uint8)
                Image.fromarray(pixels).save(folder/f'{i:04d}{suffix}.png')
        self.ns['HR_DIR'],self.ns['LR_DIR']=hr,lr
        return hr,lr

    def archive(self):
        hr,lr=self.fixtures();path=self.source/'dataset.zip'
        with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_STORED) as z:
            for p in sorted(self.source.rglob('*.png')):z.write(p,p.relative_to(self.source).as_posix())
        for folder in [hr,lr.parent]:
            folder.resolve().relative_to(self.root)
            shutil.rmtree(folder)  # Only generated fixture directories.
        return path

    def test_raw_images_require_no_image_open_or_catalog_scan(self):
        expected=self.fixtures()
        with mock.patch.object(Image,'open',side_effect=AssertionError('Image inspected during setup')):
            actual=self.ns['prepare_data']()
        self.assertEqual(expected,actual)

    def test_nested_alias_layout(self):
        hr=self.source/'DIV2K_train_HR/DIV2K_train_HR';hr.mkdir(parents=True)
        lr=self.source/'DIV2K_train_LR_bicubic_X4/X4';lr.mkdir(parents=True)
        (hr/'0001.png').write_bytes(b'name-only');(lr/'0001x4.png').write_bytes(b'name-only')
        self.assertEqual(self.ns['prepare_data'](),(hr,lr))

    def test_explicit_overrides_require_no_scan(self):
        hr,lr=self.fixtures();self.ns['HR_DIR_OVERRIDE']=hr;self.ns['LR_DIR_OVERRIDE']=lr
        with mock.patch.object(os,'walk',side_effect=AssertionError('Scanned despite explicit paths')):
            self.assertEqual(self.ns['prepare_data'](),(hr,lr))

    def test_zip_extraction_and_second_run_no_member_reads(self):
        self.archive();first=self.ns['prepare_data']()
        with mock.patch.object(zipfile.ZipFile,'open',side_effect=AssertionError('Reread ZIP images')):
            second=self.ns['prepare_data']()
        self.assertEqual(first,second)
        self.assertEqual(len(list(first[0].glob('*.png'))),3)

    def test_interrupted_extraction_keeps_completed_files(self):
        self.archive();calls=0
        def interrupt(reserve):
            nonlocal calls
            calls+=1
            if calls==3:raise KeyboardInterrupt()
        self.ns['require_time']=interrupt
        with self.assertRaises(KeyboardInterrupt):self.ns['prepare_data']()
        self.assertEqual(len(list(self.cache.rglob('*.png'))),2)
        self.ns['require_time']=lambda reserve:None
        self.ns['prepare_data']()
        self.assertEqual(len(list(self.cache.rglob('*.png'))),6)

    def test_legacy_cache_reused_without_crc_pass(self):
        archive=self.archive();legacy=self.cache/'data_old'
        with zipfile.ZipFile(archive) as z:z.extractall(legacy)
        with mock.patch.object(zipfile.ZipFile,'open',side_effect=AssertionError('Reread image stream')):
            paths=self.ns['prepare_data']()
        self.assertEqual(paths[0],legacy/'DIV2K_train_HR')

    def test_duplicate_image_packages_are_not_silently_selected(self):
        archive=self.archive();shutil.copyfile(archive,self.source/'duplicate.zip')
        with self.assertRaisesRegex(ValueError,'một gói ảnh'):self.ns['prepare_data']()

    def test_missing_input_has_clear_message(self):
        with self.assertRaisesRegex(FileNotFoundError,'Gắn gói DIV2K'):self.ns['prepare_data']()

    def test_cached_samples_match_original_pixels_ids_and_trace(self):
        self.fixtures()
        samples=self.ns['PairedSamples']()
        for index,(image_id,lr_hash,hr_hash) in EXPECTED_SAMPLES.items():
            sample=samples[index]
            self.assertEqual(sample['image_id'],image_id)
            self.assertEqual(sample['sample_index'],index)
            self.assertEqual(hashlib.sha256(sample['lr'].tobytes()).hexdigest(),lr_hash)
            self.assertEqual(hashlib.sha256(sample['hr'].tobytes()).hexdigest(),hr_hash)

    def test_decoded_cache_respects_budget_and_reuses_images(self):
        hr,_=self.fixtures();cache=self.ns['ImageCache'](.3)
        p=hr/'0001.png';first=cache.get(p)
        with mock.patch.object(Image,'open',side_effect=AssertionError('Decoded twice')):
            self.assertIs(cache.get(p),first)
        cache.get(hr/'0002.png');cache.get(hr/'0003.png')
        self.assertLessEqual(cache.bytes,cache.limit)

    def test_update_batches_resume_exact_sample_indices(self):
        self.assertEqual(list(self.ns['UpdateBatches'](3,5)),[list(range(48,64)),list(range(64,80))])

    def test_profile_is_metadata_and_cached_samples_still_match(self):
        self.fixtures()
        dataset=self.ns['PairedSamples']()
        cold=dataset[47445*16]
        warm=dataset[47445*16]
        np.testing.assert_array_equal(cold['lr'],warm['lr'])
        np.testing.assert_array_equal(cold['hr'],warm['hr'])
        first=dict(zip(READER_FIELDS,cold['input_profile']))
        second=dict(zip(READER_FIELDS,warm['input_profile']))
        self.assertEqual(first['png_decodes'],2.)
        self.assertEqual(second['png_decodes'],0.)
        self.assertEqual(second['disk_cache_reads'],2.)
        self.assertEqual(cold['sample_index'],759120)
        self.assertEqual(cold['input_profile'].shape,(len(READER_FIELDS),))

    def test_collation_preserves_profile_and_resumed_sample_cursor(self):
        from torch.utils.data import default_collate
        self.fixtures()
        dataset=self.ns['PairedSamples']()
        start=47445*16
        batch=default_collate([dataset[start+i] for i in range(16)])
        self.assertEqual(batch['sample_index'].tolist(),list(range(759120,759136)))
        self.assertEqual(tuple(batch['lr'].shape),(16,3,32,32))
        self.assertEqual(tuple(batch['hr'].shape),(16,3,128,128))
        self.assertEqual(tuple(batch['input_profile'].shape),(16,len(READER_FIELDS)))
        profile=dict(zip(READER_FIELDS,batch['input_profile'].sum(dim=0).tolist()))
        self.assertEqual(profile['png_decodes']+profile['disk_cache_reads']+profile['memory_hits'],32.)

    def test_bicubic_from_cached_uint8_matches_original_png_resize(self):
        _,lr=self.fixtures();cache=self.ns['ImageCache'](1);p=lr/'0001x4.png'
        with Image.open(p) as im:a=np.asarray(im.resize((256,256),Image.Resampling.BICUBIC),dtype=np.float32)/255
        b=np.asarray(Image.fromarray(cache.get(p)).resize((256,256),Image.Resampling.BICUBIC),dtype=np.float32)/255
        np.testing.assert_array_equal(a,b)

class MetricTests(unittest.TestCase):
    def test_cpu_metric_formula_matches_previous_protocol(self):
        ns={'np':np,'math':math,'structural_similarity':structural_similarity}
        load_definitions(''.join(N['cells'][11]['source']),ns,names={'psnr','cpu_image_metrics'})
        rng=np.random.default_rng(42)
        hr=rng.random((64,80,3),dtype=np.float32);sr=np.clip(hr+.03,0,1)
        actual=ns['cpu_image_metrics'](hr,sr)
        _,mapping=structural_similarity(hr,sr,data_range=1.,channel_axis=-1,gaussian_weights=True,
            sigma=1.5,win_size=11,use_sample_covariance=False,K1=.01,K2=.03,full=True)
        h8,s8=np.rint(hr*255).astype(np.uint8),np.rint(sr*255).astype(np.uint8)
        self.assertEqual(actual['PSNR_dB'],ns['psnr'](hr,sr))
        self.assertEqual(actual['SSIM'],float(np.mean(mapping,dtype=np.float64)))
        self.assertEqual(actual['PSNR_RGB_u8_crop4_dB'],ns['psnr'](h8[4:-4,4:-4],s8[4:-4,4:-4],255.))

    def test_no_diagnostics_and_export_has_no_zip_recheck(self):
        code='\n'.join(''.join(c['source']) for c in N['cells'] if c['cell_type']=='code')
        for obsolete in ['run_preflight','probe_updates','verify_metrics','PREFLIGHT_OK','METRICS_OK',
                         'build_data_catalog','data_json_write','zlib.crc32','gradient_ok','testzip()']:
            self.assertNotIn(obsolete,code)
        export=''.join(N['cells'][17]['source'])
        self.assertIn('ZIP_STORED',export);self.assertIn('bundle_manifest.json',export)
        self.assertIn("saved['next_sample_index']==state['step']*16",export)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    unittest.main(verbosity=2)
