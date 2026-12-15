"""Continuation contracts only: no pretrained forward, Adam step or training."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE))
import continuation
from policy import WEIGHTS,PARENT_RUN,acceptance,learning_rate,score
from face_data import FaceBatches


class ContinuationTests(unittest.TestCase):
    def metrics(self):
        return {'complete':True,'coverage':{'faces':5000,'natural':50},
            'face':{'face_nme':.1,'nose_nme':.12,'eyes_nme':.08,'mouth_nme':.1,
                    'LPIPS':.2,'hr_point_coverage':1.,'sr_point_failure_rate':0.},
            'natural':{'LPIPS':.13},'face_by_lr_size':{str(s):{'face_nme':.1} for s in [12,16,24,32]}}

    def test_learning_rate_starts_at_parent_floor_and_never_restarts_high(self):
        config={'schedule_start':20000,'total_updates':50000,'lr':1e-6,'minimum_lr':5e-7}
        values=[learning_rate(config,i) for i in range(20000,50001,100)]
        self.assertAlmostEqual(values[0],1e-6);self.assertAlmostEqual(values[-1],5e-7)
        self.assertTrue(all(a>=b for a,b in zip(values,values[1:])))
        self.assertEqual(learning_rate(config,35000),learning_rate(config,35000))
        with self.assertRaises(ValueError):learning_rate(config,19999)

    def test_geometry_gain_can_compensate_lpips_without_hard_veto(self):
        base=self.metrics();candidate=copy.deepcopy(base)
        candidate['face'].update(face_nme=.06,nose_nme=.07,LPIPS=.3)
        candidate['natural']['LPIPS']=.14
        self.assertLess(score(candidate,base,WEIGHTS),1)
        self.assertTrue(acceptance(base,candidate,base,WEIGHTS)[0])

    def test_failures_and_a_damaged_nose_are_not_hidden_by_score(self):
        base=self.metrics();candidate=copy.deepcopy(base)
        candidate['face'].update(face_nme=.01,LPIPS=.01)
        for change in [{'nose_nme':.2},{'sr_point_failure_rate':.01}]:
            bad=copy.deepcopy(candidate);bad['face'].update(change)
            self.assertFalse(acceptance(base,bad,base,WEIGHTS)[0])
        candidate['complete']=False
        self.assertFalse(acceptance(base,candidate,base,WEIGHTS)[0])

    def test_higher_score_does_not_replace_start20k(self):
        base=self.metrics();parent=copy.deepcopy(base)
        parent['face'].update(face_nme=.06,nose_nme=.07)
        candidate=copy.deepcopy(parent);candidate['face']['LPIPS']=.3
        self.assertFalse(acceptance(base,candidate,parent,WEIGHTS)[0])

    def test_nonfinite_metric_or_wrong_normalization_is_rejected(self):
        base=self.metrics();candidate=copy.deepcopy(base);candidate['face']['LPIPS']=float('nan')
        with self.assertRaises(ValueError):score(candidate,base,WEIGHTS)
        base['face']['face_nme']=0
        with self.assertRaises(ValueError):score(self.metrics(),base,WEIGHTS)

    def test_resume_data_cursor_does_not_repeat_first_20k(self):
        args={'stop':20005,'microbatches':6,'batch':2,'sizes':[12,16,24,32]}
        batches=list(FaceBatches(start=20002,**args))
        self.assertEqual(batches[0][0][0],20002)
        self.assertEqual(len(batches),18)
        self.assertEqual(batches[6:],list(FaceBatches(start=20003,**args)))

    def test_parent_restores_full_state_and_rejects_other_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'raw';folder.mkdir();path=folder/'last.pt'
            names=['face_data.py','face_models.py','face_evaluation.py','model_arch.py','fan68_arch.py','fan98_arch.py']
            config={'run_id':PARENT_RUN,'input_identity':{'split':'verified'},'source_G_sha256':'G145k',
                    'source_hashes':{n:n for n in names}}
            data={'kind':'face_sr_resume_v1','config':config,'model':{'x':torch.tensor([2.])},
                  'optimizer':{'state':{0:{'exp_avg':torch.tensor([.2]),'step':torch.tensor(20000)}}},
                  'scaler':{'scale':1024.},'state':{'step':20000,'cursor':20002,'pending_eval':None,'overflow_skips':2},
                  'torch_rng':torch.get_rng_state(),'cuda_rng':torch.get_rng_state()}
            torch.save(data,path);digest=hashlib.sha256(path.read_bytes()).hexdigest()
            with patch.object(continuation,'PARENT_SHA',digest):
                restored=continuation.load_parent(path,config)
                self.assertEqual(restored['state']['cursor'],20002)
                self.assertTrue(torch.equal(restored['optimizer']['state'][0]['exp_avg'],data['optimizer']['state'][0]['exp_avg']))
                self.assertEqual(restored['scaler'],data['scaler'])
                self.assertTrue(torch.equal(restored['torch_rng'],data['torch_rng']))
                with self.assertRaises(ValueError):continuation.load_parent(path,config|{'input_identity':{'split':'wrong'}})
                (folder/'run_config.json').write_text(json.dumps(config),'utf-8')
                archive=Path(tmp)/f'face_sr_{PARENT_RUN}_u0020000.zip'
                with ZipFile(archive,'w') as z:
                    z.write(path,'run_parent/last.pt');z.write(folder/'run_config.json','run_parent/run_config.json')
                output=Path(tmp)/'out'
                found=continuation.parent_source('auto',output,input_root=Path(tmp))
                self.assertEqual(hashlib.sha256(found.read_bytes()).hexdigest(),digest)
            with self.assertRaises(ValueError):continuation.load_parent(path,config)

    def test_delivered_notebook_sources_match_and_no_cells_executed(self):
        import nbformat
        nb=nbformat.read(HERE/'srgan_face_continue_20k_to50k_kaggle.ipynb',as_version=4);nbformat.validate(nb)
        embedded=None
        for c in nb.cells:
            if c.cell_type!='code':continue
            self.assertIsNone(c.execution_count);self.assertEqual(c.outputs,[])
            for node in ast.parse(c.source).body:
                if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SOURCES' for t in node.targets):
                    embedded=ast.literal_eval(node.value)
        self.assertIsNotNone(embedded)
        for name,text in embedded.items():
            expected=HERE/name if name in ('continuation.py','policy.py') else HERE.parent/name
            self.assertEqual(text,expected.read_text('utf-8'),name)


if __name__=='__main__':unittest.main(verbosity=2)
