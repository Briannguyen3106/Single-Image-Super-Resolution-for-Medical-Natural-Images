"""Contract checks with synthetic tensors; never run pretrained model inference or an optimizer step."""
from pathlib import Path
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

sys.path.insert(0,str(Path(__file__).parent))
from training.face_sr.face_models import heatmap_loss,landmark_errors,acceptance
from training.face_sr.face_data import FaceBatches,FaceTraining,validation_cases,safe_extract,face_pair
from training.face_sr.face_evaluation import checked_chunk
from training.face_sr.face_data import save

torch.set_num_threads(2)


class RecipeTests(unittest.TestCase):
    def test_geometry_loss_reaches_image_branch_but_not_target(self):
        predicted=torch.zeros(2,68,8,8,requires_grad=True)
        target=torch.zeros_like(predicted).detach();target[:,:,3,4]=1
        target.requires_grad_(True)
        loss,coverage=heatmap_loss(predicted,target)
        loss.backward()
        self.assertEqual(coverage,1.)
        self.assertGreater(float(predicted.grad.abs().sum()),0)
        self.assertIsNone(target.grad)

    def test_bad_hr_is_not_used_as_a_structure_target(self):
        with self.assertRaises(RuntimeError):heatmap_loss(torch.zeros(1,68,8,8),torch.zeros(1,68,8,8))

    def test_sr_cannot_remove_itself_from_geometry_score(self):
        hr=torch.zeros(1,98,64,64);hr[:,:,30,30]=1
        same=landmark_errors(hr,hr)[0]
        failed=landmark_errors(hr,torch.zeros_like(hr))[0]
        self.assertEqual(same['face_nme'],0.)
        self.assertEqual(failed['face_nme'],1.)
        self.assertEqual(failed['sr_point_failure_rate'],1.)
        self.assertEqual(same['hr_point_coverage'],failed['hr_point_coverage'])

    def test_nose_error_is_reported_separately(self):
        hr=torch.zeros(1,98,64,64);hr[:,:,30,30]=1
        sr=hr.clone();sr[:,51:60]=0;sr[:,51:60,32,30]=1
        result=landmark_errors(hr,sr)[0]
        self.assertGreater(result['nose_nme'],0)
        self.assertEqual(result['eyes_nme'],0)
        self.assertEqual(result['mouth_nme'],0)

    def test_all_5000_validation_ids_are_disjoint_from_test_and_balanced(self):
        sizes=[12,16,24,32]
        val=validation_cases(60000,65000,sizes);test=validation_cases(65000,70000,sizes)
        self.assertEqual(len(val),5000)
        self.assertFalse({r['id'] for r in val}&{r['id'] for r in test})
        for size in sizes:self.assertEqual(sum(r['size']==size for r in val),1250)

    def test_resume_sampler_starts_at_same_complete_attempt(self):
        args=dict(stop=7,microbatches=6,batch=2,sizes=[12,16,24,32])
        full=list(FaceBatches(start=0,**args))
        resumed=list(FaceBatches(start=4,**args))
        self.assertEqual(full[4*6:],resumed)
        self.assertTrue(all(len({k[-1] for k in batch})==1 for batch in full))

    def test_sample_is_independent_of_worker_rng_and_keeps_scale4(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'face.png'
            Image.fromarray(np.random.default_rng(8).integers(0,256,(128,128,3),dtype=np.uint8)).save(path)
            dataset=FaceTraining({i:path for i in range(60000)},seed=17)
            a=dataset[(12,3,1,16)];np.random.seed(97);b=dataset[(12,3,1,16)]
            self.assertTrue(torch.equal(a[0],b[0]))
            self.assertEqual(tuple(a[0].shape),(3,16,16));self.assertEqual(tuple(a[1].shape),(3,64,64))

    def test_unsafe_zip_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            archive=Path(temp)/'bad.zip'
            with ZipFile(archive,'w') as z:z.writestr('../escape.txt','bad')
            with self.assertRaises(ValueError):safe_extract(archive,Path(temp)/'out')
            self.assertFalse((Path(temp)/'escape.txt').exists())

    def test_eval_chunk_from_other_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'chunk.json';save(p,{'signature':'old','rows':[]})
            with self.assertRaises(ValueError):checked_chunk(p,'new')

    def test_sharper_output_does_not_override_failed_structure_or_natural_guard(self):
        base={'complete':True,'coverage':{'faces':5000,'natural':50},
            'face':{'face_nme':.1,'nose_nme':.12,'eyes_nme':.08,'mouth_nme':.1,'LPIPS':.2,
                    'hr_point_coverage':.95,'sr_point_failure_rate':.01},
            'natural':{'LPIPS':.13},'face_by_lr_size':{str(s):{'face_nme':.1} for s in [12,16,24,32]}}
        import copy
        better=copy.deepcopy(base);better['face']['face_nme']=.09;better['face']['nose_nme']=.1
        self.assertTrue(acceptance(base,better,base)[0])
        better['natural']['LPIPS']=.14
        self.assertFalse(acceptance(base,better,base)[0])
        better['natural']['LPIPS']=.13;better['face']['nose_nme']=.15
        self.assertFalse(acceptance(base,better,base)[0])


if __name__=='__main__':unittest.main(verbosity=2)
