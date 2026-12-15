"""Verify generated notebook structure and pure boundary helpers without executing cells."""
import ast
from copy import deepcopy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import stat
import tempfile
import unittest
from uuid import uuid4
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
NOTEBOOK = HERE/'lesson_25_msrgan_kaggle.ipynb'


def code_cells(path=NOTEBOOK):
    return [''.join(cell['source']) for cell in json.loads(path.read_text(encoding='utf-8'))['cells']
            if cell['cell_type'] == 'code']


def pure_helpers():
    names = {'file_sha256','choose_source','unpack_source','resolve_vgg_source','validate_resume_payload'}
    nodes = [node for source in code_cells() for node in ast.parse(source).body
             if isinstance(node,ast.FunctionDef) and node.name in names]
    space = {'Path':Path,'hashlib':hashlib,'shutil':shutil,'stat':stat,'uuid4':uuid4,
             'zipfile':zipfile,'math':math,'EXPECTED_RUN_ID':None,'VAL_EVERY':5000}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'isolated_boundary_helpers','exec'),space)
    return space


class NotebookChecks(unittest.TestCase):
    def test_schema_and_compile(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
        self.assertEqual(notebook['nbformat'],4)
        ids = [cell['id'] for cell in notebook['cells']]
        self.assertEqual(len(ids),len(set(ids)))
        for index,cell in enumerate(notebook['cells']):
            if cell['cell_type'] == 'code':
                self.assertIsNone(cell['execution_count'])
                self.assertEqual(cell['outputs'],[])
                compile(''.join(cell['source']),f'cell_{index}','exec')

    def test_generator_is_deterministic(self):
        spec = importlib.util.spec_from_file_location('candidate_builder',HERE/'build_lesson25.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.build(ROOT),json.loads(NOTEBOOK.read_text(encoding='utf-8')))

    def test_reader_model_and_metrics_match_baseline(self):
        baseline = code_cells(ROOT/'lesson_24_msrresnet_baseline_kaggle.ipynb')
        current = code_cells()
        def definitions(sources):
            return {node.name:ast.dump(node,include_attributes=False)
                    for source in sources for node in ast.parse(source).body
                    if isinstance(node,(ast.FunctionDef,ast.ClassDef))}
        old,new = definitions(baseline),definitions(current)
        for name in ['default_init_weights','make_layer','ResidualBlockNoBN','MSRResNet',
                     'TrainingImageStore','PairedSamples','UpdateBatches','training_loader_options',
                     'tiled','tiled_with_fallback','bchw','read_pair','bicubic_for',
                     'lp_distance_on','lp_distance','psnr','cpu_image_metrics','image_metrics']:
            self.assertEqual(old[name],new[name],name)

    def test_snapshots_match_semantic_cells(self):
        cells = code_cells()
        state_tree = ast.parse(cells[4])
        bindings = {node.targets[0].id:node for node in state_tree.body
                    if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name)}
        snapshots = ast.literal_eval(bindings['SOURCE_SNAPSHOTS'].value)
        execution = ast.literal_eval(bindings['EXECUTION_SOURCE'].value)
        state_nodes = [node for node in state_tree.body if node not in
                       [bindings['SOURCE_SNAPSHOTS'],bindings['EXECUTION_SOURCE']]]
        state_source = snapshots['source_state.py']
        self.assertEqual(ast.dump(ast.Module(body=state_nodes,type_ignores=[]),include_attributes=False),
                         ast.dump(ast.parse(state_source),include_attributes=False))
        names = ['source_setup.py','source_data.py','source_model_cell.py','source_state.py',
                 'source_metrics.py','source_validation.py','source_training.py','source_export.py']
        for name,source in zip(names,[cells[1],cells[2],cells[3],state_source,*cells[5:]]):
            self.assertEqual(snapshots[name],source,name)
        self.assertEqual(execution,'\n\n'.join(snapshots.values())+'\n')


class Boundaries(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name)
        self.space = pure_helpers()
        self.space['TEMP'] = self.root/'temp'
        self.space['TEMP'].mkdir()

    def test_pretrain_auto_matches_delivered_filename(self):
        source = self.root/'lesson25_best995k_pretrain_input.zip'
        source.write_bytes(b'fixture')
        self.assertEqual(self.space['choose_source']('auto',self.root,'pretrain'),source)

    def test_auto_missing_or_ambiguous_fails(self):
        with self.assertRaises(ValueError):
            self.space['choose_source']('auto',self.root,'pretrain')
        for name in ['a','b']:
            folder=self.root/name;folder.mkdir();(folder/'best.pt').write_bytes(b'fixture')
        with self.assertRaises(ValueError):
            self.space['choose_source']('auto',self.root,'pretrain')

    def test_baseline_last_is_not_a_gan_auto_candidate(self):
        folder = self.root/'baseline';folder.mkdir();(folder/'last.pt').write_bytes(b'fixture')
        with self.assertRaises(ValueError):
            self.space['choose_source']('auto',self.root,'resume')

    def test_safe_archive_extracts_only_pretrain_members(self):
        source=self.root/'weights.zip'
        with zipfile.ZipFile(source,'w') as archive:
            archive.writestr('best.pt',b'best')
            archive.writestr('vgg19_conv5_4.pt',b'vgg')
            archive.writestr('unrelated-large.pt',b'not-extracted')
        selected=self.space['unpack_source'](source,'pretrain')
        self.assertEqual(selected.read_bytes(),b'best')
        self.assertEqual((selected.parent/'vgg19_conv5_4.pt').read_bytes(),b'vgg')
        self.assertFalse((selected.parent/'unrelated-large.pt').exists())

    def test_archive_rejects_traversal_absolute_and_symlink(self):
        for bad in ['../escape','/escape','C:/escape','\\\\server\\escape']:
            with self.subTest(member=bad):
                source=self.root/(uuid4().hex+'.zip')
                with zipfile.ZipFile(source,'w') as archive:
                    archive.writestr(bad,b'bad')
                with self.assertRaises(ValueError):
                    self.space['unpack_source'](source,'resume')
        source=self.root/'symlink.zip'
        with zipfile.ZipFile(source,'w') as archive:
            info=zipfile.ZipInfo('alias');info.external_attr=(stat.S_IFLNK|0o777)<<16
            archive.writestr(info,b'../outside')
        with self.assertRaises(ValueError):
            self.space['unpack_source'](source,'resume')

    def test_vgg_resume_extracts_from_attached_pack_and_hashes(self):
        weights=b'feature-weights'
        self.space['VGG_FEATURE_SHA']=hashlib.sha256(weights).hexdigest()
        pack=self.root/'lesson25_best995k_pretrain_input.zip'
        with zipfile.ZipFile(pack,'w') as archive:
            archive.writestr('best.pt',b'not-needed')
            archive.writestr('vgg19_conv5_4.pt',weights)
        checkpoint=self.root/'resume'/'last.pt'
        actual=self.space['resolve_vgg_source']('auto',checkpoint,self.root)
        self.assertEqual(actual.read_bytes(),weights)
        self.assertFalse((actual.parent/'best.pt').exists())
        self.space['VGG_FEATURE_SHA']='wrong'
        with self.assertRaises(ValueError):
            self.space['resolve_vgg_source'](actual,checkpoint,self.root)


class ResumeState(unittest.TestCase):
    def setUp(self):
        self.space=pure_helpers()
        self.config={'kind':'lesson25_msrgan_v1','total_updates':400000,'batch_size':16,
                     'lr':1e-4,'gamma':.5,'milestones':[50000,100000,200000,300000],
                     'betas':[.9,.99],'eps':1e-8,'weight_decay':0.}
        self.space.update(CONFIG=self.config,CATALOG_SHA='catalog')

    def payload(self,step,pending):
        end=step if pending else step//5000*5000+1
        history=[{'step':value,'LPIPS':.3-value/1e7} for value in range(0,end,5000)]
        best=None if not history else {'step':history[-1]['step'],'metrics':{'LPIPS':history[-1]['LPIPS']}}
        lr=1e-4*.5**sum(step>=mark for mark in self.config['milestones'])
        scheduler={'last_epoch':step,'gamma':.5,'milestones':dict.fromkeys(self.config['milestones'],1)}
        optimizer={'param_groups':[{'lr':lr,'betas':[.9,.99],'eps':1e-8,'weight_decay':0.}]}
        return {'kind':self.config['kind'],'config':self.config,'catalog_sha256':'catalog',
                'model':{},'discriminator':{},'optimizer_g':deepcopy(optimizer),'optimizer_d':deepcopy(optimizer),
                'scheduler_g':deepcopy(scheduler),'scheduler_d':deepcopy(scheduler),'rng':{},'runtime':{},
                'next_sample_index':step*16,'state':{'step':step,'pending_validation':pending,
                    'history':history,'best':best,'logical_run_id':'run'}}

    def test_valid_fresh_pending_intermediate_milestone_and_complete_states(self):
        for step,pending in [(0,True),(0,False),(1000,False),(50000,True),(50000,False),(400000,True),(400000,False)]:
            with self.subTest(step=step,pending=pending):
                self.assertEqual(self.space['validate_resume_payload'](self.payload(step,pending))['step'],step)

    def test_rejects_wrong_kind_config_cursor_scheduler_lr_and_history(self):
        changes=[lambda p:p.update(kind='lesson24'),lambda p:p.update(next_sample_index=1),
                 lambda p:p['scheduler_d'].update(last_epoch=0),
                 lambda p:p['optimizer_g']['param_groups'][0].update(lr=1e-4),
                 lambda p:p['state']['history'].append(dict(p['state']['history'][-1])),
                 lambda p:p['state'].update(pending_validation='yes')]
        for change in changes:
            payload=self.payload(50000,False);change(payload)
            with self.assertRaises(ValueError):
                self.space['validate_resume_payload'](payload)

    def test_run_id_guard(self):
        self.space['EXPECTED_RUN_ID']='another-run'
        with self.assertRaises(ValueError):
            self.space['validate_resume_payload'](self.payload(50000,False))


if __name__ == '__main__':
    unittest.main(verbosity=2)
