"""Filesystem-only regression tests; no notebook cells or models executed."""
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

# Materialize a standalone helper module; do not execute a notebook cell.
from fix_lesson24_data_discovery import HELPERS, PREPARE
Path('tmp/lesson24_discovery_helpers.py').write_bytes(
    ('from pathlib import Path\n\n'+HELPERS+'\n'+PREPARE).encode('utf-8'))
import lesson24_discovery_helpers as helper

class DataDiscoveryTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='lesson24_paths_',dir=Path('tmp').resolve())
        self.root=Path(self.temp.name).resolve()
        assert self.root.is_relative_to((Path.cwd()/'tmp').resolve())
        helper.DATA_ROOT_OVERRIDE=self.root
        helper.HR_DIR_OVERRIDE=None
        helper.LR_DIR_OVERRIDE=None

    def tearDown(self):
        # Only our verified synthetic fixture tree is removed, never any dataset.
        assert self.root.is_relative_to((Path.cwd()/'tmp').resolve())
        self.temp.cleanup()

    def fake_images(self,directory,lr=False):
        directory=self.root/directory
        directory.mkdir(parents=True,exist_ok=True)
        for image_id in ['0001','0007','0800']:
            (directory/(image_id+('x4' if lr else '')+'.png')).write_bytes(b'fixture-name-only')
        return directory

    def prepare(self):
        with contextlib.redirect_stdout(io.StringIO()): return helper.prepare_data()

    def test_original_project_layout(self):
        hr=self.fake_images('dataset/DIV2K_train_HR')
        lr=self.fake_images('dataset/DIV2K_train_LR_bicubic/X4',lr=True)
        self.assertEqual(self.prepare(),(hr,lr))

    def test_screenshot_nested_hr_and_nested_lr_alias(self):
        hr=self.fake_images('datasets/owner/div2k/DIV2K_train_HR/DIV2K_train_HR')
        lr=self.fake_images('datasets/owner/div2k/DIV2K_train_LR_bicubic_X4/DIV2K_train_LR_bicubic/X4',lr=True)
        self.assertEqual(self.prepare(),(hr,lr))

    def test_flat_lr_alias(self):
        hr=self.fake_images('dataset/DIV2K_train_HR/DIV2K_train_HR')
        lr=self.fake_images('dataset/DIV2K_train_LR_bicubic_X4',lr=True)
        self.assertEqual(self.prepare(),(hr,lr))

    def test_separately_attached_hr_and_lr(self):
        hr=self.fake_images('hr-mount/DIV2K_train_HR')
        lr=self.fake_images('lr-mount/DIV2K_train_LR_bicubic_X4/X4',lr=True)
        self.assertEqual(self.prepare(),(hr,lr))

    def test_multiple_copies_not_silently_chosen(self):
        self.fake_images('copy1/DIV2K_train_HR')
        self.fake_images('copy2/DIV2K_train_HR')
        self.fake_images('copy1/DIV2K_train_LR_bicubic/X4',lr=True)
        with self.assertRaisesRegex(RuntimeError,'nhiều thư mục'):self.prepare()

    def test_partial_raw_data_reports_missing_side_not_zip_counts(self):
        self.fake_images('dataset/DIV2K_train_HR/DIV2K_train_HR')
        with self.assertRaisesRegex(RuntimeError,'chưa tìm đủ hai thư mục'):self.prepare()

    def test_explicit_leaf_override(self):
        hr=self.fake_images('custom/hr')
        lr=self.fake_images('custom/lr',lr=True)
        helper.HR_DIR_OVERRIDE=hr;helper.LR_DIR_OVERRIDE=lr
        self.assertEqual(self.prepare(),(hr,lr))

    def test_official_val_ignored(self):
        hr=self.fake_images('dataset/DIV2K_train_HR')
        lr=self.fake_images('dataset/DIV2K_train_LR_bicubic/X4',lr=True)
        self.fake_images('other/DIV2K_valid_HR')
        self.fake_images('other/DIV2K_valid_LR_bicubic/X4',lr=True)
        self.assertEqual(self.prepare(),(hr,lr))

if __name__=='__main__':
    notebook=Path('lesson_24_msrresnet_baseline_kaggle.ipynb')
    n=json.loads(notebook.read_text(encoding='utf-8'))
    cell_tree=ast.parse(''.join(n['cells'][5]['source']))
    test_tree=ast.parse(HELPERS+'\n'+PREPARE)
    nodes={x.name:ast.dump(x,include_attributes=False) for x in cell_tree.body if isinstance(x,ast.FunctionDef)}
    assert all(nodes[x.name]==ast.dump(x,include_attributes=False) for x in test_tree.body)
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(DataDiscoveryTest)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful()
    import nbformat
    nbformat.validate(nbformat.read(notebook,as_version=4))
    for c in n['cells']:
        if c['cell_type']=='code': compile(''.join(c['source']),notebook.name,'exec')
    report={'notebook':notebook.name,'sha256':hashlib.sha256(notebook.read_bytes()).hexdigest(),
        'tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
        'scope':'Standalone path-discovery helpers on synthetic name-only files; AST matches notebook; no notebook cells, image decoding, models, CUDA or training executed',
        'static_checks':['nbformat schema','code cells compile','only data cell changed; other cells/outputs preserved'],
        'Kaggle_result_confirmed':False}
    Path('outputs/code_audit/lesson24_data_path_fix_audit.json').write_bytes(
        (json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
    print(json.dumps(report,ensure_ascii=False,indent=2))
