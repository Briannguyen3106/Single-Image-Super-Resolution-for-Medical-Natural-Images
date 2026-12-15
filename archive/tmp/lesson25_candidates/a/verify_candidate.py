"""Check candidate A structure and independent file-boundary helpers without ML execution."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import stat
import tempfile
import unittest
from uuid import uuid4
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NOTEBOOK = HERE / 'lesson_25_msrgan_kaggle.ipynb'


def notebook():
    return json.loads(NOTEBOOK.read_text(encoding='utf-8'))


def source(index):
    return ''.join(notebook()['cells'][index]['source'])


def helpers():
    names = {'select_source', 'file_sha256', 'unpack_source'}
    nodes = [node for node in ast.parse(source(3)).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {'Path': Path, 'hashlib': hashlib, 'zipfile': zipfile,
                 'stat': stat, 'uuid4': uuid4, 'shutil': shutil, '__builtins__': __builtins__}
    import os
    namespace['os'] = os
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'isolated_file_helpers', 'exec'), namespace)
    return namespace


class CandidateChecks(unittest.TestCase):
    def test_all_cells_compile_without_execution(self):
        for index, cell in enumerate(notebook()['cells']):
            if cell['cell_type'] == 'code':
                self.assertIsNone(cell['execution_count'])
                self.assertEqual(cell['outputs'], [])
                compile(''.join(cell['source']), f'lesson25_cell_{index}', 'exec')

    def test_reader_class_unchanged(self):
        def definition(text, name):
            return ast.dump(next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == name), include_attributes=False)
        original = (ROOT / 'tools/lesson24_reader.py').read_text(encoding='utf-8')
        self.assertEqual(definition(source(5), 'TrainingImageStore'), definition(original, 'TrainingImageStore'))

    def test_g_class_unchanged(self):
        original = json.loads((ROOT / 'lesson_24_msrresnet_baseline_kaggle.ipynb').read_text(encoding='utf-8'))
        def definition(text):
            return ast.dump(next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == 'MSRResNet'), include_attributes=False)
        self.assertEqual(definition(source(7)), definition(''.join(original['cells'][7]['source'])))

    def test_source_selection_rejects_ambiguity(self):
        select = helpers()['select_source']
        with self.assertRaises(ValueError):
            select('auto', [], 'fixture')
        self.assertEqual(select('auto', [Path('a')], 'fixture'), Path('a'))
        with self.assertRaises(ValueError):
            select('auto', [Path('a'), Path('b')], 'fixture')

    def test_select_missing_explicit_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                helpers()['select_source'](str(Path(folder) / 'absent.pt'), [], 'fixture')

    def test_zip_only_extracts_requested_members(self):
        ns = helpers()
        with tempfile.TemporaryDirectory() as folder:
            ns['TEMP'] = Path(folder)
            path = Path(folder) / 'pretrain.zip'
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('best.pt', b'best')
                archive.writestr('large-unneeded.txt', b'unneeded')
            out = ns['unpack_source'](path, {'best.pt'})
            self.assertEqual((out / 'best.pt').read_bytes(), b'best')
            self.assertFalse((out / 'large-unneeded.txt').exists())

    def test_zip_escape_is_rejected(self):
        for member in ['../escape', '/absolute', 'C:/absolute']:
            ns = helpers()
            with tempfile.TemporaryDirectory() as folder:
                ns['TEMP'] = Path(folder)
                path = Path(folder) / 'unsafe.zip'
                with zipfile.ZipFile(path, 'w') as archive:
                    archive.writestr(member, b'x')
                with self.assertRaises(ValueError):
                    ns['unpack_source'](path)

    def test_symbolic_link_is_rejected(self):
        ns = helpers()
        with tempfile.TemporaryDirectory() as folder:
            ns['TEMP'] = Path(folder)
            path = Path(folder) / 'unsafe.zip'
            info = zipfile.ZipInfo('link')
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr(info, b'outside')
            with self.assertRaises(ValueError):
                ns['unpack_source'](path)

    def test_training_boundaries(self):
        train = source(15)
        self.assertEqual(train.count('prediction = G(low)'), 1)
        self.assertIn('old_fake = prediction.detach()', train)
        self.assertIn('with torch.no_grad():\n                target_feature = VGG(high)', train)
        self.assertIn('F.l1_loss(VGG(prediction), target_feature', train)
        self.assertNotIn('clamp', train)
        self.assertNotIn('autocast', train)
        self.assertLess(train.index('OPT_G.step()'), train.index('OPT_D.step()'))
        self.assertLess(train.index('OPT_D.step()'), train.index("STATE['step'] += 1"))
        self.assertIn('torch.stack(values).cpu().tolist()', train)

    def test_export_uses_disk_checkpoint(self):
        export = source(17)
        self.assertIn("torch.load(checkpoint, map_location='cpu', weights_only=True)", export)
        self.assertNotIn('checkpoint_payload(', export)
        self.assertIn('compression=zipfile.ZIP_STORED', export)


if __name__ == '__main__':
    unittest.main(verbosity=2)
