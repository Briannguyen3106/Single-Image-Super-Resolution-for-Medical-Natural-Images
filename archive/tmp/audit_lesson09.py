"""Isolated control-flow tests: no torch import, notebook execution or training."""
from pathlib import Path
import ast
import copy
import io
import json
import pickle
import tempfile
import types
import unittest
from uuid import uuid4

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'lesson_09_srresnet_kaggle_batch16.ipynb'
notebook = nbformat.read(NOTEBOOK, as_version=4)
namespace = {'Path': Path, 'json': json, 'uuid4': uuid4}
for name in ['assert_resume_metadata', 'write_json_atomic',
             'save_validation_checkpoint', 'commit_validation_record']:
    node = next(node for cell in notebook.cells if cell.cell_type == 'code'
                for node in ast.parse(cell.source).body
                if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]),
                 '<isolated-checkpoint-helper>', 'exec'), namespace)
loop = next(node for node in ast.parse(notebook.cells[18].source).body
            if isinstance(node, ast.Try)
            and any(isinstance(child, ast.While) for child in ast.walk(node)))
loop_code = compile(ast.Module(body=[loop], type_ignores=[]),
                    '<mocked-epoch-control>', 'exec')
work_parent = ROOT / 'outputs/code_audit/test_work'
work_parent.mkdir(parents=True, exist_ok=True)
assert work_parent.resolve().is_relative_to(ROOT)


class FakeTorch:
    def __init__(self):
        self.cuda = types.SimpleNamespace(get_rng_state_all=lambda: [])
        self.fail = None
        self.calls = []

    def get_rng_state(self):
        return [42]

    def save(self, state, path):
        self.calls.append(Path(path).name)
        assert namespace['pending_validation'] is True
        if self.fail and Path(path).name.startswith(self.fail):
            raise OSError('injected disk error')
        Path(path).write_bytes(pickle.dumps(state))


class Audit(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='case_', dir=work_parent)
        self.work = Path(self.temp.name)
        assert self.work.resolve().is_relative_to(work_parent.resolve())
        self.fake = FakeTorch()
        namespace.update(
            torch=self.fake, model=types.SimpleNamespace(state_dict=lambda: {}),
            optimizer=types.SimpleNamespace(state_dict=lambda: {}),
            config={'batch_size': 32}, runtime={'mode': 'test'}, epoch=1,
            history=[], best_psnr=-float('inf'), pending_validation=True,
            pending_train_mse=.08, pending_train_seconds=296., run_dir=self.work)
        self.validation = self.work / 'validation'
        self.validation.mkdir()
        self.record = {'epoch': 1, 'PSNR_dB': 20., 'SSIM': .5, 'LPIPS': .4}

    def tearDown(self):
        self.temp.cleanup()

    def commit(self, record=None):
        return namespace['commit_validation_record'](
            self.record if record is None else record, self.validation)

    def test_pending_first_epoch_without_best_can_resume(self):
        namespace['assert_resume_metadata']({
            'epoch': 1, 'history': [], 'pending_validation': True,
            'best_psnr': -float('inf')}, self.work)

    def test_completed_without_best_rejected(self):
        with self.assertRaises(AssertionError):
            namespace['assert_resume_metadata']({
                'epoch': 1, 'history': [self.record], 'pending_validation': False,
                'best_psnr': 20.}, self.work)

    def test_noncontiguous_history_rejected(self):
        (self.work / 'best.pt').touch()
        with self.assertRaises(AssertionError):
            namespace['assert_resume_metadata']({
                'epoch': 2, 'history': [{'epoch': 2}],
                'pending_validation': True, 'best_psnr': 20.}, self.work)

    def test_completed_checkpoint_and_globals_agree(self):
        self.assertTrue(self.commit())
        saved = pickle.loads((self.work / 'last.pt').read_bytes())
        self.assertEqual(saved['history'], [self.record])
        self.assertEqual(saved['epoch'], 1)
        self.assertFalse(saved['pending_validation'])
        self.assertFalse(namespace['pending_validation'])
        self.assertEqual(self.fake.calls, ['best.pt.tmp', 'last.pt.tmp'])

    def test_failed_best_save_is_retryable(self):
        self.fake.fail = 'best'
        with self.assertRaises(OSError):
            self.commit()
        self.assertTrue(namespace['pending_validation'])
        self.assertEqual(namespace['history'], [])
        self.fake.fail = None
        self.commit()
        self.assertEqual(len(namespace['history']), 1)

    def test_failed_last_save_keeps_old_last(self):
        previous = b'previous epoch boundary'
        (self.work / 'last.pt').write_bytes(previous)
        self.fake.fail = 'last'
        with self.assertRaises(OSError):
            self.commit()
        self.assertEqual((self.work / 'last.pt').read_bytes(), previous)
        self.assertTrue(namespace['pending_validation'])
        self.assertEqual(namespace['history'], [])
        self.fake.fail = None
        self.commit()
        self.assertEqual(len(namespace['history']), 1)

    def test_nonbest_keeps_best_file(self):
        namespace.update(epoch=2, history=[copy.deepcopy(self.record)], best_psnr=20.)
        (self.work / 'best.pt').write_bytes(b'best old')
        self.assertFalse(self.commit(dict(self.record, epoch=2, PSNR_dB=19.)))
        self.assertEqual((self.work / 'best.pt').read_bytes(), b'best old')

    def test_nan_does_not_commit(self):
        with self.assertRaises(ValueError):
            self.commit(dict(self.record, PSNR_dB=float('nan')))
        self.assertTrue(namespace['pending_validation'])
        self.assertEqual(namespace['history'], [])

    def test_infinity_json_is_strict_and_recursive(self):
        path = self.work / 'number.json'
        namespace['write_json_atomic'](path, {'v': [{'score': float('inf')}]})
        self.assertEqual(json.loads(path.read_text()), {'v': [{'score': 'Infinity'}]})

    def mock_loop(self, target):
        state = {'epoch': 1, 'TARGET_EPOCH': target, 'pending_validation': True,
                 'multi_epoch_training_incomplete': False,
                 'print': lambda *args, **kwargs: None}
        events = []
        def train():
            self.assertFalse(state['pending_validation'])
            state['epoch'] += 1
            state['pending_validation'] = True
            events.append('train2')
        def validate():
            events.append('val' + str(state['epoch']))
            state['pending_validation'] = False
        state.update(train_one_epoch_auto=train, validate_one_epoch_auto=validate)
        exec(loop_code, state)
        return events

    def test_pending_validation_before_next_training(self):
        self.assertEqual(self.mock_loop(2), ['val1', 'train2', 'val2'])

    def test_target_reached_still_finishes_pending(self):
        self.assertEqual(self.mock_loop(1), ['val1'])

    def test_inplace_mutations_scoped(self):
        for cell in notebook.cells:
            if cell.cell_type != 'code':
                continue
            self.assertFalse(any(
                isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute)
                and x.func.attr == 'clamp_' for x in ast.walk(ast.parse(cell.source))))
        infer = next(x for x in ast.parse(notebook.cells[16].source).body
                     if isinstance(x, ast.FunctionDef) and x.name == 'infer_tiled')
        self.assertTrue(any(
            isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute)
            and x.func.attr == 'inference_mode' for x in infer.decorator_list))


if __name__ == '__main__':
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Audit))
    print(stream.getvalue())
    report = {'notebook': NOTEBOOK.name, 'tests': result.testsRun,
              'failures': len(result.failures), 'errors': len(result.errors),
              'scope': 'isolated helpers with fake serialization and mocked loop; '
                       'no notebook cells/model/CUDA/training executed',
              'details': stream.getvalue()}
    (ROOT / 'outputs/code_audit/lesson09_audit_report.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)
