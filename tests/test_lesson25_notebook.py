"""Pure fixtures for isolated Notebook25 lifecycle helpers. No ML execution."""
import ast
import contextlib
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock
from uuid import uuid4
import zipfile


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = Path(os.environ.get('LESSON25_NOTEBOOK', ROOT / 'lesson_25_msrgan_kaggle.ipynb'))


def isolated_helpers(*names, namespace=None):
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    nodes = {}
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            for node in ast.parse(''.join(cell['source'])).body:
                if isinstance(node, ast.FunctionDef) and node.name in names:
                    nodes[node.name] = node
    if set(nodes) != set(names):
        raise AssertionError(f'Missing helper definitions: {set(names) - set(nodes)}')
    scope = {'Path': Path, 'hashlib': hashlib, 'zipfile': zipfile, 'stat': stat,
             'shutil': shutil, 'uuid4': uuid4, 'json': json, 'os': os,
             'time': time, 'math': math, 'print': lambda *args, **kwargs: None}
    scope.update(namespace or {})
    module = ast.Module(body=[nodes[name] for name in names], type_ignores=[])
    exec(compile(module, 'isolated_notebook25_helpers', 'exec'), scope)
    return scope


class SourceFixtures(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='n25_fixture_')
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.temp = self.root / 'unpacked'
        self.temp.mkdir()
        self.scope = isolated_helpers('choose_source', 'unpack_source', namespace={'TEMP': self.temp})

    def create_file(self, relative, content=b'fixture'):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def archive(self, name, members):
        path = self.root / name
        with zipfile.ZipFile(path, 'w') as archive:
            for member, data in members:
                archive.writestr(member, data)
        return path

    def test_auto_resume_ignores_baseline_and_requires_one_gan_source(self):
        self.create_file('baseline/last.pt')
        self.create_file('baseline/lesson24_abcd_u1000000_1234.zip')
        with self.assertRaises(ValueError):
            self.scope['choose_source']('auto', self.root, 'resume')
        gan = self.create_file('lesson25_abcd_u0005000_1234.zip')
        self.assertEqual(self.scope['choose_source']('auto', self.root, 'resume'), gan)
        self.create_file('lesson25_abcd_u0010000_2345.zip')
        with self.assertRaises(ValueError):
            self.scope['choose_source']('auto', self.root, 'resume')

    def test_explicit_source_does_not_guess_an_alternative(self):
        present = self.create_file('chosen.pt')
        self.assertEqual(self.scope['choose_source'](str(present), self.root, 'resume'), present)
        with self.assertRaises(FileNotFoundError):
            self.scope['choose_source'](str(self.root / 'missing.pt'), self.root, 'resume')

    def test_auto_pretrain_accepts_delivered_package_name(self):
        package = self.create_file('lesson25_best995k_pretrain_input.zip')
        self.assertEqual(self.scope['choose_source']('auto', self.root, 'pretrain'), package)
        self.create_file('other/best.pt')
        with self.assertRaises(ValueError):
            self.scope['choose_source']('auto', self.root, 'pretrain')

    def test_pretrain_extracts_needed_files_without_copying_dataset(self):
        package = self.archive('pretrain.zip', [('best.pt', b'g'), ('vgg19_conv5_4.pt', b'vgg'),
                                                ('DIV2K/image.png', b'unwanted')])
        checkpoint = self.scope['unpack_source'](package, 'pretrain')
        self.assertEqual(checkpoint.read_bytes(), b'g')
        self.assertEqual((checkpoint.parent / 'vgg19_conv5_4.pt').read_bytes(), b'vgg')
        self.assertFalse((checkpoint.parent / 'DIV2K').exists())

    def test_zip_rejects_traversal_rooted_drive_and_symlink_entries(self):
        for index, member in enumerate(['../best.pt', '/best.pt', '\\best.pt', 'C:/best.pt', 'x/../../best.pt']):
            with self.subTest(member=member):
                package = self.archive(f'unsafe{index}.zip', [(member, b'outside')])
                with self.assertRaises(ValueError):
                    self.scope['unpack_source'](package, 'pretrain')
        link = zipfile.ZipInfo('best.pt')
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        package = self.archive('link.zip', [(link, '../outside')])
        with self.assertRaises(ValueError):
            self.scope['unpack_source'](package, 'pretrain')
        self.assertFalse((self.root / 'best.pt').exists())

    def test_zip_requires_one_checkpoint_of_the_requested_role(self):
        for name, members in [('missing.zip', [('best.pt', b'g')]),
                              ('duplicate.zip', [('a/last.pt', b'a'), ('b/last.pt', b'b')])]:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    self.scope['unpack_source'](self.archive(name, members), 'resume')


class ResumePayloadFixtures(unittest.TestCase):
    def setUp(self):
        self.config = {'kind': 'lesson25_msrgan_v1', 'total_updates': 400000, 'batch_size': 16,
                       'lr': 1e-4, 'gamma': .5, 'milestones': [50000, 100000, 200000, 300000],
                       'betas': [.9, .99], 'eps': 1e-8, 'weight_decay': 0.}
        self.scope = isolated_helpers('validate_resume_payload', namespace={
            'CONFIG': self.config, 'CATALOG_SHA': 'catalog', 'VAL_EVERY': 5000, 'EXPECTED_RUN_ID': None})

    def payload(self, step=5000, pending=False):
        history = [{'step': 0, 'LPIPS': .3}]
        if not pending:
            history.append({'step': 5000, 'LPIPS': .2})
        best = {'step': history[-1]['step'], 'metrics': {'LPIPS': history[-1]['LPIPS']}}
        result = {'kind': self.config['kind'], 'config': self.config, 'catalog_sha256': 'catalog',
                  'model': {}, 'discriminator': {}, 'rng': {}, 'runtime': {}, 'next_sample_index': step * 16,
                  'state': {'step': step, 'pending_validation': pending, 'history': history,
                            'best': best, 'logical_run_id': 'run25'}}
        for suffix in ['g', 'd']:
            result['scheduler_' + suffix] = {'last_epoch': step, 'gamma': .5,
                                             'milestones': dict.fromkeys(self.config['milestones'], 1)}
            result['optimizer_' + suffix] = {'param_groups': [{'lr': 1e-4, 'betas': [.9, .99],
                                                               'eps': 1e-8, 'weight_decay': 0.}]}
        return result

    def test_committed_and_pending_validation_boundaries_are_accepted(self):
        for pending in [True, False]:
            with self.subTest(pending=pending):
                payload = self.payload(pending=pending)
                self.assertIs(self.scope['validate_resume_payload'](payload), payload['state'])

    def test_baseline_missing_state_cursor_and_history_errors_are_rejected(self):
        mutations = [
            lambda p: p.update(kind='lesson24_G_inference'),
            lambda p: p.pop('optimizer_d'),
            lambda p: p.update(next_sample_index=79999),
            lambda p: p['state'].update(pending_validation='false'),
            lambda p: p['state']['history'].append({'step': 5000, 'LPIPS': .2}),
            lambda p: p['state']['best']['metrics'].update(LPIPS=.1),
            lambda p: p['scheduler_d'].update(last_epoch=4999),
            lambda p: p['optimizer_d']['param_groups'][0].update(lr=1e-3),
        ]
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index):
                payload = self.payload()
                mutate(payload)
                with self.assertRaises(ValueError):
                    self.scope['validate_resume_payload'](payload)

    def test_pending_nonvalidation_step_and_another_run_are_rejected(self):
        payload = self.payload(step=5001, pending=True)
        with self.assertRaises(ValueError):
            self.scope['validate_resume_payload'](payload)
        self.scope['EXPECTED_RUN_ID'] = 'another_run'
        with self.assertRaises(ValueError):
            self.scope['validate_resume_payload'](self.payload())


class CheckpointFixtures(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='n25_state_')
        self.addCleanup(self.directory.cleanup)
        self.run = Path(self.directory.name) / 'run'
        self.run.mkdir()
        self.state = {'step': 5000, 'pending_validation': True, 'history': [],
                      'logical_run_id': 'run25', 'best': None}
        self.writes = []
        optimizer = lambda name: SimpleNamespace(state_dict=lambda: {'name': name})
        scheduler = lambda name: SimpleNamespace(last_epoch=5000, state_dict=lambda: {'name': name, 'last_epoch': 5000})
        self.scope = isolated_helpers('checkpoint_payload', 'save_last', 'sync_metadata', 'json_write', namespace={
            'STATE': self.state, 'CONFIG': {'kind': 'lesson25_msrgan_v1', 'batch_size': 16},
            'CATALOG_SHA': 'catalog', 'REFERENCE': {'commit': 'source'}, 'G': 'Gweights', 'D': 'Dweights',
            'OPT_G': optimizer('AdamG'), 'OPT_D': optimizer('AdamD'),
            'SCH_G': scheduler('schedulerG'), 'SCH_D': scheduler('schedulerD'),
            'cpu_state': lambda network: {'weights': network}, 'pack_rng': lambda: {'rng': 'saved'},
            'RUNTIME': {}, 'SESSION_START': time.monotonic(), 'SESSION_COUNTER_START': {},
            'SESSION_INPUT_TOTALS': {}, 'session_counter_snapshot': lambda *args: {'updates': 1},
            'TRAINING_DIRTY': False, 'DEVICE': 'fake', 'RUN': self.run, 'BEST_FILE_STEP': None,
            'torch': SimpleNamespace(cuda=SimpleNamespace(max_memory_allocated=lambda _: 12,
                                                        max_memory_reserved=lambda _: 24)),
            'atomic_torch_save': lambda payload, path: self.writes.append((copy.deepcopy(payload), path)),
        })

    def test_payload_preserves_both_networks_optimizers_schedulers_and_cursor(self):
        payload = self.scope['checkpoint_payload']()
        self.assertEqual(payload['model'], {'weights': 'Gweights'})
        self.assertEqual(payload['discriminator'], {'weights': 'Dweights'})
        self.assertEqual([payload[key]['name'] for key in ['optimizer_g', 'optimizer_d']], ['AdamG', 'AdamD'])
        self.assertEqual([payload[key]['name'] for key in ['scheduler_g', 'scheduler_d']], ['schedulerG', 'schedulerD'])
        self.assertEqual(payload['next_sample_index'], 80000)
        self.assertEqual(payload['rng'], {'rng': 'saved'})

    def test_dirty_or_mismatched_pair_never_overwrites_checkpoint(self):
        self.scope['TRAINING_DIRTY'] = True
        with self.assertRaises(RuntimeError):
            self.scope['save_last']()
        self.assertFalse(self.writes)
        self.scope['TRAINING_DIRTY'] = False
        self.scope['SCH_D'].last_epoch = 4999
        with self.assertRaises((AssertionError, RuntimeError)):
            self.scope['save_last']()
        self.assertFalse(self.writes)
        self.scope['SCH_D'].last_epoch = 5000
        self.scope['save_last']()
        self.assertEqual(len(self.writes), 1)
        self.assertEqual(self.writes[0][1], self.run / 'last.pt')

    def test_validation_commit_can_save_proposed_state_before_publishing_it(self):
        proposed = {**self.state, 'pending_validation': False, 'history': [{'step': 5000}]}
        self.scope['save_last'](proposed)
        self.assertFalse(self.writes[0][0]['state']['pending_validation'])
        self.assertTrue(self.state['pending_validation'])


class Scalar:
    def __init__(self, value):
        self.value = value

    def to(self, *args, **kwargs): return self
    def detach(self): return self
    def backward(self): return None
    def __mul__(self, other): return Scalar(self.value * other)
    __rmul__ = __mul__
    def __add__(self, other): return Scalar(self.value + (other.value if isinstance(other, Scalar) else other))
    __radd__ = __add__


class TrainingStateFixtures(unittest.TestCase):
    def make_scope(self, failure=False, pending=False):
        events, saves = [], []
        state = {'step': 0, 'pending_validation': pending, 'history': [], 'best': None,
                 'training_loss_sum': 0., 'training_loss_count': 0,
                 'train_seconds': 0., 'data_wait_seconds': 0.}

        class Network:
            def train(self): return self
            def eval(self): return self
            def requires_grad_(self, value): return self
            def __call__(self, value): return Scalar(.5)

        class Optimizer:
            def __init__(self, name):
                self.name = name
                self.param_groups = [{'lr': 1e-4}]
            def zero_grad(self, **kwargs): return None
            def step(self):
                events.append(self.name)
                if failure and self.name == 'D':
                    raise RuntimeError('simulated interruption in D update')

        class Scheduler:
            def __init__(self): self.last_epoch = 0
            def step(self): self.last_epoch += 1

        def evaluate():
            state['history'].append({'step': state['step']})
            state['pending_validation'] = False

        def save(*args):
            self.assertFalse(scope['TRAINING_DIRTY'])
            saves.append(copy.deepcopy(state))

        profile = SimpleNamespace(sum=lambda **kwargs: SimpleNamespace(tolist=lambda: [0., 0., 1., 0.]))
        batch = {'lr': Scalar(0), 'hr': Scalar(1), 'input_profile': profile}
        scope = isolated_helpers('train_until_session_end', namespace={
            'TRAINING_DIRTY': False, 'STATE': state, 'TOTAL': 1,
            'SessionBudgetReached': type('SessionBudgetReached', (RuntimeError,), {}),
            'evaluate_validation': evaluate, 'require_time': lambda *args: None,
            'DataLoader': lambda *args, **kwargs: [batch], 'TRAIN_DATA': object(),
            'UpdateBatches': lambda *args: [], 'training_loader_options': lambda *args: {},
            'NUM_WORKERS': 2, 'CONFIG': {'seed': 0, 'milestones': []}, 'DEVICE': 'fake',
            'G': Network(), 'D': Network(), 'VGG': Network(),
            'OPT_G': Optimizer('G'), 'OPT_D': Optimizer('D'), 'SCH_G': Scheduler(), 'SCH_D': Scheduler(),
            'F': SimpleNamespace(l1_loss=lambda *args, **kwargs: Scalar(.2)),
            'BCE': lambda *args: Scalar(.3),
            'torch': SimpleNamespace(no_grad=contextlib.nullcontext, ones_like=lambda _: Scalar(1),
                zeros_like=lambda _: Scalar(0),
                stack=lambda values: SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: [v.value for v in values]))),
            'READER_FIELDS': ['disk_cache_reads', 'memory_hits', 'png_decodes', 'cache_errors'],
            'SESSION_INPUT_TOTALS': dict.fromkeys(['disk_cache_reads', 'memory_hits', 'png_decodes', 'cache_errors'], 0.),
            'VAL_EVERY': 5000, 'SAVE_EVERY': 1000, 'RUN': Path('not-written'),
            'save_last': save, 'sync_metadata': lambda: None, 'cpu_state': lambda _: {},
            'atomic_torch_save': lambda *args: None,
        })
        return scope, events, saves

    def test_complete_pair_commits_once_and_finishes_pending_validation(self):
        scope, events, saves = self.make_scope(pending=True)
        scope['train_until_session_end']()
        self.assertEqual(events, ['G', 'D'])
        self.assertEqual(scope['STATE']['step'], 1)
        self.assertEqual(scope['STATE']['history'], [{'step': 0}, {'step': 1}])
        self.assertTrue(saves[0]['pending_validation'])
        self.assertFalse(saves[-1]['pending_validation'])
        self.assertEqual({saved['step'] for saved in saves}, {1})
        self.assertFalse(scope['TRAINING_DIRTY'])

    def test_interrupted_second_half_keeps_committed_step_and_blocks_ram_retry(self):
        scope, events, saves = self.make_scope(failure=True)
        with self.assertRaises(RuntimeError):
            scope['train_until_session_end']()
        self.assertEqual(events, ['G', 'D'])
        self.assertEqual(scope['STATE']['step'], 0)
        self.assertTrue(scope['TRAINING_DIRTY'])
        self.assertFalse(saves)
        with self.assertRaises(RuntimeError):
            scope['train_until_session_end']()
        self.assertEqual(events, ['G', 'D'])


class ExportFixtures(unittest.TestCase):
    def test_export_uses_committed_disk_state_even_when_ram_is_newer_and_dirty(self):
        with tempfile.TemporaryDirectory(prefix='n25_export_') as directory:
            root = Path(directory)
            run = root / 'run'
            run.mkdir()
            checkpoint = run / 'last.pt'
            checkpoint.write_bytes(b'committed checkpoint fixture')
            config = {'kind': 'lesson25_msrgan_v1', 'batch_size': 16}
            best = {'step': 4, 'metrics': {'LPIPS': .2}, 'model': {'weights': 'committed'}}
            committed = {'step': 4, 'pending_validation': False, 'logical_run_id': 'abc12345678',
                         'history': [{'step': 4, 'LPIPS': .2}], 'best': best}
            saved = {'kind': config['kind'], 'config': config, 'state': committed,
                     'scheduler_g': {'last_epoch': 4}, 'scheduler_d': {'last_epoch': 4},
                     'next_sample_index': 64, 'runtime': {'origin': 'committed'}}
            dirty = {**committed, 'step': 9, 'history': [{'step': 9, 'dirty': True}],
                     'best': {'step': 9, 'model': {'weights': 'dirty'}}}

            def write_fake_checkpoint(payload, path):
                Path(path).write_text(json.dumps(payload), encoding='utf-8')

            scope = isolated_helpers('file_sha256', 'json_write', 'sync_metadata', 'export_committed_bundle', namespace={
                'ROOT': root, 'RUN': run, 'CONFIG': config, 'STATE': dirty,
                'TRAINING_DIRTY': True, 'BEST_FILE_STEP': 9,
                'atomic_torch_save': write_fake_checkpoint,
                'torch': SimpleNamespace(load=lambda *args, **kwargs: copy.deepcopy(saved)),
            })
            ipython = ModuleType('IPython')
            display = ModuleType('IPython.display')
            display.FileLink = str
            display.display = lambda *args: None
            with mock.patch.dict(sys.modules, {'IPython': ipython, 'IPython.display': display}):
                output = scope['export_committed_bundle']()
            with zipfile.ZipFile(output) as archive:
                status = json.loads(archive.read('status.json'))
                history = json.loads(archive.read('history.json'))
                best_output = json.loads(archive.read('best.pt'))
                manifest = json.loads(archive.read('bundle_manifest.json'))
                self.assertEqual(archive.read('last.pt'), b'committed checkpoint fixture')
            self.assertEqual(status['step'], 4)
            self.assertEqual(history, [{'step': 4, 'LPIPS': .2}])
            self.assertEqual(best_output['model'], {'weights': 'committed'})
            self.assertEqual(manifest['step'], 4)
            self.assertEqual(manifest['next_sample_index'], 64)
            self.assertEqual(manifest['last_sha256'], hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            self.assertEqual(dirty['step'], 9)
            self.assertTrue(scope['TRAINING_DIRTY'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
