"""Check trained-state loading and sparse validation without running notebook cells."""

import ast
import hashlib
import json
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import nbformat
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding='utf8')
PATH = ROOT / 'lesson_21_srgan_B_continue_20k_kaggle_b32.ipynb'
PARENT = ROOT / 'outputs/lesson_20_srgan_ablation_extension/kaggle_srgan_ablation20_b32_20261106T070018Z_74d34bb4/arms/B'
notebook = nbformat.read(PATH, as_version=4)
prior = nbformat.read(ROOT / 'lesson_20_srgan_paired_continue_to30_kaggle_b32.ipynb', as_version=4)
nbformat.validate(notebook)
for cell in notebook.cells:
    if cell.cell_type == 'code':
        compile(cell.source, cell.id, 'exec')
        assert cell.execution_count is None and not cell.outputs
for index in (4, 8, 9, 13, 14, 16, 17):
    assert notebook.cells[index].source == prior.cells[index].source, index


def load_definitions(cell_number, names, namespace):
    tree = ast.parse(notebook.cells[cell_number].source)
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
             and node.name in names]
    assert {node.name for node in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<isolated helpers>', 'exec'), namespace)


def equal(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


torch.set_num_threads(4)
setup = notebook.cells[11].source
env = {'torch': torch, 'nn': nn, 'np': np, 'Path': Path, 'random': random,
       'DEVICE': torch.device('cpu'), 'BATCH_SIZE': 32, 'START_EPOCH': 30, 'TARGET_EPOCH': 833,
       'UPDATES_PER_EPOCH': 24, 'VALIDATE_EVERY': 10, 'SAVE_EVERY': 5}
configuration = setup[setup.index('PARENT_ID ='):setup.index('def validation_due')]
exec(compile(configuration, '<isolated protocol constants>', 'exec'), env)
load_definitions(11, {'validation_due', 'expected_history_epochs', 'candidate_relpath', 'atomic_torch_save',
                      'cpu_tree', 'save_candidate', 'best_records', 'migrate_parent', 'check_resume',
                      'activate_checkpoint', 'restore_rng'}, env)
load_definitions(8, {'ResidualBlock', 'UpsampleBlock', 'SRResNet', 'DiscriminatorBlock', 'SRGANDiscriminator'}, env)
env['VGG54'] = nn.Identity  # Pretrained VGG is only needed for forward and backward.

for filename, expected in env['PARENT_HASHES'].items():
    with (PARENT / filename).open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected
source = torch.load(PARENT / 'last.pt', map_location='cpu', weights_only=True)
saved = env['migrate_parent'](source)
env['check_resume'](saved)
for key in source.keys() - {'config', 'early'}:
    assert saved[key] is source[key], key
assert saved['lesson20_early'] == source['early']

with tempfile.TemporaryDirectory(dir=ROOT / 'outputs/code_audit', prefix='lesson21_check_') as directory:
    env['run_dir'] = Path(directory)
    lpips_record, psnr_record = env['best_records'](saved['history'])
    assert (lpips_record['epoch'], psnr_record['epoch']) == (30, 0)
    for filename, record in zip(('best_lpips.pt', 'best_psnr.pt'), (lpips_record, psnr_record)):
        parent_best = torch.load(PARENT / filename, map_location='cpu', weights_only=True)
        assert parent_best['epoch'] == record['epoch'] and parent_best['config'] == env['PARENT_CONFIG']
        env['save_candidate'](parent_best['G'], record)
        candidate = torch.load(Path(directory) / env['candidate_relpath'](record['epoch']),
                               map_location='cpu', weights_only=True)
        assert equal(candidate['G'], parent_best['G']) and candidate['validation'] == record
        del parent_best, candidate
    env['atomic_torch_save'](saved, Path(directory) / 'last.pt')
    restored = torch.load(Path(directory) / 'last.pt', map_location='cpu', weights_only=True)
    assert equal(saved, restored)
    del restored
    env['activate_checkpoint'](saved)
    assert env['epoch'] == 30 and not env['pending_validation']
    for name in ('G', 'D', 'optimizer_G', 'optimizer_D', 'scheduler_G', 'scheduler_D'):
        assert equal(env[name].state_dict(), saved[name]), name
    assert torch.equal(torch.get_rng_state(), saved['rng']['cpu'])

assert env['expected_history_epochs'](39, False) == list(range(31))
assert env['expected_history_epochs'](40, True) == list(range(31))
assert env['expected_history_epochs'](40, False)[-1] == 40
assert env['expected_history_epochs'](833, True)[-1] == 830
assert env['expected_history_epochs'](833, False)[-1] == 833
assert len(env['expected_history_epochs'](833, False)) - 31 == 81

budget_settings = {}
for node in ast.parse(notebook.cells[6].source).body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        key = node.targets[0].id
        if key in ('SESSION_BUDGET_HOURS', 'EXPORT_RESERVE_MINUTES'):
            budget_settings[key] = ast.literal_eval(node.value)
assert budget_settings == {'SESSION_BUDGET_HOURS': 11.5, 'EXPORT_RESERVE_MINUTES': 30}
assert notebook.cells[2].source.index('session_started = time.monotonic()') < notebook.cells[2].source.index('safe_extract(selected_state')
assert 'session_started = ' not in notebook.cells[6].source
cutoff_seconds = budget_settings['SESSION_BUDGET_HOURS'] * 3600 - budget_settings['EXPORT_RESERVE_MINUTES'] * 60
assert cutoff_seconds == 11 * 3600

# Simulate session boundaries with the actual driver and no model operations.
simulation = {'metrics_setup_ready': True, 'inference_setup_ready': True, 'preflight_ready': True,
              'training_incomplete': False, **budget_settings,
              'session_started': 0, 'TARGET_EPOCH': 833, 'UPDATES_PER_EPOCH': 24,
              'pending_train': {'train_seconds': 81.6}, 'history': [{'validation_seconds': 101}],
              'print': lambda *args: None}
load_definitions(19, {'run_session'}, simulation)
actions = []


def fake_validate():
    assert simulation['pending_validation']
    actions.append(('validate', simulation['epoch']))
    simulation['pending_validation'] = False


def fake_train():
    assert not simulation['pending_validation']
    simulation['epoch'] += 1
    actions.append(('train', simulation['epoch']))
    simulation['pending_validation'] = env['validation_due'](simulation['epoch'])


simulation.update(epoch=832, pending_validation=False, time=SimpleNamespace(monotonic=lambda: 1),
                  train_epoch=fake_train, validate_epoch=fake_validate,
                  save_last=lambda: actions.append(('save', simulation['epoch'])))
simulation['run_session']()
assert actions == [('train', 833), ('validate', 833)]
actions.clear()
simulation.update(epoch=40, pending_validation=True, time=SimpleNamespace(monotonic=lambda: cutoff_seconds))
simulation['run_session']()
assert actions == [('save', 40)] and simulation['pending_validation']
actions.clear()
simulation.update(epoch=37, pending_validation=False)
simulation['run_session']()
assert actions == [('save', 37)]

report = {'notebook_sha256': hashlib.sha256(PATH.read_bytes()).hexdigest(), 'passed': True,
          'checks': ['schema and syntax', 'lesson20 dataset, architectures, metrics and training pair unchanged',
                     'all parent checkpoint hashes', 'B30 migration and exact CPU serialization',
                     'actual CPU restore of G/D, trained Adam, schedulers and CPU RNG',
                     'inference G candidate serialization', 'sparse validation history boundaries',
                     'session clock starts before input extraction and reserves export time',
                     'simulated off-grid pause, pending validation pause and final validation'],
          'notebook_cells_executed': 0, 'model_forward_backward': 0, 'optimizer_updates': 0,
          'start_updates': 720, 'target_updates': 19992, 'new_validation_count': 81}
(ROOT / 'outputs/code_audit/lesson21_delivery_audit.json').write_text(json.dumps(report, indent=2), encoding='utf8')
print('PASS. Actual B30 state restored on CPU, with no notebook cells or optimizer updates.')
