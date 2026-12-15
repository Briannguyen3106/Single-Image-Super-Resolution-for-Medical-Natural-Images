"""Static review only: no notebook execution, forward/backward or optimizer steps."""
import ast
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / 'lesson_18_srgan_basicsr_loss_best_b32.ipynb'
old_path = ROOT / 'lesson_16_srgan_kaggle_batch32_bnfix.ipynb'
n = json.loads(path.read_text(encoding='utf8'))
old = json.loads(old_path.read_text(encoding='utf8'))
src = lambda book, i: ''.join(book['cells'][i]['source'])
checks = {}

def require(name, condition):
    assert condition, name
    checks[name] = True

nbformat.validate(nbformat.from_dict(n))
for i, c in enumerate(n['cells']):
    if c['cell_type'] == 'code':
        compile(c['source'], f'cell-{i}', 'exec')
        require(f'cell_{i}_unexecuted', c['execution_count'] is None and not c['outputs'])
checks['nbformat_and_compile'] = True

def definitions(text, kind):
    return {node.name: ast.dump(node, include_attributes=False)
            for node in ast.parse(text).body if isinstance(node, kind)}

a = definitions(src(old, 8), ast.ClassDef)
b = definitions(src(n, 8), ast.ClassDef)
for name in a:
    if name != 'VGG54':
        require('unchanged_architecture_' + name, a[name] == b[name])
for i in [4, 9, 13, 14, 16]:
    require(f'unchanged_data_metrics_inference_cell_{i}', src(old, i) == src(n, i))
require('early_stopping_function_unchanged',
        definitions(src(old, 19), ast.FunctionDef)['early_next'] == definitions(src(n, 19), ast.FunctionDef)['early_next'])

s = src(n, 8)
require('VGG_conv5_4_before_ReLU', 'self.features = backbone.features[:35]' in s and 'features[:36]' not in s)
s = src(n, 17)
pair = next(x for x in ast.parse(s).body if isinstance(x, ast.FunctionDef) and x.name == 'train_pair')
text = ast.unparse(pair)
require('L1_content_and_pixel', 'F.l1_loss(features_sr, features_hr)' in text and 'F.l1_loss(sr, hr)' in text and 'mse_loss' not in text)
require('correct_weighted_G_objective', 'total = LAMBDA_PIXEL * pixel + LAMBDA_CONTENT * content + LAMBDA_ADV * adv' in text)
require('no_clamp_in_train_pair', '.clamp(' not in text)
require('one_generator_forward', sum(isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == 'G' for x in ast.walk(pair)) == 1)
require('D_train_during_G', 'D.train()' in text and 'D.eval()' not in text and 'D.requires_grad_(False)' in text)
require('VGG_frozen_branch_contract', 'with torch.no_grad():' in text and 'features_hr = VGG(hr)' in text and 'VGG.eval()' in text)
require('G_before_D', text.index('optimizer_G.step()') < text.index('optimizer_D.step()'))
require('detach_fake_for_D', 'fake = D(sr.detach())' in text)
backwards = [ast.unparse(x.func.value) for x in ast.walk(pair)
             if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr == 'backward']
require('D_unweighted_sum_backwards', set(backwards) == {'total', 'loss_real', 'loss_fake'})
require('scheduler_once_per_pair', text.count('scheduler_G.step()') == text.count('scheduler_D.step()') == 1)
for key in ['backup_sg', 'backup_sd', 'restore_rng(before_rng)', 'scheduler_G.load_state_dict(backup_sg)', 'scheduler_D.load_state_dict(backup_sd)']:
    require('preflight_rollback_' + key.split('(')[0], key in s)

s = src(n, 11)
require('strict_revision_resume', "saved['config']==config" in s and "'kind':'srgan_basicsr_loss_best_v4'" in s)
require('best792_source_checks', "sha256(source_path)==SOURCE_SHA256" in s and "source['epoch']==SOURCE_EPOCH" in s and "len(source['model_state'])==225" in s)
require('fresh_G_only_no_SRResNet_optimizer', "G.load_state_dict(source['model_state'],strict=True)" in s and "source['optimizer_state']" not in s)
require('optimizer_new_Adam_reference_betas', s.count('betas=ADAM_BETAS') == 2)
require('resume_scheduler_and_epoch', "scheduler_G.load_state_dict(saved['scheduler_G'])" in s and 'scheduler_G.last_epoch==scheduler_D.last_epoch==24*epoch' in s)
require('resume_history_export', "write_json_atomic(run_dir/'history.json',history)" in s)

s = src(n, 19)
require('checkpoint_full_scheduler_state', "'scheduler_G':scheduler_G.state_dict()" in s and "'scheduler_D':scheduler_D.state_dict()" in s)
require('source_epoch0_gate_before_commit', s.index("assert check['passed']") < s.index("next_history=history+[record]"))
require('full_50_ordered_validation', "assert [r['image_id'] for r in rows]==val_ids" in s)
require('last_pending_before_validation', s.index("save_gan('last.pt')") < s.index('def validate_epoch'))
require('atomic_last_commit_before_RAM', s.index("save_gan('last.pt',payload=payload)") < s.index('history=next_history;early=next_early'))
require('early_stopping_no_epoch_cap', "while not early['stopped']:" in s and 'PILOT_EPOCHS' not in s and 'range(10)' not in s)
require('weighted_terms_logged', "['loss_D','weighted_pixel','weighted_content','weighted_adv']" in s)
require('source_label_best792', 'G last800' not in s and 'SRResNet best792 (G epoch0)' in s)

archive = ROOT / 'outputs/kaggle_transfer/srgan_start_best792_basicsr_b32.zip'
with zipfile.ZipFile(archive) as z:
    require('zip_CRC', z.testzip() is None)
    prefix = 'srgan_best792_basicsr_start/'
    bundle = json.loads(z.read(prefix + 'lesson18_bundle.json'))
    for name, expected in bundle['files_sha256'].items():
        require('bundle_sha256_' + name, hashlib.sha256(z.read(prefix + name)).hexdigest() == expected)
    require('bundle_source_is_best792', bundle['source_epoch'] == 792 and bundle['source_sha256'] == '6cf2b7b67509ae730aa975e3b6e91701b0724e94e5b451072ed77a189b292219')
    split = json.loads(z.read(prefix + 'div2k_750_50_seed42.json'))
    rows = list(csv.DictReader(io.StringIO(z.read(prefix + 'bicubic_baseline/per_image.csv').decode('utf8'))))
    protocol = json.loads(z.read(prefix + 'bicubic_baseline/protocol.json'))
    source = json.loads(z.read(prefix + 'source_metadata.json'))
    require('split_750_50', len(split['train_ids']) == 750 and len(split['val_ids']) == 50 and set(split['train_ids']).isdisjoint(split['val_ids']))
    require('baseline_all50_ID_order', [r['image_id'] for r in rows] == split['val_ids'])
    require('source_baseline_same_manifest', source['config']['manifest_sha256'] == protocol['manifest_sha256'] == hashlib.sha256(z.read(prefix + 'div2k_750_50_seed42.json')).hexdigest())
    ref = json.loads(z.read(prefix + 'reference/reference.json'))
    require('pinned_reference_consistent', ref['commit'] == bundle['reference_commit'] == '8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a')
    for name, expected in ref['files'].items():
        require('reference_sha256_' + name, hashlib.sha256(z.read(prefix + 'reference/' + name)).hexdigest() == expected)
    require('reference_license_included', 'LICENSE.txt' in ref['files'])
    cfg = z.read(prefix + 'reference/options/train/SRResNet_SRGAN/train_MSRGAN_x4.yml').decode()
    for phrase in ['betas: [0.9, 0.99]', 'criterion: l1', "'conv5_4': 1", 'loss_weight: !!float 1e-2', 'loss_weight: !!float 5e-3', 'range_norm: false']:
        require('reference_config_' + phrase, phrase in cfg)

report = {'kind': 'lesson18_static_delivery_audit', 'passed': True, 'checks': checks,
          'notebook_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
          'input_zip_bytes': archive.stat().st_size,
          'reference_commit': bundle['reference_commit'], 'source_epoch': 792,
          'notebook_cells_executed': 0, 'optimizer_updates': 0,
          'limitations': ['No notebook cell/forward/backward/optimizer or training executed.',
                         'Batch32 preflight, source epoch0 parity and training quality remain to be observed on Kaggle.']}
(ROOT / 'outputs/code_audit/lesson18_static_delivery_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
print('PASS:', len(checks), 'static/schema/archive/source/reference checks. Notebook cells executed: 0.')
