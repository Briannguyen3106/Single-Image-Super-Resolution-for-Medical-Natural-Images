"""Intake and CPU-only audit of saved Lesson25 output; never execute notebook/model code."""
import argparse
import ast
from collections import Counter
import csv
import json
import math
from pathlib import Path

from audit_lesson24_bundle import file_digest, ingest, notebook_constants, validation_progress, write_json


def audit(payload, project, previous_payload=None):
    import torch
    torch.set_num_threads(1)
    read = lambda name: json.loads((payload / name).read_text(encoding='utf-8'))
    config, manifest, history = read('config.json'), read('bundle_manifest.json'), read('history.json')
    # Resume contains numpy/python RNG. Only load the user-supplied, CRC/hash-checked bundle on CPU.
    saved = torch.load(payload / 'last.pt', map_location='cpu', weights_only=False)
    best = torch.load(payload / 'best.pt', map_location='cpu', weights_only=True)
    state = saved['state']
    checks = []
    def check(name, passed):
        checks.append({'name': name, 'passed': bool(passed)})
    check('recipe matches delivered Notebook25', config == notebook_constants(project / 'lesson_25_msrgan_kaggle.ipynb')['CONFIG'])
    check('checkpoint metadata matches sidecars', saved['config'] == config and saved['runtime'] == read('runtime.json')
          and saved['reference'] == read('reference.json') and state['history'] == history
          and saved['kind'] == manifest['kind'] == config['kind'])
    check('manifest last hash matches', file_digest(payload / 'last.pt') == manifest['last_sha256'])
    check('run, step, pending, cursor agree', all(state[k] == manifest[k] == read('status.json')[k]
          for k in ('logical_run_id', 'step', 'pending_validation'))
          and saved['next_sample_index'] == manifest['next_sample_index'] == state['step'] * config['batch_size'])
    counters = saved['session_counters']
    check('session start and update counters agree', counters['updates'] == state['step'] - counters['start_step']
          and counters['updates'] >= 0)
    continuity = None
    if previous_payload is None:
        check('first session has no resume source', state['resume_chain'] == [] and counters['start_step'] == 0)
    else:
        previous_payload = Path(previous_payload).resolve()
        previous_manifest = read_project_json(previous_payload / 'bundle_manifest.json')
        previous_history = read_project_json(previous_payload / 'history.json')
        previous_audit = read_project_json(previous_payload.parent / 'audit.json')
        previous_receipt = read_project_json(previous_payload.parent / 'intake.json')
        previous_sha = file_digest(previous_payload / 'last.pt')
        previous_chain = previous_audit.get('resume_chain', [])
        chain = state['resume_chain']
        check('resume uses exact previous committed last', len(chain) == len(previous_chain) + 1
              and chain[:-1] == previous_chain and chain[-1]['sha256'] == previous_sha == previous_manifest['last_sha256']
              and chain[-1]['step'] == counters['start_step'] == previous_manifest['step']
              and counters['start_validation_pending'] == previous_manifest['pending_validation'])
        check('same logical run recipe and dataset as previous', state['logical_run_id'] == previous_manifest['logical_run_id']
              and config == read_project_json(previous_payload / 'config.json')
              and read('split.json') == read_project_json(previous_payload / 'split.json')
              and read('data_source.json')['catalog_sha256'] == read_project_json(previous_payload / 'data_source.json')['catalog_sha256'])
        check('previous committed history preserved', history[:len(previous_history)] == previous_history)
        retained = [f for f in previous_receipt['files'] if f['path'].startswith(('metrics/', 'previews/', 'audits/'))]
        check('previous metric preview and audit artifacts preserved', all((payload / f['path']).is_file()
              and file_digest(payload / f['path']) == f['sha256'] for f in retained))
        check('pending previous validation committed before new checkpoints', not previous_manifest['pending_validation']
              or any(r['step'] == previous_manifest['step'] for r in history[len(previous_history):]))
        continuity = {'previous_session': previous_payload.parent.name, 'previous_step': previous_manifest['step'],
                      'previous_last_sha256': previous_sha, 'new_updates': counters['updates'],
                      'new_validations': len(history) - len(previous_history), 'retained_artifacts': len(retained)}
    split = read('split.json')
    check('split and dataset agree', split == read_project_json(project / 'data/splits/div2k_750_50_seed42.json')
          and saved['catalog_sha256'] == read('data_source.json')['catalog_sha256']
          and file_digest(project / 'data/splits/div2k_750_50_seed42.json') == config['manifest_sha256'])
    expected_steps, next_validation = validation_progress(state, config['val_every'], config['total_updates'])
    check('committed validation schedule complete', [r['step'] for r in history] == expected_steps)
    check('unvalidated loss tail accounted', state['training_loss_count'] == state['step'] - history[-1]['step']
          and math.isfinite(state['training_loss_sum']))
    keys = ('PSNR_dB', 'SSIM', 'LPIPS', 'PSNR_RGB_u8_crop4_dB')
    validation = []
    for record in history:
        folder = payload / record['metrics_dir']
        folder.resolve().relative_to(payload.resolve())
        with (folder / 'per_image.csv').open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        means = {key: math.fsum(float(r[key]) for r in rows) / len(rows) for key in keys}
        passed = (len(rows) == 50 and [r['image_id'] for r in rows] == split['val_ids']
                  and all(math.isfinite(float(r[k])) for r in rows for k in keys)
                  and all(math.isclose(means[k], record[k], abs_tol=1e-11, rel_tol=0) for k in keys))
        validation.append({'step': record['step'], 'passed': passed, 'rows': len(rows), 'recomputed_means': means})
    check('all 50-image CSVs match history', all(v['passed'] for v in validation))
    check('three previews per committed validation', all((payload / 'previews' / Path(r['metrics_dir']).name / (i+'.png')).is_file()
          for r in history for i in ('0007', '0518', '0575')))
    chosen = min(history, key=lambda r: r['LPIPS'])
    check('best is committed LPIPS minimum', best['kind'] == 'lesson25_G_inference'
          and best['config'] == config and best['step'] == state['best']['step'] == chosen['step']
          and all(best['metrics'][k] == state['best']['metrics'][k] == chosen[k] for k in keys))
    check('best weights equal resume embedded best', set(best['model']) == set(state['best']['model'])
          and all(torch.equal(t, state['best']['model'][k]) for k, t in best['model'].items()))
    baseline_path = project / 'outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/payload/best.pt'
    baseline = torch.load(baseline_path, map_location='cpu', weights_only=True)
    check('pretrain hash and step0 metrics match baseline', file_digest(baseline_path) == config['pretrain_sha256']
          and all(history[0][k] == baseline['metrics'][k] == state['baseline'][k] for k in keys))
    check('G and best tensor keys/shapes match baseline', all(set(weights) == set(baseline['model'])
          and all(t.shape == baseline['model'][k].shape for k,t in weights.items()) for weights in (saved['model'], best['model'])))
    check('G D best tensors finite', all(torch.isfinite(t).all().item() for weights in
          (saved['model'], saved['discriminator'], best['model']) for t in weights.values()))
    for suffix, weights in (('g', saved['model']), ('d', {k:v for k,v in saved['discriminator'].items()
                                                      if not k.endswith(('running_mean','running_var','num_batches_tracked'))})):
        optimizer, scheduler = saved['optimizer_'+suffix], saved['scheduler_'+suffix]
        adam, groups = optimizer['state'], optimizer['param_groups']
        check(f'Adam {suffix} every parameter at saved update', len(groups) == 1 and len(adam) == len(weights)
              and {int(v['step'].item()) for v in adam.values()} == {state['step']}
              and len(groups[0]['params']) == len(weights)
              and all(tuple(adam[pid][k].shape) == tuple(t.shape) for pid,t in zip(groups[0]['params'], weights.values())
                      for k in ('exp_avg','exp_avg_sq')))
        check(f'Adam {suffix} moments finite', all(torch.isfinite(v[k]).all().item() for v in adam.values() for k in ('exp_avg','exp_avg_sq')))
        predicted = config['lr'] * config['gamma'] ** sum(state['step'] >= m for m in config['milestones'])
        check(f'Adam/scheduler {suffix} recipe and LR match', tuple(groups[0]['betas']) == tuple(config['betas'])
              and groups[0]['eps'] == config['eps'] and groups[0]['weight_decay'] == config['weight_decay']
              and groups[0]['lr'] == predicted == scheduler['_last_lr'][0]
              and scheduler['last_epoch'] == state['step'] and scheduler['gamma'] == config['gamma']
              and scheduler['milestones'] == Counter(config['milestones']))
    check('RNG complete', set(saved['rng']) == {'python','numpy','torch','cuda'}
          and len(saved['rng']['cuda']) == saved['runtime']['device_count'])
    runtime = saved['runtime']
    check('snapshot hashes match runtime', all(file_digest(payload / name) == digest for name,digest in runtime['source_snapshot_sha256'].items())
          and file_digest(payload / 'source_models.py') == runtime['model_source_sha256']
          and file_digest(payload / 'source_execution.py') == runtime['execution_source_sha256']
          and file_digest(payload / 'source_training_reader.py') == runtime['reader_source_sha256'])
    notebook = json.loads((project / 'lesson_25_msrgan_kaggle.ipynb').read_text(encoding='utf-8'))
    cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    source_matches = []
    for name in runtime['source_snapshot_sha256']:
        content = (payload / name).read_text(encoding='utf-8')
        def semantic(source):
            tree = ast.parse(source)
            tree.body = [n for n in tree.body if not (isinstance(n, ast.Assign)
                         and any(isinstance(t,ast.Name) and t.id in ('MODEL_SOURCE','EXECUTION_SOURCE','NOTEBOOK_SOURCES','SOURCE_SNAPSHOTS') for t in n.targets))]
            return ast.dump(tree, include_attributes=False)
        source_matches.append({'file': name, 'matches_delivered_cell': any(semantic(content) == semantic(''.join(c['source'])) for c in cells)})
    check('saved semantic snapshots match notebook cells', all(v['matches_delivered_cell'] for v in source_matches))
    return {'passed': all(c['passed'] for c in checks), 'logical_run_id': state['logical_run_id'],
            'step': state['step'], 'pending_validation': state['pending_validation'], 'next_validation_step': next_validation,
            'remaining_updates': config['total_updates'] - state['step'], 'best_step': best['step'], 'best_metrics': best['metrics'],
            'best_sha256': file_digest(payload / 'best.pt'), 'last_sha256': file_digest(payload / 'last.pt'),
            'checks': checks, 'validation_checks': validation, 'source_matches': source_matches,
            'history': history, 'runtime': runtime, 'session_wall_seconds': saved['session_wall_seconds'],
            'session_counters': saved['session_counters'], 'next_sample_index': saved['next_sample_index'],
            'resume_chain': state['resume_chain'], 'continuity': continuity,
            'training_seconds_total': state['train_seconds'], 'data_wait_seconds_total': state['data_wait_seconds'],
            'limits': ['CPU metadata/tensor/CSV audit only; no notebook cells, model, training, benchmark or resume execution.',
                       'Dataset identity declared by package, not rehashed in Kaggle.',
                       'Saved source snapshots are not an executed notebook; setup overrides outside captured strings cannot be verified.',
                       'Two CUDA devices visible in runtime does not imply multi-GPU training.']}


def read_project_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--previous', type=Path, help='Previous audited session payload for resume continuity checks')
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    session, receipt = ingest(args.archive.resolve(), project, kind='lesson25_msrgan_v1', model_family='srgan')
    report = audit(session / 'payload', project, args.previous)
    write_json(session / 'audit.json', report)
    receipt.update(audit_path=(session / 'audit.json').relative_to(project).as_posix(), audit_passed=report['passed'])
    write_json(session / 'intake.json', receipt)
    print(json.dumps({k:report[k] for k in ('passed','step','pending_validation','best_step','best_metrics','best_sha256')},indent=2))
    print('Session:', session)
    if not report['passed']:
        raise SystemExit('Failed: ' + ', '.join(c['name'] for c in report['checks'] if not c['passed']))


if __name__ == '__main__':
    main()
