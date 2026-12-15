"""Copy a Lesson24 bundle into the project and audit saved CPU state without executing models."""
import argparse
import ast
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import zipfile
import zlib
from lesson24_counters import checkpoint_timing


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                         encoding='utf-8', newline='\n')
    temporary.replace(path)


def validation_progress(state, period, total_updates):
    """Return committed steps and the next validation target, or None after completion."""
    step, pending = state['step'], state['pending_validation']
    if step < 0 or step > total_updates or period <= 0 or (pending and step % period):
        raise ValueError('Invalid validation boundary in checkpoint state')
    completed_through = step - 1 if pending else step
    next_step = step if pending else (step // period + 1) * period
    if step == total_updates and not pending:
        next_step = None
    return (list(range(0, completed_through + 1, period)),
            next_step)


def notebook_constants(path):
    notebook = json.loads(path.read_text(encoding='utf-8'))
    values = {}

    def literal(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, ast.List):
            return [literal(x) for x in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(literal(x) for x in node.elts)
        if isinstance(node, ast.Dict):
            return {literal(k): literal(v) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.Subscript):
            return literal(node.value)[literal(node.slice)]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            return literal(node.left) * literal(node.right)
        raise ValueError(ast.dump(node))

    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        for node in ast.parse(''.join(cell['source'])).body:
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            try:
                value = literal(node.value)
            except (ValueError, KeyError, TypeError):
                continue
            target = node.targets[0]
            if isinstance(target, ast.Name):
                values[target.id] = value
            elif (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                  and isinstance(values.get(target.value.id), dict)):
                values[target.value.id][literal(target.slice)] = value
    return values


def ingest(source, project, *, kind='lesson24_msrresnet_baseline_v1', model_family='srresnet'):
    archive_sha = file_digest(source)
    with zipfile.ZipFile(source) as z:
        entries = z.infolist()
        names = set()
        for entry in entries:
            path = PurePosixPath(entry.filename)
            if (path.is_absolute() or '..' in path.parts or '\\' in entry.filename
                    or any(':' in p or p.endswith((' ', '.')) for p in path.parts)):
                raise ValueError(f'Unsafe member path: {entry.filename}')
            for component in path.parts:
                stem = component.split('.')[0].upper()
                if stem in {'CON', 'PRN', 'AUX', 'NUL'} or re.fullmatch(r'(COM|LPT)[1-9]', stem):
                    raise ValueError(f'Reserved member name: {entry.filename}')
            key = str(path).casefold()
            if key in names or stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError(f'Duplicate or symlink member: {entry.filename}')
            names.add(key)
        if z.testzip() is not None:
            raise ValueError('Archive CRC failed')
        bundle = json.loads(z.read('bundle_manifest.json'))
        runtime = json.loads(z.read('runtime.json'))
        run_id = bundle['logical_run_id']
        if not re.fullmatch(r'[0-9a-f]{32}', run_id) or bundle['kind'] != kind:
            raise ValueError(f'Not an identified {kind} bundle')
        if model_family not in {'srresnet', 'srgan'}:
            raise ValueError('Unknown model family')
        start = datetime.fromisoformat(runtime['session_started_utc']).astimezone(timezone.utc)
        session_id = start.strftime('%Y%m%dT%H%M%SZ') + f"_u{bundle['step']:07d}"
        run_root = project / 'outputs/runs' / model_family / run_id
        session = run_root / 'sessions' / session_id
        if (session / 'intake.json').exists():
            previous = json.loads((session / 'intake.json').read_text(encoding='utf-8'))
            if previous['archive_sha256'] != archive_sha:
                session = session.with_name(session.name + '_' + archive_sha[:12])
        archived = run_root / 'archives' / (archive_sha + '.zip')
        archived.parent.mkdir(parents=True, exist_ok=True)
        if not archived.exists():
            with source.open('rb') as src, archived.open('xb') as dst:
                shutil.copyfileobj(src, dst)
        if file_digest(archived) != archive_sha:
            raise ValueError('Project copy hash does not match supplied archive')
        payload = session / 'payload'
        payload.mkdir(parents=True, exist_ok=True)
        inventory = []
        for entry in entries:
            destination = payload.joinpath(*PurePosixPath(entry.filename).parts)
            destination.resolve().relative_to(payload.resolve())
            if entry.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                with z.open(entry) as src, destination.open('xb') as dst:
                    shutil.copyfileobj(src, dst)
            checksum = 0
            with destination.open('rb') as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b''):
                    checksum = zlib.crc32(chunk, checksum)
            if destination.stat().st_size != entry.file_size or checksum != entry.CRC:
                raise ValueError(f'Existing payload differs from source: {entry.filename}')
            inventory.append({'path': entry.filename, 'bytes': entry.file_size,
                              'sha256': file_digest(destination)})
    receipt_path = session / 'intake.json'
    previous = json.loads(receipt_path.read_text(encoding='utf-8')) if receipt_path.exists() else {}
    receipt = {'source_path': str(source), 'source_name': source.name, 'archive_sha256': archive_sha,
               'archive_bytes': source.stat().st_size,
               'received_at_utc': previous.get('received_at_utc', datetime.now(timezone.utc).isoformat()),
               'logical_run_id': run_id, 'session_id': session.name,
               'archive_path': archived.relative_to(project).as_posix(),
               'payload_path': payload.relative_to(project).as_posix(),
               'zip_crc_and_paths': 'passed', 'source_copy_sha256_match': True, 'files': inventory}
    write_json(receipt_path, receipt)
    return session, receipt


def audit_saved_state(payload, project):
    print('Reading checkpoint storage on CPU; no model execution.', flush=True)
    import torch
    torch.set_num_threads(1)
    read = lambda name: json.loads((payload / name).read_text(encoding='utf-8'))
    expected = notebook_constants(project / 'lesson_24_msrresnet_baseline_kaggle.ipynb')
    config, bundle, history = read('config.json'), read('bundle_manifest.json'), read('history.json')
    locations = Counter()

    def cpu_storage(storage, location):
        locations[location] += 1
        return storage

    saved = torch.load(payload / 'last.pt', map_location=cpu_storage, weights_only=True)
    best_file = torch.load(payload / 'best.pt', map_location='cpu', weights_only=True)
    state = saved['state']
    checks = []

    def check(name, predicate):
        checks.append({'name': name, 'passed': bool(predicate)})

    check('config matches approved notebook and checkpoint', config == expected['CONFIG'] == saved['config'])
    check('kind matches baseline', bundle['kind'] == saved['kind'] == config['kind'])
    check('reference metadata matches', read('reference.json') == saved['reference'] == expected['REFERENCE'])
    check('split matches approved 750/50', read('split.json') == expected['SPLIT'])
    split = read('split.json')
    check('split disjoint and complete', len(split['train_ids']) == len(set(split['train_ids'])) == 750
          and len(split['val_ids']) == len(set(split['val_ids'])) == 50
          and not set(split['train_ids']) & set(split['val_ids'])
          and set(split['train_ids']) | set(split['val_ids']) == {f'{i:04d}' for i in range(1, 801)})
    source_text = (payload / 'source_arch_scheduler.txt').read_text(encoding='utf-8')
    check('model/scheduler source matches notebook', source_text == expected['SOURCE_IMPLEMENTATION_TEXT'])
    check('implementation source hash matches', hashlib.sha256(source_text.encode()).hexdigest() == config['implementation_sha256'])
    check('last hash matches export manifest', file_digest(payload / 'last.pt') == bundle['last_sha256'])
    check('state history matches history JSON', state['history'] == history)
    check('status matches last and manifest', read('status.json') == {k: state[k] for k in ('step', 'pending_validation', 'logical_run_id')}
          and all(bundle[k] == state[k] for k in ('step', 'pending_validation', 'logical_run_id')))
    check('sample cursor matches completed batches', bundle['next_sample_index'] == saved['next_sample_index'] == state['step'] * config['batch_size'])
    check('declared data catalog matches input identity', saved['catalog_sha256'] == read('data_source.json')['catalog_sha256'] == expected['CATALOG_SHA'])
    check('runtime matches checkpoint', read('runtime.json') == saved['runtime'])
    check('no BN buffers in model', not any('running_mean' in k or 'running_var' in k or 'num_batches_tracked' in k for k in saved['model']))
    check('model has expected parameter count', sum(t.numel() for t in saved['model'].values()) == 1517571)
    check('model parameters FP32 and finite', all(t.dtype == torch.float32 and torch.isfinite(t).all().item() for t in saved['model'].values()))
    shapes = {'conv_first.weight': (64, 3, 3, 3), 'conv_first.bias': (64,)}
    for block in range(config['blocks']):
        for layer in ('conv1', 'conv2'):
            shapes[f'body.{block}.{layer}.weight'] = (64, 64, 3, 3)
            shapes[f'body.{block}.{layer}.bias'] = (64,)
    for layer, outputs in [('upconv1', 256), ('upconv2', 256), ('conv_hr', 64), ('conv_last', 3)]:
        shapes[layer + '.weight'] = (outputs, 64, 3, 3)
        shapes[layer + '.bias'] = (outputs,)
    check('state keys and shapes match approved B16F64 x4 architecture',
          set(saved['model']) == set(shapes) and all(tuple(saved['model'][key].shape) == shape for key, shape in shapes.items()))
    groups = saved['optimizer']['param_groups']
    adam = saved['optimizer']['state']
    adam_steps = sorted({int(item['step'].item()) for item in adam.values()})
    check('Adam updated every parameter at saved step', len(adam) == len(saved['model']) == 74 and adam_steps == [state['step']])
    check('Adam moments finite', all(torch.isfinite(item[key]).all().item() for item in adam.values() for key in ('exp_avg', 'exp_avg_sq')))
    check('Adam hyperparameters match', len(groups) == 1 and tuple(groups[0]['betas']) == tuple(config['betas'])
          and groups[0]['eps'] == config['eps'] and groups[0]['weight_decay'] == config['weight_decay'])
    check('Adam parameter mapping and moment shapes match model',
          len(groups[0]['params']) == len(saved['model'])
          and all(tuple(adam[pid][key].shape) == tuple(parameter.shape)
                  for pid, parameter in zip(groups[0]['params'], saved['model'].values())
                  for key in ('exp_avg', 'exp_avg_sq')))
    cycle = next(i for i, boundary in enumerate(saved['scheduler']['cumulative_period']) if state['step'] <= boundary)
    offset = 0 if cycle == 0 else saved['scheduler']['cumulative_period'][cycle - 1]
    eta = config['scheduler']['eta_min']
    predicted_lr = eta + config['scheduler']['restart_weights'][cycle] * .5 * (config['lr'] - eta) * (1 + math.cos(math.pi * (state['step'] - offset) / config['scheduler']['periods'][cycle]))
    check('scheduler and Adam LR match saved update', saved['scheduler']['last_epoch'] == state['step']
          and math.isclose(groups[0]['lr'], predicted_lr, rel_tol=1e-10, abs_tol=1e-14)
          and groups[0]['lr'] == saved['scheduler']['_last_lr'][0])
    check('all RNG components saved', set(saved['rng']) == {'python', 'numpy', 'torch', 'cuda'} and len(saved['rng']['cuda']) == saved['runtime']['device_count'])
    keys = ['PSNR_dB', 'SSIM', 'LPIPS', 'PSNR_RGB_u8_crop4_dB']
    validation_checks = []
    for record in history:
        csv_path = payload / record['metrics_dir'] / 'per_image.csv'
        csv_path.resolve().relative_to(payload.resolve())
        with csv_path.open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        correct_ids = [row['image_id'] for row in rows] == split['val_ids']
        means = {key: math.fsum(float(row[key]) for row in rows) / len(rows) for key in keys}
        finite = all(math.isfinite(float(row[key])) for row in rows for key in keys)
        equal = all(math.isclose(means[key], record[key], rel_tol=0., abs_tol=1e-11) for key in keys)
        validation_checks.append({'step': record['step'], 'rows': len(rows), 'IDs_match': correct_ids,
                                  'finite': finite, 'means_match': equal, 'recomputed_mean': means})
    check('every validation has 50 correct IDs and matching means', all(x['rows'] == 50 and x['IDs_match'] and x['finite'] and x['means_match'] for x in validation_checks))
    expected_validations, next_validation = validation_progress(state, config['val_every'], config['total_updates'])
    check('validation schedule complete through last evaluated step', [r['step'] for r in history] == expected_validations)
    check('loss counter matches unvalidated tail', state['training_loss_count'] == state['step'] - history[-1]['step'])
    chosen = max(history, key=lambda r: r['PSNR_dB'])
    embedded_best = state['best']
    check('best file is an inference checkpoint', best_file['kind'] == 'lesson24_G_inference')
    check('best selected by primary PSNR', embedded_best['step'] == best_file['step'] == chosen['step']
          and all(embedded_best['metrics'][key] == best_file['metrics'][key] == chosen[key] for key in keys))
    check('best payload equals embedded checkpoint best', best_file['config'] == config
          and set(best_file['model']) == set(embedded_best['model'])
          and all(torch.equal(value, embedded_best['model'][key]) for key, value in best_file['model'].items()))
    bicubic = read('audits/bicubic.json')
    check('Bicubic cache IDs/protocol match', [r['image_id'] for r in bicubic['rows']] == split['val_ids']
          and bicubic['config_protocol'] == config['primary_protocol'] and bicubic['catalog_sha256'] == saved['catalog_sha256'])
    check('Bicubic means match saved rows', all(math.isclose(math.fsum(float(r[key]) for r in bicubic['rows']) / 50, bicubic['mean'][key], abs_tol=1e-11, rel_tol=0.) for key in keys))
    check('three previews exist for each completed validation', all((payload / 'previews' / Path(record['metrics_dir']).name / (image_id + '.png')).is_file() for record in history for image_id in ('0007', '0518', '0575')))
    timing = checkpoint_timing(saved)
    return {'logical_run_id': state['logical_run_id'], 'step': state['step'],
            'pending_validation': state['pending_validation'], 'fresh_resume_chain': state['resume_chain'],
            'recipe_complete': state['step'] == config['total_updates'] and not state['pending_validation'],
            'next_sample_index': saved['next_sample_index'], 'remaining_updates': config['total_updates'] - state['step'],
            'next_validation_step': next_validation,
            'best_step': chosen['step'], 'best_metrics': {key: chosen[key] for key in keys},
            'best_checkpoint_sha256': file_digest(payload / 'best.pt'), 'last_checkpoint_sha256': file_digest(payload / 'last.pt'),
            'optimizer_steps': adam_steps, 'optimizer_lr': groups[0]['lr'], 'predicted_lr': predicted_lr,
            'original_tensor_storage_locations': dict(locations), 'runtime': saved['runtime'], 'config': config,
            'checks': checks, 'passed': all(x['passed'] for x in checks), 'validation_checks': validation_checks,
            'history': history, 'bicubic_mean': bicubic['mean'], 'timing': timing,
            'limits': ['No model construction, forward/backward, training, benchmark or execution-based resume test.',
                       'Image dataset identity is declared, not rehashed on Kaggle; no per-sample trace is included.',
                       'Architecture source matches; full executed training notebook is not included in the bundle.',
                       'Recorded storage/optimizer/metrics are audited; actual GPU utilization and individual input substeps were not profiled.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    project = args.project.resolve()
    session, receipt = ingest(args.archive.resolve(), project)
    report = audit_saved_state(session / 'payload', project)
    report['intake'] = {k: v for k, v in receipt.items() if k != 'files'}
    write_json(session / 'audit.json', report)
    receipt['audit_path'] = (session / 'audit.json').relative_to(project).as_posix()
    receipt['audit_passed'] = report['passed']
    write_json(session / 'intake.json', receipt)
    print(json.dumps({k: report[k] for k in ('step', 'passed', 'best_step', 'best_metrics', 'optimizer_lr',
                                           'original_tensor_storage_locations', 'timing')}, ensure_ascii=False, indent=2))
    print('Audit:', session / 'audit.json', flush=True)
    if not report['passed']:
        raise SystemExit('Failed checks: ' + ', '.join(c['name'] for c in report['checks'] if not c['passed']))


if __name__ == '__main__':
    main()
