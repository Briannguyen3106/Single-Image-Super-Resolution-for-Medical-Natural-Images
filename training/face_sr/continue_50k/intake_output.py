"""Audit a completed continuation ZIP using saved results and CPU tensors only."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'training/face_sr'))
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT))
from training.face_sr.intake_output import sha, save, load
from policy import acceptance, score, PARENT_RUN, PARENT_SHA


def csv_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def verify_means(records, expected):
    for key, value in expected.items():
        if key == 'n':
            assert value == len(records)
        else:
            actual = math.fsum(float(row[key]) for row in records) / len(records)
            assert math.isclose(actual, value, abs_tol=1e-10), (key, actual, value)


def deltas(candidate, reference):
    return {group: {key: (value / reference[group][key] - 1) * 100
                    for key, value in candidate[group].items() if reference[group][key] > 0}
            for group in ('face', 'natural')}


def paired(candidate, reference):
    a = {row['id']: row for row in candidate}
    b = {row['id']: row for row in reference}
    assert a.keys() == b.keys()
    result = {}
    for key in ('face_nme', 'nose_nme', 'eyes_nme', 'mouth_nme', 'LPIPS'):
        differences = [float(a[i][key]) - float(b[i][key]) for i in a]
        result[key] = {'improved': sum(v < 0 for v in differences),
                       'worse': sum(v > 0 for v in differences),
                       'unchanged': sum(v == 0 for v in differences),
                       'mean_delta': math.fsum(differences) / len(differences)}
    return result


def main(source):
    source = source.resolve()
    digest = sha(source)
    with ZipFile(source) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)), 'Duplicate members'
        roots = {n.split('/')[0] for n in names}
        assert len(roots) == 1
        prefix = next(iter(roots)) + '/'
        config = json.loads(archive.read(prefix + 'run_config.json'))
        run_id = config['run_id']
        assert prefix == 'run_' + run_id + '/'
        assert config['phase'] == 'continue_face20k_to50k_v1'
        assert config['parent_run_id'] == PARENT_RUN
        assert config['parent_checkpoint_sha256'] == PARENT_SHA
        manifest = json.loads(archive.read(prefix + 'export_manifest.json'))
        assert set(names) == {prefix + n for n in manifest['files']} | {prefix + 'export_manifest.json'}
        for name in names:
            relative = PurePosixPath(name[len(prefix):])
            assert relative.parts and not relative.is_absolute() and '..' not in relative.parts
            assert not any(':' in part or '\\' in part for part in relative.parts)
            assert (archive.getinfo(name).external_attr >> 16) & 0o170000 != 0o120000
        for relative, info in manifest['files'].items():
            name = prefix + relative
            assert archive.getinfo(name).file_size == info['bytes'], relative
            with archive.open(name) as stream:
                assert hashlib.file_digest(stream, 'sha256').hexdigest() == info['sha256'], relative
        base = ROOT / 'outputs/runs/face_sr' / run_id
        original = base / 'archives' / source.name
        original.parent.mkdir(parents=True, exist_ok=True)
        if original.exists():
            assert sha(original) == digest
        else:
            shutil.copy2(source, original)
        assert sha(original) == digest
        previous = [p for p in (base / 'sessions').glob('*/intake.json')
                    if load(p)['archive_sha256'] == digest]
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        session = previous[0].parent if previous else base / 'sessions' / f'intake_{stamp}_{digest[:8]}'
        payload = session / 'payload'
        for name in names:
            target = payload / name[len(prefix):]
            target.parent.mkdir(parents=True, exist_ok=True)
            content = archive.read(name)
            if target.exists():
                assert target.read_bytes() == content
            else:
                target.write_bytes(content)

    summary = load(payload / 'final_summary.json')
    assert summary['status'] == 'complete' and summary['step'] == 50000
    assert summary['run_id'] == run_id and summary['training_target_reached']
    assert summary['final_report_complete'] and not summary['resume_needed']
    source_matches = {}
    for name, expected in config['source_hashes'].items():
        content = (payload / 'source' / name).read_text('utf-8')
        assert hashlib.sha256(content.encode()).hexdigest() == expected, name
        current = Path(__file__).parent / name if name in ('continuation.py', 'policy.py') else ROOT / 'training/face_sr' / name
        source_matches[name] = current.exists() and current.read_text('utf-8') == content
    assert all(source_matches.values()), source_matches
    parent_path = next((ROOT / 'outputs/runs/face_sr' / PARENT_RUN / 'sessions').glob('*/payload/last.pt'))
    assert sha(parent_path) == PARENT_SHA
    assert load(payload / 'parent.json')['checkpoint_sha256'] == PARENT_SHA
    baseline = load(payload / 'baseline_metrics.json')
    evaluated, cases = {}, {}
    stages = ['baseline_validation'] + [f'update_{step:07d}' for step in range(20000, 50001, 5000)]
    stages += ['baseline_final_test', 'parent20k_final_test', 'best_final_test']
    for stage in stages:
        folder = payload / 'evaluation' / stage
        metrics = load(folder / 'complete.json')
        face, natural = csv_rows(folder / 'face_per_case.csv'), csv_rows(folder / 'natural_per_image.csv')
        is_test = stage.endswith('final_test')
        first = 65000 if is_test else 60000
        assert len(face) == 5000 and {int(r['id']) for r in face} == set(range(first, first + 5000))
        assert len(natural) == (100 if is_test else 50)
        assert len({r['id'] for r in natural}) == len(natural)
        assert metrics['coverage'] == {'faces': 5000, 'natural': len(natural)}
        if is_test:
            assert {int(r['id']) for r in natural} == set(range(801, 901))
        else:
            assert {r['id'] for r in natural} == {r['id'] for r in csv_rows(payload / 'evaluation/baseline_validation/natural_per_image.csv')}
        verify_means(face, metrics['face'])
        verify_means(natural, metrics['natural'])
        for size in (12, 16, 24, 32):
            subset = [r for r in face if int(r['lr_size']) == size]
            assert len(subset) == 1250
            verify_means(subset, metrics['face_by_lr_size'][str(size)])
        evaluated[stage], cases[stage] = metrics, face
    assert baseline == evaluated['baseline_validation']
    for stage in stages:
        reference = cases['baseline_final_test' if stage.endswith('final_test') else 'baseline_validation']
        assert {r['id']: r['lr_size'] for r in cases[stage]} == {r['id']: r['lr_size'] for r in reference}
    weights = config['selection_weights']
    best_metrics, best_step = baseline, 0
    table = []
    for step in range(20000, 50001, 5000):
        metrics = evaluated[f'update_{step:07d}']
        accepted, checks, scores = acceptance(baseline, metrics, best_metrics, weights)
        recorded = load(payload / f'selection_{step:07d}.json')
        assert recorded['accepted'] == accepted and recorded['checks'] == checks
        for key, value in scores.items():
            assert math.isclose(recorded['scores'][key], value, abs_tol=1e-12)
        if accepted:
            best_metrics, best_step = metrics, step
        table.append({'step': step, 'score': score(metrics, baseline, weights), 'accepted': accepted,
                      'face_nme': metrics['face']['face_nme'], 'nose_nme': metrics['face']['nose_nme'],
                      'face_LPIPS': metrics['face']['LPIPS'], 'natural_LPIPS': metrics['natural']['LPIPS']})
    assert best_step == summary['best_step'] == load(payload / 'best.json')['step']
    final = load(payload / 'final_report.json')
    assert final['baseline'] == evaluated['baseline_final_test']
    assert final['parent20k'] == evaluated['parent20k_final_test']
    assert final['selected'] == evaluated['best_final_test'] and final['best_step'] == best_step
    assert final['test_used_for_checkpoint_selection'] is False
    for name in ('baseline_check.json', 'final_baseline_check.json'):
        assert load(payload / name)['passed']

    import torch
    from model_arch import MSRResNet
    torch.set_num_threads(2)
    parent = torch.load(parent_path, map_location='cpu', weights_only=True)
    best = torch.load(payload / 'best.pt', map_location='cpu', weights_only=True)
    last = torch.load(payload / 'last.pt', map_location='cpu', weights_only=True)
    assert best['step'] == best_step and last['state']['step'] == 50000
    model = MSRResNet(num_feat=64, num_block=16, upscale=4)
    model.load_state_dict(best['model'], strict=True)
    for step in range(20000, 50001, 5000):
        checkpoint = torch.load(payload / f'checkpoints/update_{step:07d}.pt', map_location='cpu', weights_only=True)
        assert checkpoint['step'] == step
        assert all(torch.isfinite(t).all() for t in checkpoint['model'].values())
        if step in (20000, best_step, 50000):
            reference = parent if step == 20000 else best if step == best_step else last
            assert all(torch.equal(t, reference['model'][k]) for k, t in checkpoint['model'].items())
    assert all(torch.equal(t, best['model'][k]) for k, t in last['model'].items()) if best_step == 50000 else True
    adam_steps = {int(row['step'].item()) for row in last['optimizer']['state'].values()}
    assert adam_steps == {50000} and len(last['optimizer']['state']) == len(best['model'])
    state = last['state']
    changes = {f'{candidate}_vs_{ref}': deltas(final[candidate], final[ref])
               for candidate, ref in [('selected', 'baseline'), ('selected', 'parent20k')]}
    comparisons = {ref: paired(cases['best_final_test'], cases[ref + '_final_test']) for ref in ('baseline', 'parent20k')}
    report = {'run_id': run_id, 'archive_sha256': digest, 'archive_bytes': source.stat().st_size,
              'payload': str(payload.relative_to(ROOT)), 'summary': summary,
              'verified_export_members': len(manifest['files']), 'exported_source_matches_current': source_matches,
              'all_CSV_means_and_size_means_verified': True, 'selection_recomputed': True,
              'validation': table, 'final_test': final, 'test_changes_percent': changes,
              'paired_face_test': comparisons,
              'checkpoints': {'best_step': best_step, 'last_step': state['step'],
                              'cursor': state['cursor'], 'overflow_skips': state['overflow_skips'],
                              'best_sha256': sha(payload / 'best.pt'), 'last_sha256': sha(payload / 'last.pt'),
                              'strict_load_passed': True, 'all_checkpoints_finite': True,
                              'adam_steps': sorted(adam_steps), 'adam_states': len(last['optimizer']['state']),
                              'parent20k_tensor_equal': True, 'best_last_tensor_equal': best_step == 50000,
                              'parameters': sum(p.numel() for p in model.parameters())},
              'new_training_or_inference_executed': False, 'model_web_changed': False}
    save(session / 'intake.json', {'archive_sha256': digest, 'archive': str(original.relative_to(ROOT)),
                                  'source_path': str(source), 'payload': str(payload.relative_to(ROOT)),
                                  'verified_members': len(manifest['files']), 'training_executed': False})
    save(session / 'analysis.json', report)
    with (session / 'validation_summary.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(json.dumps({'session': str(session.relative_to(ROOT)), 'checkpoints': report['checkpoints'],
                      'validation': table, 'test_changes_percent': changes,
                      'paired_face_test': comparisons, 'verified_members': len(manifest['files']),
                      'source_matches': all(source_matches.values()), 'new_inference': False}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    main(parser.parse_args().source)
