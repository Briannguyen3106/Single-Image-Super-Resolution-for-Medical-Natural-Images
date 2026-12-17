"""Paired, fixed-test-set analysis for the 20k/50k face adaptations.

The no-heatmap control has aggregate results only, so no paired CI against it
is manufactured. The bootstrap resamples image IDs within each of the four
fixed LR-size strata; it measures image sampling uncertainty, not seed variance.
"""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'submission/results/face50k'
METRICS = ('face_nme', 'LPIPS', 'PSNR_dB', 'SSIM')
SIDES = (12, 16, 24, 32)


def load(path):
    rows = list(csv.DictReader(path.open(encoding='utf-8', newline='')))
    by_id = {int(r['id']): r for r in rows}
    assert len(rows) == len(by_id) == 5000
    assert set(by_id) == set(range(65000, 70000))
    assert all(sum(int(r['lr_size']) == side for r in rows) == 1250 for side in SIDES)
    assert all(float(r['hr_point_coverage']) == 1 for r in rows)
    assert all(sum(int(r[f'{g}_hr_points']) for g in ('eyes', 'nose', 'mouth')) == 45 for r in rows)
    return by_id


def bootstrap(delta, groups, seed=42, repetitions=10000):
    rng = np.random.default_rng(seed)
    # Chunked draws keep memory bounded on the laptop.
    samples = []
    for start in range(0, repetitions, 200):
        n = min(200, repetitions - start)
        sums = np.zeros((n, delta.shape[1]))
        for g in groups:
            chosen = rng.integers(0, len(g), size=(n, len(g)))
            sums += delta[g][chosen].sum(axis=1)
        samples.append(sums / len(delta))
    return np.quantile(np.concatenate(samples), [.025, .975], axis=0)


def main():
    parent = list((ROOT / 'outputs/runs/face_sr/45341c03c2e84c50ca440e91').glob('sessions/*/payload/evaluation/parent20k_final_test/face_per_case.csv'))
    assert len(parent) == 1, parent
    paths = {'SRGAN': OUT/'baseline_final_test/face_per_case.csv',
             'Face20k': parent[0], 'Face50k': OUT/'best_final_test/face_per_case.csv'}
    data = {k: load(v) for k, v in paths.items()}
    ids = sorted(data['SRGAN'])
    side = np.array([int(data['SRGAN'][i]['lr_size']) for i in ids])
    for rows in data.values():
        assert all(int(rows[i]['lr_size']) == s for i, s in zip(ids, side))
    vals = {k: np.array([[float(rows[i][m]) for m in METRICS] for i in ids]) for k, rows in data.items()}
    assert all(np.isfinite(v).all() for v in vals.values())
    results = {}
    for left, right in [('Face20k', 'SRGAN'), ('Face50k', 'SRGAN'), ('Face50k', 'Face20k')]:
        delta = vals[left] - vals[right]
        ci = bootstrap(delta, [np.flatnonzero(side == s) for s in SIDES])
        results[f'{left}_minus_{right}'] = {
            'overall': {m: {'mean': float(delta[:, j].mean()), 'ci95': ci[:, j].tolist()}
                        for j, m in enumerate(METRICS)},
            'by_lr_size': {str(s): {'n': int((side == s).sum()),
                                  'mean_delta': dict(zip(METRICS, delta[side == s].mean(axis=0).tolist())),
                                  'nme_improved': int((delta[side == s, 0] < 0).sum()),
                                  'nme_worsened': int((delta[side == s, 0] > 0).sum())} for s in SIDES}}
    detection = {}
    for k, rows in data.items():
        failures = np.array([round(45*float(rows[i]['sr_point_failure_rate'])) for i in ids])
        nme = vals[k][:, 0]
        detection[k] = {'failed_points': int(failures.sum()),
                        'faces_with_any_failed_point': int((failures > 0).sum()),
                        'mean_nme_successful_points': float(((nme*45-failures)/(45-failures)).mean())}
    worst = []
    delta_nme = vals['Face50k'][:,0]-vals['SRGAN'][:,0]
    for j in np.argsort(-delta_nme, kind='stable')[:5]:
        worst.append({'id':ids[j],'lr_size':int(side[j]),
                      'srgan_nme':float(vals['SRGAN'][j,0]),'face50k_nme':float(vals['Face50k'][j,0]),
                      'delta_nme':float(delta_nme[j]),'srgan_lpips':float(vals['SRGAN'][j,1]),
                      'face50k_lpips':float(vals['Face50k'][j,1])})
    ablation = json.loads((ROOT/'submission/results/face_ablation/summary.json').read_text('utf-8'))
    aggregate = {}
    for key in ('srresnet_best995k', 'control_no_hm_20k_faces'):
        o = ablation[key]['overall']
        assert ablation[key]['n_cases'] == 5000 and o['hr_point_coverage'] == 1
        failures = round(o['sr_point_failure_rate'] * 225000)
        assert abs(o['sr_point_failure_rate'] * 225000 - failures) < 1e-6
        aggregate[key] = {'failed_points_derived_from_aggregate': failures,
                          'faces_with_any_failed_point_bounds': [(failures+44)//45, min(failures,5000)],
                          'note': 'Exact affected-image count unavailable unless zero.'}
    out = {'protocol': 'Same 5000 FFHQ test IDs, stratified paired image bootstrap, 10000 replicates, seed 42. No training-seed CI.',
           'sources': {k: {'path': str(v.relative_to(ROOT)).replace('\\','/'), 'sha256': hashlib.sha256(v.read_bytes()).hexdigest()} for k,v in paths.items()},
           'comparisons': results, 'detector': detection, 'aggregate_detector': aggregate,
           'worst_face50k_vs_srgan':worst,
           'control_limitation': 'No per-image control rows; cannot calculate paired CI for heatmap versus control. The two 20k configurations also differ in training arithmetic.'}
    (OUT/'feedback_paired_analysis.json').write_text(json.dumps(out, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
