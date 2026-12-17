"""F17/F25 evaluation, independent of the single-slice deployment experiment (F14).

Uses the original adjacent-slice, float/BF16 test protocol. Pass exact 25k
Stage II inference exports or last.pt training states; no best-step substitution.
The existing 20k service model is evaluated separately for failure cases.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import numpy as np
import torch

from .config import save_json
from .dataset import MRIEvalDataset


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_model(path, device, step, kind, weights=None, template=None, pretrain_sha=None):
    from .models import MSRResNet25D
    raw = torch.load(path, map_location='cpu', weights_only=True)
    cfg = raw['config']
    recorded_step = raw['step'] if 'step' in raw else raw['state']['step']
    if recorded_step != step or cfg['kind'] != kind:
        raise ValueError(f'Wrong checkpoint step/kind for {path}: {recorded_step}, {cfg["kind"]}')
    if raw['kind'] not in (kind + '_inference', kind + '_last'):
        raise ValueError(f'Unsupported checkpoint kind: {raw["kind"]}')
    required = {'in_ch': 3, 'out_ch': 1, 'scale': 4, 'degradation': 'bicubic', 'precision': 'bf16_amp'}
    for k, v in required.items():
        if cfg.get(k) != v:
            raise ValueError(f'{path}: expected {k}={v}; got {cfg.get(k)}')
    if weights is not None:
        if (cfg['perceptual_weight'], cfg['gan_weight']) != weights:
            raise ValueError(f'{path}: wrong loss weights')
        if cfg['pretrain_sha256'] != pretrain_sha:
            raise ValueError(f'{path}: Stage I initialization hash differs')
        if cfg['total_updates'] != 25000:
            raise ValueError(f'{path}: wrong Stage II budget')
        if template is not None:
            ignore = {'perceptual_weight', 'gan_weight'}
            if {k:v for k,v in cfg.items() if k not in ignore} != {k:v for k,v in template.items() if k not in ignore}:
                raise ValueError(f'{path}: configuration differs beyond the two factorial weights')
    model = MSRResNet25D(num_in_ch=3, num_out_ch=1, num_feat=cfg['features'], num_block=cfg['blocks'], upscale=4)
    model.load_state_dict(raw['ema'] if raw['kind'].endswith('_last') else raw['model'], strict=True)
    meta = {'path': str(path), 'sha256': digest(path), 'step': recorded_step, 'config': cfg}
    return model.to(device).eval().requires_grad_(False), meta


def roi_psnr_evaluation(ds, predictor, device, batch_size):
    """Original float inference + FG-ROI PSNR, without optional feature metrics."""
    from .metrics import psnr_pair
    buckets = defaultdict(list)
    for i, item in enumerate(ds.items):
        buckets[item[4]].append(i)
    rows = []
    for indices in buckets.values():
        for start in range(0, len(indices), batch_size):
            samples = [ds[i] for i in indices[start:start+batch_size]]
            lr = torch.stack([s['lr'] for s in samples]).to(device)
            sr, _ = predictor(lr)
            sr = sr.detach().cpu().numpy()
            for s, pred in zip(samples, sr):
                y0,y1,x0,x1 = map(int,s['roi'])
                hr = s['hr'][0].numpy()
                if not (0 <= y0 < y1 <= hr.shape[0] and 0 <= x0 < x1 <= hr.shape[1]):
                    raise ValueError(f'Invalid ROI for {s["subject_id"]} slice {s["slice_idx"]}')
                v = psnr_pair(hr[y0:y1,x0:x1],pred[0,y0:y1,x0:x1])
                if not np.isfinite(v):
                    raise ValueError('Nonfinite ROI PSNR; review the slice before ranking')
                rows.append({'subject_id':s['subject_id'],'site':s['site'],'slice_idx':s['slice_idx'],
                             'orig_idx':s['orig_idx'],'PSNR_roi':v})
    grouped=defaultdict(list)
    for row in rows: grouped[row['subject_id']].append(row)
    per_subject=[{'subject_id':sid,'site':group[0]['site'],'n_slices':len(group),
                  'PSNR_roi':float(np.mean([r['PSNR_roi'] for r in group]))}
                 for sid,group in sorted(grouped.items())]
    return {'per_slice':rows,'per_subject':per_subject,'n_slices':len(rows),'n_subjects':len(grouped),
            'subject_macro':{'PSNR_roi':float(np.mean([r['PSNR_roi'] for r in per_subject]))}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--h5-path', type=Path, required=True)
    ap.add_argument('--stage1', type=Path, default=Path('models/srresnet_mri_25d.pt'))
    ap.add_argument('--deployed', type=Path, default=Path('models/srgan_mri_25d.pt'))
    for key in ('rec-only', 'vgg-only', 'gan-only', 'full'):
        ap.add_argument('--'+key+'-25k', type=Path)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--preflight-only', action='store_true', help='Check split size, checkpoint metadata, and dependency availability without inference')
    ap.add_argument('--roi-psnr-only', action='store_true', help='F25 ranking using actual adjacent-slice FG-ROI PSNR; no PIQ/LPIPS required, not a complete F17 evaluation')
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error('--batch-size must be positive')
    for p in (args.h5_path,args.stage1,args.deployed,args.rec_only_25k,args.vgg_only_25k,args.gan_only_25k,args.full_25k):
        if p is not None and not p.is_file(): ap.error(f'Missing input: {p}')
    ds = MRIEvalDataset(args.h5_path, split='test', degradation='bicubic')
    if len(ds) != 7059 or len({r[0] for r in ds.items}) != 60:
        raise ValueError('Unexpected held-out IXI test population')
    if args.preflight_only:
        import importlib.util
        import json
        cpu = torch.device('cpu')
        _, stage1_meta = load_model(args.stage1,cpu,60000,'mri_msrresnet25d_ixi_t1_v1')
        _, deployed_meta = load_model(args.deployed,cpu,20000,'mri_srgan25d_ixi_t1_v1',(.15,.005),pretrain_sha=stage1_meta['sha256'])
        arm_meta = {}
        for name,path,weights in [('rec_only',args.rec_only_25k,(0.,0.)),('vgg_only',args.vgg_only_25k,(.15,0.)),
                                  ('gan_only',args.gan_only_25k,(0.,.005)),('full',args.full_25k,(.15,.005))]:
            if path is not None:
                _, arm_meta[name] = load_model(path,cpu,25000,'mri_srgan25d_ixi_t1_v1',weights,
                                              deployed_meta['config'],stage1_meta['sha256'])
        print(json.dumps({'n_slices':len(ds),'n_subjects':len({r[0] for r in ds.items}),
                          'cuda_bf16':torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                          'dependencies':{k:importlib.util.find_spec(k) is not None for k in ('piq','h5py','lpips','torchvision','matplotlib')},
                          'stage1_sha256':stage1_meta['sha256'],'deployed_sha256':deployed_meta['sha256'],
                          'matched_25k_arms':arm_meta},indent=2))
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        ap.error('CUDA BF16 required for this matched float protocol')
    from .metrics import MRIComputeMetrics, bicubic_x4_batch, infer_float_batch, evaluate_predictor_on_dataset
    from .evaluate_mri import _write_csv, bootstrap_subject_ci, paired_subject_delta
    device = torch.device('cuda')
    metric = None if args.roi_psnr_only else MRIComputeMetrics(device, include_lpips=True, include_fsim=True)
    s1, m1 = load_model(args.stage1,device,60000,'mri_msrresnet25d_ixi_t1_v1')
    s2, m2 = load_model(args.deployed,device,20000,'mri_srgan25d_ixi_t1_v1',(.15,.005),pretrain_sha=m1['sha256'])
    arms = {'rec_only': (args.rec_only_25k,(0.,0.)), 'vgg_only': (args.vgg_only_25k,(.15,0.)),
            'gan_only': (args.gan_only_25k,(0.,.005)), 'full': (args.full_25k,(.15,.005))}
    predictors = {'bicubic': lambda lr:(bicubic_x4_batch(lr[:,1:2]),None),
                  'stage1': lambda lr:infer_float_batch(s1,lr,use_bf16=True),
                  'deployed20k': lambda lr:infer_float_batch(s2,lr,use_bf16=True)}
    args.out_dir.mkdir(parents=True,exist_ok=True)
    results, metadata = {}, {'stage1':m1,'deployed20k':m2}

    def evaluate(name, fn):
        r = (roi_psnr_evaluation(ds,fn,device,args.batch_size) if args.roi_psnr_only else
             evaluate_predictor_on_dataset(ds,fn,metric,batch_size=args.batch_size,log_prefix=name))
        if r['n_subjects'] != 60 or r['n_slices'] != 7059: raise ValueError('Incomplete evaluation')
        _write_csv(args.out_dir/f'{name}_per_slice.csv',r['per_slice'])
        _write_csv(args.out_dir/f'{name}_per_subject.csv',r['per_subject'])
        results[name] = r

    for name, fn in predictors.items(): evaluate(name,fn)
    for name,(path,w) in arms.items():
        if path is None: continue
        model, meta = load_model(path,device,25000,'mri_srgan25d_ixi_t1_v1',w,m2['config'],m1['sha256'])
        evaluate(name,lambda lr, model=model:infer_float_batch(model,lr,use_bf16=True))
        metadata[name] = meta
        del model
    # Select adverse GAN-versus-reconstruction cases from ALL test slices,
    # with distinct patients, independent of F14's replicated-input protocol.
    key = lambda r:(r['subject_id'],r['slice_idx'])
    stage1 = {key(r):r for r in results['stage1']['per_slice']}
    ranked = sorted(results['deployed20k']['per_slice'],key=lambda r:r['PSNR_roi']-stage1[key(r)]['PSNR_roi'])
    worst, seen = [], set()
    for r in ranked:
        if r['subject_id'] in seen: continue
        seen.add(r['subject_id']); worst.append(r)
        if len(worst)==3: break
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lookup = {(sid,z):i for i,(sid,_,z,_,_) in enumerate(ds.items)}
    fig,axs = plt.subplots(3,5,figsize=(10,6.5),layout='constrained')
    examples=[]
    for i,r in enumerate(worst):
        sample=ds[lookup[key(r)]]; lr=sample['lr'].unsqueeze(0).to(device)
        hr=sample['hr'][0].numpy(); imgs=[hr]
        for fn in predictors.values():
            sr,_=fn(lr); imgs.append(sr[0,0].detach().cpu().numpy())
        imgs.append(np.abs(imgs[3]-hr))
        for j,(ax,img,label) in enumerate(zip(axs[i],imgs,['HR','Bicubic','SRResNet-MRI','SRGAN-MRI','GAN absolute error'])):
            ax.imshow(img.T,cmap='magma' if j==4 else 'gray',origin='lower',vmin=0,vmax=.2 if j==4 else 1)
            ax.axis('off'); ax.set_title(label,fontsize=9)
        axs[i,0].set_title(f"HR: {r['subject_id']} z={r['slice_idx']}",fontsize=9)
        examples.append({'subject_id':r['subject_id'],'slice_idx':r['slice_idx'],'gan_PSNR_roi':r['PSNR_roi'],
                         'stage1_PSNR_roi':stage1[key(r)]['PSNR_roi']})
    fig.savefig(args.out_dir/'mri_adjacent_failure_cases.png',dpi=200); plt.close(fig)
    metric_keys=('PSNR_roi',) if args.roi_psnr_only else ('PSNR_full','PSNR_roi','SSIM_full','SSIM_roi','DISTS','HFEN_full','FSIM','LPIPS')
    pair_keys=('PSNR_roi',) if args.roi_psnr_only else ('PSNR_roi','SSIM_roi','DISTS','HFEN_full','LPIPS')
    summaries={k:{'subject_macro':r['subject_macro'],'ci95':bootstrap_subject_ci(r['per_subject'],keys=metric_keys)} for k,r in results.items()}
    matched=[k for k in arms if k in results]
    pairs={f'{a}_minus_{b}':paired_subject_delta(results[a]['per_subject'],results[b]['per_subject'],keys=pair_keys)
           for i,a in enumerate(matched) for b in matched[:i]}
    save_json(args.out_dir/'mri_feedback_summary.json',{'protocol':'Adjacent-slice float BF16, Bicubic x4, 60 held-out subjects, 7059 slices',
              'complete_metric_protocol':not args.roi_psnr_only,
              'checkpoints':metadata,'results':summaries,'paired_deltas':pairs,'missing_factorial_arms':[k for k in arms if k not in results],
              'worst_gan_vs_stage1':examples,'failure_selection':'Lowest FG-ROI PSNR difference (GAN minus reconstruction), distinct subjects'})


if __name__ == '__main__':
    main()
