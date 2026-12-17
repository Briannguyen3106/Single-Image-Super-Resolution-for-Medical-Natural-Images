"""Matched IXI test comparison for single-slice uploads and optional 25k full loss.

Run from the repository root (no training). Requires the original prepared IXI HDF5
and the matched 2D Stage I checkpoint. See docs/REPORT_FEEDBACK_LATEST.md.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from .config import save_json
from .dataset import MRIEvalDataset


def load(path, channels, step, device, stage):
    from .models import MSRResNet25D
    raw = torch.load(path, map_location='cpu', weights_only=True)
    cfg = raw['config']
    assert cfg['in_ch'] == channels and cfg['out_ch'] == 1 and cfg['scale'] == 4
    assert cfg['degradation'] == 'bicubic' and raw['step'] == step
    assert cfg['kind'] == ('mri_msrresnet25d_ixi_t1_v1' if stage == 1 else 'mri_srgan25d_ixi_t1_v1')
    if stage == 2:
        assert cfg['perceptual_weight'] == .15 and cfg['gan_weight'] == .005
    model = MSRResNet25D(num_in_ch=channels, num_out_ch=1, num_feat=cfg['features'],
                          num_block=cfg['blocks'], upscale=4)
    # Training-state checkpoints store the EMA separately. Inference exports
    # already contain the selected EMA in model; never silently use raw G.
    state = raw['ema'] if 'ema' in raw else raw['model']
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False), {'path':str(path),
        'sha256':hashlib.sha256(path.read_bytes()).hexdigest(), 'step':raw['step'], 'config':cfg}


def quant8(x):
    return x.clamp(0, 1).mul(255).round().div(255)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--h5-path', type=Path, required=True)
    ap.add_argument('--srresnet-2d', type=Path, required=True)
    ap.add_argument('--srresnet-25d', type=Path, default=Path('models/srresnet_mri_25d.pt'))
    ap.add_argument('--full-loss-25k', type=Path)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--batch-size', type=int, default=8)
    args = ap.parse_args()
    for p in (args.h5_path,args.srresnet_2d,args.srresnet_25d,args.full_loss_25k):
        if p is not None and not p.is_file():
            ap.error(f'Missing input: {p}')
    from .evaluate_mri import _write_csv, bootstrap_subject_ci, paired_subject_delta
    from .metrics import MRIComputeMetrics, bicubic_x4_batch, infer_float_batch, evaluate_predictor_on_dataset
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = MRIEvalDataset(args.h5_path, split='test', degradation='bicubic')
    assert len(ds) == 7059 and len({r[0] for r in ds.items}) == 60, 'Unexpected IXI split'
    m2, c2 = load(args.srresnet_2d,1,60000,device,1)
    m25, c25 = load(args.srresnet_25d,3,60000,device,1)
    # Check the paired training recipes before calling them matched. Validation
    # and checkpoint cadence (val_every/save_every) do not affect training.
    recipe = lambda cfg: {k:v for k,v in cfg.items() if k not in ('in_ch','val_every','save_every')}
    assert recipe(c2['config']) == recipe(c25['config']), 'Stage I configs differ beyond channel count and logging cadence'
    metric = MRIComputeMetrics(device, include_lpips=True, include_fsim=True)

    def predict(model, transform):
        def fn(lr):
            sr, _ = infer_float_batch(model, transform(quant8(lr)), use_bf16=False)
            return quant8(sr), None
        return fn

    predictors = {'bicubic':lambda lr:(quant8(bicubic_x4_batch(quant8(lr[:,1:2]))),None),
                  '2d_single':predict(m2,lambda lr:lr[:,1:2]),
                  '25d_replicated':predict(m25,lambda lr:lr[:,1:2].repeat(1,3,1,1)),
                  '25d_adjacent':predict(m25,lambda lr:lr)}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name,fn in predictors.items():
        r = evaluate_predictor_on_dataset(ds,fn,metric,batch_size=args.batch_size,log_prefix=name)
        outputs[name] = r
        _write_csv(args.out_dir/f'{name}_per_slice.csv',r['per_slice'])
        _write_csv(args.out_dir/f'{name}_per_subject.csv',r['per_subject'])
    report={'protocol':'Same 60 IXI held-out subjects, 7059 Bicubic LR slices, subject-macro aggregation. FP32, all inputs and predictions quantized to uint8-equivalent values to model grayscale PNG uploads/exports; HR stays original normalized reference. Bicubic uses the evaluation pipeline, not the Pillow web baseline. This is batched offline evaluation of deployed input format, not exact HTTP output or latency.',
            'checkpoints':{'2d':c2,'25d':c25},'device':str(device),
            'results':{k:{'n_subjects':v['n_subjects'],'n_slices':v['n_slices'],
                          'subject_macro':v['subject_macro'],'ci95':bootstrap_subject_ci(v['per_subject'])} for k,v in outputs.items()},
            'paired_deltas':{'2d_minus_replicated':paired_subject_delta(outputs['2d_single']['per_subject'],outputs['25d_replicated']['per_subject']),
                             'adjacent_minus_replicated':paired_subject_delta(outputs['25d_adjacent']['per_subject'],outputs['25d_replicated']['per_subject'])}}
    # Select the largest PSNR deterioration relative to bicubic for 3 distinct patients.
    key=lambda row:(row['subject_id'],row['slice_idx'])
    base={key(r):r for r in outputs['bicubic']['per_slice']}
    ordered=sorted(outputs['25d_replicated']['per_slice'],key=lambda r:r['PSNR_roi']-base[key(r)]['PSNR_roi'])
    selected=[]; seen=set()
    for row in ordered:
        if row['subject_id'] not in seen:
            selected.append(row); seen.add(row['subject_id'])
        if len(selected)==3: break
    lookup={(sid,z):i for i,(sid,_,z,_,_) in enumerate(ds.items)}
    fig,axes=plt.subplots(3,5,figsize=(10,6.5),layout='constrained')
    for i,row in enumerate(selected):
        sample=ds[lookup[key(row)]]; lr=sample['lr'].unsqueeze(0).to(device)
        hr=sample['hr'][0].numpy(); imgs=[hr]
        for fn in predictors.values():
            sr,_=fn(lr); imgs.append(sr[0,0].cpu().numpy())
        for ax,img,label in zip(axes[i],imgs,['HR','Bicubic','2D','2.5D repeated','2.5D adjacent']):
            ax.imshow(img.T,cmap='gray',origin='lower',vmin=0,vmax=1); ax.axis('off'); ax.set_title(label,fontsize=9)
        axes[i,0].set_title(f"HR — {row['subject_id']} z={row['slice_idx']}",fontsize=9)
    fig.savefig(args.out_dir/'mri_failure_cases.png',dpi=200); plt.close(fig)
    report['worst_replicated_vs_bicubic']=[{'subject_id':r['subject_id'],'slice_idx':r['slice_idx'],
          'replicated_psnr_roi':r['PSNR_roi'],'bicubic_psnr_roi':base[key(r)]['PSNR_roi']} for r in selected]
    save_json(args.out_dir/'deployed_summary.json',report)

    if args.full_loss_25k:
        gan,meta=load(args.full_loss_25k,3,25000,device,2)
        assert meta['config']['pretrain_sha256']==c25['sha256'], 'Stage II initialization mismatch'
        # Do not use PNG-quantized/FP32 values for the original float BF16 loss ablation.
        if device.type!='cuda': raise RuntimeError('CUDA BF16 is required to match original ablation')
        r=evaluate_predictor_on_dataset(ds,lambda lr:infer_float_batch(gan,lr,use_bf16=True),metric,
                                        batch_size=args.batch_size,log_prefix='full_loss_25k')
        _write_csv(args.out_dir/'full_loss_25k_per_slice.csv',r['per_slice'])
        _write_csv(args.out_dir/'full_loss_25k_per_subject.csv',r['per_subject'])
        save_json(args.out_dir/'full_loss_25k_summary.json',{'checkpoint':meta,'protocol':'Original float BF16 adjacent-slice Bicubic protocol',
            'subject_macro':r['subject_macro'],'ci95':bootstrap_subject_ci(r['per_subject'])})


if __name__=='__main__':
    main()
