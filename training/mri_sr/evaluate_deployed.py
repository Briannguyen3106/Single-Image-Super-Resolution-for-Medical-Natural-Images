"""Full IXI test comparison for the deployed single-slice 2D MRI model.

Run from the repository root (no training). Requires the prepared IXI HDF5 and
the matched 2D checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import save_json
from .dataset import MRIEvalDataset
from .evaluate_mri import _write_csv, bootstrap_subject_ci, paired_subject_delta
from .metrics import bicubic_x4_batch, evaluate_predictor_on_dataset, infer_float_batch, MRIComputeMetrics, psnr_pair
from .models import MSRResNetMRI


def load(path: Path, device: torch.device):
    raw = torch.load(path, map_location="cpu", weights_only=True)
    cfg = raw["config"]
    assert cfg["in_ch"] == 1 and cfg["out_ch"] == 1 and cfg["scale"] == 4
    assert cfg["degradation"] == "bicubic" and raw["step"] == 60000
    assert cfg["kind"] == "mri_msrresnet_ixi_t1_v1"
    model = MSRResNetMRI(num_in_ch=1, num_out_ch=1, num_feat=cfg["features"],
                         num_block=cfg["blocks"], upscale=4)
    state = raw["ema"] if "ema" in raw else raw["model"]
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False), {
        "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "step": raw["step"], "config": cfg,
    }


def quant8(x):
    return x.clamp(0, 1).mul(255).round().div(255)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5-path", type=Path, required=True)
    ap.add_argument("--srresnet-2d", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    for p in (args.h5_path, args.srresnet_2d):
        if not p.is_file():
            ap.error(f"Missing input: {p}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = MRIEvalDataset(args.h5_path, split="test", degradation="bicubic")
    assert len(ds) == 7059 and len({r[0] for r in ds.items}) == 60, "Unexpected IXI split"
    model, ckpt = load(args.srresnet_2d, device)
    metric = MRIComputeMetrics(device, include_lpips=True, include_fsim=True)

    def predict_2d(lr):
        sr, _ = infer_float_batch(model, quant8(lr), use_bf16=False)
        return quant8(sr), None

    predictors = {
        "bicubic": lambda lr: (quant8(bicubic_x4_batch(quant8(lr))), None),
        "2d_single": predict_2d,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name, fn in predictors.items():
        r = evaluate_predictor_on_dataset(ds, fn, metric, batch_size=args.batch_size, log_prefix=name)
        outputs[name] = r
        _write_csv(args.out_dir / f"{name}_per_slice.csv", r["per_slice"])
        _write_csv(args.out_dir / f"{name}_per_subject.csv", r["per_subject"])

    report = {
        "protocol": "Same 60 IXI held-out subjects, 7059 Bicubic LR slices, subject-macro aggregation. FP32, inputs and predictions quantized to uint8-equivalent values to model grayscale PNG uploads/exports; HR stays original normalized reference. Bicubic uses the evaluation pipeline, not the Pillow web baseline. This is batched offline evaluation of the deployed single-slice input, not exact HTTP output or latency.",
        "checkpoint": ckpt,
        "device": str(device),
        "results": {
            k: {
                "n_subjects": v["n_subjects"], "n_slices": v["n_slices"],
                "subject_macro": v["subject_macro"],
                "ci95": bootstrap_subject_ci(v["per_subject"]),
            }
            for k, v in outputs.items()
        },
        "paired_deltas": {
            "2d_minus_bicubic": paired_subject_delta(
                outputs["2d_single"]["per_subject"], outputs["bicubic"]["per_subject"])
        },
    }

    save_json(args.out_dir / "deployed_summary.json", report)
    render_examples(ds, predictors, device, args.out_dir)


def render_examples(ds, predictors, device, out_dir):
    lookup = {(sid, z): i for i, (sid, _, z, _, _) in enumerate(ds.items)}
    example_subjects = ("IXI192", "IXI363", "IXI433")
    fig, axes = plt.subplots(3, 4, figsize=(9, 6.2), layout="constrained")
    for row, subject in enumerate(example_subjects):
        slice_idx = next(item[3] // 2 for item in ds.items if item[0] == subject)
        sample = ds[lookup[(subject, slice_idx)]]
        lr = sample["lr"].unsqueeze(0).to(device)
        hr = sample["hr"][0].cpu().numpy()
        bic = predictors["bicubic"](lr)[0][0, 0].cpu().numpy()
        sr = predictors["2d_single"](lr)[0][0, 0].cpu().numpy()
        panels = [
            ("HR", hr, 0, 1),
            (f"Bicubic\nPSNR {psnr_pair(hr, bic):.2f} dB", bic, 0, 1),
            (f"SRResNet-MRI 2D\nPSNR {psnr_pair(hr, sr):.2f} dB", sr, 0, 1),
            ("|2D - HR|", np.abs(sr - hr), 0, 0.2),
        ]
        for ax, (title, img, vmin, vmax) in zip(axes[row], panels):
            ax.imshow(img.T, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
            ax.set_title(title if row == 0 else f"{subject} z={slice_idx}\n{title}", fontsize=8)
            ax.axis("off")
    fig.savefig(out_dir / "mri_2d_examples.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
