"""Evaluate classical, zero-shot DIV2K, and MRI-trained SR models on IXI T1 test split.

Usage:
  python -m training.mri_sr.evaluate_mri \
    --h5-path data/IXI/prepared/ixi_t1_x4.h5 \
    --out-dir outputs/evaluation/mri \
    --srresnet-mri models/srresnet_mri_2d.pt
  """
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from local_sr.model_arch import MSRResNet

from .checkpoint import load_safe_checkpoint
from .config import save_json
from .dataset import MRIEvalDataset
from .metrics import (
    MRIComputeMetrics,
    bicubic_x4_batch,
    evaluate_predictor_on_dataset,
    infer_float_batch,
    kspace_zerofill_x4_batch,
)
from .models import MSRResNetMRI


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_subject_ci(
    per_subject_rows: list[dict],
    keys: tuple[str, ...] = ("PSNR_full", "PSNR_roi", "SSIM_full", "SSIM_roi", "DISTS", "HFEN_full", "FSIM", "LPIPS"),
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    n = len(per_subject_rows)
    if n == 0:
        return {}
    out: dict[str, dict[str, float]] = {}
    idx_samples = rng.integers(0, n, size=(n_boot, n))
    for k in keys:
        vals = np.array([float(r[k]) for r in per_subject_rows], dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            out[k] = {"mean": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
            continue
        boot_means = vals[idx_samples].mean(axis=1)
        out[k] = {
            "mean": float(vals.mean()),
            "ci95_low": float(np.percentile(boot_means, 2.5)),
            "ci95_high": float(np.percentile(boot_means, 97.5)),
        }
    return out


def paired_subject_delta(
    target_subj: list[dict],
    ref_subj: list[dict],
    keys: tuple[str, ...] = ("PSNR_roi", "SSIM_roi", "DISTS", "HFEN_full", "LPIPS"),
) -> dict[str, dict[str, float]]:
    ref_map = {r["subject_id"]: r for r in ref_subj}
    out: dict[str, dict[str, float]] = {}
    rng = np.random.default_rng(42)
    for k in keys:
        diffs = np.array(
            [float(r[k]) - float(ref_map[r["subject_id"]][k]) for r in target_subj if r["subject_id"] in ref_map],
            dtype=np.float64,
        )
        diffs = diffs[np.isfinite(diffs)]
        if diffs.size == 0:
            continue
        idx = rng.integers(0, diffs.size, size=(1000, diffs.size))
        bm = diffs[idx].mean(axis=1)
        out[k] = {
            "delta_mean": float(diffs.mean()),
            "ci95_low": float(np.percentile(bm, 2.5)),
            "ci95_high": float(np.percentile(bm, 97.5)),
        }
    return out


def _load_div2k_frozen(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m = MSRResNet(num_in_ch=1, num_out_ch=3, num_feat=64, num_block=16, upscale=4)
    # Fold the RGB baseline's first convolution into a grayscale input.
    # Its single-channel bilinear shortcut broadcasts over the RGB output.
    state = dict(ckpt["model"])
    state["conv_first.weight"] = state["conv_first.weight"].sum(dim=1, keepdim=True)
    m.load_state_dict(state, strict=True)
    return m.to(device).eval().requires_grad_(False)


def _load_mri_model(ckpt_path: Path, expected_kind: str, device: torch.device) -> tuple[torch.nn.Module, dict]:
    ckpt = load_safe_checkpoint(ckpt_path, expected_kind=expected_kind)
    cfg = ckpt.get("config", {})
    m = MSRResNetMRI(
        num_in_ch=cfg["in_ch"],
        num_out_ch=int(cfg.get("out_ch", 1)),
        num_feat=int(cfg.get("features", 64)),
        num_block=int(cfg.get("blocks", 16)),
        upscale=int(cfg.get("scale", 4)),
    )
    m.load_state_dict(ckpt["model"], strict=True)
    return m.to(device).eval().requires_grad_(False), ckpt


def render_comparison_strip(
    dataset: MRIEvalDataset,
    predictors: list[tuple[str, object]],
    out_path: Path,
    device: torch.device,
) -> None:
    """Render one held-out mid-slice with matched inputs and zoomed error maps."""
    by_site: dict[str, list[int]] = {}
    for idx, (sid, site, z, n_slices, _) in enumerate(dataset.items):
        if z == n_slices // 2:
            by_site.setdefault(site, []).append(idx)
    chosen_indices = [by_site[s][0] for s in sorted(by_site) if by_site[s]]
    if not chosen_indices:
        chosen_indices = [len(dataset) // 2]

    # Render first representative subject in detail (HR, methods, zoomed ROI + error maps)
    sample = dataset[chosen_indices[0]]
    lr_b = sample["lr"].unsqueeze(0).to(device)
    hr = sample["hr"][0].numpy()
    y0, y1, x0, x1 = [int(v) for v in sample["roi"].numpy()]
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    zh = min(48, cy, hr.shape[0] - cy, cx, hr.shape[1] - cx)

    cols = 1 + len(predictors)
    fig, axes = plt.subplots(3, cols, figsize=(3.2 * cols, 9.2), dpi=160)
    axes[0, 0].imshow(hr.T, cmap="gray", origin="lower", vmin=0, vmax=1)
    axes[0, 0].set_title(f"HR Ground Truth\n({sample['subject_id']}, {sample['site']})", fontsize=9)
    axes[1, 0].imshow(hr[cy - zh : cy + zh, cx - zh : cx + zh].T, cmap="gray", origin="lower", vmin=0, vmax=1)
    axes[1, 0].set_title("Cortical Zoom", fontsize=9)
    axes[2, 0].imshow(np.zeros_like(hr).T, cmap="inferno", origin="lower", vmin=0, vmax=0.20)
    axes[2, 0].set_title("|SR - HR| Reference (0)", fontsize=9)

    for col_idx, (label, fn) in enumerate(predictors, start=1):
        with torch.inference_mode():
            sr_b, _ = fn(lr_b)
        sr = sr_b[0, 0].detach().cpu().numpy()
        err = np.abs(hr - sr)
        mse_roi = float(np.mean((hr[y0:y1, x0:x1] - sr[y0:y1, x0:x1]) ** 2))
        psnr_roi = 10.0 * math.log10(1.0 / max(mse_roi, 1e-12))
        axes[0, col_idx].imshow(sr.T, cmap="gray", origin="lower", vmin=0, vmax=1)
        axes[0, col_idx].set_title(f"{label}\nROI PSNR={psnr_roi:.2f} dB", fontsize=9)
        axes[1, col_idx].imshow(sr[cy - zh : cy + zh, cx - zh : cx + zh].T, cmap="gray", origin="lower", vmin=0, vmax=1)
        axes[1, col_idx].set_title("Cortical Zoom", fontsize=9)
        axes[2, col_idx].imshow(err.T, cmap="inferno", origin="lower", vmin=0, vmax=0.20)
        axes[2, col_idx].set_title("|SR - HR| (max 0.20)", fontsize=9)

    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate IXI T1 MRI SR methods on test split.")
    parser.add_argument("--h5-path", type=Path, default=Path("data/IXI/prepared/ixi_t1_x4.h5"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/evaluation/mri"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--degradation", choices=("kspace", "bicubic"), default="bicubic")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--srresnet-div2k", type=Path, default=Path("models/srresnet_best995k.pt"))
    parser.add_argument("--srgan-div2k", type=Path, default=Path("models/srgan_best145k.pt"))
    parser.add_argument("--srresnet-mri", type=Path, default=Path("models/srresnet_mri_2d.pt"))
    parser.add_argument("--srgan-mri", type=Path, default=None, help="Stage II 2D SRGAN-MRI inference checkpoint")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.h5_path.is_file():
        parser.error("Prepare IXI first with python -m training.mri_sr.prepare_ixi --data-root data/IXI")
    ds = MRIEvalDataset(args.h5_path, split=args.split, degradation=args.degradation)
    ds_kspace = MRIEvalDataset(args.h5_path, split=args.split, degradation="kspace")
    metric_engine = MRIComputeMetrics(device, include_lpips=True, include_fsim=True)

    predictors: list[tuple[str, str, MRIEvalDataset, object, dict]] = [
        ("bicubic", "Bicubic x4", ds, lambda lr_b: (bicubic_x4_batch(lr_b), None), {"degradation": args.degradation}),
        ("kspace_zf", "k-Space Zero-Fill (1/4)", ds_kspace, lambda lr_b: (kspace_zerofill_x4_batch(lr_b), None), {"degradation": "kspace"}),
    ]

    if args.srresnet_div2k is not None:
        m_div_res = _load_div2k_frozen(args.srresnet_div2k, device)
        predictors.append(
            (
                "srresnet_div2k",
                "SRResNet-DIV2K (Zero-Shot)",
                ds,
                lambda lr_b, m=m_div_res: infer_float_batch(m, lr_b, scale=4, use_bf16=False),
                {"checkpoint": str(args.srresnet_div2k), "degradation": args.degradation},
            )
        )

    if args.srgan_div2k is not None:
        m_div_gan = _load_div2k_frozen(args.srgan_div2k, device)
        predictors.append(
            (
                "srgan_div2k",
                "SRGAN-DIV2K (Zero-Shot)",
                ds,
                lambda lr_b, m=m_div_gan: infer_float_batch(m, lr_b, scale=4, use_bf16=False),
                {"checkpoint": str(args.srgan_div2k), "degradation": args.degradation},
            )
        )

    if args.srresnet_mri is not None:
        m_mri_res, ck_res = _load_mri_model(args.srresnet_mri, "mri_msrresnet_ixi_t1_v1_inference", device)
        if ck_res["config"]["degradation"] != args.degradation:
            parser.error("MRI checkpoint degradation must match --degradation")
        predictors.append(
            (
                "srresnet_mri_2d",
                "SRResNet-MRI (2D)",
                ds,
                lambda lr_b, m=m_mri_res: infer_float_batch(m, lr_b, scale=4, use_bf16=True),
                {"checkpoint": str(args.srresnet_mri), "step": ck_res.get("step"), "degradation": args.degradation},
            )
        )

    if args.srgan_mri is not None:
        m_mri_gan, ck_gan = _load_mri_model(args.srgan_mri, "mri_srgan2d_ixi_t1_v1_inference", device)
        if ck_gan["config"]["degradation"] != args.degradation:
            parser.error("MRI checkpoint degradation must match --degradation")
        predictors.append(
            (
                "srgan_mri_2d",
                "SRGAN-MRI (2D)",
                ds,
                lambda lr_b, m=m_mri_gan: infer_float_batch(m, lr_b, scale=4, use_bf16=True),
                {"checkpoint": str(args.srgan_mri), "step": ck_gan.get("step"), "degradation": args.degradation},
            )
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_methods: dict[str, dict] = {}
    site_rows: list[dict] = []
    per_subject_by_method: dict[str, list[dict]] = {}

    for key, label, eval_ds, fn, meta in predictors:
        t0 = time.perf_counter()
        res = evaluate_predictor_on_dataset(eval_ds, fn, metric_engine, batch_size=args.batch_size, log_prefix=key)
        dt = time.perf_counter() - t0
        per_subject_by_method[key] = res["per_subject"]
        _write_csv(args.out_dir / f"per_slice_{key}.csv", res["per_slice"])
        _write_csv(args.out_dir / f"per_subject_{key}.csv", res["per_subject"])
        for site, sstats in res["by_site"].items():
            site_rows.append({"method": key, "site": site, **sstats})

        cis = bootstrap_subject_ci(res["per_subject"])
        summary_methods[key] = {
            "label": label,
            "meta": meta,
            "seconds": round(dt, 2),
            "n_subjects": res["n_subjects"],
            "n_slices": res["n_slices"],
            "subject_macro": res["subject_macro"],
            "subject_std": res["subject_std"],
            "slice_macro": res["slice_macro"],
            "ci95": cis,
            "by_site": res["by_site"],
        }
        sm = res["subject_macro"]
        print(
            f"[eval:{key}] PSNR_roi={sm['PSNR_roi']:.3f} PSNR_full={sm['PSNR_full']:.3f} "
            f"SSIM_roi={sm['SSIM_roi']:.4f} DISTS={sm['DISTS']:.4f} HFEN={sm['HFEN_full']:.4f} "
            f"FSIM={sm['FSIM']:.4f} LPIPS={sm['LPIPS']:.4f} ({dt:.1f}s)",
            flush=True,
        )

    _write_csv(args.out_dir / "site_summary.csv", site_rows)

    paired: dict[str, dict] = {}
    for ref_key in ("bicubic", "kspace_zf", "srresnet_div2k"):
        if ref_key not in per_subject_by_method:
            continue
        paired[f"vs_{ref_key}"] = {
            m_key: paired_subject_delta(per_subject_by_method[m_key], per_subject_by_method[ref_key])
            for m_key in per_subject_by_method
            if m_key != ref_key
        }

    summary = {
        "split": args.split,
        "degradation": args.degradation,
        "h5_path": str(args.h5_path),
        "methods": summary_methods,
        "paired_subject_deltas": paired,
    }
    save_json(args.out_dir / "summary.json", summary)

    render_comparison_strip(
        ds,
        [(label, fn) for key, label, _, fn, _ in predictors if key != "kspace_zf"],
        args.out_dir / "mri_test_comparison.png",
        device,
    )
    print(f"[eval] Saved summary and visual strip to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
