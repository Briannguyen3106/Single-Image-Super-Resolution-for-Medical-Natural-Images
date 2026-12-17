"""Generate readable multi-patient IXI T1 MRI comparison figures with quantitative crop metrics.

Produces two publication-grade figures for the final report:
1. outputs/evaluation/mri/figures/mri_ixi_comparison.png
   - Unseen HH 3T patient: zoomed cortical ROI across all 5 comparators + Ground Truth,
     paired with absolute error maps and exact crop PSNR / MAE metrics.
2. outputs/evaluation/mri/figures/mri_ixi_sites_zoom.png
   - Cross-scanner qualitative comparison across 3 unseen test patients (one per hospital:
     Guy's 1.5T, HH 3T, IOP 1.5T) with full-slice context + zoomed cortical ROI and exact
     crop PSNR / MAE printed on each panel.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch

from local_sr.model_arch import MSRResNet
from training.mri_sr.checkpoint import load_safe_checkpoint
from training.mri_sr.dataset import MRIEvalDataset
from training.mri_sr.metrics import bicubic_x4_batch, infer_float_batch
from training.mri_sr.models import MSRResNet25D

H5_PATH = ROOT / "data/IXI/prepared/ixi_t1_x4.h5"
FIG_DIR = ROOT / "outputs/evaluation/mri/figures"


def load_div2k_frozen(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m = MSRResNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=16, upscale=4)
    m.load_state_dict(ckpt["model"], strict=True)
    return m.to(device).eval().requires_grad_(False)


def load_mri_model(ckpt_path: Path, expected_kind: str, device: torch.device) -> torch.nn.Module:
    ckpt = load_safe_checkpoint(ckpt_path, expected_kind=expected_kind)
    cfg = ckpt.get("config", {})
    m = MSRResNet25D(
        num_in_ch=int(cfg.get("in_ch", 3)),
        num_out_ch=int(cfg.get("out_ch", 1)),
        num_feat=int(cfg.get("features", 64)),
        num_block=int(cfg.get("blocks", 16)),
        upscale=int(cfg.get("scale", 4)),
    )
    m.load_state_dict(ckpt["model"], strict=True)
    return m.to(device).eval().requires_grad_(False)


def crop_psnr(sr: np.ndarray, hr: np.ndarray) -> float:
    mse = float(np.mean((sr.astype(np.float64) - hr.astype(np.float64)) ** 2))
    return 99.0 if mse < 1e-12 else float(10.0 * np.log10(1.0 / mse))


def pick_cortical_box(hr: np.ndarray, box_size: int = 84) -> tuple[int, int, int, int]:
    """Select a rich anatomical brain-interior zoom box via gradient energy inside foreground."""
    H, W = hr.shape
    gx = np.abs(np.diff(hr, axis=1, prepend=hr[:, :1]))
    gy = np.abs(np.diff(hr, axis=0, prepend=hr[:1, :]))
    grad = gx + gy
    fg = (hr > 0.08).astype(np.float32)

    best_score = -1.0
    best_yx = (H // 2 - box_size // 2, W // 2 - box_size // 2)
    step = 8
    y_min, y_max = max(12, H // 5), min(H - box_size - 12, int(H * 0.78) - box_size)
    x_min, x_max = max(12, W // 5), min(W - box_size - 12, int(W * 0.78) - box_size)
    for y in range(y_min, max(y_min + 1, y_max), step):
        for x in range(x_min, max(x_min + 1, x_max), step):
            fg_frac = float(fg[y : y + box_size, x : x + box_size].mean())
            if fg_frac < 0.85:
                continue
            score = float(grad[y : y + box_size, x : x + box_size].mean())
            if score > best_score:
                best_score = score
                best_yx = (y, x)
    y0, x0 = best_yx
    return y0, y0 + box_size, x0, x0 + box_size


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = MRIEvalDataset(H5_PATH, split="test", degradation="bicubic")

    m_div_res = load_div2k_frozen(ROOT / "models/srresnet_best995k.pt", device)
    m_div_gan = load_div2k_frozen(ROOT / "models/srgan_best145k.pt", device)
    m_mri_res = load_mri_model(ROOT / "models/srresnet_mri_25d.pt", "mri_msrresnet25d_ixi_t1_v1_inference", device)
    m_mri_gan = load_mri_model(ROOT / "models/srgan_mri_25d.pt", "mri_srgan25d_ixi_t1_v1_inference", device)

    def predict_all(idx: int) -> dict[str, np.ndarray]:
        s = ds[idx]
        hr = s["hr"][0].numpy()
        lr = s["lr"].unsqueeze(0).to(device)

        with torch.no_grad():
            bi = bicubic_x4_batch(lr[:, 1:2]).clamp(0, 1)[0, 0].cpu().numpy()
            # Zero-shot DIV2K models take single-slice repeated 3-ch bicubic LR
            lr_rep = lr[:, 1:2].repeat(1, 3, 1, 1)
            div_res = infer_float_batch(m_div_res, lr_rep, scale=4, use_bf16=False)[0][0, 0].cpu().numpy()
            div_gan = infer_float_batch(m_div_gan, lr_rep, scale=4, use_bf16=False)[0][0, 0].cpu().numpy()
            mri_res = infer_float_batch(m_mri_res, lr, scale=4, use_bf16=True)[0][0, 0].cpu().numpy()
            mri_gan = infer_float_batch(m_mri_gan, lr, scale=4, use_bf16=True)[0][0, 0].cpu().numpy()

        def upright(arr: np.ndarray) -> np.ndarray:
            # Rotate sagittal IXI slice 90 deg CCW so superior (crown) is at top
            return np.rot90(arr, k=1).copy()

        return {
            "sid": s["subject_id"],
            "site": s["site"],
            "z": int(ds.items[idx][2]),
            "hr": upright(hr),
            "bicubic": upright(bi),
            "srresnet_div2k": upright(div_res),
            "srgan_div2k": upright(div_gan),
            "srresnet_mri": upright(mri_res),
            "srgan_mri": upright(mri_gan),
        }

    # Pick one clean mid-slice representative subject per site (Guys, HH, IOP)
    by_site: dict[str, list[int]] = {}
    for idx, (sid, site, z, n_slices, _) in enumerate(ds.items):
        if z == n_slices // 2:
            by_site.setdefault(site, []).append(idx)

    chosen = {site: by_site[site][len(by_site[site]) // 2] for site in ("Guys", "HH", "IOP")}
    preds = {site: predict_all(idx) for site, idx in chosen.items()}

    report_stats: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # Figure 1: Detailed single-patient (HH 3T) zoomed ROI + 5x error map
    # ------------------------------------------------------------------
    p_hh = preds["HH"]
    hr = p_hh["hr"]
    y0, y1, x0, x1 = pick_cortical_box(hr, box_size=84)
    hr_c = hr[y0:y1, x0:x1]

    cols_fig1 = [
        ("hr", "Ground Truth\n(IXI T1 HR)"),
        ("bicubic", "Bicubic x4"),
        ("srresnet_div2k", "SRResNet-DIV2K\n(Zero-Shot)"),
        ("srgan_div2k", "SRGAN-DIV2K\n(Zero-Shot)"),
        ("srresnet_mri", "SRResNet-MRI\n(2.5D, 60k)"),
        ("srgan_mri", "SRGAN-MRI\n(2.5D, 20k)"),
    ]

    fig, axes = plt.subplots(2, 6, figsize=(16.5, 6.2), gridspec_kw={"wspace": 0.08, "hspace": 0.22})
    err_im = None
    hh_metrics = {}
    for c, (key, title) in enumerate(cols_fig1):
        ax_top = axes[0, c]
        ax_bot = axes[1, c]
        img = p_hh[key]
        crop = img[y0:y1, x0:x1]

        ax_top.imshow(crop, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
        ax_top.set_xticks([])
        ax_top.set_yticks([])

        if key == "hr":
            ax_top.set_title(title, fontsize=11.5, fontweight="bold", pad=6)
            # Bottom-left: Full slice context with red zoom box
            ax_bot.imshow(hr, cmap="gray", vmin=0.0, vmax=1.0)
            rect = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=2.0, edgecolor="#ff3333", facecolor="none")
            ax_bot.add_patch(rect)
            ax_bot.set_title(f"Full Slice ({p_hh['sid']}, z={p_hh['z']})", fontsize=10.5, pad=5)
            ax_bot.set_xticks([])
            ax_bot.set_yticks([])
        else:
            psnr_c = crop_psnr(crop, hr_c)
            mae_c = float(np.mean(np.abs(crop - hr_c)))
            hh_metrics[key] = {"crop_psnr": round(psnr_c, 2), "crop_mae": round(mae_c, 4)}
            ax_top.set_title(title, fontsize=11.5, fontweight="bold", pad=6)
            ax_top.text(
                0.03, 0.96, f"{psnr_c:.2f} dB",
                transform=ax_top.transAxes, va="top", ha="left",
                fontsize=10.5, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="black", alpha=0.72, edgecolor="none"),
            )
            err = np.abs(crop - hr_c)
            err_im = ax_bot.imshow(err, cmap="inferno", vmin=0.0, vmax=0.20, interpolation="nearest")
            ax_bot.set_title(f"MAE = {mae_c:.4f}", fontsize=10.5, pad=5)
            ax_bot.set_xticks([])
            ax_bot.set_yticks([])

    cbar_ax = fig.add_axes([0.925, 0.11, 0.012, 0.35])
    cbar = fig.colorbar(err_im, cax=cbar_ax)
    cbar.set_label("Absolute error |SR − HR|", fontsize=10)
    cbar.set_ticks([0.0, 0.10, 0.20])
    cbar.set_ticklabels(["0.00", "0.10", "0.20+"])

    fig.subplots_adjust(left=0.015, right=0.915, top=0.86, bottom=0.04)
    fig.suptitle(
        f"Held-Out IXI T1 Subject {p_hh['sid']} (HH 3T, Slice {p_hh['z']}): 84x84 Crops and Absolute Error Maps",
        fontsize=13.5, fontweight="bold", y=0.97,
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out1 = FIG_DIR / "mri_ixi_comparison.png"
    fig.savefig(out1, dpi=220)
    plt.close(fig)
    report_stats["fig1_hh_3t"] = {"subject": p_hh["sid"], "site": "HH", "z": p_hh["z"], "box": [y0, y1, x0, x1], "metrics": hh_metrics}

    # ------------------------------------------------------------------
    # Figure 2: Cross-scanner 3-site comparison (Guys 1.5T, HH 3T, IOP 1.5T)
    # ------------------------------------------------------------------
    site_order = [
        ("Guys", "Guy's 1.5T"),
        ("HH", "HH 3T"),
        ("IOP", "IOP 1.5T"),
    ]
    cols_fig2 = [
        ("full", "Full Slice\n(+ Zoom Box)"),
        ("bicubic", "Bicubic x4"),
        ("srresnet_div2k", "SRResNet-DIV2K\n(Zero-Shot)"),
        ("srresnet_mri", "SRResNet-MRI\n(2.5D, 60k)"),
        ("srgan_mri", "SRGAN-MRI\n(2.5D, 20k)"),
        ("hr", "Ground Truth\n(IXI T1 HR)"),
    ]

    fig2, axes2 = plt.subplots(3, 6, figsize=(16.5, 8.8), gridspec_kw={"wspace": 0.07, "hspace": 0.14})
    report_stats["fig2_three_sites"] = {}
    for r, (site_key, site_label) in enumerate(site_order):
        p = preds[site_key]
        hr_s = p["hr"]
        by0, by1, bx0, bx1 = pick_cortical_box(hr_s, box_size=84)
        hr_sc = hr_s[by0:by1, bx0:bx1]
        site_metrics = {}
        for c, (key, title) in enumerate(cols_fig2):
            ax = axes2[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=11.5, fontweight="bold", pad=7)
            if key == "full":
                ax.imshow(hr_s, cmap="gray", vmin=0.0, vmax=1.0)
                rect = patches.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, linewidth=2.0, edgecolor="#ff3333", facecolor="none")
                ax.add_patch(rect)
                ax.set_ylabel(f"{site_label}\n{p['sid']} (z={p['z']})", fontsize=11.0, fontweight="bold", labelpad=6)
            elif key == "hr":
                ax.imshow(hr_sc, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
            else:
                crop_s = p[key][by0:by1, bx0:bx1]
                psnr_s = crop_psnr(crop_s, hr_sc)
                mae_s = float(np.mean(np.abs(crop_s - hr_sc)))
                site_metrics[key] = {"crop_psnr": round(psnr_s, 2), "crop_mae": round(mae_s, 4)}
                ax.imshow(crop_s, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
                ax.text(
                    0.03, 0.96, f"{psnr_s:.2f} dB\nMAE {mae_s * 100:.2f}e-2",
                    transform=ax.transAxes, va="top", ha="left",
                    fontsize=9.5, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="black", alpha=0.72, edgecolor="none"),
                )
        report_stats["fig2_three_sites"][site_key] = {
            "subject": p["sid"], "z": p["z"], "box": [by0, by1, bx0, bx1], "metrics": site_metrics,
        }

    fig2.subplots_adjust(left=0.065, right=0.99, top=0.90, bottom=0.02)
    fig2.suptitle(
        "IXI T1 Reconstruction on Held-Out Subjects from Three Study Sites (84x84 Crops)",
        fontsize=13.5, fontweight="bold", y=0.975,
    )
    out2 = FIG_DIR / "mri_ixi_sites_zoom.png"
    fig2.savefig(out2, dpi=220)
    plt.close(fig2)

    print(json.dumps(report_stats, indent=2))
    print(f"Saved: {out1} and {out2}")


if __name__ == "__main__":
    main()
