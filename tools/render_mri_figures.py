"""Generate the report and presentation figures from single-image IXI pairs."""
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

from PIL import Image
from local_sr.inference import SRRunner
from training.mri_sr.dataset import MRIEvalDataset
from training.mri_sr.evaluate_mri import _load_div2k_frozen, _load_mri_model
from training.mri_sr.metrics import bicubic_x4_batch, infer_float_batch

H5_PATH = ROOT / "data/IXI/prepared/ixi_t1_x4.h5"
FIG_DIR = ROOT / "submission/report/figures"


def render_report_assets():
    figures = ROOT / "submission/report/figures"
    history = json.loads((ROOT / "submission/results/mri/srresnet_2d/history.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
    for ax, metric in zip(axes, ["PSNR", "SSIM"]):
        ax.plot([r["step"] // 1000 for r in history],
                [r["subject_macro"][metric + "_roi"] for r in history], "o-", color="#16727A")
        ax.set(title="Validation FG-ROI " + metric, xlabel="Updates (thousands)")
        ax.grid(alpha=.2)
    fig.savefig(figures / "srresnet_2d_training_curves.png", dpi=200)
    plt.close(fig)

    gan_hist_path = ROOT / "submission/results/mri/srgan_2d/history.json"
    if gan_hist_path.is_file():
        gan_hist = json.loads(gan_hist_path.read_text())
        fig, axes = plt.subplots(2, 2, figsize=(8, 5.6), layout="constrained", sharex=True)
        panels = [
            ("PSNR_roi", "Validation FG-ROI PSNR (dB)", True),
            ("SSIM_roi", "Validation FG-ROI SSIM", False),
            ("DISTS", "Validation DISTS", False),
            ("LPIPS", "Validation LPIPS", False),
        ]
        for ax, (key, title, best_high) in zip(axes.flat, panels):
            xs = [r["step"] / 1000 for r in gan_hist]
            ys = [r["subject_macro"][key] for r in gan_hist]
            ax.plot(xs, ys, "o-", color="#16727A", ms=4)
            ax.axvline(15, color="#9a1b3c", ls="--", lw=1)
            best_idx = max(range(len(ys)), key=lambda i: ys[i]) if best_high else min(range(len(ys)), key=lambda i: ys[i])
            ax.plot(xs[best_idx], ys[best_idx], "o", ms=7, mfc="none", mec="#9a1b3c", mew=1.4)
            ax.set(title=title, xlabel="Stage II updates (thousands)")
            ax.grid(alpha=.2)
        fig.suptitle("SRGAN-MRI validation trajectory on 57 subjects; dashed line = selected 15k", fontsize=10)
        fig.savefig(figures / "mri_srgan_2d_training_curves.png", dpi=200)
        assets_slides = ROOT / "submission/slides/beamer_assets"
        assets_slides.mkdir(exist_ok=True)
        fig.savefig(assets_slides / "mri_srgan_history.png", dpi=180)
        plt.close(fig)

    assets = ROOT / "local_sr/static/assets"
    lr = Image.open(assets / "ixi_t1_sample_lr.png").convert("RGB")
    hr = Image.open(assets / "ixi_t1_sample_hr.png").convert("RGB")
    sr = SRRunner("cpu", method="srresnet_mri_2d").run(lr, lambda *_: None)
    gan = SRRunner("cpu", method="srgan_mri_2d").run(lr, lambda *_: None)
    assert sr.size == hr.size == (256, 256) and gan.size == (256, 256)
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 6.4), layout="constrained")
    for ax, img, title in zip(axes.flat, [lr, sr, gan, hr],
                              ["LR input", "SRResNet-MRI (default)", "SRGAN-MRI", "HR reference"]):
        ax.imshow(img, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(figures / "mri_application_demo.png", dpi=200)
    fig.savefig(ROOT / "submission/slides/beamer_assets/mri_application_demo.png", dpi=180)
    plt.close(fig)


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
    render_report_assets()
    device = torch.device("cpu")
    ds = MRIEvalDataset(H5_PATH, split="test", degradation="bicubic")

    m_div_res = _load_div2k_frozen(ROOT / "models/srresnet_best995k.pt", device)
    m_div_gan = _load_div2k_frozen(ROOT / "models/srgan_best145k.pt", device)
    m_mri_res, _ = _load_mri_model(ROOT / "models/srresnet_mri_2d.pt", "mri_msrresnet_ixi_t1_v1_inference", device)
    srgan_mri_path = ROOT / "models/srgan_mri_2d.pt"
    m_mri_gan = None
    mri_gan_step = None
    if srgan_mri_path.is_file():
        m_mri_gan, ck_gan = _load_mri_model(srgan_mri_path, "mri_srgan2d_ixi_t1_v1_inference", device)
        mri_gan_step = int(ck_gan["step"])
    gan_label = f"SRGAN-MRI\n({mri_gan_step // 1000}k)" if mri_gan_step and mri_gan_step % 1000 == 0 else f"SRGAN-MRI\n({mri_gan_step})"

    def predict_all(idx: int) -> dict[str, np.ndarray]:
        s = ds[idx]
        hr = s["hr"][0].numpy()
        lr = s["lr"].unsqueeze(0).to(device)

        with torch.no_grad():
            bi = bicubic_x4_batch(lr).clamp(0, 1)[0, 0].cpu().numpy()
            div_res = infer_float_batch(m_div_res, lr, scale=4, use_bf16=False)[0][0, 0].cpu().numpy()
            div_gan = infer_float_batch(m_div_gan, lr, scale=4, use_bf16=False)[0][0, 0].cpu().numpy()
            mri_res = infer_float_batch(m_mri_res, lr, scale=4, use_bf16=True)[0][0, 0].cpu().numpy()
            mri_gan = infer_float_batch(m_mri_gan, lr, scale=4, use_bf16=True)[0][0, 0].cpu().numpy() if m_mri_gan is not None else None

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
            **({"srgan_mri": upright(mri_gan)} if mri_gan is not None else {}),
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
    # Figure 1: Detailed single-patient (HH 3T) zoomed ROI + error maps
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
        ("srresnet_mri", "SRResNet-MRI\n(2D, 60k)"),
        *([("srgan_mri", gan_label)] if m_mri_gan is not None else []),
    ]

    fig, axes = plt.subplots(2, len(cols_fig1), figsize=(14.5, 6.2), gridspec_kw={"wspace": 0.08, "hspace": 0.22})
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
        ("srresnet_mri", "SRResNet-MRI\n(2D, 60k)"),
        *([("srgan_mri", gan_label)] if m_mri_gan is not None else []),
        ("hr", "Ground Truth\n(IXI T1 HR)"),
    ]

    fig2, axes2 = plt.subplots(3, len(cols_fig2), figsize=(14.5, 8.8), gridspec_kw={"wspace": 0.07, "hspace": 0.14})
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

    stats = ROOT / "submission/results/mri/crop_metrics.json"
    stats.write_text(json.dumps(report_stats, indent=2) + "\n")
    assets = ROOT / "submission/slides/beamer_assets"
    assets.mkdir(exist_ok=True)
    slide_keys = [("hr", "hr"), ("bicubic", "bicubic"), ("srresnet", "srresnet_mri")]
    if m_mri_gan is not None:
        slide_keys.append(("srgan", "srgan_mri"))
    for name, key in slide_keys:
        crop = p_hh[key][y0:y1, x0:x1]
        plt.imsave(assets / f"mri_crop_{name}.png", crop, cmap="gray", vmin=0, vmax=1)
        if key != "hr":
            plt.imsave(assets / f"mri_error_{name}.png", np.abs(crop - hr_c),
                       cmap="inferno", vmin=0, vmax=0.20)
    context, ax = plt.subplots(figsize=(3, 3))
    context.subplots_adjust(0, 0, 1, 1)
    ax.imshow(hr, cmap="gray", vmin=0, vmax=1)
    ax.add_patch(patches.Rectangle((x0, y0), 84, 84, fill=False, edgecolor="red", linewidth=2))
    ax.axis("off")
    context.savefig(assets / "mri_error_hr.png", dpi=160)
    plt.close(context)
    plt.imsave(assets / "mri_error_scale.png", np.linspace(1, 0, 256)[:, None], cmap="inferno")
    print(f"Saved: {out1} and {out2}")


if __name__ == "__main__":
    main()
