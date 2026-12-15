"""Generate additional figures for the report:
1. implemented_discriminator.pdf (BasicSR VGGStyleDiscriminator128 + MRI UNetDiscriminatorSN)
2. mri_training_curves.pdf (when MRI training histories exist)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent.parent
FIG = REPORT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
BLUE, RED, GRAY, SAND, TEAL = "#224461", "#a71930", "#eef2f5", "#f8f2e5", "#e6f2ef"


def _box(ax, x, y, w, h, text, color=GRAY, ec=BLUE, size=8.5):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", facecolor=color, edgecolor=ec, linewidth=1.0
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color="#172c3d", linespacing=1.35)


def _arrow(ax, p0, p1, color=BLUE):
    ax.annotate("", xy=p1, xytext=p0, arrowprops={"arrowstyle": "->", "color": color, "lw": 1.15, "shrinkA": 2, "shrinkB": 2})


def make_discriminator_diagram() -> None:
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.95)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    # Top row: Natural-image BasicSR VGGStyleDiscriminator128
    ax.text(0.01, 0.94, "(a) Natural-Image SRGAN Discriminator: BasicSR VGGStyleDiscriminator128 (14.50M params, 4.45 GFLOPs)",
            fontsize=9.5, fontweight="bold", color=BLUE)
    top_nodes = [
        (0.01, 0.145, "Input Crop\n$3\\times128\\times128$"),
        (0.18, 0.175, "5 Conv Pairs (BN+LReLU)\n$3\\times3$ s1 + $4\\times4$ s2\n64→128→256→512→512"),
        (0.38, 0.145, "Spatial Map\n$512\\times4\\times4$\nFlatten (8192)"),
        (0.55, 0.155, "FC 100 + LReLU\n→ FC 1\n(Global Classifier)"),
        (0.73, 0.25, "Scalar Raw Logit\nBCEWithLogitsLoss\n(Not PatchGAN)", SAND),
    ]
    for idx, item in enumerate(top_nodes):
        x, w, label = item[0], item[1], item[2]
        col = item[3] if len(item) > 3 else GRAY
        _box(ax, x, 0.62, w, 0.26, label, color=col, size=8.2)
        if idx > 0:
            prev_x, prev_w = top_nodes[idx - 1][0], top_nodes[idx - 1][1]
            _arrow(ax, (prev_x + prev_w, 0.75), (x, 0.75))

    # Bottom row: MRI Track UNetDiscriminatorSN
    ax.text(0.01, 0.515, "(b) Medical MRI SRGAN Discriminator: Real-ESRGAN UNetDiscriminatorSN (4.38M params, 12.92 GFLOPs)",
            fontsize=9.5, fontweight="bold", color=RED)
    bot_nodes = [
        (0.01, 0.145, "MRI Slice Crop\n$1\\times128\\times128$"),
        (0.18, 0.19, "Encoder (SN+LReLU)\nConv $3\\times3$ (64) +\n3$\\times$ Strided $4\\times4$"),
        (0.395, 0.195, "Decoder + Skip Adds\n3$\\times$ Bilinear $\\times2$ + SN\n(512→256→128→64)"),
        (0.615, 0.155, "2$\\times$ SN Conv $3\\times3$\n+ Conv $3\\times3$ (1)\n(Pixel-Level Map)"),
        (0.795, 0.19, "Dense Logit Map\n$1\\times128\\times128$\nGlobal+Local BCE", TEAL),
    ]
    for idx, item in enumerate(bot_nodes):
        x, w, label = item[0], item[1], item[2]
        col = item[3] if len(item) > 3 else GRAY
        _box(ax, x, 0.10, w, 0.27, label, color=col, ec=RED, size=8.0)
        if idx > 0:
            prev_x, prev_w = bot_nodes[idx - 1][0], bot_nodes[idx - 1][1]
            _arrow(ax, (prev_x + prev_w, 0.235), (x, 0.235), color=RED)

    # Skip connection arc over Encoder -> Decoder
    ax.annotate(
        "",
        xy=(0.492, 0.378),
        xytext=(0.275, 0.378),
        arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.1, "connectionstyle": "arc3,rad=-0.16"},
    )
    ax.text(0.384, 0.448, "U-Net Skip Connections ($x_0, x_1, x_2$)", ha="center", fontsize=8.0, color=RED)

    fig.savefig(FIG / "implemented_discriminator.pdf", bbox_inches="tight", pad_inches=0.08)
    preview = REPORT / "review/diagrams"
    preview.mkdir(parents=True, exist_ok=True)
    fig.savefig(preview / "implemented_discriminator.png", dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text("utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def make_mri_training_curves() -> bool:
    res_hist_p = ROOT / "outputs/runs/srresnet_mri/bicubic_v1/history.json"
    gan_hist_p = ROOT / "outputs/runs/srgan_mri/bicubic_v1/history.json"
    if not (res_hist_p.is_file() and gan_hist_p.is_file()):
        return False
    res_h = json.loads(res_hist_p.read_text("utf-8"))
    gan_h = json.loads(gan_hist_p.read_text("utf-8"))
    res_loss = _read_jsonl(ROOT / "outputs/runs/srresnet_mri/bicubic_v1/train_losses.jsonl")
    gan_loss = _read_jsonl(ROOT / "outputs/runs/srgan_mri/bicubic_v1/train_losses.jsonl")

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 5.8), dpi=160)
    # Row 0: Stage 1 SRResNet-MRI
    s1_steps = [r["step"] / 1000.0 for r in res_h]
    axes[0, 0].plot(s1_steps, [r["subject_macro"]["PSNR_roi"] for r in res_h], "-o", ms=3.5, color=BLUE, label="Brain-ROI PSNR")
    axes[0, 0].plot(s1_steps, [r["subject_macro"]["PSNR_full"] for r in res_h], "--", color="#5b8db8", label="Full-FOV PSNR")
    axes[0, 0].set_title("Stage 1 (SRResNet-MRI): Val PSNR")
    axes[0, 0].set_xlabel("Updates (k)")
    axes[0, 0].set_ylabel("PSNR (dB) ↑")
    axes[0, 0].legend(frameon=False, fontsize=7.5)
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].plot(s1_steps, [r["subject_macro"]["DISTS"] for r in res_h], "-o", ms=3.5, color=RED, label="DISTS ↓")
    axes[0, 1].plot(s1_steps, [r["subject_macro"]["HFEN_full"] for r in res_h], "-s", ms=3.0, color="#2a7f62", label="HFEN ↓")
    axes[0, 1].set_title("Stage 1 (SRResNet-MRI): DISTS & HFEN")
    axes[0, 1].set_xlabel("Updates (k)")
    axes[0, 1].legend(frameon=False, fontsize=7.5)
    axes[0, 1].grid(alpha=0.25)

    if res_loss:
        axes[0, 2].plot([r["step"] / 1000.0 for r in res_loss], [r["loss"] for r in res_loss], color=BLUE, lw=1.1, label="Total Rec Loss")
        axes[0, 2].set_title("Stage 1: Training Loss")
        axes[0, 2].set_xlabel("Updates (k)")
        axes[0, 2].legend(frameon=False, fontsize=7.5)
        axes[0, 2].grid(alpha=0.25)
    else:
        axes[0, 2].plot(s1_steps, [r["subject_macro"]["SSIM_roi"] for r in res_h], "-o", ms=3.5, color="#7a5195", label="Brain-ROI SSIM ↑")
        axes[0, 2].set_title("Stage 1: Brain-ROI SSIM")
        axes[0, 2].set_xlabel("Updates (k)")
        axes[0, 2].legend(frameon=False, fontsize=7.5)
        axes[0, 2].grid(alpha=0.25)

    # Row 1: Stage 2 SRGAN-MRI
    s2_steps = [r["step"] / 1000.0 for r in gan_h]
    axes[1, 0].plot(s2_steps, [r["subject_macro"]["PSNR_roi"] for r in gan_h], "-o", ms=3.5, color=BLUE, label="Brain-ROI PSNR")
    axes[1, 0].plot(s2_steps, [r["subject_macro"]["SSIM_roi"] * 30.0 for r in gan_h], "--", color="#7a5195", label="Brain-ROI SSIM × 30")
    axes[1, 0].set_title("Stage 2 (SRGAN-MRI): Val Fidelity")
    axes[1, 0].set_xlabel("Updates (k)")
    axes[1, 0].legend(frameon=False, fontsize=7.5)
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].plot(s2_steps, [r["subject_macro"]["DISTS"] for r in gan_h], "-o", ms=3.5, color=RED, label="DISTS ↓ (Selection)")
    axes[1, 1].plot(s2_steps, [r["subject_macro"]["LPIPS"] for r in gan_h], "-^", ms=3.0, color="#d48c2e", label="LPIPS ↓")
    axes[1, 1].set_title("Stage 2 (SRGAN-MRI): Perceptual")
    axes[1, 1].set_xlabel("Updates (k)")
    axes[1, 1].legend(frameon=False, fontsize=7.5)
    axes[1, 1].grid(alpha=0.25)

    if gan_loss:
        g_steps = [r["step"] / 1000.0 for r in gan_loss]
        d_tot = [0.5 * (r.get("d_real", 0.0) + r.get("d_fake", 0.0)) for r in gan_loss]
        axes[1, 2].plot(g_steps, d_tot, color=RED, lw=1.1, alpha=0.9, label="D-loss 0.5(r+f)")
        axes[1, 2].plot(g_steps, [r.get("gan", 0.0) for r in gan_loss], color=BLUE, lw=1.0, alpha=0.85, label="G adv loss")
        axes[1, 2].plot(g_steps, [r.get("perc", 0.0) for r in gan_loss], color="#2a7f62", lw=1.0, alpha=0.85, label="ShallowVGG perc")
        axes[1, 2].set_title("Stage 2: G & D Training Losses")
        axes[1, 2].set_xlabel("Updates (k)")
        axes[1, 2].legend(frameon=False, fontsize=7.2)
        axes[1, 2].grid(alpha=0.25)
    else:
        axes[1, 2].plot(s2_steps, [r["subject_macro"]["HFEN_full"] for r in gan_h], "-s", ms=3.5, color="#2a7f62", label="HFEN ↓")
        axes[1, 2].set_title("Stage 2: HFEN")
        axes[1, 2].set_xlabel("Updates (k)")
        axes[1, 2].legend(frameon=False, fontsize=7.5)
        axes[1, 2].grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIG / "mri_training_curves.pdf", bbox_inches="tight", pad_inches=0.08)
    preview = REPORT / "review/diagrams"
    preview.mkdir(parents=True, exist_ok=True)
    fig.savefig(preview / "mri_training_curves.png", dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return True


def make_face_ablation_chart() -> bool:
    p = ROOT / "outputs/evaluation/face_ablation/summary.json"
    if not p.is_file():
        p = ROOT / "submission/results/face_ablation/summary.json"
    if not p.is_file():
        return False
    data = json.loads(p.read_text("utf-8"))
    sizes = ["12", "16", "24", "32"]
    x = list(range(len(sizes)))
    series = []
    if "srgan_best145k_check" in data:
        series.append(("SRGAN (145k, base)", data["srgan_best145k_check"], "#6c7a89", "--o"))
    if "srresnet_best995k" in data:
        series.append(("SRResNet (995k, DIV2K L1)", data["srresnet_best995k"], "#2a7f62", "-.s"))
    if "control_no_hm_20k_faces" in data:
        series.append(("Control (λ_hm=0, 20k)", data["control_no_hm_20k_faces"], "#d48c2e", "-^"))
    if "srgan_face50k_check" in data:
        series.append(("SRGAN-Face (λ_hm=0.05, 50k)", data["srgan_face50k_check"], RED, "-D"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6), dpi=160)
    for label, entry, color, style in series:
        by_sz = entry.get("by_lr_size", {})
        ys = [by_sz[s]["face_nme"] for s in sizes if s in by_sz]
        if len(ys) == len(sizes):
            ax1.plot(x, ys, style, color=color, lw=1.7, ms=5.5, label=label)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"LR {s}→{int(s)*4}" for s in sizes])
    ax1.set_ylabel("Landmark NME ↓")
    ax1.set_title("(a) NME by Input Resolution (n = 5,000)")
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False, fontsize=7.5)

    # Right panel: Face NME vs Face LPIPS Pareto scatter
    offsets = {
        "SRGAN": (0.003, 0.0005),
        "SRResNet": (-0.017, 0.0012),
        "Control": (-0.026, 0.0002),
        "SRGAN-Face": (0.0035, -0.0008),
    }
    for label, entry, color, style in series:
        ov = entry["overall"]
        marker = style[-1]
        short = label.split(" (")[0]
        dx, dy = offsets.get(short, (0.002, 0.0008))
        ax2.scatter([ov["LPIPS"]], [ov["face_nme"]], color=color, marker=marker, s=64, label=label, zorder=4)
        ax2.annotate(short, (ov["LPIPS"], ov["face_nme"]),
                     xytext=(ov["LPIPS"] + dx, ov["face_nme"] + dy), fontsize=8.0, color=color, fontweight="bold")
    ax2.set_xlabel("Face LPIPS ↓ (Perceptual Distance)")
    ax2.set_ylabel("Overall Face NME ↓")
    ax2.set_title("(b) Face Structure vs. Perceptual Trade-Off")
    ax2.set_xlim(0.06, 0.162)
    ax2.set_ylim(0.015, 0.033)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIG / "face_ablation_chart.pdf", bbox_inches="tight", pad_inches=0.08)
    preview = REPORT / "review/diagrams"
    preview.mkdir(parents=True, exist_ok=True)
    fig.savefig(preview / "face_ablation_chart.png", dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return True


def make_face_landmark_overlay() -> bool:
    """Render 98-point WFLW landmark overlays (GT green vs Pred red) on held-out FFHQ test faces."""
    ffhq_root = ROOT / "data/face_ablation/FFHQ128"
    fan98_path = ROOT / "outputs/pretrained/face_sr/fan98.pth"
    ctrl_ckpt = ROOT / "outputs/evaluation/face_ablation/control_no_hm_20k.pt"
    if not (ffhq_root.is_dir() and fan98_path.is_file() and ctrl_ckpt.is_file()):
        return False

    import sys
    for p in (str(ROOT), str(ROOT / "training/face_sr")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import numpy as np
    import torch
    from local_sr.model_arch import MSRResNet
    from face_data import face_pair
    from face_models import IndependentLandmarks, heatmap_points, point_errors

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluator = IndependentLandmarks(fan98_path).to(device).eval()

    def _load(path: Path):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        m = MSRResNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=16, upscale=4)
        m.load_state_dict(ckpt["model"], strict=True)
        return m.to(device).eval()

    models = [
        ("SRGAN (145k)", _load(ROOT / "models/srgan_best145k.pt")),
        ("SRResNet (995k)", _load(ROOT / "models/srresnet_best995k.pt")),
        ("Control (λ_hm=0)", _load(ctrl_ckpt)),
        ("SRGAN-Face (50k)", _load(ROOT / "models/srgan_face50k.pt")),
    ]
    cases = [
        (65000, 12, "FFHQ 65000 (LR 12→48)"),
        (65003, 16, "FFHQ 65003 (LR 16→64)"),
    ]
    # Locate exact PNG files
    face_paths = {}
    for cid, _, _ in cases:
        matches = list(ffhq_root.rglob(f"{cid:05d}.png"))
        if not matches:
            return False
        face_paths[cid] = matches[0]

    fig, axes = plt.subplots(len(cases), len(models) + 1, figsize=(11.5, 4.9), dpi=180)
    with torch.inference_mode():
        for row_idx, (cid, lr_sz, row_label) in enumerate(cases):
            low, high = face_pair(face_paths[cid], lr_sz)
            low_b = low.unsqueeze(0).to(device)
            high_b = high.unsqueeze(0).to(device)
            hr_pts, hr_conf = heatmap_points(evaluator(high_b))
            hr_np = high.permute(1, 2, 0).numpy().clip(0, 1)
            h_img, w_img = hr_np.shape[:2]
            # heatmap coords are in 64x64 space -> scale to image pixels
            scale_x = w_img / 64.0
            scale_y = h_img / 64.0
            gt_xy = hr_pts[0].cpu().numpy()

            # Col 0: HR Ground Truth with GT green landmarks
            ax0 = axes[row_idx, 0]
            ax0.imshow(hr_np, interpolation="nearest")
            ax0.scatter(gt_xy[:, 0] * scale_x, gt_xy[:, 1] * scale_y, s=7, c="#00e676", linewidths=0, alpha=0.9)
            ax0.set_title(f"HR Ground Truth\n{row_label}", fontsize=8.0, fontweight="bold")
            ax0.axis("off")

            for col_idx, (m_name, m) in enumerate(models, start=1):
                sr = m(low_b).float().clamp(0.0, 1.0)
                sr_pts, sr_conf = heatmap_points(evaluator(sr))
                err = point_errors(sr_pts, sr_conf, hr_pts, hr_conf)
                nme = float(err[0]["face_nme"])
                pred_xy = sr_pts[0].cpu().numpy()
                sr_np = sr[0].permute(1, 2, 0).cpu().numpy()

                ax = axes[row_idx, col_idx]
                ax.imshow(sr_np, interpolation="nearest")
                ax.scatter(gt_xy[:, 0] * scale_x, gt_xy[:, 1] * scale_y, s=6, c="#00e676", linewidths=0, alpha=0.75, label="HR GT")
                ax.scatter(pred_xy[:, 0] * scale_x, pred_xy[:, 1] * scale_y, s=6, c="#ff1744", linewidths=0, alpha=0.85, label="SR Pred")
                ax.set_title(f"{m_name}\nNME = {nme:.4f}", fontsize=8.0, fontweight="bold")
                ax.axis("off")

    fig.suptitle("98-Point WFLW Landmark Overlay on Held-Out FFHQ Test Faces (Green: HR GT · Red: SR Predicted)", fontsize=9.5, fontweight="bold", y=0.99)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.87, wspace=0.14, hspace=0.34)
    fig.savefig(FIG / "face_landmark_overlay.png", dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return True


if __name__ == "__main__":
    make_discriminator_diagram()
    made_mri = make_mri_training_curves()
    made_face = make_face_ablation_chart()
    made_lm = make_face_landmark_overlay()
    print(f"Generated implemented_discriminator.pdf | mri_training_curves={made_mri} | face_ablation_chart={made_face} | face_landmark_overlay={made_lm}")
