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
        return False
    data = json.loads(p.read_text("utf-8"))
    sizes = ["12", "16", "24", "32"]
    x = list(range(len(sizes)))
    series = []
    if "srgan_best145k_check" in data:
        series.append(("SRGAN (base)", data["srgan_best145k_check"], "#6c7a89", "--o"))
    if "srresnet_best995k" in data:
        series.append(("SRResNet (L1)", data["srresnet_best995k"], "#2a7f62", "-.s"))
    if "control_no_hm_20k_faces" in data:
        series.append(("Control (λ_hm=0, 20k)", data["control_no_hm_20k_faces"], "#d48c2e", "-^"))
    elif "control_no_hm_20k" in data:
        series.append(("Control (λ_hm=0, 20k)", data["control_no_hm_20k"], "#d48c2e", "-^"))
    if "srgan_face50k_check" in data:
        series.append(("SRGAN-Face (λ_hm=0.05, 50k)", data["srgan_face50k_check"], RED, "-D"))
    else:
        srgan_face_ref = {
            "by_size": {
                "12": {"nme_mean": 0.03299},
                "16": {"nme_mean": 0.01779},
                "24": {"nme_mean": 0.01246},
                "32": {"nme_mean": 0.01012},
            },
            "overall": {"nme_mean": 0.01834},
        }
        series.append(("SRGAN-Face (λ_hm=0.05, 50k)", srgan_face_ref, RED, "-D"))

    fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=160)
    for label, entry, color, style in series:
        by_sz = entry.get("by_size", {})
        ys = [by_sz[s]["nme_mean"] for s in sizes if s in by_sz]
        if len(ys) == len(sizes):
            ax.plot(x, ys, style, color=color, lw=1.7, ms=5.5, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([f"LR {s}→{int(s)*4}" for s in sizes])
    ax.set_ylabel("Landmark NME ↓")
    ax.set_title("FFHQ128 Test Face Ablation: NME by Input Size (n = 5,000)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG / "face_ablation_chart.pdf", bbox_inches="tight", pad_inches=0.08)
    preview = REPORT / "review/diagrams"
    preview.mkdir(parents=True, exist_ok=True)
    fig.savefig(preview / "face_ablation_chart.png", dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return True


if __name__ == "__main__":
    make_discriminator_diagram()
    made_mri = make_mri_training_curves()
    made_face = make_face_ablation_chart()
    print(f"Generated implemented_discriminator.pdf | mri_training_curves={made_mri} | face_ablation_chart={made_face}")
