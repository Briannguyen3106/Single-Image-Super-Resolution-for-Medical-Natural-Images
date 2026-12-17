"""Generate additional figures for the report:
1. implemented_discriminator.pdf (BasicSR VGGStyleDiscriminator128 + MRI UNetDiscriminatorSN)
2. mri_stage2_fidelity.pdf (from the recorded validation history)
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
        (0.795, 0.19, "Dense Logit Map\n$1\\times128\\times128$\nDense BCE", TEAL),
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


def make_mri_stage2_fidelity() -> bool:
    history_path = ROOT / "submission/results/mri/srgan_history.json"
    if not history_path.is_file():
        return False
    history = json.loads(history_path.read_text("utf-8"))
    updates = [entry["step"] / 1000 for entry in history]

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(3.66, 2.84), layout="constrained")
    fig.suptitle("Stage II (SRGAN-MRI): Validation fidelity", fontsize=10.8)
    for axis, metric, label, color in zip(
        axes,
        ("PSNR_roi", "SSIM_roi"),
        ("FG-ROI PSNR (dB)", "FG-ROI SSIM"),
        (BLUE, "#7a5195"),
    ):
        scores = [entry["subject_macro"][metric] for entry in history]
        axis.plot(updates, scores, "-o", ms=3.0, lw=1.35, color=color)
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
        axis.locator_params(axis="y", nbins=4)
    axes[1].set_xlabel("Updates (k)")
    fig.savefig(FIG / "mri_stage2_fidelity.pdf")
    plt.close(fig)
    return True


def make_face_ablation_chart() -> bool:
    ablation_path = ROOT / "submission/results/face_ablation/summary.json"
    final_path = ROOT / "submission/results/face50k/final_report.json"
    if not (ablation_path.is_file() and final_path.is_file()):
        return False
    ablation = json.loads(ablation_path.read_text("utf-8"))
    final = json.loads(final_path.read_text("utf-8"))
    sizes = ["12", "16", "24", "32"]
    x = list(range(len(sizes)))
    baseline = final["baseline"]
    selected = final["selected"]
    series = [
        ("SRGAN (145k, base)", baseline["face_by_lr_size"], baseline["face"], "#6c7a89", "--o"),
        ("SRResNet (995k)", ablation["srresnet_best995k"]["by_lr_size"],
         ablation["srresnet_best995k"]["overall"], "#2a7f62", "-.s"),
        ("No landmark loss (20k)", ablation["control_no_hm_20k_faces"]["by_lr_size"],
         ablation["control_no_hm_20k_faces"]["overall"], "#d48c2e", "-^"),
        ("SRGAN-Face (50k)", selected["face_by_lr_size"], selected["face"], RED, "-D"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6), dpi=160)
    for label, by_size, _, color, style in series:
        ys = [by_size[size]["face_nme"] for size in sizes]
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
        "No landmark loss": (-0.004, 0.0002),
        "SRGAN-Face": (0.0035, -0.0008),
    }
    for label, _, ov, color, style in series:
        marker = style[-1]
        short = label.split(" (")[0]
        dx, dy = offsets.get(short, (0.002, 0.0008))
        ax2.scatter([ov["LPIPS"]], [ov["face_nme"]], color=color, marker=marker, s=64, label=label, zorder=4)
        ax2.annotate(short, (ov["LPIPS"], ov["face_nme"]),
                     xytext=(ov["LPIPS"] + dx, ov["face_nme"] + dy), fontsize=8.0, color=color, fontweight="bold",
                     ha="right" if short == "No landmark loss" else "left")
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
    """Render facial landmarks for the saved SRGAN and SRGAN-Face FFHQ examples."""
    import csv
    import sys

    from PIL import Image

    evaluation = ROOT / (
        "outputs/runs/face_sr/45341c03c2e84c50ca440e91/sessions/"
        "intake_20261213T165547Z_a4d50d1e/payload/evaluation"
    )
    cases = [(65000, 12), (65017, 16)]
    previews = evaluation / "best_final_test/previews"
    fan98_path = ROOT / "outputs/pretrained/face_sr/fan98.pth"
    if not fan98_path.is_file() or any(
        not (previews / f"{identifier:05d}_lr{side}.png").is_file()
        for identifier, side in cases
    ):
        return False

    for directory in (ROOT, ROOT / "training/face_sr"):
        sys.path.insert(0, str(directory))
    import numpy as np
    import torch

    from face_data import tensor
    from face_models import IndependentLandmarks, heatmap_points, point_errors
    from local_sr.model_arch import MSRResNet

    metrics = ROOT / "submission/results/face50k"
    methods = [
        ("SRGAN", "srgan_best145k.pt", "baseline_final_test"),
        ("SRGAN-Face", "srgan_face50k.pt", "best_final_test"),
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluator = IndependentLandmarks(fan98_path).to(device).eval()
    generators = []
    recorded = []
    for _, checkpoint, partition in methods:
        generator = MSRResNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=16, upscale=4)
        state = torch.load(ROOT / "models" / checkpoint, map_location="cpu", weights_only=True)
        generator.load_state_dict(state["model"], strict=True)
        generators.append(generator.to(device).eval())
        with (metrics / partition / "face_per_case.csv").open(encoding="utf-8", newline="") as file:
            recorded.append(
                {(int(row["id"]), int(row["lr_size"])): float(row["face_nme"]) for row in csv.DictReader(file)}
            )

    fig, axes = plt.subplots(len(cases), 4, figsize=(10.2, 4.55), dpi=180)
    fig.subplots_adjust(left=0.04, right=0.96, top=0.86, bottom=0.025, hspace=0.43, wspace=0.15)
    fig.suptitle("Facial landmarks on two FFHQ test examples", fontsize=11, fontweight="bold", y=0.975)
    with torch.inference_mode():
        for row, (identifier, lr_side) in enumerate(cases):
            side = 4 * lr_side
            with Image.open(previews / f"{identifier:05d}_lr{lr_side}.png") as preview:
                panels = [preview.crop((j * side, 18, (j + 1) * side, 18 + side)) for j in range(4)]
            hr = panels[-1]
            lr = hr.resize((lr_side, lr_side), Image.Resampling.BICUBIC)
            assert np.array_equal(np.asarray(lr.resize((side, side), Image.Resampling.NEAREST)), panels[0])
            high = tensor(hr).unsqueeze(0).to(device)
            low = tensor(lr).unsqueeze(0).to(device)
            hr_pts, hr_conf = heatmap_points(evaluator(high))
            # Plot only the regions used in face NME: nose, eyes, and mouth.
            plotted = slice(51, 96)
            reference = hr_pts[0, plotted].cpu().numpy() * (side / 64)
            captions = [f"LR input\nFFHQ {identifier}, {lr_side} to {side} px", "", "", "HR reference"]

            for column, (model, scores) in enumerate(zip(generators, recorded), start=1):
                sr = model(low).float().clamp(0, 1)
                sr_pts, sr_conf = heatmap_points(evaluator(sr))
                nme = point_errors(hr_pts, hr_conf, sr_pts, sr_conf)[0]["face_nme"]
                recorded_nme = scores[(identifier, lr_side)]
                assert abs(nme - recorded_nme) < 0.001, (identifier, methods[column-1][0], nme, recorded_nme)
                pixels = np.rint(sr[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.int16)
                assert np.abs(pixels - np.asarray(panels[column], dtype=np.int16)).max() <= 1
                prediction = sr_pts[0, plotted].cpu().numpy() * (side / 64)
                axes[row, column].scatter(*reference.T, c="#00e676", s=5, linewidths=0)
                axes[row, column].scatter(*prediction.T, c="#ff1744", s=4, linewidths=0)
                captions[column] = f"{methods[column-1][0]}\nNME = {recorded_nme:.4f}"

            axes[row, 3].scatter(*reference.T, c="#00e676", s=5, linewidths=0)
            for axis, panel, caption in zip(axes[row], panels, captions):
                axis.imshow(panel, interpolation="nearest")
                axis.set_title(caption, fontsize=9, fontweight="bold")
                axis.axis("off")

    fig.savefig(FIG / "face_landmark_overlay.png", dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return True


if __name__ == "__main__":
    make_discriminator_diagram()
    made_mri = make_mri_stage2_fidelity()
    made_face = make_face_ablation_chart()
    made_lm = make_face_landmark_overlay()
    print(f"Generated implemented_discriminator.pdf | mri_stage2_fidelity={made_mri} | face_ablation_chart={made_face} | face_landmark_overlay={made_lm}")
