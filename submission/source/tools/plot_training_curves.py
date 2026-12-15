"""Create PNG/SVG figures from committed histories; no model execution."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"srresnet": "#2463ad", "srgan": "#dc6b24", "bicubic": "#7d8793"}


def read(path):
    return json.loads(Path(path).read_text("utf-8"))


def build_curves(output, evidence=None):
    output = Path(output)
    if evidence is None:
        evidence = next(p for p in (ROOT / "submission/results", ROOT.parent / "results")
                        if (p / "srresnet/history.json").is_file())
    evidence = Path(evidence)
    histories = {m: read(evidence / m / "history.json") for m in ("srresnet", "srgan")}
    record = read(output / "recorded_validation.json")
    baseline = next(row for row in record["models"] if row["method"] == "bicubic")
    selected = {row["method"]: row for row in record["models"] if row["method"] != "bicubic"}
    folder = output / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    metrics = [("PSNR_dB", "PSNR (dB), higher is better"), ("SSIM", "SSIM, higher is better"),
               ("LPIPS", "LPIPS, lower is better")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey="col")
    for row_index, method in enumerate(("srresnet", "srgan")):
        history = histories[method]
        steps = np.array([row["step"] for row in history]) / 1000
        chosen = selected[method]
        for col_index, (metric, title) in enumerate(metrics):
            ax = axes[row_index, col_index]
            ax.plot(steps, [row[metric] for row in history], color=COLORS[method], linewidth=1.7,
                    label="Validation mean (50 images)")
            ax.axhline(baseline[metric], color=COLORS["bicubic"], linestyle="--", linewidth=1,
                       label="Bicubic baseline")
            ax.axvline(chosen["step"] / 1000, color="#9b4eab", linestyle=":", linewidth=1)
            ax.scatter([chosen["step"] / 1000], [chosen[metric]], color="#9b4eab", s=42,
                       zorder=5, label=f"Selected checkpoint ({chosen['step']//1000}k)")
            ax.set_title(f"{method.upper()} · {title}", fontsize=10)
            ax.set_xlabel("Updates (thousands, within this stage)")
            ax.set_xlim(0, steps[-1] * 1.025)
            ax.xaxis.set_major_locator(MaxNLocator(6))
            ax.grid(True, alpha=.2)
            if col_index == 0:
                ax.legend(fontsize=8, loc="best")
    fig.suptitle("Training-time evaluation on internal validation (50 images)", fontsize=15, weight="bold")
    fig.text(.5, .015, "SRResNet: 1M updates, best PSNR at995k.  SRGAN: 400k updates, best LPIPS at145k.  Not independent test data.", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .045, 1, .95))
    for extension in ("png", "svg"):
        fig.savefig(folder / f"training_quality_curves.{extension}", dpi=180, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    fields = {"srresnet": "mean_train_L1_since_validation", "srgan": "mean_train_G_total_since_validation"}
    for index, method in enumerate(("srresnet", "srgan")):
        history = histories[method]
        steps = [row["step"] / 1000 for row in history]
        values = [float(row[fields[method]]) if row.get(fields[method]) is not None else np.nan for row in history]
        axes[index, 0].plot(steps, values, color=COLORS[method], linewidth=1.5)
        axes[index, 0].set_title(f"{method.upper()}: {'L1 reconstruction' if method == 'srresnet' else 'G total objective'}")
        axes[index, 0].set_ylabel("Mean training loss since preceding validation")
        rates = [("next_lr", "G")] if method == "srresnet" else [("next_lr_g", "G"), ("next_lr_d", "D")]
        for field, label in rates:
            axes[index, 1].plot(steps, [row[field] for row in history], label=label,
                color=COLORS[method] if label == "G" else "#3d4b61",
                linestyle="-" if label == "G" else "--", linewidth=1.5)
        axes[index, 1].set_yscale("log")
        axes[index, 1].set_title(f"{method.upper()}: next learning rate")
        axes[index, 1].legend()
        for ax in axes[index]:
            ax.set_xlabel("Updates (thousands, within this stage)")
            ax.grid(True, alpha=.2)
    fig.suptitle("Recorded training loss and learning-rate schedules", fontsize=14, weight="bold")
    fig.text(.5, .015, "Loss definitions differ between stages; magnitudes are not comparable. D loss is not present in these history records.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .045, 1, .95))
    for extension in ("png", "svg"):
        fig.savefig(folder / f"training_loss_lr.{extension}", dpi=180, facecolor="white")
    plt.close(fig)

    if (output / "quality_summary.json").is_file():
        quality = read(output / "quality_summary.json")
        if quality.get("full_official_100") and quality.get("status") == "complete":
            fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
            for ax, (metric, title) in zip(axes, metrics):
                names = [row["method"] for row in quality["models"]]
                values = [row[metric] for row in quality["models"]]
                bars = ax.bar(names, values, color=[COLORS[name] for name in names], width=.65)
                ax.bar_label(bars, labels=[f"{value:.4f}" for value in values], padding=4, fontsize=10)
                ax.set_title(title, fontsize=10)
                ax.set_ylim(0, 1 if metric == "SSIM" else max(values) * 1.23)
                ax.grid(axis="y", alpha=.2)
                ax.set_axisbelow(True)
            fig.suptitle("Fixed-checkpoint evaluation: DIV2K official validation (100 images)", weight="bold")
            fig.tight_layout(rect=(0, 0, 1, .9))
            for extension in ("png", "svg"):
                fig.savefig(folder / f"official_validation_comparison.{extension}", dpi=180, facecolor="white")
            plt.close(fig)

    rows = []
    for method, history in histories.items():
        for entry in history:
            rows.append({"method": method, "step": entry["step"],
                "selected_checkpoint": entry["step"] == selected[method]["step"],
                **{metric: entry[metric] for metric, _ in metrics},
                "train_L1": entry.get("mean_train_L1_since_validation"),
                "train_G_total": entry.get("mean_train_G_total_since_validation"),
                "lr_G": entry.get("next_lr", entry.get("next_lr_g")), "lr_D": entry.get("next_lr_d")})
    with (folder / "training_curve_data.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"inference_or_training_executed": False, "histories": {
        method: {"records": len(history), "last_update": history[-1]["step"],
                 "selected_update": selected[method]["step"],
                 "source_sha256": hashlib.sha256((evidence / method / "history.json").read_bytes()).hexdigest()}
        for method, history in histories.items()}, "scope": "internal50 checkpoint-selection validation; not official100",
        "figures": sorted(p.name for p in folder.glob("*.png"))}
    (folder / "provenance.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/evaluation/final_20261210")
    args = parser.parse_args()
    print(json.dumps(build_curves(args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
