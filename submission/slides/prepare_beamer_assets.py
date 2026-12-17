"""Prepare presentation crops and the SRResNet PSNR curve from report evidence."""
from pathlib import Path
import json

from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
OUT = HERE / "beamer_assets"
OUT.mkdir(exist_ok=True)

with Image.open(FIG / "face_examples.png") as image:
    image.crop((0, 338, 1108, 595)).save(OUT / "face_65005.png")
    image.crop((840, 338, 1096, 594)).save(OUT / "sample_ffhq.png")
with Image.open(FIG / "div2k_qualitative.png") as image:
    image.crop((0, 0, 2200, 1415)).save(OUT / "div2k_three_rows.png")
    # Matched DIV2K 0846 building crops (columns LR and SRResNet in Fig. 4.4).
    image.crop((55, 84, 440, 469)).save(OUT / "problem_lr.png")
    image.crop((916, 84, 1301, 469)).save(OUT / "problem_sr.png")
    # Crop the matched image panels individually; slide labels and ROI boxes
    # are typeset in Beamer for legibility rather than baked into the figure.
    columns = dict(zip(("lr", "bicubic", "srresnet", "srgan", "hr"),
                       (55, 486, 917, 1347, 1778)))
    for row, top in (("fur", 533), ("sign", 983)):
        for model, left in columns.items():
            image.crop((left, top, left + 385, top + 385)).save(
                OUT / f"div2k_{row}_{model}.png")
with Image.open(HERE.parents[1] / "local_sr/static/assets/ixi_t1_sample_hr.png") as image:
    image.save(OUT / "sample_ixi.png")

# Same recorded PSNR points as report Figure 4.3; separate axis for the talk.
history = json.loads((HERE.parent / "results" / "srresnet" / "history.json").read_text(encoding="utf-8"))
selected = next(row for row in history if row["step"] == 995_000)
fig, ax = plt.subplots(figsize=(6.2, 3.5), layout="constrained")
ax.plot([row["step"] / 1000 for row in history],
        [row["PSNR_dB"] for row in history], color="#16727A", lw=2)
ax.axvline(995, color="#A71930", ls="--", lw=1.3)
ax.scatter(995, selected["PSNR_dB"], color="#A71930", zorder=3)
ax.annotate("995k: 28.3643 dB", xy=(995, selected["PSNR_dB"]),
            xytext=(690, 27.65), fontsize=11, color="#A71930",
            arrowprops={"arrowstyle": "-", "color": "#A71930"})
ax.set(xlabel="Optimizer updates (thousands)", ylabel="PSNR (dB)",
       xticks=[0, 250, 500, 750, 1000])
ax.grid(alpha=0.22)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(OUT / "srresnet_validation_psnr.pdf", bbox_inches="tight")
plt.close(fig)
