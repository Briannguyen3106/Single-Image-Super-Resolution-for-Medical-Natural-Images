"""Render the report's training and application diagrams."""
import argparse
from datetime import datetime, timezone
from math import hypot
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from PIL import Image

WIDTH = 453.5
INK = "#202B3B"
SECONDARY = "#4A5668"
BLUE = "#315D91"
BORDER = "#CAD8E7"
LEARNED = "#EBF2FA"
NEUTRAL = "#F5F7FA"
WARM = "#9A4D28"
LOSS = "#FAF0E9"
TEAL = "#1B6A68"
MINT = "#E7F4F2"
RULE = "#D3DBE4"

plt.rcParams.update({"pdf.fonttype": 42, "font.family": ["Arial", "DejaVu Sans"]})


class Diagram:
    def __init__(self, height):
        self.fig = plt.figure(figsize=(WIDTH / 72, height / 72), dpi=72, facecolor="white")
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(0, height), frameon=False)
        self.ax.axis("off")
        self.ax.set_autoscale_on(False)
        self.renderer = self.fig.canvas.get_renderer()

    def label(self, x, y, value, size=8, bold=False, align="left", color=INK):
        drawn = self.ax.text(x, y, value, fontsize=size, fontweight="bold" if bold else "normal",
                             color=color, ha=align, va="baseline", zorder=5)
        assert 0 <= drawn.get_window_extent(self.renderer).x0
        assert drawn.get_window_extent(self.renderer).x1 <= WIDTH
        return drawn

    def heading(self, y, letter, title, detail=""):
        self.label(7, y, letter, 10.5, True, color=BLUE)
        self.label(21, y, title, 10.5, True)
        if detail:
            self.label(446, y, detail, 7.8, align="right", color=SECONDARY)

    def line(self, *points, color=BLUE, thickness=1.05, arrow=False, dashed=False):
        self.ax.plot(*zip(*points), color=color, linewidth=thickness, solid_capstyle="round",
                     solid_joinstyle="round", linestyle="--" if dashed else "-", zorder=2)
        if arrow:
            (x0, y0), (x, y) = points[-2:]
            length = hypot(x-x0, y-y0)
            ux, uy = (x-x0)/length, (y-y0)/length
            triangle = [(x, y), (x-3.7*ux-1.65*uy, y-3.7*uy+1.65*ux),
                        (x-3.7*ux+1.65*uy, y-3.7*uy-1.65*ux)]
            self.ax.add_patch(Polygon(triangle, facecolor=color, linewidth=0, zorder=2))

    def box(self, x, y, width, height, title, detail="", fill=NEUTRAL, color=BORDER):
        self.ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=3",
                                        edgecolor=color, facecolor=fill, linewidth=0.65, zorder=3))
        center = x + width/2
        mid = y + height/2
        labels = [self.label(center, mid+(2 if detail else -3), title, 8.1, True, "center")]
        if detail:
            labels.append(self.label(center, mid-8.4, detail, 7.35, align="center", color=SECONDARY))
        for label in labels:
            bounds = label.get_window_extent(self.renderer)
            assert bounds.x0 >= x+3 and bounds.x1 <= x+width-3, label.get_text()

    def image(self, x, y, width, height, image):
        self.ax.imshow(image, extent=(x, x+width, y, y+height), interpolation="nearest", zorder=3)
        self.ax.set_aspect("auto")
        self.ax.add_patch(Rectangle((x,y), width, height, fill=False, edgecolor=BORDER,
                                    linewidth=0.7, zorder=4))

    def add(self, x, y, radius=4.3):
        self.ax.add_patch(Circle((x,y),radius,facecolor="white",edgecolor=BLUE,linewidth=0.9,zorder=4))
        self.ax.text(x,y-0.25,"+",ha="center",va="center",fontsize=7.7,color=BLUE,zorder=5)

    def save(self, output, title):
        self.fig.savefig(output, metadata={"Title": title, "CreationDate": datetime(2000, 1, 1, tzinfo=timezone.utc)})
        plt.close(self.fig)


def srgan_natural(output):
    d = Diagram(209)
    d.heading(195, "a", "Natural-image SRGAN training", "Shared generator")
    d.line((7,184),(446,184),color=RULE,thickness=0.6)
    d.box(7,144,68,30,"LR crop","32 × 32")
    d.box(91,144,107,30,"Modified SRResNet","Initialize at 995k",LEARNED)
    d.box(214,144,72,30,"Generated SR","128 × 128")
    d.box(367,144,79,30,"Paired HR","128 × 128")
    d.line((75,159),(91,159),arrow=True)
    d.line((198,159),(214,159),arrow=True)
    d.line((250,144),(250,126),(406.5,126),(406.5,144),color=WARM)
    d.label(252,130,"SR and HR crops",7.7,color=WARM)
    branches = (
        (7,137,"Pixel","L1 on paired RGB"),
        (158,137,"Perceptual","Frozen VGG19 features"),
        (309,137,"Adversarial","VGG-style discriminator"),
    )
    d.line((250,126),(250,110),(75.5,110),color=WARM)
    d.line((250,110),(377.5,110),color=WARM)
    for x,width,title,detail in branches:
        center=x+width/2
        d.line((center,110),(center,99),color=WARM,arrow=True)
        d.box(x,68,width,31,title,detail,LOSS)
    d.line((7,58),(446,58),color=RULE,thickness=0.6)
    d.heading(47,"b","Discriminator", "BasicSR VGGStyleDiscriminator128")
    d.box(7,7,76,29,"RGB crop","3 × 128 × 128")
    d.box(97,7,103,29,"Five conv pairs","Stride 1 then stride 2",LEARNED)
    d.box(214,7,98,29,"Flatten","512 × 4 × 4")
    d.box(326,7,120,29,"FC 100 → FC 1","One raw logit")
    for x,y in ((83,97),(200,214),(312,326)):
        d.line((x,21.5),(y,21.5),arrow=True)
    d.save(output/"srgan_natural_training.pdf","Natural image SRGAN training and discriminator")



def srgan_face(output, assets):
    d = Diagram(218)
    d.heading(202, "a", "Portrait supervision", "Generator initialized from SRGAN 145k")
    d.line((7,192),(446,192),color=RULE,thickness=0.65)
    with Image.open(assets/"face_examples.png") as portraits:
        # FFHQ 65005, three matching columns from the report's portrait panel.
        cells = [portraits.crop((12 + i*276, 338, 268 + i*276, 594)).resize((80,80),Image.Resampling.NEAREST)
                 for i in (0,2,3)]
    for x, label, image in zip((15,194,257), ("Face LR", "Generated SR", "Paired HR"), cells):
        d.image(x,127,51,51,image)
        d.label(x+25.5,115,label,7.6,align="center")
    d.box(83,136,93,32,"RGB generator","Trainable",LEARNED)
    d.line((66,152),(83,152),arrow=True)
    d.line((176,152),(194,152),arrow=True)
    d.box(330,148,116,30,"Frozen 68-point FAN","Heatmaps for SR and HR",MINT,TEAL)
    d.box(330,106,116,27,"Heatmap loss","Compares landmark maps",LOSS)
    d.line((388,148),(388,133),color=WARM,arrow=True)
    d.line((219.5,178),(219.5,186),(321,186),(321,166),(330,166),color=TEAL,arrow=True)
    d.line((308,153),(318,153),(318,154),(330,154),color=TEAL,arrow=True)
    d.line((194,132),(187,132),(187,112),(251,112),color=WARM)
    d.line((308,132),(315,132),(315,112),(251,112),color=WARM)
    d.line((251,112),(251,107),color=WARM,arrow=True)
    d.box(184,82,135,25,"Pixel and VGG losses","Compare paired SR and HR",LOSS)
    d.line((7,73),(446,73),color=RULE,thickness=0.65)
    d.heading(60,"b","Natural-image retention","Same DIV2K LR patch to both generators")
    d.box(7,17,73,28,"Natural LR","From DIV2K")
    d.box(111,31,117,19,"Adapted generator",fill=LEARNED)
    d.box(111,5,117,19,"Frozen initial SRGAN",fill=MINT,color=TEAL)
    d.box(273,17,173,28,"L1 between their outputs","Preserves the initial rendering as a target",LOSS)
    d.line((80,31),(96,31),(96,40.5),(111,40.5),arrow=True)
    d.line((96,31),(96,14.5),(111,14.5),arrow=True,color=TEAL)
    for y in (40.5,14.5):
        d.line((228,y),(250,y),(250,31),color=WARM)
    d.line((250,31),(273,31),color=WARM,arrow=True)
    d.save(output/"srgan_face_training.pdf","SRGAN-Face portrait guidance and natural-image retention")


def mri(output, assets):
    """Show the single-image residual and bilinear paths using the IXI019 demo."""
    d = Diagram(108)
    d.ax.set_ylim(108, 216)
    with Image.open(assets / "mri_application_demo.png") as panel:
        # Each third contains one 256-pixel display panel with its title above.
        third = panel.width // 3
        size = third - 12
        top = panel.height - size - 8
        low = panel.crop((6, top, 6 + size, top + size))
        high = panel.crop((third + 6, top, third + 6 + size, top + size))
    d.image(23,148,54,54,low)
    d.label(49,136,"LR image",8.1,True,align="center")
    d.label(49,125,"64 × 64",7.8,align="center")
    d.box(93,156,62,38,"3 × 3 Conv","1 to 64",LEARNED)
    d.box(171,158,92,36,"","",LEARNED)
    d.label(217,185,"16 residual blocks",8.1,True,align="center")
    for x,t in ((178,"1"),(196,"2"),(215,"…"),(238,"16")):
        d.box(x,163,19 if t == "16" else 17,15,t,fill="white")
    d.box(279,156,68,38,"PixelShuffle","×2, then ×2",LEARNED)
    d.line((77,175),(93,175),arrow=True)
    d.line((155,175),(171,175),arrow=True)
    d.line((263,175),(279,175),arrow=True)
    d.line((347,175),(358,175),(358,169),(366,169),arrow=True)
    d.label(346,149,"1-channel",7.1,align="center")
    d.label(346,141,"residual",7.1,align="center")
    d.add(372,169,6)
    d.line((378,169),(392,169),arrow=True)
    d.image(392,142,54,54,high)
    d.label(419,130,"SR image",8.0,True,align="center")
    d.line((77,152),(82,152),(82,120),(372,120),(372,163),color=WARM,arrow=True)
    d.label(214,124,"Bilinear ×4 of the input image",8.1,align="center",color=WARM)
    d.save(output / "mri_2d_architecture.pdf", "Single-image MRI generator")


def application(output, assets):
    d = Diagram(176)
    with Image.open(assets/"application_example.png") as sample:
        low = sample.crop((168,90,680,602)).resize((90,90),Image.Resampling.BOX)
        high = sample.crop((1824,90,2336,602)).resize((90,90),Image.Resampling.BOX)
    for x,width in ((7,130),(156,141),(316,130)):
        d.ax.add_patch(FancyBboxPatch((x,41),width,126,boxstyle="round,pad=0,rounding_size=6",
                                    facecolor="#FAFCFE",edgecolor=BORDER,linewidth=0.8,zorder=1))
    for x,y,title in ((17,149,"Choose image and model"),(166,149,"Generate ×4"),(326,149,"Preview and export")):
        d.label(x,y,title,9.7,True)
    d.image(17,87,46,46,low)
    d.label(71,122,"PNG / JPEG",8.1,True)
    d.label(71,108,"or sample",7.65,color=SECONDARY)
    d.box(17,50,110,25,"Natural RGB / Brain MRI","Select one or more models",LEARNED)
    for y,title,detail in ((104,"Prepare input","Validate · RGB or luminance"),(61,"Run selected generator","Tile large images · CUDA or CPU")):
        d.box(165,y,123,30,title,detail,LEARNED)
    d.line((226.5,104),(226.5,91),arrow=True)
    d.line((137,90),(156,90),arrow=True)
    d.line((297,90),(316,90),arrow=True)
    split = 44
    d.image(326,71,split,63,low.crop((0,0,split*90//88,90)))
    d.image(326+split,71,88-split,63,high.crop((split*90//88,0,90,90)))
    d.ax.plot([326+split]*2,[71,134],linewidth=1.15,color="white",zorder=4)
    d.ax.add_patch(Circle((326+split,101),3.8,facecolor="white",edgecolor=BLUE,linewidth=0.7,zorder=5))
    d.label(420,117,"LR / SR",7.8,True)
    d.label(420,103,"slider",7.5,color=SECONDARY)
    d.box(326,48,110,18,"Download PNG",fill=MINT,color=TEAL)
    d.box(206,7,132,21,"Optional matched HR reference",fill=NEUTRAL)
    d.line((338,17.5),(451,17.5),(451,112),(446,112),arrow=True,color=TEAL,dashed=True)
    d.label(394,22,"Comparison only",7.4,align="center",color=TEAL)
    d.save(output/"application_pipeline.pdf","Local upload, model inference, preview, and download")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path(__file__).resolve().parent/"figures")
    parser.add_argument("--assets-dir",type=Path,default=Path(__file__).resolve().parent/"figures")
    args=parser.parse_args()
    output=args.output_dir
    output.mkdir(parents=True,exist_ok=True)
    srgan_natural(output)
    srgan_face(output,args.assets_dir)
    mri(output,args.assets_dir)
    application(output,args.assets_dir)


if __name__ == "__main__":
    main()

