"""Prepare report figures from recorded artifacts; no model execution.

Run from any directory: python submission/report/prepare_figures.py
The official HUST logo must already exist in figures/hust_logo.png.
"""
from pathlib import Path
import hashlib
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent.parent
FIG = REPORT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
FACE = ROOT / "outputs/runs/face_sr/fb0a02ab3aa6650fac5fd67c/sessions/intake_20261212T013541Z_4cde5256"
FACE50 = ROOT / "outputs/runs/face_sr/45341c03c2e84c50ca440e91/sessions/intake_20261213T165547Z_a4d50d1e"
EVAL = ROOT / "submission/results/evaluation"
FACE_PREVIEWS = EVAL / "face50k_previews"
sources = []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record(path, role):
    path = Path(path)
    sources.append({"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path), "role": role})


def copy(source, name, role):
    shutil.copy2(source, FIG / name)
    record(source, role)


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False})
BLUE, RED, GRAY = "#224461", "#a71930", "#eef2f5"


def canvas(height=4.4):
    fig, ax = plt.subplots(figsize=(8.8, height))
    fig.subplots_adjust(left=.025, right=.975, bottom=.035, top=.965)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.report_boxes = []
    return fig, ax


def box(ax, x, y, w, h, text, color=GRAY, size=10):
    patch = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0,rounding_size=0.012",
                          facecolor=color, edgecolor=BLUE, linewidth=1.0)
    ax.add_patch(patch)
    label = ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=size,
                    color="#172c3d", linespacing=1.4)
    ax.report_boxes.append((patch, label))


def arrow(ax, start, end, text=None):
    ax.annotate("", xy=end, xytext=start,
                arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.2,
                            "shrinkA": 3, "shrinkB": 3})
    if text:
        ax.text((start[0]+end[0])/2, (start[1]+end[1])/2+.035, text,
                ha="center", fontsize=8, color=BLUE)


def save(fig, name):
    # Check rendered text, not estimated string lengths, against each node boundary.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        for patch, label in ax.report_boxes:
            outer = patch.get_window_extent(renderer)
            inner = label.get_window_extent(renderer)
            assert (outer.x0+5 <= inner.x0 and inner.x1 <= outer.x1-5
                    and outer.y0+5 <= inner.y0 and inner.y1 <= outer.y1-5), (
                        name, label.get_text(), tuple(outer.bounds), tuple(inner.bounds))
    fig.savefig(FIG / (name+".pdf"), bbox_inches="tight", pad_inches=.12)
    preview = REPORT / "review" / "diagrams"
    preview.mkdir(parents=True, exist_ok=True)
    fig.savefig(preview / (name+".png"), dpi=180, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


# Reuse the two original Figure 4 panels, extracted losslessly from the paper PDF.
# They are reference architectures; report captions/table identify project changes.
REFERENCE = ROOT / "docs/research/sources/report_figures"
copy(REFERENCE/"ledig2017_generator.jpg", "srgan_reference_generator.jpg",
     "Ledig et al., arXiv:1609.04802v5, Figure 4 upper panel; original embedded JPEG")
copy(REFERENCE/"ledig2017_discriminator.jpg", "srgan_reference_discriminator.jpg",
     "Ledig et al., arXiv:1609.04802v5, Figure 4 lower panel; original embedded JPEG")
record(REFERENCE/"srgan_1609.04802v5.pdf", "Downloaded original paper; embedded image source, PDF page 5")
record(ROOT/"local_sr/model_arch.py", "Actual Modified SRResNet architecture for comparison table")
record(ROOT/"submission/source/training_executed/srgan/source_models.py",
       "Executed discriminator/VGG architecture for comparison table")

fig, ax = canvas(3.2)
for x, label in [(0.01, "LR RGB\n$3\\,\\times\\,H\\,\\times\\,W$"),
                 (.213, "Conv $3\\times3$\n16 residual blocks"),
                 (.416, "Conv + PixelShuffle\nTwo $\\times2$ stages"),
                 (.619, "RGB residual\nConv head"),
                 (.822, "SR RGB\n$3\\,\\times\\,4H\\,\\times\\,4W$")]:
    box(ax, x, .65, .168, .25, label, size=9)
    if x > .01:
        arrow(ax, (x-.035, .775), (x, .775))
box(ax, .36, .16, .28, .25, "Bilinear $\\times4$ shortcut\nInput RGB", color="#f8f2e5", size=10)
ax.plot([.094,.094,.333],[.65,.285,.285],color=BLUE,lw=1.2)
arrow(ax, (.333,.285), (.36,.285))
ax.plot([.64,.805],[.285,.285],color=BLUE,lw=1.2)
arrow(ax, (.805,.285), (.805,.752))
ax.text(.805,.785,"+",ha="center",va="center",fontsize=12,color=BLUE,
        bbox={"facecolor":"white","edgecolor":"none","pad":1})
save(fig,"implemented_generator")

fig, ax = canvas(4.2)
for x, text in [(0.02,"Upload PNG/JPEG\nValidate + RGB"),(.37,"FastAPI job queue\nSingle worker"),(.72,"Selected generator\nCUDA / CPU, tiles")]:
    box(ax,x,.67,.26,.24,text,size=11)
arrow(ax,(.28,.79),(.37,.79)); arrow(ax,(.63,.79),(.72,.79))
box(ax,.72,.16,.26,.24,"Assemble + clamp\nuint8 PNG output",size=11)
box(ax,.37,.16,.26,.24,"Browser comparison\nSlider, zoom,\nPNG download",size=11)
box(ax,.02,.16,.26,.24,"Optional matched HR\nComparison only",color="#f8f2e5",size=11)
arrow(ax,(.85,.67),(.85,.40)); arrow(ax,(.72,.28),(.63,.28))
arrow(ax,(.28,.28),(.37,.28))
save(fig,"application_pipeline")

for path in ["submission/results/evaluation/quality_summary.json",
             "submission/results/evaluation/benchmark_summary.json",
             "submission/results/srresnet/config.json",
             "submission/results/srgan/config.json",
             "training/face_sr/config.json",
             "training/face_sr/face_workflow.py",
             "training/face_sr/face_models.py",
             "training/face_sr/continue_50k/config.json",
             "training/face_sr/continue_50k/policy.py",
             "training/face_sr/continue_50k/continuation.py",
             "outputs/runs/face_sr/45341c03c2e84c50ca440e91/inference/manifest.json",
             "outputs/local_web_checks/face50k_20261213T170406Z/summary.json",
             "outputs/local_web_validation/face50k_default_20261214/browser.json"]:
    record(ROOT/path, "Reported metric, configuration, or implementation evidence")

for name in ["training_quality_curves.png", "training_loss_lr.png"]:
    copy(EVAL/"figures"/name, name, "Recorded baseline internal-50 learning curves")

# Re-layout the original histories for readable labels at A4 report width.
histories = {}
for method, count in [("srresnet", 201), ("srgan", 81)]:
    path = ROOT / f"submission/results/{method}/history.json"
    histories[method] = json.loads(path.read_text("utf-8"))
    assert len(histories[method]) == count
    record(path, "Original recorded training/validation history; report chart layout only")

fig, axes = plt.subplots(3, 2, figsize=(8.8, 7.5), sharex="col", sharey="row",
                         layout="constrained")
for col, (method, title, selected, color) in enumerate([
        ("srresnet", "SRResNet", 995000, BLUE), ("srgan", "SRGAN", 145000, RED)]):
    history = histories[method]
    chosen = next(r for r in history if r["step"] == selected)
    x = [r["step"]/1000 for r in history]
    for row, (metric, label) in enumerate([
            ("PSNR_dB", "PSNR (dB; higher is better)"),
            ("SSIM", "SSIM (higher is better)"),
            ("LPIPS", "LPIPS (lower is better)")]):
        ax = axes[row, col]
        ax.plot(x, [r[metric] for r in history], color=color, lw=1.5)
        ax.axvline(selected/1000, color="#75558a", ls="--", lw=.9)
        ax.plot(selected/1000, chosen[metric], marker="o", color="#75558a", ms=5)
        ax.grid(alpha=.18)
        ax.tick_params(labelsize=10)
        if col == 0:
            ax.set_ylabel(label, fontsize=11)
        if row == 0:
            ax.set_title(f"{title} | selected at {selected//1000}k", fontsize=12, pad=10)
        if row == 2:
            ax.set_xlabel("Stage updates (thousands)", fontsize=11)
    axes[2,col].set_xticks([0,250,500,750,1000] if col==0 else [0,100,200,300,400])
fig.savefig(FIG/"training_quality_report.pdf", bbox_inches="tight")
fig.savefig(REPORT/"review/diagrams/training_quality_report.png", dpi=160, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.7), layout="constrained")
for row, (method,title,color,key) in enumerate([
        ("srresnet","SRResNet",BLUE,"mean_train_L1_since_validation"),
        ("srgan","SRGAN",RED,"mean_train_G_total_since_validation")]):
    history = histories[method]
    valid = [r for r in history if r.get(key) is not None]
    axes[row,0].plot([r["step"]/1000 for r in valid], [r[key] for r in valid], color=color, lw=1.4)
    axes[row,0].set_title(f"{title}: {'L1 loss' if row==0 else 'generator loss'}",fontsize=12)
    for lrkey,label,style in ([("next_lr","G","-")] if row==0 else
                              [("next_lr_g","G","-"),("next_lr_d","D","--")]):
        axes[row,1].plot([r["step"]/1000 for r in history], [r[lrkey] for r in history],
                         label=label,ls=style,color=color if label=="G" else BLUE,lw=1.5)
    axes[row,1].set_yscale("log")
    axes[row,1].set_title(f"{title}: learning rate",fontsize=12)
    axes[row,1].legend(frameon=False,loc="upper right",fontsize=10)
    for col in [0,1]:
        axes[row,col].set_xlabel("Stage updates (thousands)",fontsize=11)
        axes[row,col].grid(alpha=.18)
        axes[row,col].tick_params(labelsize=10)
fig.savefig(FIG/"training_loss_report.pdf",bbox_inches="tight")
fig.savefig(REPORT/"review/diagrams/training_loss_report.png",dpi=160,bbox_inches="tight")
plt.close(fig)

font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 20)
small = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 17)
CELL, GUTTER, OUTER = 256, 20, 12
panel_layouts = []


def column_x(col):
    return OUTER + col*(CELL+GUTTER)


def panel_width(columns):
    return 2*OUTER + columns*CELL + (columns-1)*GUTTER


def verify_gutters(im, name, columns, image_top, image_height=CELL,
                   cell_width=CELL, gutter_width=GUTTER, outer_padding=OUTER):
    for col in range(columns-1):
        left=outer_padding+col*(cell_width+gutter_width)+cell_width
        band=im.crop((left,image_top,left+gutter_width,image_top+image_height))
        assert band.getextrema()==((255,255),(255,255),(255,255)), (name,col)
    panel_layouts.append({"asset":name,"columns":columns,"cell_width":cell_width,
                          "gutter_width":gutter_width,"outer_padding":outer_padding,
                          "image_top":image_top,"image_height":image_height})


panel=Image.new("RGB",(panel_width(6),3*312+44),"white")
draw=ImageDraw.Draw(panel)
names=[("input","LR (nearest)"),("bicubic","Bicubic"),("srresnet","SRResNet"),("srgan","SRGAN"),
       ("srgan_face50k","SRGAN-Face"),("hr","HR")]
for col,(_,label) in enumerate(names):
    draw.text((column_x(col)+CELL//2,8),label,font=font,fill=BLUE,anchor="mt")
for row,identifier in enumerate(["0801","0860","0900"]):
    top=44+row*312
    for col,(name,_) in enumerate(names):
        path=(FACE_PREVIEWS/(identifier+".png") if name=="srgan_face50k"
              else EVAL/"previews"/identifier/(name+".png"))
        with Image.open(path) as im:
            im=im.convert("RGB")
            if im.size!=(256,256):
                if name!="input":raise ValueError(f"Unexpected panel size: {path} {im.size}")
                im=im.resize((256,256),Image.Resampling.NEAREST)
            panel.paste(im,(column_x(col),top))
        record(path, f"Official validation {identifier}, stored {name} center crop")
    draw.text((OUTER,top+268),"DIV2K "+identifier,font=small,fill=BLUE)
    verify_gutters(panel,"baseline_crops.png",6,top)
panel.save(FIG/"baseline_crops.png")
record(FACE_PREVIEWS/"summary.json", "SRGAN-Face DIV2K crop coordinates, hashes and inference configuration")
for name in ("benchmark_summary.json", "benchmark_summary.csv", "benchmark_samples.csv"):
    record(EVAL/"face50k_benchmark"/name, "Common RTX 2050 benchmark of deployment checkpoints")

# Extract only image regions of saved face previews; keep labels in white margins.
face_panel=Image.new("RGB",(panel_width(4),2*336+OUTER),"white")
draw=ImageDraw.Draw(face_panel)
for row,(identifier,lr_side) in enumerate([(65000,12),(65003,32)]):
    matches=list((FACE50/"payload/evaluation/best_final_test/previews").glob(f"{identifier:05d}_lr{lr_side}.png"))
    assert len(matches)==1, matches
    path=matches[0]
    with Image.open(path) as im:
        im=im.convert("RGB"); width=im.width//4
        assert im.width==4*width and im.height>=18+width
        for col,label in enumerate(["LR (nearest)","SRGAN","SRGAN-Face","HR"]):
            crop=im.crop((col*width,18,(col+1)*width,18+width))
            crop=crop.resize((CELL,CELL),Image.Resampling.NEAREST)
            top=row*336
            face_panel.paste(crop,(column_x(col),top+40))
            draw.text((column_x(col)+CELL//2,top+10),label,font=font,fill=BLUE,anchor="mt")
    draw.text((OUTER,row*336+306),f"FFHQ test {identifier} | LR side {lr_side}",font=small,fill=BLUE)
    verify_gutters(face_panel,"face_examples.png",4,row*336+40)
    record(path,f"Saved FFHQ test comparison {identifier}, selected50k; image-only crops, separate labels")
face_panel.save(FIG/"face_examples.png")
current_ui=ROOT/"outputs/local_web_validation/face50k_default_20261214/browser.png"
if current_ui.is_file():
    copy(current_ui,"web_interface.png","Current functional UI screenshot with API fixtures; NOT quality evidence")

# Current application illustration from already recorded HTTP/CUDA outputs.
job=ROOT/"outputs/local_web_checks/face50k_20261213T170406Z/edaf6baa672c406a8a1599a4faa6f691"
app_cell,app_height,app_gutter,app_outer,app_top=768,512,60,24,90
app_font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",52)
app_small=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",40)
application=Image.new("RGB",(2*app_outer+3*app_cell+2*app_gutter,app_top+app_height+90),"white")
draw=ImageDraw.Draw(application)
for col,(name,label) in enumerate([("input","LR (nearest)"),("srgan","SRGAN"),
                                   ("srgan_face50k","SRGAN-Face")]):
    path=job/(name+".png")
    with Image.open(path) as im:
        panel_image=im.convert("RGB")
        if name=="input":
            assert panel_image.size==(192,128)
            panel_image=panel_image.resize((app_cell,app_height),Image.Resampling.NEAREST)
        assert panel_image.size==(app_cell,app_height)
        x=app_outer+col*(app_cell+app_gutter)
        application.paste(panel_image,(x,app_top))
    draw.text((x+app_cell//2,16),label,font=app_font,fill=BLUE,anchor="mt")
    record(path,"Recorded current50k HTTP output; DIV2K0518 training crop; no matched HR in job")
draw.text((application.width//2,app_top+app_height+24),
          "Recorded functional application check | DIV2K 0518 training crop",font=app_small,fill=BLUE,anchor="mt")
record(job/"metadata.json","Recorded real HTTP job provenance, not a new inference")
record(ROOT/"tools/check_face50k_web.py","Application crop provenance; script not executed for report")
verify_gutters(application,"application_example.png",3,app_top,app_height,app_cell,app_gutter,app_outer)
application.save(FIG/"application_example.png")

steps=list(range(0,50001,5000))
records=[]
for step in steps:
    folder="baseline_validation" if step==0 else f"update_{step:07d}"
    parent=FACE if step<=20000 else FACE50
    path=parent/"payload/evaluation"/folder/"complete.json"
    records.append(json.loads(path.read_text("utf-8")))
    record(path,"Recorded face/natural validation metrics; no re-evaluation")
fig, ax=plt.subplots(figsize=(9,3.6),layout="constrained")
for group,key,label,color in [("face","face_nme","Face NME",BLUE),
                             ("face","LPIPS","Face LPIPS",RED),
                             ("natural","LPIPS","Natural LPIPS","#a2771d")]:
    base=records[0][group][key]
    ax.plot([s/1000 for s in steps],[r[group][key]/base for r in records],
            marker="o",lw=1.8,label=label,color=color)
ax.axhline(1,color="#8d959c",ls="--",lw=.8)
ax.axvline(20,color="#75558a",ls=":",lw=1)
ax.set(xlabel="Cumulative face fine-tuning updates (thousands)",
       ylabel="Metric / initial SRGAN metric",xticks=[0,10,20,30,40,50])
ax.grid(axis="y",alpha=.18)
ax.legend(frameon=False,ncol=3,loc="lower center",bbox_to_anchor=(.5,1.02))
fig.savefig(FIG/"face_tradeoff.pdf",bbox_inches="tight");plt.close(fig)

final_path=FACE50/"payload/final_report.json"
record(final_path,"Completed selected50k final test; selection uses validation only")
record(FACE50/"analysis.json","Prior intake audit of CSV means, selection, hashes and checkpoints")
for group in ["baseline_final_test","best_final_test"]:
    for name in ["complete.json","face_per_case.csv","natural_per_image.csv"]:
        record(FACE50/"payload/evaluation"/group/name,"Existing final evaluation data; no model execution")

manifest={"training_executed":False,"inference_executed":False,
          "selected_face":{"display_name":"SRGAN-Face","step":50000,
              "run_id":"45341c03c2e84c50ca440e91","test_report":final_path.relative_to(ROOT).as_posix(),
              "checkpoint_sha256":"9c6bdec28ae25b1e45f9f1c737ef79c2fc099fa82c16a859cb54125ecedd96ff"},
          "panel_layouts":panel_layouts,
          "external_illustrations":{"source":"https://arxiv.org/pdf/1609.04802v5",
              "authors":"Ledig et al.","figure":4,"pdf_page":5,
              "extraction":"Original embedded JPEG bytes; no redrawing or relabeling",
              "use":"Reference architectures only; implementation changes documented in report table"},
          "sources":sources,"assets":[{"name":p.name,"sha256":sha(p),"bytes":p.stat().st_size}
          for p in sorted(FIG.iterdir()) if p.is_file()],
          "logo":{"source":"https://hust.edu.vn/uploads/sys/logo-dhbk-1-02_130_191.png",
                  "publisher":"Hanoi University of Science and Technology",
                  "accessed":"2026-12-13","use":"Unmodified institutional cover emblem"}}
(REPORT/"evidence_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
print(f"Prepared {len(manifest['assets'])} assets from {len(sources)} recorded sources.")
