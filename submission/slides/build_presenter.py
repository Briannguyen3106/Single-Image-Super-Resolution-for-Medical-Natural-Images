"""Create a dual-screen PDF with the existing slide above its private speaker notes.
Requires pypdf and matplotlib. Open the output with Pympress --notes=bottom.
"""
from pathlib import Path
from io import BytesIO
import hashlib
import re
import sys
from pypdf import PdfReader, PdfWriter, Transformation, PageObject
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "project28_beamer.pdf"
VI = "--vi" in sys.argv
SCRIPT = HERE / ("PRESENTATION_SCRIPT_VI.md" if VI else "PRESENTATION_SCRIPT.md")
OUT = HERE / ("Project28_Presenter_VI.pdf" if VI else "Project28_Presenter.pdf")
INK, MUTED, ACCENT = "#152b39", "#526776", "#9a1b3c"
matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def parse_script():
    s = SCRIPT.read_text("utf-8")
    parts = re.split(r"^### Slide (\d+) [\u2014-] (.+)$", s, flags=re.M)
    main = []
    for i in range(1, len(parts), 3):
        n, title, body = parts[i:i+3]
        body = re.split(r"^## ", body, maxsplit=1, flags=re.M)[0]
        timing = re.search(r"^\*\*(\d{2}:\d{2})[\u2013-](\d{2}:\d{2}) \| (.+?)\*\*$",body,re.M)
        assert timing, n
        beg, end = timing.group(1, 2)
        sec=lambda x: int(x.split(":")[0])*60+int(x.split(":")[1])
        duration=sec(end)-sec(beg)
        title = "Natural-Image Visual Comparison" if n == "9" else title
        paras=[line[2:].strip() for line in body.splitlines() if line.startswith("> ")]
        action=next((line.split(":*",1)[1].strip() for line in body.splitlines() if line.startswith("*Thao")),"")
        item={"n":int(n),"title":title,"begin":beg,"end":end,"duration":f"{duration//60}:{duration%60:02d}","paragraphs":paras,"action":action}
        if n=="18":
            demo=[]
            labels=(["Mở ứng dụng", "So sánh ảnh tự nhiên", "So sánh ảnh mặt", "Brain MRI", "Tải ảnh và quay lại"] if VI else ["Open the web app", "Natural RGB comparison", "Portrait comparison", "Brain MRI", "Download and return"])
            for l in body.splitlines():
                if re.match(r"^\| \d:\d{2}[\u2013-]\d:\d{2} \|",l):
                    tm,act,spoken=[z.strip() for z in l.strip("|").split("|")]
                    demo.append((tm,labels[len(demo)],spoken.strip(chr(34))))
            assert len(demo)==5
            item["demo"]=demo
        main.append(item)
    assert [m["n"] for m in main]==list(range(1,20))
    backup=[]
    for l in s.splitlines():
        if re.match(r"^\| B[1-5] \|",l):
            tag,question,answer=[z.strip() for z in l.strip("|").split("|")]
            backup.append({"n":19+int(tag[1:]),"tag":tag,"title":question,"paragraphs":[answer]})
    assert [x["tag"] for x in backup] == ["B1", "B2", "B3", "B4", "B5"]
    return main+backup


def notes_page(item, w, h):
    """Draw private notes in the lower half of a Pympress page."""
    fig = plt.figure(figsize=(w / 72, h / 72), dpi=72)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, w), ylim=(h, 0), frameon=False)
    ax.axis("off")
    renderer = fig.canvas.get_renderer()

    def wrap(text, size, width, bold=False):
        font = FontProperties(size=size, weight="bold" if bold else "normal")
        lines = []
        line = ""
        for word in text.split():
            candidate = (line + " " + word).strip()
            if renderer.get_text_width_height_descent(candidate, font, False)[0] > width:
                if not line:
                    raise ValueError(f"Unbreakable word in {item['title']}")
                lines.append(line)
                line = word
            else:
                line = candidate
        return lines + [line] if line else lines

    def draw(text, y, size, x=15, bold=False, color=INK, align="left"):
        ax.text(x, y, text, fontsize=size, va="top", ha=align, color=color,
                weight="bold" if bold else "normal", parse_math=False)

    ax.add_patch(Rectangle((0, 0), w, 4, color=ACCENT))
    timing = ("Chỉ dùng khi hỏi đáp" if VI else "Q&A only") if "tag" in item else (
        f"{item['begin']} - {item['end']}   ({item['duration']})")
    draw(item.get("tag", f"Slide {item['n']:02d}"), 12, 10, bold=True, color=ACCENT)
    draw(timing, 12, 10, w - 15, True, MUTED, "right")
    y = 31
    for line in wrap(item["title"], 13, w - 30, True):
        draw(line, y, 13, bold=True)
        y += 16
    ax.plot([15, w - 15], [y + 4] * 2, color="#ccd7dc", lw=1)
    y += 12
    blocks = item["paragraphs"]
    if "demo" in item:
        blocks = [f"{tm}  {label} — {spoken}" for tm, label, spoken in item["demo"]]
    cue = item.get("action", "")
    bottom = h - 10
    if cue:
        lines = wrap(("Thao tác · " if VI else "Cue · ") + cue, 9, w - 42)
        bottom -= 11 * len(lines) + 10
        ax.add_patch(Rectangle((15, bottom), w - 30, 11 * len(lines) + 10, color="#f3f6f7"))
        for i, line in enumerate(lines):
            draw(line, bottom + 5 + 11 * i, 9, 21, color=MUTED)
        bottom -= 5
    if not blocks:
        raise ValueError(f"Missing notes for {item['title']}")
    for halfpoints in range(27, 15, -1):
        size = halfpoints / 2
        rows = [wrap(text, size, w - 32) for text in blocks]
        if y + sum(len(lines) * size * 1.22 + 5 for lines in rows) <= bottom:
            break
    else:
        raise ValueError(f"Notes overflow for {item['title']}")
    for lines in rows:
        for line in lines:
            draw(line, y, size)
            y += size * 1.22
        y += 5
    buf = BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    buf.seek(0)
    return PdfReader(buf), size


def main():
    source=PdfReader(SOURCE); items=parse_script(); assert len(source.pages)==len(items)==24
    writer=PdfWriter(); sizes=[]
    for i,(slide,item) in enumerate(zip(source.pages,items),1):
        w,h=float(slide.mediabox.width),float(slide.mediabox.height)
        assert not slide.rotation and abs(w/h-16/9)<.01
        n,size=notes_page(item,w,h); sizes.append(size)
        page=PageObject.create_blank_page(width=w,height=h*2)
        page.merge_page(n.pages[0]);page.merge_transformed_page(slide,Transformation().translate(0,h),expand=False)
        writer.add_page(page)
    writer.add_metadata({"/Title":"Project 28 - Presenter View", "/Subject":"Private notes below each slide; Pympress notes position: bottom"})
    with OUT.open("wb") as f: writer.write(f)
    final=PdfReader(OUT); assert len(final.pages)==24
    for i,page in enumerate(final.pages):
        assert abs(float(page.mediabox.height)-2*float(source.pages[i].mediabox.height))<.01
        text=page.extract_text(); assert (items[i].get("tag") or f"Slide {i+1:02d}") in text, i+1
    print(f"Created {OUT.name}, {len(final.pages)} pages, note font sizes {sizes}")
    print("Audience SHA256:", hashlib.sha256(SOURCE.read_bytes()).hexdigest())

if __name__ == "__main__": main()
