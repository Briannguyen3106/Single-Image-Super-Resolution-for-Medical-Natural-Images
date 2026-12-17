"""Create a dual-screen PDF with the existing slide above its private speaker notes.
Requires pypdf and reportlab. Open the output with Pympress --notes=bottom.
"""
from pathlib import Path
from io import BytesIO
import html
import hashlib
import re
import sys
from pypdf import PdfReader, PdfWriter, Transformation, PageObject
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "project28_beamer.pdf"
VI = "--vi" in sys.argv
SCRIPT = HERE / ("PRESENTATION_SCRIPT_VI.md" if VI else "PRESENTATION_SCRIPT.md")
OUT = HERE / ("Project28_Presenter_VI.pdf" if VI else "Project28_Presenter.pdf")
fontdir = Path("C:/Windows/Fonts")
if (fontdir / "arial.ttf").is_file():
    pdfmetrics.registerFont(TTFont("Presenter", str(fontdir / "arial.ttf")))
    pdfmetrics.registerFont(TTFont("PresenterBold", str(fontdir / "arialbd.ttf")))
    FONT, BOLD = "Presenter", "PresenterBold"
else:
    FONT, BOLD = "Helvetica", "Helvetica-Bold"
INK, MUTED, ACCENT = HexColor("#152b39"), HexColor("#526776"), HexColor("#9a1b3c")
PANEL = HexColor("#f3f6f7")


def para(text, size, bold=False, color=INK, lead=None):
    return Paragraph(html.escape(text), ParagraphStyle("notes", fontName=BOLD if bold else FONT,
        fontSize=size, leading=lead or size * 1.18, textColor=color, spaceAfter=0))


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
        if n=="17":
            demo=[]
            labels=(["Mở ứng dụng", "So sánh ảnh tự nhiên", "So sánh ảnh mặt", "Brain MRI", "Tải ảnh và quay lại"] if VI else ["Open the web app", "Natural RGB comparison", "Portrait comparison", "Brain MRI", "Download and return"])
            for l in body.splitlines():
                if re.match(r"^\| \d:\d{2}[\u2013-]\d:\d{2} \|",l):
                    tm,act,spoken=[z.strip() for z in l.strip("|").split("|")]
                    demo.append((tm,labels[len(demo)],spoken.strip(chr(34))))
            assert len(demo)==5
            item["demo"]=demo
        elif n=="12" and not VI:
            # Include the additional report comparison requested after the initial script.
            # Add it once, without changing the other scripted paragraphs.
            if not any("nineteen point eight" in v or "19.8%" in v for v in paras):
                item["paragraphs"].append("Compared with SRResNet, the mean NME reduction is nineteen point eight percent.")
        main.append(item)
    assert [m["n"] for m in main]==list(range(1,19))
    backup=[]
    for l in s.splitlines():
        if re.match(r"^\| B[1-7] \|",l):
            tag,question,answer=[z.strip() for z in l.strip("|").split("|")]
            backup.append({"n":18+int(tag[1:]),"tag":tag,"title":question,"paragraphs":[answer]})
    assert len(backup)==7
    return main+backup


def fit_blocks(blocks, width, height, sizes, gap):
    for size in sizes:
        ps=[para(t,size, b, color, size*1.18) for t,b,color in blocks]
        hs=[p.wrap(width,height)[1] for p in ps]
        if sum(hs)+gap*(len(ps)-1)<=height:
            return ps,hs,size
    raise ValueError(f"Notes overflow: {blocks[0][0][:70]}")


def draw_blocks(c,ps,hs,x,y,gap):
    for p,h in zip(ps,hs):
        y-=h;p.drawOn(c,x,y);y-=gap
    return y+gap


def notes_page(item,w,h):
    buf=BytesIO(); c=canvas.Canvas(buf,pagesize=(w,h))
    c.setFillColor(white);c.rect(0,0,w,h,fill=1,stroke=0)
    c.setFillColor(ACCENT);c.rect(0,h-4,w,4,fill=1,stroke=0)
    margin=15; top=h-15
    tag=item.get("tag",f"Slide {item['n']:02d}")
    timing=("Chỉ dùng khi hỏi đáp" if VI else "Q&A only") if "tag" in item else f"{item['begin']} - {item['end']}   ({item['duration']})"
    c.setFont(BOLD,10);c.setFillColor(ACCENT);c.drawString(margin,top-8,tag)
    c.setFillColor(MUTED);c.drawRightString(w-margin,top-8,timing)
    title=para(item['title'],14,True,INK); _,th=title.wrap(w-2*margin,35); title.drawOn(c,margin,top-16-th)
    y=top-16-th-7
    c.setStrokeColor(HexColor("#ccd7dc"));c.line(margin,y,w-margin,y);y-=9
    bottom=12
    if "demo" in item:
        width=w-2*margin
        for size in [12.5,12,11.5,11,10.5,10,9.5]:
            ps=[]
            for tm,label,spoken in item['demo']:
                markup=f'<font name="{BOLD}" color="#9a1b3c">{html.escape(tm+"  "+label)}:</font> {html.escape(spoken)}'
                ps.append(Paragraph(markup,ParagraphStyle("demo",fontName=FONT,fontSize=size,leading=size*1.16,textColor=INK)))
            hs=[p.wrap(width,y-bottom)[1] for p in ps]
            if sum(hs)+5*(len(ps)-1)<=y-bottom: break
        else: raise ValueError("Demo overflow")
        draw_blocks(c,ps,hs,margin,y,5)
        min_size=size
    else:
        action=item.get('action',''); aw=w-2*margin-12
        action_p=para(("Thao tác: " if VI else "Cue: ")+action,9.8,False,MUTED) if action else None
        ah=action_p.wrap(aw,100)[1] if action_p else 0
        if action_p:
            c.setFillColor(PANEL);c.roundRect(margin,bottom,w-2*margin,ah+9,4,fill=1,stroke=0)
            action_p.drawOn(c,margin+6,bottom+4)
            bottom+=ah+15
        blocks=[(t,False,INK) for t in item['paragraphs']]
        ps,hs,min_size=fit_blocks(blocks,w-2*margin,y-bottom,[13.5,13,12.5,12,11.5,11,10.5,10],6)
        end=draw_blocks(c,ps,hs,margin,y,6)
        assert end>=bottom-0.1,(item['n'],end,bottom)
    c.showPage();c.save();buf.seek(0)
    return PdfReader(buf),min_size


def main():
    source=PdfReader(SOURCE); items=parse_script(); assert len(source.pages)==len(items)==25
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
    final=PdfReader(OUT); assert len(final.pages)==25
    for i,page in enumerate(final.pages):
        assert abs(float(page.mediabox.height)-2*float(source.pages[i].mediabox.height))<.01
        text=page.extract_text(); assert (items[i].get("tag") or f"Slide {i+1:02d}") in text, i+1
    print(f"Created {OUT.name}, {len(final.pages)} pages, note font sizes {sizes}")
    print("Audience SHA256:", hashlib.sha256(SOURCE.read_bytes()).hexdigest())

if __name__ == "__main__": main()
