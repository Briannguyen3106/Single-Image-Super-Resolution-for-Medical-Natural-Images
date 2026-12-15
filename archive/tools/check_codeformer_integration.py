"""Bounded opt-in real inference and file-backed Chrome checks, no training/benchmark."""
import argparse
import html as html_module
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUTPUT = ROOT / "outputs/local_web_validation/codeformer_20261203"
REGIONS = [(232, 151, 273, 203), (281, 184, 330, 242)]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def real_check():
    import numpy as np
    from PIL import Image, ImageDraw
    from local_sr.app import JobStore

    image = Image.open(ROOT / "data/DIV2K/DIV2K_valid_LR_bicubic/X4/0860x4.png").convert("RGB")
    store = JobStore(OUTPUT / "jobs", experimental_faces=True)
    try:
        job = store.submit(image, ["srgan", "gfpgan", "codeformer"], "0860x4.png",
                           face_regions=REGIONS, face_source="srgan", codeformer_weight=0.5)
        print("Queued real job", job["id"], flush=True)
        store.executor.shutdown(wait=True)
        report = store.get(job["id"])
        assert report["status"] == "done", report
        folder = store.jobs[job["id"]].folder
        background = Image.open(folder / "srgan.png").convert("RGB")
        mask = np.zeros((background.height, background.width), dtype=bool)
        for x0, y0, x1, y1 in REGIONS:
            mask[y0*4:y1*4, x0*4:x1*4] = True
        checks = []

        def check(name, restored, details):
            assert restored.size == background.size == (2040, 1536)
            delta = np.any(np.array(restored) != np.array(background), axis=2)
            record = {"name": name, "outside_changed_pixels": int(delta[~mask].sum()),
                      "inside_changed_pixels": int(delta[mask].sum()),
                      "faces_restored": details["faces_restored"], "device": store.codeformer_runner.device,
                      "face_source": details["face_source"], "fidelity_weight": details.get("fidelity_weight")}
            assert record["outside_changed_pixels"] == 0, record
            assert record["inside_changed_pixels"] > 0 and record["faces_restored"] == 2, record
            checks.append(record)

        for result in report["results"]:
            if result["method"] != "srgan":
                check(result["method"], Image.open(folder / (result["method"] + ".png")).convert("RGB"), result)
        runner = store.codeformer_runner
        for source, weight in [("srgan", 0.0), ("srgan", 1.0), ("lr", 0.5)]:
            print(f"Checking CodeFormer source={source} w={weight}", flush=True)
            restored, details = runner.run(image, background, lambda *_: None,
                                           regions=REGIONS, face_source=source, fidelity_weight=weight)
            name = f"codeformer_{source}_w{weight}"
            restored.save(OUTPUT / (name + ".png"))
            check(name, restored, details)
        columns = [("LR x4", image.resize(background.size, Image.Resampling.NEAREST)),
                   ("SRGAN", background), ("GFPGAN", Image.open(folder / "gfpgan.png")),
                   ("CodeFormer w=0.5", Image.open(folder / "codeformer.png")),
                   ("HR", Image.open(folder / "hr.png"))]
        sheet = Image.new("RGB", (250 * len(columns), 300 * len(REGIONS)), "white")
        draw = ImageDraw.Draw(sheet)
        for row, box in enumerate(REGIONS):
            for col, (label, source_image) in enumerate(columns):
                crop = source_image.crop(tuple(value * 4 for value in box))
                draw.text((col * 250 + 8, row * 300 + 8), label, fill="black")
                sheet.paste(crop, (col * 250 + 8, row * 300 + 32))
        sheet.save(OUTPUT / "faces_0860.png")
        result = {"job": report, "checks": checks, "scope": "Real checkpoints and JobStore worker; no live HTTP; 0860 is a previously inspected diagnostic image, not a holdout; no quality metrics or benchmark"}
        write_json(OUTPUT / "real.json", result)
        print(json.dumps(checks, indent=2), flush=True)
    finally:
        store.close()


def browser_check():
    # Real scripts/CSS with deterministic API fixtures, independent of local socket restrictions.
    from PIL import Image
    from tools.check_local_web_display import data_url

    image_url = data_url(Image.new("RGB", (32, 24), (160, 180, 220)))
    high_url = data_url(Image.new("RGB", (128, 96), (180, 200, 240)))
    page_html = (ROOT / "local_sr/experimental_static/index.html").read_text(encoding="utf-8")
    page_html = page_html.replace('"/static/', '"' + (ROOT / "local_sr/experimental_static").as_uri() + "/")
    stub = """
    window.requests=[];
    window.fetch=async (url) => {
      if(url==='/api/health') return {ok:true,json:async()=>({features:{multiple_methods:true,gfpgan:true,codeformer:true,gfpgan_source:true,gfpgan_regions:true},gfpgan:{ready:true},codeformer:{ready:true}})};
      const query=new URL(url, 'http://localhost').searchParams;
      window.requests.push([...query.entries()]);
      return {ok:true,json:async()=>({status:'done',progress:1,message:'fixture done',input:{width:32,height:24,url:LOW},
        reference:{width:128,height:96,url:HIGH,dataset:'fixture',image_id:'fixture'},
        results:['srgan','gfpgan','codeformer'].map(method=>({method,width:128,height:96,url:HIGH,download_url:HIGH,elapsed_seconds:1,device:'cpu',faces_restored:2,face_source:query.get('face_source'),fidelity_weight:Number(query.get('codeformer_weight'))}))})};
    };
    """.replace("url:LOW", "url:" + json.dumps(image_url)).replace("url:HIGH", "url:" + json.dumps(high_url)).replace("download_url:HIGH", "download_url:" + json.dumps(high_url))
    page_html = page_html.replace("<head>", "<head><script>" + stub + "</script>")
    script = """
    window.addEventListener('load', async()=>{
      try {
        const assert=(value,message)=>{if(!value)throw Error(message)};
        selected=new File(['fixture'],'fixture.png',{type:'image/png'});
        sourceURL=LOW; sourceSize={width:32,height:24};
        facePicker.selectedRegions=[[0,0,8,8],[16,0,24,8]];
        document.querySelectorAll('input[name="methods"]').forEach(input=>{input.checked=['srgan','gfpgan','codeformer'].includes(input.value)});
        setBusy(false);
        assert(!document.getElementById('face-source').disabled,'source disabled');
        assert(!document.getElementById('codeformer-weight').disabled,'weight disabled');
        for(const weight of ['0','0.5','1']) {
          document.getElementById('codeformer-weight').value=weight;
          document.getElementById('codeformer-weight').dispatchEvent(new Event('change'));
          await processImage();
          const sent=new URLSearchParams(requests.at(-1));
          assert(sent.get('codeformer_weight')===weight,'weight not submitted');
          assert(sent.get('face_source')==='srgan','source not submitted');
          assert(sent.getAll('face_regions').length===8,'regions not submitted');
        }
        await Promise.all([...document.querySelectorAll('.viewport img')].map(im=>im.decode()));
        const cards=[...document.querySelectorAll('.image-card')];
        assert(cards.length===5,'wrong card count');
        assert(cards.at(-1).querySelector('strong').textContent==='HR tham chiếu','HR not last');
        const tops=cards.map(card=>card.getBoundingClientRect().top);
        assert(tops.every(top=>Math.abs(top-tops[0])<1),'cards wrapped');
        const viewportTops=[...document.querySelectorAll('.viewport')].map(v=>v.getBoundingClientRect().top);
        assert(viewportTops.every(top=>Math.abs(top-viewportTops[0])<1),'images not vertically aligned');
        document.getElementById('zoom100').click();
        const widths100=[...document.querySelectorAll('.viewport img')].map(im=>im.getBoundingClientRect().width*devicePixelRatio);
        document.getElementById('zoom200').click();
        const widths200=[...document.querySelectorAll('.viewport img')].map(im=>im.getBoundingClientRect().width*devicePixelRatio);
        assert(widths100.every(w=>Math.abs(w-128)<0.05)&&widths200.every(w=>Math.abs(w-256)<0.05),'wrong zoom');
        document.getElementById('codeformer-weight').dispatchEvent(new Event('change'));
        assert(document.querySelectorAll('.image-card').length===2,'old results not cleared');
        await processImage();
        const report={ok:true,source:'srgan',regions:2,weights:['0','0.5','1'],order:cards.map(card=>card.querySelector('strong').textContent),viewportTops,widths100,widths200,oldResultsCleared:true,scope:'real Chrome and production UI; stubbed API, not model inference'};
        const marker=document.createElement('pre');marker.id='codeformer-check';marker.hidden=true;marker.textContent=JSON.stringify(report);document.body.append(marker);
      }catch(error){const marker=document.createElement('pre');marker.id='codeformer-check';marker.textContent=JSON.stringify({ok:false,error:String(error)});document.body.append(marker)}
    });
    """.replace("sourceURL=LOW", "sourceURL=" + json.dumps(image_url))
    page = OUTPUT / "browser.html"
    page.write_text(page_html.replace("</body>", "<script>" + script + "</script></body>"), encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="sr-codeformer-browser-") as profile:
        command = [r"C:\Program Files\Google\Chrome\Application\chrome.exe", "--headless", "--disable-gpu", "--no-sandbox", "--no-first-run", "--allow-file-access-from-files", "--window-size=1600,1800", "--force-device-scale-factor=1.25", "--virtual-time-budget=2500", f"--user-data-dir={profile}", f"--screenshot={OUTPUT / 'browser.png'}", "--dump-dom", page.as_uri()]
        run = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=35, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    (OUTPUT / "browser.dom.html").write_text(run.stdout, encoding="utf-8")
    (OUTPUT / "browser.stderr.txt").write_text(run.stderr, encoding="utf-8")
    match = re.search(r'<pre id="codeformer-check"[^>]*>(.*?)</pre>', run.stdout)
    assert match, run.stderr[-1000:]
    report = json.loads(html_module.unescape(match.group(1)))
    write_json(OUTPUT / "browser.json", report)
    assert report["ok"], report
    print(json.dumps(report, ensure_ascii=False, indent=2))


def http_check(base):
    import time
    import urllib.parse
    import urllib.request
    import numpy as np
    from PIL import Image

    folder = OUTPUT / "http"
    folder.mkdir(exist_ok=True)
    def fetch(path):
        with urllib.request.urlopen(base + path, timeout=15) as response:
            return json.loads(response.read())
    health = fetch("/api/health")
    assert health["codeformer"]["ready"], health
    query = urllib.parse.urlencode({"filename": "0860x4.png", "methods": ["srgan", "gfpgan", "codeformer"],
                                   "face_regions": [value for box in REGIONS for value in box],
                                   "face_source": "srgan", "codeformer_weight": 0.5}, doseq=True)
    data = (ROOT / "data/DIV2K/DIV2K_valid_LR_bicubic/X4/0860x4.png").read_bytes()
    request = urllib.request.Request(base + "/api/jobs?" + query, data=data,
                                     headers={"Content-Type": "application/octet-stream"})
    with urllib.request.urlopen(request, timeout=15) as response:
        assert response.status == 202
        job = json.loads(response.read())
    print("HTTP job", job["id"], flush=True)
    deadline = time.monotonic() + 180
    while job["status"] not in {"done", "error"}:
        if time.monotonic() >= deadline:
            raise RuntimeError("HTTP job timed out")
        time.sleep(0.5)
        job = fetch("/api/jobs/" + job["id"])
    assert job["status"] == "done", job
    downloads = []
    for item in job["results"]:
        with urllib.request.urlopen(base + item["download_url"], timeout=15) as response:
            assert "attachment" in response.headers["Content-Disposition"]
            path = folder / (item["method"] + ".png")
            path.write_bytes(response.read())
            with Image.open(path) as image:
                assert image.size == (2040, 1536) and image.mode == "RGB"
            downloads.append(item["method"])
    background = np.array(Image.open(folder / "srgan.png"))
    actual = np.array(Image.open(folder / "codeformer.png"))
    mask = np.zeros(background.shape[:2], dtype=bool)
    for x0, y0, x1, y1 in REGIONS:
        mask[y0*4:y1*4, x0*4:x1*4] = True
    assert np.array_equal(actual[~mask], background[~mask])
    report = {"base": base, "health": health, "job": job, "downloads": downloads,
              "outside_changed_pixels": int(np.any(actual != background, axis=2)[~mask].sum()),
              "scope": "Actual HTTP upload/queue/poll/model inference/PNG attachment downloads on local validation server"}
    write_json(OUTPUT / "http.json", report)
    print("HTTP upload, inference, HR reference and 3 PNG downloads passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", help="Run bounded inference on 0860 with existing checkpoints")
    parser.add_argument("--browser", action="store_true", help="Inspect production UI with stubbed API in Chrome")
    parser.add_argument("--http", metavar="BASE_URL", help="Run bounded real job against an already running validation server")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.real:
        real_check()
    if args.browser:
        browser_check()
    if args.http:
        http_check(args.http.rstrip("/"))
