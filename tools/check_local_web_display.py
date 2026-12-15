"""Inspect saved HR pixels and real Chromium rendering without running SR models."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def data_url(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def check_hr(output):
    from local_sr.app import create_app
    from starlette.requests import Request
    app = create_app(output_root=output / "api")
    checks = []
    try:
        preview = next(route.endpoint for route in app.routes if route.path == "/api/reference")
        asset = next(route.endpoint for route in app.routes if route.path == "/api/references/{preview_id}/hr.png")
        for split, image_id in [("train", "0001"), ("valid", "0801"), ("valid", "0860")]:
            lr = ROOT / f"data/DIV2K/DIV2K_{split}_LR_bicubic/X4/{image_id}x4.png"
            async def receive():
                return {"type": "http.request", "body": lr.read_bytes(), "more_body": False}
            request = Request({"type": "http", "method": "POST", "path": "/api/reference", "headers": [(b"content-type", b"application/octet-stream")]}, receive)
            coroutine = preview(request, filename=lr.name)
            try:
                coroutine.send(None)
                raise AssertionError("Unexpected asynchronous I/O")
            except StopIteration as finished:
                meta = finished.value["reference"]
            finally:
                coroutine.close()
            response = asset(meta["url"].split("/")[-2])
            assert response.status_code == 200
            actual = np.asarray(Image.open(response.path).convert("RGB"))
            with Image.open(ROOT / "data/DIV2K" / meta["hr_source"]) as high:
                expected = np.asarray(high.convert("RGB"))[:meta["height"], :meta["width"]]
            difference = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
            assert difference.max() == 0, image_id
            checks.append({"image_id": image_id, "size": [meta["width"], meta["height"]], "max_pixel_difference": int(difference.max()), "crop_box": meta["crop_box"]})
    finally:
        app.state.jobs.close()
    return checks


def check_browser(output, browser, label):
    # Alternating single-pixel columns reveal resampling that natural images can hide.
    pixels = np.tile((np.arange(128) % 2 * 255).astype(np.uint8), (128, 1))
    target = Image.fromarray(pixels).convert("RGB")
    low = target.resize((32, 32), Image.Resampling.NEAREST)
    html = (ROOT / "local_sr/static/index.html").read_text(encoding="utf-8")
    html = html.replace('"/static/', '"' + (ROOT / "local_sr/static").as_uri() + "/")
    html = html.replace("<head>", "<head><script>window.fetch = async () => ({ok:true, json:async () => ({gfpgan:{ready:false}})});</script>")
    script = """
    window.addEventListener('load', async () => {
      sourceSize = {width:32, height:32};
      render([{method:'input', width:32, height:32, url:LOW},
              {method:'hr', width:128, height:128, url:HIGH, dataset:'fixture', image_id:'stripes'}]);
      await Promise.all([...document.querySelectorAll('.viewport img')].map(im => im.decode()));
      document.getElementById('zoom100').click();
      await new Promise(resolve => setTimeout(resolve, 100));
      const image = document.querySelectorAll('.viewport img')[1];
      const r = image.getBoundingClientRect();
      const report = {dpr:devicePixelRatio, rect:{x:r.x,y:r.y,width:r.width,height:r.height}, natural:[image.naturalWidth,image.naturalHeight], rendering:getComputedStyle(image).imageRendering,
        panelWidths100:[...document.querySelectorAll('.viewport img')].map(im => im.getBoundingClientRect().width * devicePixelRatio),
        hrDownload:document.querySelector('.image-card:last-child .image-info a')?.download};
      document.getElementById('zoom200').click();
      report.panelWidths200=[...document.querySelectorAll('.viewport img')].map(im => im.getBoundingClientRect().width * devicePixelRatio);
      document.getElementById('fit').click();
      report.fitInside=[...document.querySelectorAll('.viewport')].every(v => v.querySelector('img').getBoundingClientRect().width <= v.clientWidth);
      document.getElementById('zoom100').click();
      const marker=document.createElement('pre');marker.id='display-check';marker.hidden=true;marker.textContent=JSON.stringify(report);document.body.append(marker);
    });
    """.replace("url:LOW", "url:" + json.dumps(data_url(low))).replace("url:HIGH", "url:" + json.dumps(data_url(target)))
    html = html.replace("</body>", "<script>" + script + "</script></body>")
    page = output / f"{label}.html"
    page.write_text(html, encoding="utf-8")
    results = []
    for dpr in [1, 1.25, 1.5]:
        screenshot = output / f"{label}_dpr{dpr}.png"
        with tempfile.TemporaryDirectory(prefix="sr-display-browser-") as profile:
            command = [str(browser), "--headless", "--disable-gpu", "--no-sandbox", "--no-first-run", "--noerrdialogs", "--disable-breakpad", "--disable-crash-reporter", "--allow-file-access-from-files", "--force-color-profile=srgb", f"--force-device-scale-factor={dpr}", "--window-size=1600,1300", "--virtual-time-budget=1500", f"--user-data-dir={profile}", f"--screenshot={screenshot.resolve()}", "--dump-dom", page.resolve().as_uri()]
            run = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=35, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        (output / f"{label}_dpr{dpr}.stderr.txt").write_text(run.stderr, encoding="utf-8")
        (output / f"{label}_dpr{dpr}.dom.html").write_text(run.stdout, encoding="utf-8")
        import re
        match = re.search(r'<pre id="display-check"[^>]*>(.*?)</pre>', run.stdout)
        if not match:
            raise RuntimeError(f"Browser did not finish verification: {run.stderr[-800:]}")
        report = json.loads(match.group(1))
        rect = report["rect"]
        # Stay inside the image and exclude borders. Count colors introduced by scaling.
        x, y = round(rect["x"] * dpr), round(rect["y"] * dpr)
        width, height = round(rect["width"] * dpr), round(rect["height"] * dpr)
        with Image.open(screenshot) as shot:
            crop = shot.convert("RGB").crop((x+20, y+20, x+width-20, y+height-20))
            values = np.asarray(crop)
            report["physical_size"] = [width, height]
            report["intermediate_pixels"] = int(np.count_nonzero((values[:, :, 0] != 0) & (values[:, :, 0] != 255)))
            report["sample_pixel_count"] = int(values.shape[0] * values.shape[1])
            crop.save(output / f"{label}_dpr{dpr}_crop.png")
        results.append(report)
        if label == "after":
            assert report["physical_size"] == [128, 128], report
            assert all(abs(width-128) < 0.05 for width in report["panelWidths100"]), report
            assert all(abs(width-256) < 0.05 for width in report["panelWidths200"]), report
            assert report["fitInside"] and report["hrDownload"] == "HR_stripes.png", report
            assert report["intermediate_pixels"] == 0, report
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="current")
    parser.add_argument("--browser", type=Path, default=Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"))
    args = parser.parse_args()
    output = ROOT / "outputs/local_web_validation/display_20261125"
    output.mkdir(parents=True, exist_ok=True)
    result = {"hr": check_hr(output), "browser": check_browser(output, args.browser, args.label), "scope": "Direct production endpoints and real headless Chromium, file-backed app scripts and synthetic stripes. No ASGI/live HTTP, no model inference, no training/benchmark."}
    (output / f"{args.label}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
