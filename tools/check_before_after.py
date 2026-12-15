"""Real Chrome mouse/touch/keyboard and pixel checks with fixed API fixtures; no model run."""
import base64
from io import BytesIO
import json
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request

from PIL import Image
import websocket

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/local_web_validation/before_after_20261210"


class Chrome:
    def __init__(self, connection):
        self.connection = connection
        self.sequence = 0
        self.errors = []

    def call(self, method, **params):
        self.sequence += 1
        token = self.sequence
        self.connection.send(json.dumps({"id": token, "method": method, "params": params}))
        while True:
            response = json.loads(self.connection.recv())
            if response.get("method") == "Runtime.exceptionThrown":
                self.errors.append(response["params"]["exceptionDetails"])
            if response.get("id") != token:
                continue
            if "error" in response:
                raise RuntimeError(response["error"])
            return response.get("result", {})

    def evaluate(self, expression):
        result = self.call("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"])
        return result["result"].get("value")

    def mouse(self, kind, x, y, **options):
        return self.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, **options)

    def click(self, x, y):
        self.mouse("mouseMoved", x, y)
        self.mouse("mousePressed", x, y, button="left", clickCount=1)
        self.mouse("mouseReleased", x, y, button="left", clickCount=1)

    def key(self, key, code):
        for kind in ["keyDown", "keyUp"]:
            self.call("Input.dispatchKeyEvent", type=kind, key=key, code=key, windowsVirtualKeyCode=code)

    def rectangle(self, selector):
        return self.evaluate(f"(() => {{const r=document.querySelector({json.dumps(selector)}).getBoundingClientRect();return {{x:r.x,y:r.y,width:r.width,height:r.height}}}})()")

    def screenshot(self, name):
        raw = base64.b64decode(self.call("Page.captureScreenshot", format="png")["data"])
        (OUTPUT / name).write_bytes(raw)
        return Image.open(BytesIO(raw)).convert("RGB")


def image_url(color, size):
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def fixture_page():
    low, high, hr = image_url((210, 40, 50), (192, 128)), image_url((20, 100, 210), (768, 512)), image_url((50, 160, 80), (768, 512))
    page = (ROOT / "local_sr/static/index.html").read_text(encoding="utf-8")
    page = page.replace('"/static/', '"' + (ROOT / "local_sr/static").as_uri() + "/")
    stub = """
    window.fixtureLow=LOW;window.sent=[];
    window.fetch=async url=>{
      const reference={width:768,height:512,url:HR,dataset:'fixture',image_id:'fixture'};
      if(url==='/api/health')return {ok:true,json:async()=>({features:{multiple_methods:true},models:{srgan_face20k:{checkpoint_exists:true}},methods:['srresnet','srgan','srgan_face20k','bicubic']})};
      if(url.startsWith('/api/reference'))return {ok:true,json:async()=>({reference,message:'fixture reference'})};
      sent.push(url);
      const methods=new URL(url,'http://localhost').searchParams.getAll('methods');
      return {ok:true,json:async()=>({status:'done',progress:1,message:'fixture done',input:{width:192,height:128,url:LOW},reference,
        results:methods.map(method=>({method,width:768,height:512,url:HIGH,download_url:'/api/jobs/fixture/'+method+'.png?download=1',elapsed_seconds:0.5,device:'cpu'}))})};
    };
    """.replace("LOW", json.dumps(low)).replace("HIGH", json.dumps(high)).replace("HR", json.dumps(hr))
    target = OUTPUT / "fixture.html"
    target.write_text(page.replace("<head>", "<head><script>" + stub + "</script>"), encoding="utf-8")
    return target


def verify(browser):
    browser.evaluate("""(async()=>{
      const data=Uint8Array.from(atob(fixtureLow.split(',')[1]),c=>c.charCodeAt(0));
      await chooseFile(new File([data],'fixture.png',{type:'image/png'}));
      await processImage();
      await Promise.all([beforeAfter.before.decode(),beforeAfter.after.decode()]);
      await new Promise(resolve=>setTimeout(resolve,100));
    })()""")
    assert browser.evaluate("chosenMethods().join(',')==='srgan_face20k' && !document.querySelector('.advanced-methods').open")
    assert browser.evaluate("beforeAfter.ready && !document.getElementById('before-after').hidden && document.getElementById('comparison').hidden")
    assert browser.evaluate("beforeAfter.download.getAttribute('href')==='/api/jobs/fixture/srgan_face20k.png?download=1'")
    browser.evaluate("beforeAfter.viewport.scrollIntoView({block:'center'})")
    browser.evaluate("""window.pointerLog=[];for(const type of ['pointerdown','pointerup','pointermove','gotpointercapture','lostpointercapture']){
      window.addEventListener(type,event=>pointerLog.push({type,id:event.pointerId,target:event.target.className,pointer:beforeAfter.pointer,captured:beforeAfter.stage.hasPointerCapture(event.pointerId),x:event.clientX,buttons:event.buttons}));
    }""")
    time.sleep(0.1)
    bounds = browser.rectangle(".wipe-stage")
    results = {"defaultFace20k": True, "defaultWipe": True, "pixels": [], "mouse": [], "keyboard": [], "touch": []}

    def split():
        return browser.evaluate("beforeAfter.split")

    def drag(fraction):
        r = browser.rectangle(".wipe-stage")
        grip = browser.rectangle(".wipe-slider")
        y = r["y"] + r["height"] * 0.7
        browser.mouse("mousePressed", grip["x"] + grip["width"] / 2, y, button="left", clickCount=1)
        browser.mouse("mouseMoved", r["x"] + r["width"] * fraction, y, buttons=1)
        browser.mouse("mouseReleased", r["x"] + r["width"] * fraction, y, button="left", clickCount=1)
        value = split()
        if abs(value - min(100, max(0, fraction * 100))) >= 0.6:
            browser.screenshot("drag_failure.png")
            context = browser.evaluate(f"({{width:innerWidth,height:innerHeight,element:document.elementFromPoint({r['x']+r['width']*fraction},{y})?.outerHTML.slice(0,250),events:pointerLog.slice(-25)}})")
            raise AssertionError({"split": value, "target": fraction, "stage": r, "context": context, "errors": browser.errors})
        assert browser.evaluate("beforeAfter.pointer===null")
        results["mouse"].append(value)

    for fraction in [0.25, 0.75, -0.05, 1.05, 0.5]:
        drag(fraction)
        if fraction not in [-0.05, 1.05, 0.5]:
            continue
        shot = browser.screenshot(f"split_{round(split())}.png")
        r = browser.rectangle(".wipe-stage")
        dpr = browser.evaluate("devicePixelRatio")
        colors = [shot.getpixel((round((r["x"] + r["width"] * x) * dpr), round((r["y"] + r["height"] * 0.35) * dpr))) for x in [0.1, 0.9]]
        expected = [(20, 100, 210)] * 2 if split() == 0 else [(210, 40, 50)] * 2 if split() == 100 else [(210, 40, 50), (20, 100, 210)]
        assert colors == expected, (split(), colors, expected)
        results["pixels"].append({"split": split(), "left": colors[0], "right": colors[1]})
    browser.key("Home", 36)
    assert split() == 0
    browser.key("ArrowRight", 39)
    assert split() > 0
    results["keyboard"].append(split())
    browser.key("End", 35)
    assert split() == 100
    reset = browser.rectangle(".wipe-reset")
    browser.click(reset["x"] + reset["width"] / 2, reset["y"] + reset["height"] / 2)
    assert split() == 50
    results["reset"] = True

    for button, expected in [("zoom100", 768), ("zoom200", 1536)]:
        browser.evaluate(f"document.getElementById('{button}').click()")
        dimensions = browser.evaluate("[beforeAfter.before,beforeAfter.after].map(im=>{const r=im.getBoundingClientRect();return {x:r.x,y:r.y,w:r.width*devicePixelRatio,h:r.height*devicePixelRatio}})")
        assert dimensions[0] == dimensions[1], dimensions
        assert abs(dimensions[0]["w"] - expected) < 0.05, dimensions
        results[button] = dimensions
    browser.evaluate("beforeAfter.viewport.scrollLeft=120")
    stage, viewport = browser.rectangle(".wipe-stage"), browser.rectangle(".wipe-viewport")
    x, y = viewport["x"] + viewport["width"] * 0.6, viewport["y"] + viewport["height"] * 0.6
    browser.click(x, y)
    assert abs(split() - (x - stage["x"]) * 100 / stage["width"]) < 0.6
    results["scrollCoordinates"] = True

    browser.evaluate("document.getElementById('view-grid').click()")
    assert browser.evaluate("document.getElementById('before-after').hidden && !document.getElementById('comparison').hidden && displayed.at(-1).method==='hr'")
    results["gridAndHR"] = True
    browser.evaluate("document.getElementById('view-wipe').click();document.getElementById('fit').click();beforeAfter.setSplit(50)")
    browser.call("Emulation.setDeviceMetricsOverride", width=420, height=900, deviceScaleFactor=2, mobile=True)
    browser.call("Emulation.setTouchEmulationEnabled", enabled=True, maxTouchPoints=1)
    browser.evaluate("beforeAfter.viewport.scrollIntoView({block:'center'});applyZoom()")
    time.sleep(0.15)
    stage = browser.rectangle(".wipe-stage")
    y = stage["y"] + stage["height"] * 0.7
    for kind, fraction in [("touchStart", 0.5), ("touchMove", 0.75)]:
        browser.call("Input.dispatchTouchEvent", type=kind, touchPoints=[{"x": stage["x"] + stage["width"] * fraction, "y": y, "id": 0}])
    browser.call("Input.dispatchTouchEvent", type="touchEnd", touchPoints=[])
    assert abs(split() - 75) < 0.6, split()
    results["touch"].append(split())
    browser.screenshot("mobile.png")
    stage = browser.rectangle(".wipe-stage")
    browser.call("Input.dispatchTouchEvent", type="touchStart", touchPoints=[{"x": stage["x"] + stage["width"] * split() / 100, "y": y, "id": 0}])
    browser.call("Input.dispatchTouchEvent", type="touchCancel", touchPoints=[])
    assert browser.evaluate("beforeAfter.pointer===null")
    results["touchCancel"] = True
    browser.evaluate("render(sourceCards())")
    assert browser.evaluate("!beforeAfter.ready && document.getElementById('before-after').hidden && document.getElementById('view-wipe').disabled && !beforeAfter.download.hasAttribute('href')")
    results["staleResultCleared"] = True
    browser.evaluate("""(async()=>{
      for(const name of ['srresnet','bicubic']){
        document.querySelectorAll('input[name=methods]').forEach(input=>{input.checked=input.value===name});
        await processImage();
        if(beforeAfter.ready||!document.getElementById('before-after').hidden)throw Error('wrong model shown as SRGAN');
      }
    })()""")
    results["nonSRGANUsesGrid"] = True
    browser.evaluate("""(async()=>{
      const pending=beforeAfter.setPair({url:fixtureLow,width:192,height:128},{url:document.querySelector('.viewport img').src,width:768,height:512});
      beforeAfter.clear();await pending;
      if(beforeAfter.ready||!beforeAfter.root.hidden)throw Error('cancelled image load reappeared');
    })()""")
    results["pendingLoadCancelled"] = True
    assert not browser.errors, browser.errors
    results["errors"] = browser.errors
    return results


def saved_result_preview(browser):
    folder = ROOT / "outputs/local_web_validation/codeformer_20261203/jobs/53a55e16ed3a49d9a8b4077268e75eca"
    if not all((folder / name).is_file() for name in ["input.png", "srgan.png", "hr.png", "metadata.json"]):
        return None
    # Reuse previously verified PNGs for visual inspection; do not run any model.
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    input_item = {"method": "input", **metadata["input"], "url": (folder / "input.png").as_uri()}
    result = next(item for item in metadata["results"] if item["method"] == "srgan")
    result = {**result, "url": (folder / "srgan.png").as_uri(), "download_url": (folder / "srgan.png").as_uri()}
    high = {"method": "hr", **metadata["reference"], "url": (folder / "hr.png").as_uri()}
    page = (ROOT / "local_sr/static/index.html").read_text(encoding="utf-8")
    page = page.replace('"/static/', '"' + (ROOT / "local_sr/static").as_uri() + "/")
    target = OUTPUT / "saved_result_preview.html"
    target.write_text(page, encoding="utf-8")
    browser.call("Emulation.setDeviceMetricsOverride", width=1600, height=1200, deviceScaleFactor=1.25, mobile=False)
    browser.call("Emulation.setTouchEmulationEnabled", enabled=False)
    browser.call("Page.navigate", url=target.as_uri())
    deadline = time.monotonic() + 10
    while not browser.evaluate("document.readyState==='complete' && typeof BeforeAfterViewer!=='undefined'"):
        if time.monotonic() > deadline:
            raise RuntimeError("Preview did not load")
        time.sleep(0.1)
    items = json.dumps([input_item, result, high])
    browser.evaluate(f"""(async()=>{{
      const items={items};sourceSize={{width:items[0].width,height:items[0].height}};
      sourceURL=items[0].url;reference=items[2];render(items);
      document.getElementById('file-info').textContent='0860x4.png · 510 × 384 px';
      setStatus('Ảnh đã xử lý bằng SRGAN. Kéo thanh để xem trước và sau.');
      await Promise.all([beforeAfter.before.decode(),beforeAfter.after.decode()]);
      beforeAfter.viewport.scrollIntoView({{block:'center'}});
    }})()""")
    browser.screenshot("saved_result_preview.png")
    return {"source_job": metadata["id"], "scope": "Existing input/SRGAN/HR PNGs rendered in new UI; no new inference"}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    page = fixture_page()
    with tempfile.TemporaryDirectory(prefix="sr-wipe-chrome-") as profile:
        with (OUTPUT / "chrome.stderr.txt").open("w", encoding="utf-8") as log:
            process = subprocess.Popen([
                r"C:\Program Files\Google\Chrome\Application\chrome.exe", "--headless", "--disable-gpu",
                "--no-sandbox", "--no-first-run", "--allow-file-access-from-files", "--remote-debugging-port=0",
                "--window-size=1600,1200", "--force-device-scale-factor=1.25", f"--user-data-dir={profile}", "about:blank"],
                stdout=subprocess.DEVNULL, stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            connection = None
            try:
                deadline = time.monotonic() + 20
                port_file = Path(profile) / "DevToolsActivePort"
                while not port_file.exists():
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("Chrome did not start")
                    time.sleep(0.1)
                port = port_file.read_text().splitlines()[0]
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=5) as response:
                    target = next(item for item in json.load(response) if item["type"] == "page")
                connection = websocket.create_connection(target["webSocketDebuggerUrl"], suppress_origin=True, timeout=15)
                browser = Chrome(connection)
                browser.call("Runtime.enable")
                browser.call("Page.enable")
                browser.call("Page.navigate", url=page.as_uri())
                while not browser.evaluate("document.readyState==='complete' && typeof BeforeAfterViewer!=='undefined'"):
                    if time.monotonic() > deadline:
                        raise RuntimeError("Page did not finish loading")
                    time.sleep(0.1)
                report = verify(browser)
                report["savedResultPreview"] = saved_result_preview(browser)
                report["scope"] = "Production HTML/JS/CSS in real Chrome; native mouse/touch/keyboard through CDP and screenshot pixels; API fixtures, no SR inference or training"
                (OUTPUT / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                print(json.dumps(report, ensure_ascii=False, indent=2))
            finally:
                if connection is not None:
                    connection.close()
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


if __name__ == "__main__":
    main()
