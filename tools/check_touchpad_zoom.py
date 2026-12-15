"""Chrome CDP Ctrl+wheel checks matching touchpad pinch; API fixtures, no SR run."""
import json
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request

import websocket

import check_before_after as fixture

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/local_web_validation/touchpad_20261210"


def verify(browser):
    browser.evaluate("""(async()=>{
      const data=Uint8Array.from(atob(fixtureLow.split(',')[1]),c=>c.charCodeAt(0));
      await chooseFile(new File([data],'fixture.png',{type:'image/png'}));
      await processImage();
      await Promise.all([beforeAfter.before.decode(),beforeAfter.after.decode()]);
      await new Promise(resolve=>setTimeout(resolve,100));
    })()""")
    results = []
    for dpr in [1, 1.25, 2]:
        browser.call("Emulation.setDeviceMetricsOverride", width=1600, height=1200, deviceScaleFactor=dpr, mobile=False)
        browser.evaluate("zoom='3';applyZoom();beforeAfter.viewport.scrollIntoView({block:'center'});beforeAfter.viewport.scrollLeft=200;beforeAfter.viewport.scrollTop=120")
        time.sleep(.1)
        box = browser.rectangle(".wipe-viewport")
        x, y = box["x"] + box["width"] * .35, box["y"] + box["height"] * .45
        def anchor():
            return browser.evaluate(f"""(()=>{{const r=beforeAfter.stage.getBoundingClientRect();return {{x:({x}-r.left)/r.width,y:({y}-r.top)/r.height,width:r.width,split:beforeAfter.split,dpr:devicePixelRatio,page:visualViewport.scale}}}})()""")
        before = anchor()
        browser.mouse("mouseWheel", x, y, deltaX=0, deltaY=-40, modifiers=2)
        time.sleep(.15)
        after = anchor()
        assert after["width"] > before["width"], (before, after)
        assert after["dpr"] == before["dpr"] == dpr and before["page"] == after["page"]
        drift = max(abs(after["x"] - before["x"]), abs(after["y"] - before["y"])) * after["width"]
        assert drift < 2.5, drift
        assert after["split"] == before["split"]
        browser.mouse("mouseWheel", x, y, deltaX=0, deltaY=40, modifiers=2)
        time.sleep(.15)
        out = anchor()
        assert out["width"] < after["width"]
        assert abs(out["width"] - before["width"]) < 1
        # Plain two-finger scroll pans; it must not change the image scale.
        old_top = browser.evaluate("beforeAfter.viewport.scrollTop")
        browser.mouse("mouseWheel", x, y, deltaX=0, deltaY=60)
        time.sleep(.2)
        assert abs(anchor()["width"] - out["width"]) < .1
        assert browser.evaluate("beforeAfter.viewport.scrollTop") > old_top
        results.append({"dpr": dpr, "native_ctrl_wheel_zoom_in_out": True,
                        "anchor_drift_css_px": drift, "page_scale_unchanged": True, "plain_scroll_pans": True})
    browser.evaluate("""(()=>{
      const v=beforeAfter.viewport;
      const r=v.getBoundingClientRect();
      window.pinch=(dy)=>v.dispatchEvent(new WheelEvent('wheel',{bubbles:true,cancelable:true,ctrlKey:true,deltaY:dy,clientX:r.left+50,clientY:r.top+50}));
      for(let i=0;i<30;i++)pinch(-100);
    })()""")
    assert browser.evaluate("Number(zoom)===8")
    browser.evaluate("for(let i=0;i<40;i++)pinch(100)")
    assert browser.evaluate("Math.abs(Number(zoom)-.05)<.000001")
    browser.evaluate("document.getElementById('zoom100').click()")
    assert browser.evaluate("document.getElementById('zoom100').classList.contains('active') && document.getElementById('zoom-level').textContent==='100%'")
    browser.evaluate("document.getElementById('zoom200').click()")
    assert browser.evaluate("document.getElementById('zoom-level').textContent==='200%'")
    browser.evaluate("document.getElementById('fit').click()")
    assert browser.evaluate("zoom==='fit'")
    browser.evaluate("""(async()=>{
      document.querySelectorAll('input[name="methods"]').forEach(x=>x.checked=true);
      await processImage();
      await new Promise(resolve=>setTimeout(resolve,100));
      setCompareView('grid');zoom='3';applyZoom();
      const v=document.querySelector('.viewport');v.scrollIntoView({block:'center'});v.scrollLeft=120;v.scrollTop=90;syncScroll(v,true);
    })()""")
    time.sleep(.1)
    box = browser.rectangle(".viewport")
    browser.mouse("mouseWheel", box["x"]+80, box["y"]+100, deltaX=0, deltaY=-35, modifiers=2)
    time.sleep(.2)
    grid = browser.evaluate("[...document.querySelectorAll('.viewport')].map(v=>({left:v.scrollLeft,top:v.scrollTop,width:v.querySelector('img').getBoundingClientRect().width}))")
    assert len(grid) == 5, grid
    assert max(x["width"] for x in grid) - min(x["width"] for x in grid) < .1
    assert max(x["left"] for x in grid) - min(x["left"] for x in grid) < 1.5
    assert max(x["top"] for x in grid) - min(x["top"] for x in grid) < 1.5
    browser.screenshot("zoomed_grid.png")
    # Selecting a new image resets custom zoom and no longer intercepts a pinch before results.
    browser.evaluate("""(async()=>{
      const data=Uint8Array.from(atob(fixtureLow.split(',')[1]),c=>c.charCodeAt(0));
      await chooseFile(new File([data],'next.png',{type:'image/png'}));
    })()""")
    assert browser.evaluate("zoom==='fit' && !beforeAfter.ready")
    assert browser.evaluate("""(()=>{const e=new WheelEvent('wheel',{ctrlKey:true,deltaY:-20,bubbles:true,cancelable:true});document.querySelector('.viewport').dispatchEvent(e);return !e.defaultPrevented})()""")
    assert not browser.errors, browser.errors
    return {"native_events": results, "grid_synced_including_hr": True, "limits_5_to_800_percent": True,
            "preset_buttons": True, "new_image_resets_zoom": True, "javascript_errors": browser.errors,
            "scope": "real Chrome/CDP wheel input, API fixtures; physical touchpad and SR inference not run"}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fixture.OUTPUT = OUTPUT
    page = fixture.fixture_page()
    with tempfile.TemporaryDirectory(prefix="sr-pinch-chrome-") as profile:
        with (OUTPUT / "chrome.stderr.txt").open("w", encoding="utf-8") as log:
            process = subprocess.Popen([
                r"C:\Program Files\Google\Chrome\Application\chrome.exe", "--headless", "--disable-gpu",
                "--no-sandbox", "--no-first-run", "--allow-file-access-from-files", "--remote-debugging-port=0",
                "--window-size=1600,1200", f"--user-data-dir={profile}", "about:blank"],
                stdout=subprocess.DEVNULL, stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            connection = None
            try:
                deadline = time.monotonic() + 20
                port_file = Path(profile) / "DevToolsActivePort"
                while not port_file.exists():
                    if process.poll() is not None or time.monotonic() > deadline: raise RuntimeError("Chrome did not start")
                    time.sleep(.1)
                port = port_file.read_text().splitlines()[0]
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=5) as response:
                    target = next(item for item in json.load(response) if item["type"] == "page")
                connection = websocket.create_connection(target["webSocketDebuggerUrl"], suppress_origin=True, timeout=15)
                browser = fixture.Chrome(connection)
                browser.call("Runtime.enable")
                browser.call("Page.enable")
                browser.call("Page.navigate", url=page.as_uri())
                while not browser.evaluate("document.readyState==='complete' && typeof BeforeAfterViewer!=='undefined'"):
                    if time.monotonic() > deadline: raise RuntimeError("Page did not load")
                    time.sleep(.1)
                report = verify(browser)
                (OUTPUT / "verification.json").write_bytes((json.dumps(report, ensure_ascii=False, indent=2)+'\n').encode('utf-8'))
                print(json.dumps(report, ensure_ascii=False))
            finally:
                if connection is not None: connection.close()
                process.terminate()
                try: process.wait(timeout=10)
                except subprocess.TimeoutExpired: process.kill(); process.wait(timeout=5)


if __name__ == "__main__":
    main()
