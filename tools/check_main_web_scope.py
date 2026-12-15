"""Check main web UI in Chrome using API fixtures; no model inference or training."""
import base64
from io import BytesIO
import html
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import websocket

from check_before_after import Chrome

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/local_web_validation/final_scope_20261211"


def main():
    global OUTPUT
    face50k = True
    OUTPUT = OUTPUT.parent/'model_guidance_20261214'
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stream = BytesIO()
    Image.new("RGB", (256, 192), (100, 160, 200)).save(stream, format="PNG")
    encoded = base64.b64encode(stream.getvalue()).decode()
    low = "data:image/png;base64," + encoded
    stream = BytesIO()
    Image.new("RGB", (1024, 768), (120, 180, 220)).save(stream, format="PNG")
    high = "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()
    page = (ROOT / "local_sr/static/index.html").read_text(encoding="utf-8")
    page = page.replace('"/static/', '"' + (ROOT / "local_sr/static").as_uri() + "/")
    fixture = """
    window.failures=[]; window.sent=[];
    window.addEventListener('error', event=>failures.push(event.message));
    window.fetch=async url=>{
      const reference={width:1024,height:768,url:HIGH,dataset:'fixture',image_id:'fixture'};
      if(url==='/api/health') return {ok:true,json:async()=>({features:{multiple_methods:true},methods:['srresnet','srgan','bicubic']})};
      if(url.startsWith('/api/reference')) return {ok:true,json:async()=>({reference,message:'fixture HR matched'})};
      const query=new URL(url,'http://localhost').searchParams;
      const methods=query.getAll('methods');sent.push([...query.entries()]);
      return {ok:true,json:async()=>({status:'done',progress:1,message:'fixture done',input:{width:256,height:192,url:LOW},reference,
        results:methods.map(method=>({method,width:1024,height:768,url:HIGH,download_url:HIGH,elapsed_seconds:0.1,device:'cpu'}))})};
    };
    """.replace("HIGH", json.dumps(high)).replace("LOW", json.dumps(low))
    page = page.replace("<head>", "<head><script>" + fixture + "</script>")
    if face50k:
        page = page.replace("methods:['srresnet','srgan',", "methods:['srresnet','srgan','srgan_face50k',")
        page = page.replace("features:{multiple_methods:true", "models:{srgan_face50k:{checkpoint_exists:true}},features:{multiple_methods:true")
    script = """
    window.addEventListener('load',async()=>{
      let report;
      try {
        const assert=(condition,message)=>{if(!condition)throw Error(message)};
        const checkboxes=[...document.querySelectorAll('input[name="methods"]:not(:disabled)')];
        assert(JSON.stringify(checkboxes.map(input=>input.value))===JSON.stringify(['srresnet','srgan','bicubic']),'wrong methods');
        assert(checkboxes.filter(input=>input.checked).map(input=>input.value).join(',')==='srgan_face50k','default changed');
        assert(!document.querySelector('#face-editor,#face-source,#codeformer-weight,input[value=srgan_portrait],#portrait-option'),'removed controls still present');
        assert(![...document.scripts].some(script=>script.src.includes('face_selection')),'face script still loaded');
        const file=new File([Uint8Array.from(atob(ENCODED),c=>c.charCodeAt(0))],'fixture.png',{type:'image/png'});
        await chooseFile(file);
        await processImage();
        assert(new URLSearchParams(sent.at(-1)).getAll('methods').join(',')==='srgan_face50k','default job uses wrong model');
        await new Promise(resolve=>setTimeout(resolve,100));
        assert(beforeAfter.ready&&document.querySelector('.wipe-label-after').textContent.includes('SRGAN-Face'),'default slider wrong');
        for(let mask=1;mask<8;mask++){
          checkboxes.forEach((input,index)=>{input.checked=!!(mask&(1<<index))});
          checkboxes[0].dispatchEvent(new Event('change'));
          assert(!document.getElementById('process').disabled,'process disabled');
          await processImage();
          const methods=checkboxes.filter(input=>input.checked).map(input=>input.value);
          const query=new URLSearchParams(sent.at(-1));
          assert(JSON.stringify(query.getAll('methods'))===JSON.stringify(methods),'wrong methods sent');
          assert([...query.keys()].every(key=>['methods','filename'].includes(key)),'face parameters sent');
          assert(displayed.length===methods.length+2&&displayed.at(-1).method==='hr','HR not last');
          assert([...document.querySelectorAll('.image-card strong')].every(title=>title.textContent&&!title.textContent.includes('undefined')),'missing model title');
          if(methods.length>1) assert(!document.getElementById('comparison').hidden,'multiple models hidden by slider');
        }
        document.getElementById('view-grid').click();
        await Promise.all([...document.querySelectorAll('.viewport img')].map(im=>im.decode()));
        document.getElementById('zoom100').click();
        const widths100=[...document.querySelectorAll('.viewport img')].map(im=>im.getBoundingClientRect().width*devicePixelRatio);
        const views=[...document.querySelectorAll('.viewport')];
        views[0].scrollLeft=30;views[0].scrollTop=40;views[0].dispatchEvent(new Event('scroll'));
        await new Promise(resolve=>setTimeout(resolve,100));
        assert(views.every(view=>view.scrollLeft===views[0].scrollLeft&&view.scrollTop===views[0].scrollTop),'scroll not synced');
        document.getElementById('zoom200').click();
        const widths200=[...document.querySelectorAll('.viewport img')].map(im=>im.getBoundingClientRect().width*devicePixelRatio);
        assert(widths100.every(w=>Math.abs(w-1024)<0.05)&&widths200.every(w=>Math.abs(w-2048)<0.05),'zoom incorrect');
        const tops=views.map(view=>view.getBoundingClientRect().top);
        assert(tops.every(top=>Math.abs(top-tops[0])<1),'image row misaligned');
        assert(document.querySelectorAll('.image-info a').length===4,'missing PNG downloads');
        assert(!failures.length,failures.join(';'));
        document.getElementById('fit').click();
        report={ok:true,selectionsChecked:7,methods:checkboxes.map(input=>input.value),defaultFace50k:true,restoreFormerRemoved:true,textTrialAbsent:!document.querySelector('input[value="srgan_text"]'),hrLast:true,downloads:4,widths100,widths200,syncedScroll:true,faceUIAbsent:true,errors:failures,scope:'Real Chrome, production HTML/JS/CSS, API fixtures; no model inference'};
      }catch(error){report={ok:false,error:String(error),errors:failures}}
      const marker=document.createElement('pre');marker.id='scope-check';marker.hidden=true;marker.textContent=JSON.stringify(report);document.body.append(marker);
    });
    """.replace("ENCODED", json.dumps(encoded))
    if face50k:
        script = script.replace("['srresnet','srgan',", "['srresnet','srgan','srgan_face50k',")
        old_count = 3
        new_count = old_count + 1
        script = script.replace(f'mask<{2**old_count}', f'mask<{2**new_count}')
        script = script.replace(f'length==={old_count+1},\'missing PNG', f'length==={new_count+1},\'missing PNG')
        script = script.replace(f'selectionsChecked:{2**old_count-1}', f'selectionsChecked:{2**new_count-1}')
        script = script.replace(f'downloads:{old_count+1}', f'downloads:{new_count+1}')
        script = script.replace("assert(!failures.length,failures.join(';'));", """
          checkboxes.forEach(input=>input.checked=input.value==='srgan_face50k');
          await processImage();
          await new Promise(resolve=>setTimeout(resolve,100));
          document.getElementById('view-wipe').click();
          assert(beforeAfter.ready, 'face50k slider not ready');
          assert(document.querySelector('.wipe-label-after').textContent.includes('SRGAN-Face'), 'wrong face50k slider label');
          assert(beforeAfter.download.getAttribute('href'), 'face50k slider download missing');
          assert(!failures.length,failures.join(';'));
        """)
    target = OUTPUT / "browser.html"
    target.write_text(page.replace("</body>", "<script>" + script + "</script></body>"), encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="sr-main-browser-") as profile, (OUTPUT/"browser.stderr.txt").open("w",encoding="utf-8") as log:
        process = subprocess.Popen([
            r"C:\Program Files\Google\Chrome\Application\chrome.exe", "--headless", "--disable-gpu",
            "--no-sandbox", "--no-first-run", "--allow-file-access-from-files", "--window-size=1600,1200",
            "--force-device-scale-factor=1.25", "--remote-debugging-port=0", f"--user-data-dir={profile}", "about:blank"],
            stdout=subprocess.DEVNULL,stderr=log,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        connection=None
        try:
            deadline=time.monotonic()+30; port_file=Path(profile)/"DevToolsActivePort"
            while not port_file.exists():
                if process.poll() is not None or time.monotonic()>deadline: raise RuntimeError("Chrome did not start")
                time.sleep(.1)
            port=port_file.read_text().splitlines()[0]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list",timeout=5) as response:
                page_target=next(item for item in json.load(response) if item["type"]=="page")
            connection=websocket.create_connection(page_target["webSocketDebuggerUrl"],suppress_origin=True,timeout=15)
            browser=Chrome(connection);browser.call("Runtime.enable");browser.call("Page.enable")
            browser.call("Page.navigate",url=target.as_uri())
            while True:
                report_text=browser.evaluate("document.getElementById('scope-check')?.textContent")
                if report_text:break
                if time.monotonic()>deadline:raise RuntimeError("Chrome did not complete checks: "+str(browser.errors))
                time.sleep(.1)
            report=json.loads(report_text)
            browser.evaluate("document.querySelector('.advanced-methods').open = true; window.scrollTo(0, 300); true")
            screenshot=browser.call("Page.captureScreenshot",format="png")
            (OUTPUT/"browser.png").write_bytes(base64.b64decode(screenshot["data"]))
            (OUTPUT/"browser.dom.html").write_text(browser.evaluate("document.documentElement.outerHTML"),encoding="utf-8")
        finally:
            if connection:connection.close()
            process.terminate()
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
    (OUTPUT / "browser.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    assert report["ok"], report
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
