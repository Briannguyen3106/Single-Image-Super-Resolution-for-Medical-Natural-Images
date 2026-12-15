"""Collect pinned primary-source snapshots for text-SR research; never run fetched code."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/research/text_sr_20261210"
PLANS = {
    "xinntao/Real-ESRGAN": ["README.md", "LICENSE", "docs/model_zoo.md", "docs/Training.md", "inference_realesrgan.py", "realesrgan/utils.py", "realesrgan/archs/srvgg_arch.py"],
    "cszn/BSRGAN": ["README.md", "LICENSE", "main_test_bsrgan.py", "models/network_rrdbnet.py", "utils/utils_blindsr.py"],
    "mjq11302010044/TATT": ["README.md", "LICENSE", "config/super_resolution.yaml", "train_TATT.sh", "test_TATT.sh", "model/tatt.py", "model/tsrn.py", "interfaces/super_resolution.py"],
    "FudanVI/FudanOCR": ["text-gestalt/README.md", "text-gestalt/interfaces/super_resolution.py", "text-gestalt/config/super_resolution.yaml", "text-gestalt/loss/stroke_focus_loss.py"],
    "nihui/realcugan-ncnn-vulkan": ["README.md", "LICENSE", "src/main.cpp"],
    "OpenVeraTeam/TiGeSR": ["README.md", "requirements.txt", "LICENSE"],
    "Bluear7878/GYLPH-SR": ["README.md", "requirements.txt", "LICENSE"],
}


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent":"TextSR-Research-ReadOnly"})
    with urllib.request.urlopen(req, timeout=40) as response:
        return response.read()


def collect(item):
    repo, files = item
    folder = OUT / repo.replace("/", "__")
    folder.mkdir(parents=True, exist_ok=True)
    try:
        head = json.loads(fetch(f"https://api.github.com/repos/{repo}/commits?per_page=1"))[0]
        commit = head["sha"]
    except Exception as error:
        return {"repository":repo,"error":str(error)}
    result = {"repository":repo,"commit":commit,"commit_date":head["commit"]["committer"]["date"],"files":[]}
    for name in files:
        url = f"https://raw.githubusercontent.com/{repo}/{commit}/{name}"
        try:
            content = fetch(url)
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            result["files"].append({"path":name,"url":url,"bytes":len(content),"sha256":hashlib.sha256(content).hexdigest()})
        except Exception as error:
            result["files"].append({"path":name,"url":url,"error":str(error)})
    (folder / "source_manifest.json").write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(collect, PLANS.items()))
    report = {"scope":"pinned source inspection only; downloaded code not imported/executed; no model inference or training", "repositories":results}
    (OUT / "sources.json").write_bytes((json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
    print(json.dumps({"output":str(OUT),"repositories":[{"name":x['repository'],"commit":x.get('commit'),"files_ok":sum('error' not in f for f in x.get('files',[])),"errors":sum('error' in f for f in x.get('files',[])),"error":x.get('error')} for x in results]},ensure_ascii=False))


if __name__=='__main__':main()
