"""Bounded real inference through HTTP; no training or dataset benchmark."""
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from time import monotonic, sleep

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from local_sr.app import create_app
from local_sr.inference import MODEL_SPECS


def main():
    folder = ROOT / "outputs/local_web_checks" / ("face50k_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    folder.mkdir(parents=True, exist_ok=False)
    source = ROOT / "local_sr/static/assets/div2k_0518_crop.png"
    spec = MODEL_SPECS["srgan_face50k"]
    manifest = json.loads((spec["checkpoint"].parent / "manifest.json").read_text("utf-8"))
    source_path = ROOT / (manifest["models"]["srgan_face50k"]["source_local"] if "models" in manifest else manifest["source"])
    original = torch.load(source_path if source_path.is_file() else spec["checkpoint"], map_location="cpu", weights_only=True)
    exported = torch.load(spec["checkpoint"], map_location="cpu", weights_only=True)
    assert original["step"] == exported["step"] == 50000
    assert set(original["model"]) == set(exported["model"])
    assert all(torch.equal(v, exported["model"][k]) for k, v in original["model"].items())
    del original, exported
    records = []
    with TestClient(create_app(folder), base_url="http://127.0.0.1:8765") as client:
        health = client.get("/api/health").json()
        assert "srgan_face50k" in health["methods"]
        assert not any(m["model_loaded"] for m in health["models"].values())
        assert health["default_method"] == "srgan_face50k"
        for methods in [None, ["srgan", "srgan_face50k"]]:
            response = client.post("/api/jobs", params=[("methods", m) for m in (methods or [])],
                                   content=source.read_bytes(), headers={"content-type": "application/octet-stream"})
            assert response.status_code == 202, response.text
            job = response.json()
            deadline = monotonic() + 90
            while job["status"] not in ("done", "error"):
                assert monotonic() < deadline, "Timed out"
                sleep(.1)
                job = client.get("/api/jobs/" + job["id"]).json()
            assert job["status"] == "done", job
            assert [r["method"] for r in job["results"]] == (methods or ["srgan_face50k"])
            arrays = {}
            for result in job["results"]:
                asset = client.get(result["url"] + "?download=true")
                assert asset.status_code == 200 and asset.headers["content-type"] == "image/png"
                assert result["method"] in asset.headers["content-disposition"]
                with Image.open(BytesIO(asset.content)) as im:
                    assert im.size == (768, 512) and im.mode == "RGB"
                    arrays[result["method"]] = np.array(im)
            if len(arrays) == 2:
                assert not np.array_equal(arrays["srgan"], arrays["srgan_face50k"])
            face = next(r for r in job["results"] if r["method"] == "srgan_face50k")
            assert face["checkpoint_step"] == 50000 and face["checkpoint_sha256"] == spec["sha256"]
            records.append({"job": job["id"], "methods": methods, "face_result": face,
                            "face_rgb_sha256": hashlib.sha256(arrays["srgan_face50k"].tobytes()).hexdigest()})
        assert not client.get("/api/health").json()["features"]["portrait"]
    result = {"ok": True, "export_tensor_equal_to_best": True, "records": records,
              "training_executed": False, "scope": "Two bounded HTTP jobs on the 192x128 demo crop; not a quality benchmark."}
    (folder / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps({"ok": True, "folder": str(folder.relative_to(ROOT)), "jobs": len(records),
                      "device": records[0]["face_result"]["device"], "output_size": [768, 512]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
