"""Exercise the real FastAPI job, reference and PNG routes in process on CPU."""
from io import BytesIO
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

from fastapi.testclient import TestClient
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from local_sr.app import create_app
from local_sr.inference import MODEL_SPECS, SRRunner


def main():
    method = "srresnet_mri_2d"
    torch.set_num_threads(1)
    runner = SRRunner("cpu", method=method)
    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(Path(tmp), mri_resnet_2d_runner=runner)
        with TestClient(app, base_url="http://127.0.0.1") as client:
            health = client.get("/api/health").json()
            assert [m for m in health["models"] if "mri" in m] == [method]
            sample = client.get("/static/assets/ixi_t1_sample_lr.png").content
            headers = {"content-type": "application/octet-stream"}
            ref = client.post("/api/reference?filename=IXI019_T1_slice64_lr.png",
                              content=sample, headers=headers).json()["reference"]
            assert ref["dataset"] == "IXI T1 test"
            response = client.post(f"/api/jobs?methods={method}", content=sample, headers=headers)
            assert response.status_code == 202, response.text
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                job = client.get("/api/jobs/" + response.json()["id"]).json()
                if job["status"] in ("done", "error"):
                    break
                time.sleep(0.01)
            assert job["status"] == "done", job
            result, = job["results"]
            assert result["method"] == method and result["checkpoint_step"] == 60000
            download = client.get(result["download_url"])
            assert download.status_code == 200 and download.headers["content-type"] == "image/png"
            image = Image.open(BytesIO(download.content))
            lr = Image.open(BytesIO(sample)).convert("RGB")
            expected = runner.run(lr, lambda *_: None)
            assert image.size == (ref["width"], ref["height"]) == (256, 256)
            assert image.mode == "RGB" and image.tobytes() == expected.tobytes()
            print(json.dumps(dict(transport="in-process ASGI", method=method, device="cpu",
                                  step=result["checkpoint_step"], reference=ref["dataset"],
                                  input_size=lr.size, output_size=image.size,
                                  checkpoint_sha256=hashlib.sha256(MODEL_SPECS[method]["checkpoint"].read_bytes()).hexdigest(),
                                  input_sha256=hashlib.sha256(sample).hexdigest(),
                                  png_sha256=hashlib.sha256(download.content).hexdigest(),
                                  matches_runner=True), indent=2))


if __name__ == "__main__":
    main()
