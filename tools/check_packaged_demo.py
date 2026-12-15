"""Check the shipped module over loopback and save the final result."""

import argparse
from io import BytesIO
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep

import httpx
from PIL import Image

from evaluate_project import ROOT, digest, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    bundle = ROOT / "submission/source"
    image = bundle / "data/DIV2K/DIV2K_valid_LR_bicubic/X4/0860x4.png"
    checkpoint = bundle / "outputs/runs/face_sr/45341c03c2e84c50ca440e91/inference/best50k.pt"
    digest50k = digest(checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    with socket.socket() as probe:
        assert probe.connect_ex(("127.0.0.1", 8765)) != 0, "Port 8765 is already in use."
    with output.with_suffix(".log").open("wb") as log:
        server = subprocess.Popen([sys.executable, "-m", "local_sr", "--no-browser"], cwd=bundle,
                                  stdout=log, stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            with httpx.Client(base_url="http://127.0.0.1:8765", trust_env=False, timeout=5) as client:
                deadline = monotonic() + 45
                while True:
                    assert server.poll() is None and monotonic() < deadline, "Packaged server failed to start."
                    try:
                        health = client.get("/api/health").raise_for_status().json()
                        break
                    except httpx.ConnectError:
                        sleep(0.25)
                assert health["default_method"] == "srgan_face50k"
                assert client.get("/").raise_for_status().text
                response = client.post("/api/jobs", content=image.read_bytes(),
                                       headers={"Content-Type": "application/octet-stream"})
                assert response.status_code == 202, response.text
                job_id = response.json()["id"]
                deadline = monotonic() + 90
                while True:
                    assert monotonic() < deadline, "Inference timed out."
                    job = client.get(f"/api/jobs/{job_id}").raise_for_status().json()
                    if job["status"] in ("done", "error"):
                        break
                    sleep(0.2)
                assert job["status"] == "done", job
                result, = job["results"]
                assert result["method"] == "srgan_face50k" and result["checkpoint_step"] == 50000
                assert result["checkpoint_sha256"] == digest50k
                png = client.get(result["download_url"]).raise_for_status()
                assert png.headers["content-type"] == "image/png"
                assert "attachment" in png.headers["content-disposition"]
                with Image.open(image) as low, Image.open(BytesIO(png.content)) as high:
                    high.load()
                    assert high.mode == "RGB" and high.size == (4 * low.width, 4 * low.height)
                    save(output, {"status": "pass", "launch": "python -m local_sr --no-browser",
                                  "working_directory": "submission/source", "default_method": health["default_method"],
                                  "checkpoint_sha256": digest50k, "checkpoint_step": 50000,
                                  "device": result["device"], "input_id": "DIV2K 0860",
                                  "input_size": low.size, "output_size": high.size, "download": "image/png"})
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait(timeout=10)
    print(f"Packaged HTTP demo passed: {output}")


if __name__ == "__main__":
    main()
