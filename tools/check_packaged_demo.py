"""Check the shipped module over loopback and save the final result."""

import argparse
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep

import httpx
from PIL import Image

from evaluate_project import ROOT, digest, save


@contextmanager
def open_client(bundle, output, transport):
    origin = "http://127.0.0.1:8765"
    if transport == "asgi":
        sys.path.insert(0, str(bundle))
        import local_sr.app as packaged_app
        from fastapi.testclient import TestClient
        assert Path(packaged_app.__file__).resolve().is_relative_to(bundle)
        with TestClient(packaged_app.create_app(output.parent / "packaged_demo_jobs"),
                        base_url=origin) as client:
            yield client, client.get("/api/health").raise_for_status().json()
        return

    with socket.socket() as probe:
        assert probe.connect_ex(("127.0.0.1", 8765)) != 0, "Port 8765 is already in use."
    with output.with_suffix(".log").open("wb") as log:
        server = subprocess.Popen([sys.executable, "-m", "local_sr", "--no-browser"], cwd=bundle,
                                  stdout=log, stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            with httpx.Client(base_url=origin, trust_env=False, timeout=5) as client:
                deadline = monotonic() + 30
                while True:
                    assert server.poll() is None and monotonic() < deadline, "Packaged loopback server unavailable."
                    try:
                        health = client.get("/api/health", timeout=1).raise_for_status().json()
                        break
                    except (httpx.ConnectError, httpx.ConnectTimeout):
                        sleep(0.25)
                yield client, health
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transport", choices=("loopback", "asgi"), default="loopback")
    args = parser.parse_args()
    output = args.output.resolve()
    bundle = ROOT / "submission/source"
    image = bundle / "data/DIV2K/DIV2K_valid_LR_bicubic/X4/0860x4.png"
    checkpoint = bundle / "outputs/runs/face_sr/45341c03c2e84c50ca440e91/inference/best50k.pt"
    digest50k = digest(checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open_client(bundle, output, args.transport) as (client, health):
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
            save(output, {"status": "pass", "transport": args.transport, "source": "submission/source",
                          "default_method": health["default_method"], "checkpoint_sha256": digest50k,
                          "checkpoint_step": 50000, "device": result["device"], "input_id": "DIV2K 0860",
                          "input_size": low.size, "output_size": high.size, "download": "image/png"})
    print(f"Packaged HTTP demo passed: {output}")


if __name__ == "__main__":
    main()
