from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import torch

from local_sr.app import MAX_QUEUED, create_app
from local_sr.inference import SRRunner


def encoded(image, format="PNG"):
    stream = BytesIO()
    image.save(stream, format=format)
    return stream.getvalue()


class FixtureRunner:
    device = "cpu"
    model = None

    def run(self, image, progress):
        progress(0.5, "Fixture")
        return image.resize((image.width * 4, image.height * 4), Image.Resampling.NEAREST)


class LocalWebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="local_sr_test_")
        self.app = create_app(Path(self.temp.name), FixtureRunner(), FixtureRunner())
        self.client = TestClient(self.app, base_url="http://127.0.0.1")
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def post(self, data, mode="both"):
        return self.client.post(f"/api/jobs?mode={mode}", content=data,
                                headers={"content-type": "application/octet-stream"})

    def finish(self, job_id):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            job = self.client.get(f"/api/jobs/{job_id}").json()
            if job["status"] in {"done", "error"}:
                return job
            time.sleep(0.01)
        self.fail("Job did not finish")

    def test_three_modes_and_exact_bicubic_png(self):
        pixels = np.arange(7 * 5 * 3, dtype=np.uint8).reshape(5, 7, 3)
        image = Image.fromarray(pixels)
        expected = np.asarray(image.resize((28, 20), Image.Resampling.BICUBIC))
        for mode, methods in [("srresnet", ["srresnet"]), ("srgan", ["srgan"]), ("bicubic", ["bicubic"]),
                              ("all", ["srresnet", "srgan", "bicubic"]),
                              ("both", ["srresnet", "bicubic"])]:
            response = self.post(encoded(image), mode)
            self.assertEqual(response.status_code, 202)
            job = self.finish(response.json()["id"])
            self.assertEqual(job["status"], "done", job)
            self.assertEqual(job["progress"], 1)
            self.assertEqual([r["method"] for r in job["results"]], methods)
            for result in job["results"]:
                download = self.client.get(result["download_url"])
                self.assertIn("attachment", download.headers["content-disposition"])
                with Image.open(BytesIO(download.content)) as output:
                    self.assertEqual(output.format, "PNG")
                    self.assertEqual(output.mode, "RGB")
                    self.assertEqual(output.size, (28, 20))
                    if result["method"] == "bicubic":
                        np.testing.assert_array_equal(np.asarray(output), expected)
            self.app.state.jobs.executor.submit(lambda: None).result(timeout=5)
            metadata = json.loads((self.app.state.jobs.jobs[job['id']].folder / 'metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(set(metadata['provenance']['models']), set(methods) - {'bicubic'})
            if 'srgan' in methods:
                self.assertEqual(metadata['provenance']['models']['srgan']['checkpoint_step'], 145000)
            self.assertEqual(job["input"]["width"], 7)
            self.assertEqual(job["input"]["height"], 5)

    def test_bicubic_does_not_load_checkpoint(self):
        with patch.object(SRRunner, "load", side_effect=AssertionError("must stay lazy")):
            app = create_app(Path(self.temp.name) / "lazy")
            with TestClient(app, base_url="http://127.0.0.1") as client:
                response = client.post("/api/jobs?mode=bicubic", content=encoded(Image.new("RGB", (3, 2))),
                                       headers={"content-type": "application/octet-stream"})
                job_id = response.json()["id"]
                for _ in range(100):
                    job = client.get(f"/api/jobs/{job_id}").json()
                    if job["status"] in {"done", "error"}:
                        break
                    time.sleep(0.01)
                self.assertEqual(job["status"], "done", job)
                self.assertFalse(client.get("/api/health").json()["model_loaded"])

    def test_invalid_format_size_mode_and_asset(self):
        self.assertEqual(self.post(b"not an image").status_code, 400)
        self.assertEqual(self.post(encoded(Image.new("RGB", (2, 2)), "GIF")).status_code, 415)
        self.assertEqual(self.post(encoded(Image.new("RGB", (2001, 2000)))).status_code, 413)
        self.assertEqual(self.post(b"x", "missing").status_code, 422)
        with patch("local_sr.app.MAX_BYTES", 64):
            self.assertEqual(self.post(b"x" * 65).status_code, 413)
        self.assertEqual(self.client.get("/api/jobs/missing").status_code, 404)
        self.assertEqual(self.client.post("/api/jobs", content=b"x").status_code, 415)
        self.assertEqual(self.client.post("/api/jobs", content=b"x", headers={"content-type": "application/octet-stream", "origin": "https://example.com"}).status_code, 403)
        response = self.post(encoded(Image.new("RGB", (2, 3))), "bicubic")
        job = self.finish(response.json()["id"])
        self.assertEqual(self.client.get(f"/api/jobs/{job['id']}/srresnet.png").status_code, 404)
        self.assertEqual(self.client.get(f"/api/jobs/{job['id']}/best.pt").status_code, 404)

    def test_alpha_white_and_jpeg_exif_rotation(self):
        response = self.post(encoded(Image.new("RGBA", (2, 3), (255, 0, 0, 0))), "bicubic")
        job = self.finish(response.json()["id"])
        with Image.open(BytesIO(self.client.get(job["input"]["url"]).content)) as image:
            self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
        image = Image.new("RGB", (3, 2), (120, 30, 15))
        exif = Image.Exif()
        exif[274] = 6
        stream = BytesIO()
        image.save(stream, format="JPEG", exif=exif)
        response = self.post(stream.getvalue(), "bicubic")
        job = self.finish(response.json()["id"])
        self.assertEqual((job["input"]["width"], job["input"]["height"]), (2, 3))

    def test_queue_bound_and_running_state(self):
        entered, release = threading.Event(), threading.Event()
        class SlowRunner(FixtureRunner):
            def run(self, image, progress):
                entered.set()
                release.wait(10)
                return super().run(image, progress)
        self.app.state.jobs.runner = self.app.state.jobs.runners["srresnet"] = SlowRunner()
        image = encoded(Image.new("RGB", (2, 2)))
        first = self.post(image, "srresnet").json()
        self.assertTrue(entered.wait(5))
        self.assertEqual(self.client.get(f"/api/jobs/{first['id']}").json()["status"], "running")
        try:
            for _ in range(MAX_QUEUED):
                self.assertEqual(self.post(image, "srresnet").status_code, 202)
            self.assertEqual(self.post(image, "srresnet").status_code, 429)
        finally:
            release.set()
        self.assertEqual(self.finish(first["id"])["status"], "done")

    def test_inference_error_is_visible_without_partial_result(self):
        class FailedRunner(FixtureRunner):
            def run(self, image, progress):
                raise RuntimeError("Lỗi model thử nghiệm")
        self.app.state.jobs.runner = self.app.state.jobs.runners["srresnet"] = FailedRunner()
        with self.assertLogs("local_sr", level="ERROR"):
            response = self.post(encoded(Image.new("RGB", (2, 3))))
            job = self.finish(response.json()["id"])
        self.assertEqual(job["status"], "error")
        self.assertEqual(job["message"], "Lỗi model thử nghiệm")
        self.assertEqual(job["results"], [])

    def test_oom_retries_discard_partial_tiles(self):
        class RetryRunner(SRRunner):
            def __init__(self):
                super().__init__(device="cuda")
                self.calls = 0

            def load(self):
                return None

            def predict_patch(self, pixels):
                self.calls += 1
                if self.calls == 2:
                    raise torch.cuda.OutOfMemoryError("simulated")
                normalized = np.asarray(pixels, dtype=np.float32) / 255.0
                return np.repeat(np.repeat(normalized, 4, axis=0), 4, axis=1)

        image = Image.fromarray(np.random.default_rng(10).integers(0, 256, (263, 261, 3), dtype=np.uint8))
        runner = RetryRunner()
        updates = []
        with patch("torch.cuda.empty_cache"):
            output = runner.run(image, lambda value, message: updates.append(message))
        self.assertTrue(any("nhỏ hơn" in message for message in updates))
        expected = np.asarray(image.resize((1044, 1052), Image.Resampling.NEAREST))
        np.testing.assert_array_equal(np.asarray(output), expected)


@unittest.skipUnless(os.environ.get("LOCAL_SR_REAL") == "1", "Explicit bounded checkpoint inference opt-in")
class RealCheckpointTests(unittest.TestCase):
    def test_srgan_checkpoint_full_tiled_and_api(self):
        runner = SRRunner(method="srgan")
        pixels = np.random.default_rng(21).integers(0, 256, (101, 109, 3), dtype=np.uint8)
        full = runner.predict_patch(pixels)
        tiled = runner.tiled(pixels, core=48, halo=48, float_output=True)
        difference = float(np.max(np.abs(full - tiled)))
        print(f"SRGAN145k full/tile max_float={difference:.9g}, device={runner.device}")
        self.assertTrue(np.isfinite(full).all())
        self.assertLessEqual(difference, 3e-5)
        self.assertLessEqual(int(np.max(np.abs(np.rint(full.clip(0,1)*255).astype(int)
                                              - np.rint(tiled.clip(0,1)*255).astype(int)))), 1)
        with tempfile.TemporaryDirectory(prefix="local_sr_gan_") as directory:
            app = create_app(Path(directory), SRRunner(), runner)
            with TestClient(app, base_url="http://127.0.0.1") as client:
                image = Image.fromarray(pixels[:9,:11])
                for mode, methods in [('srgan',['srgan']),('all',['srresnet','srgan','bicubic'])]:
                    response = client.post(f"/api/jobs?mode={mode}", content=encoded(image),
                                           headers={'content-type':'application/octet-stream'})
                    self.assertEqual(response.status_code,202)
                    deadline = time.monotonic()+30
                    while time.monotonic()<deadline:
                        job=client.get(f"/api/jobs/{response.json()['id']}").json()
                        if job['status'] in {'done','error'}: break
                        time.sleep(.05)
                    self.assertEqual(job['status'],'done',job)
                    self.assertEqual([r['method'] for r in job['results']],methods)
                    for result in job['results']:
                        with Image.open(BytesIO(client.get(result['download_url']).content)) as output:
                            self.assertEqual(output.size,(44,36))
                            self.assertEqual(output.mode,'RGB')
                            if result['method']=='srgan':
                                direct=runner.predict_patch(np.asarray(image))
                                np.testing.assert_array_equal(np.asarray(output),np.rint(direct.clip(0,1)*255).astype(np.uint8))

    def test_real_full_tiled_odd_dimensions_and_api_modes(self):
        runner = SRRunner()
        pixels = np.random.default_rng(42).integers(0, 256, (101, 109, 3), dtype=np.uint8)
        full = runner.predict_patch(pixels)
        tiled = runner.tiled(pixels, core=48, halo=48, float_output=True)
        difference = float(np.max(np.abs(full - tiled)))
        print(f"Real checkpoint full vs tiled max_abs_float={difference:.9g}, device={runner.device}")
        self.assertEqual(tiled.shape, (404, 436, 3))
        self.assertLessEqual(difference, 3e-5)
        full_png = np.rint(np.clip(full, 0, 1) * 255).astype(np.uint8)
        tile_png = np.rint(np.clip(tiled, 0, 1) * 255).astype(np.uint8)
        max_lsb = int(np.max(np.abs(full_png.astype(int) - tile_png.astype(int))))
        print(f"Real checkpoint full vs tiled max_uint8_delta={max_lsb}")
        self.assertLessEqual(max_lsb, 1)
        image = Image.fromarray(pixels[:9, :11])
        with tempfile.TemporaryDirectory(prefix="local_sr_real_") as directory:
            app = create_app(Path(directory), runner)
            with TestClient(app, base_url="http://127.0.0.1") as client:
                for mode, expected in [("srresnet", ["srresnet"]), ("bicubic", ["bicubic"]), ("both", ["srresnet", "bicubic"])]:
                    response = client.post(f"/api/jobs?mode={mode}", content=encoded(image),
                                           headers={"content-type": "application/octet-stream"})
                    self.assertEqual(response.status_code, 202)
                    for _ in range(300):
                        job = client.get(f"/api/jobs/{response.json()['id']}").json()
                        if job["status"] in {"done", "error"}:
                            break
                        time.sleep(0.05)
                    self.assertEqual(job["status"], "done", job)
                    self.assertEqual([r["method"] for r in job["results"]], expected)
                    for result in job["results"]:
                        with Image.open(BytesIO(client.get(result["url"]).content)) as output:
                            self.assertEqual(output.size, (44, 36))
                            if result["method"] == "srresnet":
                                direct = runner.predict_patch(np.asarray(image))
                                expected_pixels = np.rint(np.clip(direct, 0, 1) * 255).astype(np.uint8)
                                np.testing.assert_array_equal(np.asarray(output), expected_pixels)


if __name__ == "__main__":
    unittest.main()
