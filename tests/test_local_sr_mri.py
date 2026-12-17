"""Tests for Brain MRI 2.5D support and security headers in the local_sr web workbench."""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import torch

from local_sr.app import create_app
from local_sr.inference import MODEL_SPECS, SRRunner
from local_sr.model_arch import MSRResNet25D


def _png_bytes(image: Image.Image) -> bytes:
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _save_mri_checkpoint(path: Path, method: str, step: int) -> None:
    spec = MODEL_SPECS[method]
    in_ch = 1 if spec.get("mri_2d") else 3
    model = MSRResNet25D(num_in_ch=in_ch, num_out_ch=1, num_feat=64, num_block=16, upscale=4)
    payload = {
        "kind": spec["kind"],
        "config": {
            "kind": spec["config_kind"],
            "scale": 4,
            "features": 64,
            "blocks": 16,
            "in_ch": in_ch,
            "out_ch": 1,
        },
        "step": step,
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, path)


class LocalSRMRITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="local_sr_mri_test_")
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_reject_wrong_checkpoint_step(self):
        path = self.root / "wrong.pt"
        _save_mri_checkpoint(path, "srresnet_mri", step=12000)
        with patch.dict(MODEL_SPECS["srresnet_mri"], checkpoint=path):
            with self.assertRaisesRegex(RuntimeError, "step mismatch"):
                SRRunner(device="cpu", method="srresnet_mri").load()

    def test_mri_25d_runner_checkpoint_load_and_tiled_parity(self):
        ckpt_path = self.root / "srresnet_mri_test.pt"
        _save_mri_checkpoint(ckpt_path, "srresnet_mri", step=60000)

        spec_copy = dict(MODEL_SPECS["srresnet_mri"])
        spec_copy["checkpoint"] = ckpt_path

        with patch.dict(MODEL_SPECS, {"srresnet_mri": spec_copy}):
            runner = SRRunner(device="cpu", method="srresnet_mri")
            pixels = np.random.default_rng(7).integers(0, 256, (64, 64, 3), dtype=np.uint8)
            full = runner.predict_patch(pixels)
            tiled = runner.tiled(pixels, core=32, halo=48, float_output=True)
            self.assertEqual(full.shape, (256, 256, 3))
            self.assertEqual(tiled.shape, (256, 256, 3))
            self.assertEqual(runner.loaded_step, 60000)
            # Grayscale output must have identical RGB channels
            np.testing.assert_array_equal(full[..., 0], full[..., 1])
            np.testing.assert_array_equal(full[..., 1], full[..., 2])
            self.assertLessEqual(float(np.max(np.abs(full - tiled))), 3e-5)

    def test_mri_2d_runner_checkpoint_load_and_tiled_parity(self):
        ckpt_path = self.root / "srresnet_mri_2d_test.pt"
        _save_mri_checkpoint(ckpt_path, "srresnet_mri_2d", step=60000)
        spec_copy = dict(MODEL_SPECS["srresnet_mri_2d"], checkpoint=ckpt_path)
        with patch.dict(MODEL_SPECS, {"srresnet_mri_2d": spec_copy}):
            runner = SRRunner(device="cpu", method="srresnet_mri_2d")
            pixels = np.random.default_rng(7).integers(0, 256, (64, 64, 3), dtype=np.uint8)
            full = runner.predict_patch(pixels)
            tiled = runner.tiled(pixels, core=32, halo=48, float_output=True)
            self.assertEqual(full.shape, (256, 256, 3))
            self.assertEqual(tiled.shape, (256, 256, 3))
            self.assertEqual(runner.loaded_step, 60000)
            np.testing.assert_array_equal(full[..., 0], full[..., 1])
            np.testing.assert_array_equal(full[..., 1], full[..., 2])
            self.assertLessEqual(float(np.max(np.abs(full - tiled))), 3e-5)

    def test_mri_api_dispatch_sample_asset_and_security_headers(self):
        ckpt_res = self.root / "srresnet_mri.pt"
        ckpt_res_2d = self.root / "srresnet_mri_2d.pt"
        ckpt_gan = self.root / "srgan_mri.pt"
        _save_mri_checkpoint(ckpt_res, "srresnet_mri", step=60000)
        _save_mri_checkpoint(ckpt_res_2d, "srresnet_mri_2d", step=60000)
        _save_mri_checkpoint(ckpt_gan, "srgan_mri", step=20000)

        spec_res = dict(MODEL_SPECS["srresnet_mri"], checkpoint=ckpt_res)
        spec_res_2d = dict(MODEL_SPECS["srresnet_mri_2d"], checkpoint=ckpt_res_2d)
        spec_gan = dict(MODEL_SPECS["srgan_mri"], checkpoint=ckpt_gan)

        with patch.dict(MODEL_SPECS, {"srresnet_mri": spec_res, "srresnet_mri_2d": spec_res_2d, "srgan_mri": spec_gan}):
            app = create_app(
                self.root / "jobs",
                mri_resnet_runner=SRRunner(device="cpu", method="srresnet_mri"),
                mri_resnet_2d_runner=SRRunner(device="cpu", method="srresnet_mri_2d"),
                mri_gan_runner=SRRunner(device="cpu", method="srgan_mri"),
            )
            with TestClient(app, base_url="http://127.0.0.1") as client:
                # 1. Security headers on index and API
                index_resp = client.get("/")
                self.assertEqual(index_resp.status_code, 200)
                self.assertEqual(index_resp.headers.get("x-content-type-options"), "nosniff")
                self.assertEqual(index_resp.headers.get("x-frame-options"), "DENY")
                self.assertIn("script-src 'self'", index_resp.headers.get("content-security-policy", ""))
                self.assertIn("camera=()", index_resp.headers.get("permissions-policy", ""))

                # 2. Health endpoint reports MRI readiness
                health = client.get("/api/health").json()
                self.assertTrue(health["features"]["mri_25d"])
                self.assertTrue(health["models"]["srresnet_mri"]["checkpoint_exists"])
                self.assertTrue(health["models"]["srresnet_mri_2d"]["checkpoint_exists"])
                self.assertTrue(health["models"]["srgan_mri"]["checkpoint_exists"])

                # 3. MRI static sample LR & HR assets exist and /api/reference auto-matches IXI019 HR
                sample_resp = client.get("/static/assets/ixi_t1_sample_lr.png")
                self.assertEqual(sample_resp.status_code, 200)
                with Image.open(BytesIO(sample_resp.content)) as sample_img:
                    self.assertEqual(sample_img.size, (64, 64))
                ref_resp = client.post(
                    "/api/reference?filename=IXI019_T1_slice64_lr.png",
                    content=sample_resp.content,
                    headers={"content-type": "application/octet-stream"},
                )
                self.assertEqual(ref_resp.status_code, 200)
                ref_data = ref_resp.json()
                self.assertIsNotNone(ref_data["reference"])
                self.assertEqual(ref_data["reference"]["dataset"], "IXI T1 test")
                self.assertEqual((ref_data["reference"]["width"], ref_data["reference"]["height"]), (256, 256))

                # 4. Run both MRI models via API on a small slice
                img = Image.new("RGB", (12, 10), (120, 120, 120))
                resp = client.post(
                    "/api/jobs?methods=srresnet_mri&methods=srresnet_mri_2d&methods=srgan_mri",
                    content=_png_bytes(img),
                    headers={"content-type": "application/octet-stream"},
                )
                self.assertEqual(resp.status_code, 202)
                job_id = resp.json()["id"]
                deadline = time.monotonic() + 30
                job = None
                while time.monotonic() < deadline:
                    job = client.get(f"/api/jobs/{job_id}").json()
                    if job["status"] in {"done", "error"}:
                        break
                    time.sleep(0.02)
                self.assertIsNotNone(job)
                self.assertEqual(job["status"], "done", job)
                self.assertEqual([r["method"] for r in job["results"]], ["srresnet_mri", "srresnet_mri_2d", "srgan_mri"])
                for r in job["results"]:
                    self.assertEqual((r["width"], r["height"]), (48, 40))
                    self.assertIsNotNone(r["checkpoint_step"])
                    png_resp = client.get(r["url"])
                    self.assertEqual(png_resp.status_code, 200)
                    with Image.open(BytesIO(png_resp.content)) as out_img:
                        arr = np.asarray(out_img)
                        self.assertEqual(arr.shape, (40, 48, 3))
                        np.testing.assert_array_equal(arr[..., 0], arr[..., 1])
                        np.testing.assert_array_equal(arr[..., 1], arr[..., 2])
                app.state.jobs.executor.submit(lambda: None).result(timeout=5)
                meta = json.loads((self.root / "jobs" / job_id / "metadata.json").read_text("utf-8"))
                self.assertEqual(meta["provenance"]["models"]["srresnet_mri"]["checkpoint_step"], 60000)
                self.assertEqual(meta["provenance"]["models"]["srresnet_mri_2d"]["checkpoint_step"], 60000)
                self.assertEqual(meta["provenance"]["models"]["srgan_mri"]["checkpoint_step"], 20000)


if __name__ == "__main__":
    unittest.main()
