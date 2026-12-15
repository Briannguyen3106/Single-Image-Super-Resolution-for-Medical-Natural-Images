"""Observable GFPGAN integration behavior; fixtures do not assess face quality."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException
import numpy as np
from PIL import Image
import torch

from local_sr.app import JobStore, EXPERIMENTAL_METHOD_ORDER as METHOD_ORDER, create_app
from local_sr.face_assets import ASSETS, asset_manifest, sha256
from local_sr.face_restore import GFPGANRunner
from local_sr.reference import DatasetReferences


class Background:
    device = "cpu"
    model = None

    def __init__(self):
        self.calls = 0

    def run(self, image, progress):
        self.calls += 1
        progress(1, "fixture background")
        return image.resize((image.width * 4, image.height * 4), Image.Resampling.NEAREST)


class Faces:
    device = "cpu"
    model = None

    def __init__(self, *, ready=True, count=1, error=False):
        self.ready, self.count, self.error = ready, count, error
        self.calls = 0

    def availability(self):
        return {"ready": self.ready, "message": "Run setup_gfpgan.cmd"}

    def provenance(self):
        return {"version": "fixture", "origin": "fixture only"}

    def run(self, image, background, progress, *, face_source="srgan"):
        self.calls += 1
        if self.error:
            raise RuntimeError("fixture face inference failed")
        result = background.copy()
        if self.count:
            result.putpixel((0, 0), (255, 0, 99))
        return result, {"faces_restored": self.count,
                        "face_status": "restored" if self.count else "no_faces", "notice": "fixture notice"}


class Helper:
    def __init__(self, face=True):
        self.face = face
        self.original = None
        self.paste_called = False
        self.last_restored = None

    def clean_all(self):
        self.all_landmarks_5 = []
        self.cropped_faces = []
        self.restored_faces = []

    def read_image(self, image):
        self.original = image.copy()

    def get_face_landmarks_5(self, **options):
        self.options = options
        self.all_landmarks_5 = ["fixture landmarks"] if self.face else []

    def align_warp_face(self):
        self.cropped_faces = [np.full((512, 512, 3), (30, 80, 200), np.uint8)]

    def add_restored_face(self, face):
        self.last_restored = face.copy()
        self.restored_faces.append(face)

    def get_inverse_affine(self, _):
        self.inverse = True

    def paste_faces_to_input_image(self, upsample_img):
        self.paste_called = self.inverse
        result = upsample_img.copy()
        result[0, 0] = self.restored_faces[0][0, 0]
        return result


class Identity(torch.nn.Module):
    def forward(self, image, **options):
        self.seen = image.clone()
        self.options = options
        return image, []


class GFPGANTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.image = Image.new("RGB", (7, 9), (200, 80, 30))

    def tearDown(self):
        self.temp.cleanup()

    def test_every_selection_and_shared_srgan_background(self):
        original_methods = tuple(method for method in METHOD_ORDER if method != "codeformer")
        for count in range(1, len(original_methods) + 1):
            for chosen in itertools.combinations(original_methods, count):
                with self.subTest(chosen=chosen):
                    baseline, gan, faces = Background(), Background(), Faces()
                    store = JobStore(self.root / "jobs", baseline, gan,
                                     DatasetReferences(self.root / "no-data"), faces, experimental_faces=True)
                    job = store.submit(self.image, list(reversed(chosen)))
                    store.close()
                    result = store.get(job["id"])
                    self.assertEqual(result["status"], "done", result)
                    self.assertEqual([item["method"] for item in result["results"]], list(chosen))
                    self.assertEqual(baseline.calls, int("srresnet" in chosen))
                    self.assertEqual(gan.calls, int("srgan" in chosen or "gfpgan" in chosen))
                    self.assertEqual(faces.calls, int("gfpgan" in chosen))
                    for item in result["results"]:
                        with Image.open(store.jobs[job["id"]].folder / (item["method"] + ".png")) as image:
                            self.assertEqual(image.size, (28, 36))
                            self.assertEqual(image.mode, "RGB")
                            expected = (255, 0, 99) if item["method"] == "gfpgan" else (200, 80, 30)
                            self.assertEqual(image.getpixel((0, 0)), expected)
                        if item["method"] == "gfpgan":
                            self.assertEqual(item["background_reused"], "srgan" in chosen)
                            self.assertEqual(item["background_checkpoint_step"], 145000)
                    metadata = json.loads((store.jobs[job["id"]].folder / "metadata.json").read_text("utf-8"))
                    if "gfpgan" in chosen:
                        self.assertIn("srgan", metadata["provenance"]["models"])
                        self.assertEqual(metadata["provenance"]["gfpgan"]["origin"], "fixture only")

    def test_missing_assets_rejected_before_any_job_but_other_methods_work(self):
        gan, faces = Background(), Faces(ready=False)
        store = JobStore(self.root / "jobs", Background(), gan, face_runner=faces, experimental_faces=True)
        try:
            with self.assertRaises(HTTPException) as caught:
                store.submit(self.image, ["srgan", "gfpgan"])
            self.assertEqual(caught.exception.status_code, 503)
            self.assertIn("setup_gfpgan.cmd", caught.exception.detail)
            self.assertFalse(store.jobs)
            self.assertEqual(gan.calls, 0)
            job = store.submit(self.image, ["srgan"])
        finally:
            store.close()
        self.assertEqual(store.get(job["id"])["status"], "done")

    def test_face_failure_is_not_reported_as_success(self):
        store = JobStore(self.root / "jobs", Background(), Background(), face_runner=Faces(error=True), experimental_faces=True)
        with self.assertLogs("local_sr", level="ERROR"):
            job = store.submit(self.image, ["gfpgan"])
            store.close()
        result = store.get(job["id"])
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["results"], [])
        self.assertIn("face inference failed", result["message"])

    def test_original_lr_preprocessing_rgb_round_trip_and_paste(self):
        runner = GFPGANRunner(device="cpu")
        runner.model, runner.helper = Identity(), Helper()
        background = Image.new("RGB", (28, 36), "blue")
        with patch.object(runner, "_load"):
            result, details = runner.run(self.image, background, lambda *_: None, face_source="lr")
        self.assertEqual(result.getpixel((0, 0)), (200, 80, 30))
        self.assertEqual(result.getpixel((1, 1)), (0, 0, 255))
        self.assertEqual(background.getpixel((0, 0)), (0, 0, 255))
        self.assertEqual(runner.helper.original.shape, (9, 7, 3))
        np.testing.assert_array_equal(runner.helper.original[0, 0], [30, 80, 200])
        np.testing.assert_allclose(runner.model.seen[0, :, 0, 0], np.array([200, 80, 30]) / 127.5 - 1, atol=1e-7)
        self.assertEqual(runner.model.seen.dtype, torch.float32)
        self.assertFalse(runner.model.options["randomize_noise"])
        self.assertTrue(runner.helper.paste_called)
        self.assertEqual(details["faces_restored"], 1)
        self.assertFalse(runner.helper.cropped_faces)  # Per-image state cleared after completion.

    def test_no_face_returns_exact_background_without_inference_or_paste(self):
        runner = GFPGANRunner(device="cpu")
        runner.model, runner.helper = Identity(), Helper(face=False)
        background = self.image.resize((28, 36))
        with patch.object(runner, "_load"):
            result, details = runner.run(self.image, background, lambda *_: None)
        np.testing.assert_array_equal(result, background)
        self.assertEqual(details["faces_restored"], 0)
        self.assertEqual(details["face_status"], "no_faces")
        self.assertFalse(hasattr(runner.model, "seen"))
        self.assertFalse(runner.helper.paste_called)

    def test_changed_asset_is_rejected_by_sha256(self):
        entries = {}
        for name, url in ASSETS.items():
            target = self.root / name
            target.write_bytes(b"fixture")
            entries[name] = {"source_url": url, "sha256": sha256(target), "bytes": target.stat().st_size}
        (self.root / "manifest.json").write_text(json.dumps({"assets": entries}), encoding="utf-8")
        self.assertEqual(asset_manifest(self.root)["assets"], entries)
        (self.root / "GFPGANv1.4.pth").write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "manifest"):
            asset_manifest(self.root)

    def test_health_reports_setup_status_without_loading_faces(self):
        app = create_app(self.root / "jobs", Background(), Background(), face_runner=Faces(ready=False), experimental_faces=True)
        try:
            health = next(route.endpoint for route in app.routes if route.path == "/api/health")()
            self.assertTrue(health["features"]["gfpgan"])
            self.assertFalse(health["gfpgan"]["ready"])
            self.assertFalse(health["gfpgan"]["model_loaded"])
        finally:
            app.state.jobs.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
