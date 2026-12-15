"""Face fine-tune dispatch must use its own weights and retain original SRGAN."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from local_sr.app import JobStore, create_app
from local_sr.inference import MODEL_SPECS, SRRunner
from test_local_sr_selection_reference import ColorRunner, endpoint, immediate, png, request


class Face50kTests(unittest.TestCase):
    def test_upload_without_model_selection_uses_only_face50k(self):
        with tempfile.TemporaryDirectory() as folder:
            resnet, gan, face = [ColorRunner(c) for c in ("red", "blue", "green")]
            app = create_app(Path(folder), resnet, gan, face_runner=face)
            try:
                health = endpoint(app, "/api/health")()
                self.assertEqual(health["default_method"], "srgan_face50k")
                self.assertFalse(health["features"]["portrait"])
                self.assertNotIn("srgan_portrait", health["methods"])
                job = immediate(endpoint(app, "/api/jobs")(request(png(Image.new("RGB", (7, 5)))), methods=None))
                app.state.jobs.close()
                result = app.state.jobs.get(job["id"])
                self.assertEqual(result["status"], "done", result)
                self.assertEqual([r["method"] for r in result["results"]], ["srgan_face50k"])
                self.assertEqual((resnet.calls, gan.calls, face.calls), (0, 0, 1))
            finally:
                app.state.jobs.close()

    def test_selection_dispatch_png_and_source_metadata(self):
        for selected in [("srgan_face50k",), ("srgan_face50k", "srgan", "srgan_face50k")]:
            with self.subTest(selected=selected), tempfile.TemporaryDirectory() as folder:
                resnet, original, face = [ColorRunner(c) for c in ("red", "blue", "green")]
                store = JobStore(Path(folder), resnet, original, face_runner=face)
                try:
                    job = store.submit(Image.new("RGB", (7, 5)), selected)
                finally:
                    store.close()
                result = store.get(job["id"])
                self.assertEqual(result["status"], "done", result)
                expected = (["srgan", "srgan_face50k"] if "srgan" in selected else ["srgan_face50k"])
                self.assertEqual([r["method"] for r in result["results"]], expected)
                self.assertEqual((resnet.calls, original.calls, face.calls), (0, int("srgan" in selected), 1))
                with Image.open(Path(folder) / job["id"] / "srgan_face50k.png") as image:
                    np.testing.assert_array_equal(np.asarray(image), np.asarray(Image.new("RGB", (28, 20), "green")))
                metadata = json.loads((Path(folder) / job["id"] / "metadata.json").read_text("utf-8"))
                spec = MODEL_SPECS["srgan_face50k"]
                actual = metadata["provenance"]["models"]["srgan_face50k"]
                self.assertEqual(actual["checkpoint_sha256"], spec["sha256"])
                self.assertEqual(actual["checkpoint_step"], 50000)
                self.assertEqual(actual["logical_run_id"], spec["run_id"])

    def test_health_tracks_face_runner_independently(self):
        with tempfile.TemporaryDirectory() as folder:
            face = ColorRunner("green")
            face.model = object()
            app = create_app(Path(folder), ColorRunner("red"), ColorRunner("blue"), face_runner=face)
            try:
                health = endpoint(app, "/api/health")()
                self.assertTrue(health["models"]["srgan_face50k"]["model_loaded"])
                self.assertFalse(health["models"]["srgan"]["model_loaded"])
                self.assertEqual(health["models"]["srgan_face50k"]["checkpoint_step"], 50000)
            finally:
                app.state.jobs.close()


if __name__ == "__main__":
    unittest.main()
