"""Contract checks for the optional composite pipeline; no model forward."""
import json
from pathlib import Path
import tempfile
import unittest

from fastapi import HTTPException
from PIL import Image

from local_sr.app import JobStore, create_app
from test_local_sr_selection_reference import ColorRunner, endpoint


class Portrait:
    def __init__(self, ready=True, fail=False):
        self.ready, self.fail = ready, fail

    def availability(self):
        return {"ready": self.ready}

    def run(self, background, folder, progress):
        if self.fail:
            raise RuntimeError("portrait failure")
        assert background.getpixel((0, 0)) == (0, 0, 255)
        return background.copy(), {"faces_restored": 0, "device": "cpu", "notice": "No face; unchanged SRGAN."}


class PortraitTests(unittest.TestCase):
    def test_only_portrait_and_combination_reuse_srgan_once(self):
        for methods in [("srgan_portrait",), ("srgan", "srgan_portrait")]:
            with self.subTest(methods=methods), tempfile.TemporaryDirectory() as temp:
                gan = ColorRunner("blue")
                store = JobStore(Path(temp), ColorRunner("red"), gan,
                                 enable_portrait=True, portrait_runner=Portrait())
                job = store.submit(Image.new("RGB", (8, 6)), methods)
                store.close()
                result = store.get(job["id"])
                self.assertEqual(result["status"], "done", result)
                self.assertEqual(gan.calls, 1)
                self.assertEqual(result["results"][-1]["faces_restored"], 0)
                self.assertEqual(Image.open(Path(temp)/job["id"]/"srgan_portrait.png").size, (32, 24))
                metadata = json.loads((Path(temp)/job["id"]/"metadata.json").read_text("utf-8"))
                self.assertEqual(set(metadata["provenance"]["models"]), {"srgan"})

    def test_missing_assets_fail_before_job_is_queued(self):
        with tempfile.TemporaryDirectory() as temp:
            store = JobStore(Path(temp), ColorRunner("red"), ColorRunner("blue"),
                             enable_portrait=True, portrait_runner=Portrait(ready=False))
            try:
                with self.assertRaises(HTTPException) as caught:
                    store.submit(Image.new("RGB", (8, 6)), ["srgan_portrait"])
                self.assertEqual(caught.exception.status_code, 503)
                self.assertFalse(store.jobs)
            finally:
                store.close()

    def test_worker_error_is_not_reported_as_success(self):
        with tempfile.TemporaryDirectory() as temp:
            store = JobStore(Path(temp), ColorRunner("red"), ColorRunner("blue"),
                             enable_portrait=True, portrait_runner=Portrait(fail=True))
            job = store.submit(Image.new("RGB", (8, 6)), ["srgan_portrait"])
            store.close()
            result = store.get(job["id"])
            self.assertEqual(result["status"], "error")
            self.assertFalse(result["results"])

    def test_health_advertises_optional_capability(self):
        with tempfile.TemporaryDirectory() as temp:
            app = create_app(Path(temp), ColorRunner("red"), ColorRunner("blue"),
                             enable_portrait=True, portrait_runner=Portrait())
            try:
                health = endpoint(app, "/api/health")()
                self.assertTrue(health["portrait"]["ready"])
                self.assertIn("srgan_portrait", health["methods"])
            finally:
                app.state.jobs.close()
