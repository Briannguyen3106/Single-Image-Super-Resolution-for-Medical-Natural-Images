"""The normal product must run independently of the paused face experiments."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from fastapi import HTTPException
from PIL import Image

from local_sr.app import JobStore, Mode, create_app
from test_local_sr_selection_reference import endpoint, immediate, png, request


class Background:
    device = "cpu"
    model = None

    def __init__(self):
        self.calls = 0

    def run(self, image, progress):
        self.calls += 1
        progress(1, "fixture")
        return image.resize((image.width * 4, image.height * 4))


class MainScopeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.image = Image.new("RGB", (12, 10), "red")

    def tearDown(self):
        self.temp.cleanup()

    def test_health_exposes_face50k_and_legacy_all_keeps_three_methods(self):
        app = create_app(self.root, Background(), Background())
        try:
            health = endpoint(app, "/api/health")()
            self.assertEqual(health["methods"], ["srresnet", "srgan", "srgan_face50k", "srresnet_mri", "srresnet_mri_2d", "srgan_mri", "bicubic"])
            for method in ["gfpgan", "codeformer"]:
                self.assertNotIn(method, health["features"])
                self.assertNotIn(method, health)
            job = immediate(endpoint(app, "/api/jobs")(
                request(png(self.image)), mode=Mode.all, methods=None))
            app.state.jobs.close()
            result = app.state.jobs.get(job["id"])
            self.assertEqual(result["status"], "done", result)
            self.assertEqual([item["method"] for item in result["results"]], ["srresnet", "srgan", "bicubic"])
            metadata = json.loads((self.root / job["id"] / "metadata.json").read_text("utf-8"))
            self.assertNotIn("gfpgan", metadata["provenance"])
            self.assertNotIn("codeformer", metadata["provenance"])
        finally:
            app.state.jobs.close()

    def test_old_face_requests_rejected_without_running_or_saving(self):
        store = JobStore(self.root, Background(), Background())
        try:
            for methods, arguments in [(["srgan_text"], {}), (["srgan", "srgan_text"], {}),
                                       (["gfpgan"], {}), (["srgan", "codeformer"], {}),
                                       (["srgan"], {"face_region": [0, 0, 8, 8]}),
                                       (["srgan"], {"face_source": "lr"})]:
                with self.subTest(methods=methods, arguments=arguments), self.assertRaises(HTTPException) as caught:
                    store.submit(self.image, methods, **arguments)
                self.assertEqual(caught.exception.status_code, 422)
            self.assertFalse(store.jobs)
            self.assertEqual(store.gan_runner.calls, 0)
            self.assertFalse(list(self.root.iterdir()))
        finally:
            store.close()

    def test_fresh_default_process_never_imports_face_modules_or_dependencies(self):
        script = """
import sys, tempfile
from pathlib import Path
from local_sr.app import create_app
with tempfile.TemporaryDirectory() as folder:
    app = create_app(output_root=Path(folder))
    health = next(route.endpoint for route in app.routes if route.path == '/api/health')()
    app.state.jobs.close()
    forbidden = ['local_sr.face_restore', 'local_sr.codeformer', 'local_sr.face_assets',
                 'local_sr.codeformer_assets', 'gfpgan', 'facexlib', 'basicsr']
    assert not any(name in sys.modules for name in forbidden), [name for name in forbidden if name in sys.modules]
    assert health['methods'] == ['srresnet', 'srgan', 'srgan_face50k', 'srresnet_mri', 'srresnet_mri_2d', 'srgan_mri', 'bicubic']
print('Main app is independent of face experiments')
"""
        result = subprocess.run([sys.executable, "-X", "utf8", "-c", script],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True,
                                text=True, encoding="utf-8", timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
