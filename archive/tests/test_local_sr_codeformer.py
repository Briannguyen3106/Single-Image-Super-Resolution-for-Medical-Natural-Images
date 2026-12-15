"""Pipeline contracts with fixtures; these tests do not measure face quality."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException
import numpy as np
from PIL import Image

from local_sr.app import FACE_METHODS, EXPERIMENTAL_METHOD_ORDER as METHOD_ORDER, JobStore, Mode, create_app
from local_sr.codeformer import CodeFormerRunner
from local_sr import codeformer_assets, face_assets
from test_local_sr_gfpgan import Background, Faces, Helper, Identity
from test_local_sr_face_region import RegionHelper
from test_local_sr_selection_reference import endpoint, immediate, png, request


class CodeFaces(Faces):
    def run(self, image, background, progress, *, fidelity_weight=0.5, **options):
        self.options = {**options, "fidelity_weight": fidelity_weight}
        self.background = np.array(background)
        output, details = super().run(image, background, progress, face_source=options.get("face_source", "srgan"))
        details.update(fidelity_weight=fidelity_weight, face_source=options.get("face_source", "srgan"))
        return output, details


class CodeFormerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.image = Image.new("RGB", (40, 30), (200, 80, 30))

    def tearDown(self):
        self.temp.cleanup()

    def test_codeformer_combinations_share_original_srgan_once(self):
        # Include all 16 selections that contain CodeFormer, including face-only.
        others = [method for method in METHOD_ORDER if method != "codeformer"]
        for count in range(len(others) + 1):
            for subset in itertools.combinations(others, count):
                chosen = [method for method in METHOD_ORDER if method in {*subset, "codeformer"}]
                with self.subTest(chosen=chosen):
                    gan, code = Background(), CodeFaces()
                    store = JobStore(self.root / "jobs", Background(), gan,
                                     face_runner=Faces(), codeformer_runner=code, experimental_faces=True)
                    job = store.submit(self.image, list(reversed(chosen)), codeformer_weight=0.75)
                    store.close()
                    snapshot = store.get(job["id"])
                    self.assertEqual(snapshot["status"], "done", snapshot)
                    self.assertEqual(gan.calls, 1)
                    self.assertEqual([item["method"] for item in snapshot["results"]], chosen)
                    # GFPGAN's changed pixel must not become CodeFormer's source.
                    self.assertEqual(code.background[0, 0].tolist(), [200, 80, 30])
                    item = next(item for item in snapshot["results"] if item["method"] == "codeformer")
                    self.assertEqual(item["fidelity_weight"], 0.75)
                    self.assertEqual(item["background_reused"], bool(FACE_METHODS.intersection(subset) or "srgan" in subset))
                    with Image.open(store.jobs[job["id"]].folder / "codeformer.png") as result:
                        self.assertEqual(result.size, (160, 120))
                    metadata = json.loads((store.jobs[job["id"]].folder / "metadata.json").read_text("utf-8"))
                    self.assertIn("codeformer", metadata["provenance"])
                    self.assertIn("srgan", metadata["provenance"]["models"])

    def test_api_regions_source_fidelity_and_png_download(self):
        code = CodeFaces()
        app = create_app(self.root, Background(), Background(), face_runner=Faces(), codeformer_runner=code, experimental_faces=True)
        try:
            submit = endpoint(app, "/api/jobs")
            job = immediate(submit(request(png(self.image)), mode=Mode.both, methods=["codeformer"],
                                   face_regions=[0, 0, 8, 8, 16, 0, 24, 8], face_source="lr", codeformer_weight=1.0))
            app.state.jobs.close()
            result = app.state.jobs.get(job["id"])
            self.assertEqual(result["status"], "done", result)
            self.assertEqual(code.options, {"regions": ((0, 0, 8, 8), (16, 0, 24, 8)),
                                            "face_source": "lr", "fidelity_weight": 1.0})
            download = endpoint(app, "/api/jobs/{job_id}/{asset}")(job["id"], "codeformer.png", download=True)
            self.assertIn("attachment", download.headers["content-disposition"])
            self.assertTrue(Path(download.path).is_file())
            self.assertEqual(result["codeformer_weight"], 1.0)
        finally:
            app.state.jobs.close()

    def test_missing_codeformer_does_not_block_srgan_or_gfpgan(self):
        store = JobStore(self.root, Background(), Background(), face_runner=Faces(), codeformer_runner=CodeFaces(ready=False), experimental_faces=True)
        try:
            with self.assertRaises(HTTPException) as caught:
                store.submit(self.image, ["codeformer"])
            self.assertEqual(caught.exception.status_code, 503)
            self.assertFalse(store.jobs)
            job = store.submit(self.image, ["srgan", "gfpgan"])
        finally:
            store.close()
        self.assertEqual(store.get(job["id"])["status"], "done")

    def test_reject_invalid_fidelity_before_job_or_model(self):
        store = JobStore(self.root, Background(), Background(), codeformer_runner=CodeFaces(), experimental_faces=True)
        runner = CodeFormerRunner(device="cpu")
        try:
            for value in [float("nan"), float("inf"), -0.1, 1.1, True, "0.5"]:
                with self.subTest(value=value):
                    with self.assertRaises(HTTPException) as caught:
                        store.submit(self.image, ["codeformer"], codeformer_weight=value)
                    self.assertEqual(caught.exception.status_code, 422)
                    with self.assertRaises(ValueError):
                        runner.run(self.image, self.image, lambda *_: None, fidelity_weight=value)
            self.assertFalse(store.jobs)
            self.assertIsNone(runner.model)
        finally:
            store.close()

    def test_face_tensor_forward_arguments_and_outside_manual_region_for_both_sources(self):
        rows = [[16, 16, 48, 48, .99, 24, 24, 40, 24, 32, 32, 24, 40, 40, 40]]
        for source in ["lr", "srgan"]:
            runner = CodeFormerRunner(device="cpu")
            runner.model, runner.helper = Identity(), RegionHelper(rows)
            background = Image.new("RGB", (160, 120), "blue")
            result, details = runner.run(self.image, background, lambda *_: None,
                                         region=(5, 6, 21, 22), face_source=source, fidelity_weight=0.25)
            self.assertEqual(runner.model.options, {"w": 0.25, "adain": True})
            self.assertEqual(tuple(runner.model.seen.shape), (1, 3, 512, 512))
            np.testing.assert_allclose(runner.model.seen[0, :, 0, 0], np.array([200, 80, 30]) / 127.5 - 1, atol=1e-7)
            expected = np.array(background)
            expected[24:88, 20:84] = [90, 200, 30]
            np.testing.assert_array_equal(result, expected)
            self.assertEqual(details["fidelity_weight"], 0.25)
            self.assertIn("CodeFormer", details["notice"])

    def test_health_reports_uninstalled_without_loading(self):
        app = create_app(self.root, Background(), Background(), codeformer_runner=CodeFaces(ready=False), experimental_faces=True)
        try:
            report = endpoint(app, "/api/health")()
            self.assertTrue(report["features"]["codeformer"])
            self.assertFalse(report["codeformer"]["ready"])
            self.assertFalse(report["codeformer"]["model_loaded"])
        finally:
            app.state.jobs.close()

    def test_changed_code_or_checkpoint_rejected_and_setup_marker_required(self):
        entries = {}
        for name, url in codeformer_assets.ASSETS.items():
            path = self.root / name
            path.write_bytes(b"fixture")
            entries[name] = {"source_url": url, "sha256": face_assets.sha256(path), "bytes": 7}
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"source_ref": codeformer_assets.SOURCE_REF, "assets": entries}))
        codeformer_assets.asset_manifest(self.root)
        with patch.object(face_assets, "dependency_versions", return_value={}), patch.object(face_assets, "asset_manifest"):
            self.assertFalse(codeformer_assets.readiness(self.root)["ready"])
            (self.root / "setup_verified.json").write_text(json.dumps({"manifest_sha256": face_assets.sha256(manifest)}))
            self.assertTrue(codeformer_assets.readiness(self.root)["ready"])
        (self.root / "codeformer_arch.py").write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "manifest"):
            codeformer_assets.asset_manifest(self.root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
