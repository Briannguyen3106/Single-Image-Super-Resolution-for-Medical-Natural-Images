import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from fastapi import HTTPException
import numpy as np
from PIL import Image

from local_sr.app import JobStore, Mode, create_app
from local_sr.face_region import validate_face_region, validate_face_regions
from local_sr.face_restore import FaceNotFoundError, GFPGANRunner
from test_local_sr_gfpgan import Background, Faces, Helper, Identity
from test_local_sr_selection_reference import endpoint, immediate, png, request


class RegionalFaces(Faces):
    def run(self, image, background, progress, *, region=None, regions=None, face_source="srgan"):
        self.received_region = region
        self.received_regions = [region] if region else list(regions or [])
        self.received_source = face_source
        details = {"faces_restored": len(self.received_regions), "selection_mode": "manual",
                   "face_regions": [list(box) for box in self.received_regions], "face_source": face_source}
        if region:
            details["face_region"] = list(region)
        return background.copy(), details


class RegionalEngine(GFPGANRunner):
    def __init__(self, fail_at=()):
        super().__init__(device="cpu")
        self.helper = SimpleNamespace(clean_all=lambda: None)
        self.calls = []
        self.fail_at = fail_at

    def _load(self):
        pass

    def _restore(self, image, background, progress, region=None, *, output_scale=4):
        self.calls.append((image, region, output_scale))
        if len(self.calls) in self.fail_at:
            raise FaceNotFoundError("fixture no face")
        restored = Image.new("RGB", background.size, (20 * len(self.calls), 100, 200))
        return restored, {"face_region": list(region), "face_box_lr": list(region),
                          "landmarks_lr": [[region[0], region[1]]] * 5, "faces_restored": 1}


class Detector:
    def __init__(self, rows):
        self.rows = rows

    def detect_faces(self, image, threshold):
        self.input = image.copy()
        self.threshold = threshold
        return np.asarray(self.rows, dtype=np.float32).reshape(-1, 15)


class RegionHelper(Helper):
    def __init__(self, rows):
        super().__init__()
        self.face_det = Detector(rows)

    def paste_faces_to_input_image(self, upsample_img):
        return np.full_like(upsample_img, (30, 200, 90))


class FaceRegionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = Image.new("RGB", (40, 30), (200, 80, 30))

    def tearDown(self):
        self.temp.cleanup()

    def test_rectangle_bounds_types_and_minimum_size(self):
        self.assertIsNone(validate_face_region(None, self.source.size))
        self.assertEqual(validate_face_region([0, 0, 40, 30], self.source.size), (0, 0, 40, 30))
        for region in [[], [0, 0, 10], [0, 0, 10, 10, 10], [-1, 0, 10, 10], [1, 1, 41, 30],
                       [10, 10, 1, 1], [0, 0, 7, 10], [0, 0, 10, 7], [0., 0, 10, 10],
                       [False, 0, 10, 10], "0,0,10,10", [0, 0, float("nan"), 10]]:
            with self.subTest(region=region), self.assertRaises(ValueError):
                validate_face_region(region, self.source.size)

    def test_regions_reject_overlap_limit_and_bad_entries(self):
        self.assertEqual(validate_face_regions(None, self.source.size), ())
        self.assertEqual(validate_face_regions([[0, 0, 8, 8], [8, 0, 16, 8]], self.source.size),
                         ((0, 0, 8, 8), (8, 0, 16, 8)))
        for regions in [[[0, 0, 10, 10], [5, 5, 15, 15]], [None], [[0, 0, 8, 8]] * 11]:
            with self.subTest(regions=regions), self.assertRaises(ValueError):
                validate_face_regions(regions, self.source.size)

    def test_invalid_region_or_missing_gfpgan_creates_no_job(self):
        store = JobStore(self.root, Background(), Background(), face_runner=Faces(), experimental_faces=True)
        try:
            for methods, region in [(["srgan"], [0, 0, 10, 10]), (["gfpgan"], [0, 0, 100, 10])]:
                with self.assertRaises(HTTPException) as caught:
                    store.submit(self.source, methods, face_region=region)
                self.assertEqual(caught.exception.status_code, 422)
                self.assertFalse(store.jobs)
        finally:
            store.close()

    def test_api_passes_region_to_runner_and_records_metadata(self):
        faces = RegionalFaces()
        app = create_app(self.root, Background(), Background(), face_runner=faces, experimental_faces=True)
        try:
            job = immediate(endpoint(app, "/api/jobs")(
                request(png(self.source)), mode=Mode.both, methods=["srgan", "gfpgan"],
                filename="source.png", face_region=[5, 6, 20, 24]))
            app.state.jobs.close()
            result = app.state.jobs.get(job["id"])
            self.assertEqual(result["status"], "done", result)
            self.assertEqual(faces.received_region, (5, 6, 20, 24))
            self.assertEqual(result["face_region"], [5, 6, 20, 24])
            metadata = json.loads((self.root / job["id"] / "metadata.json").read_text("utf-8"))
            self.assertEqual(metadata["face_region"], [5, 6, 20, 24])
            self.assertEqual(metadata["results"][1]["face_region"], [5, 6, 20, 24])
        finally:
            app.state.jobs.close()

    def test_manual_face_maps_back_to_original_and_never_changes_outside_selection(self):
        region = (5, 6, 21, 22)
        landmarks = [24, 24, 40, 24, 32, 32, 24, 40, 40, 40]
        rows = [[16, 16, 48, 48, .99, *landmarks], [0, 0, 8, 8, .999, *([4, 4] * 5)]]
        runner = GFPGANRunner(device="cpu")
        runner.model, runner.helper = Identity(), RegionHelper(rows)
        background = Image.new("RGB", (160, 120), "blue")
        result, details = runner.run(self.source, background, lambda *_: None, region=region, face_source="lr")
        self.assertEqual(details["detection_scale"], 4)
        self.assertEqual(details["detections_in_region"], 2)
        np.testing.assert_allclose(details["landmarks_lr"], np.array(landmarks).reshape(5, 2) / 4 + [5, 6])
        self.assertEqual(runner.helper.face_det.input.shape, (64, 64, 3))
        np.testing.assert_array_equal(runner.helper.face_det.input[0, 0], [30, 80, 200])
        self.assertEqual(runner.helper.original.shape, (30, 40, 3))
        expected = np.array(background)
        expected[24:88, 20:84] = [90, 200, 30]
        np.testing.assert_array_equal(np.array(result), expected)
        self.assertFalse(runner.helper.all_landmarks_5)

    def test_manual_no_landmarks_reports_failure_instead_of_success(self):
        runner = GFPGANRunner(device="cpu")
        runner.model, runner.helper = Identity(), RegionHelper([])
        with self.assertRaisesRegex(RuntimeError, "căn chỉnh"):
            runner.run(self.source, self.source.resize((160, 120)), lambda *_: None, region=(5, 6, 21, 22))
        self.assertFalse(hasattr(runner.model, "seen"))

    def test_multiple_regions_partial_failure_and_default_srgan_source(self):
        runner = RegionalEngine(fail_at=(2,))
        background = Image.new("RGB", (160, 120), "blue")
        regions = [(0, 0, 8, 8), (16, 0, 24, 8), (32, 0, 40, 8)]
        result, details = runner.run(self.source, background, lambda *_: None, regions=regions)
        self.assertEqual(details["face_source"], "srgan")
        self.assertEqual(details["regions_processed"], 2)
        self.assertEqual(details["faces_restored"], 2)
        self.assertIn("Vùng 2", details["notice"])
        self.assertEqual([record["status"] for record in details["region_results"]], ["restored", "no_face", "restored"])
        for image, box, scale in runner.calls:
            self.assertIs(image, background)
            self.assertEqual(scale, 1)
        self.assertEqual(runner.calls[0][1], (0, 0, 32, 32))
        expected = np.array(background)
        expected[0:32, 0:32] = [20, 100, 200]
        expected[0:32, 128:160] = [60, 100, 200]
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(details["region_results"][2]["face_box_lr"], [32, 0, 40, 8])
        np.testing.assert_array_equal(background, Image.new("RGB", background.size, "blue"))

    def test_all_regions_fail_and_switch_source_sets_correct_paste_scale(self):
        runner = RegionalEngine(fail_at=(1, 2))
        background = Image.new("RGB", (160, 120), "blue")
        with self.assertRaises(FaceNotFoundError):
            runner.run(self.source, background, lambda *_: None, regions=[(0, 0, 8, 8), (16, 0, 24, 8)])
        runner.fail_at = ()
        runner.run(self.source, background, lambda *_: None, region=(0, 0, 8, 8), face_source="lr")
        self.assertIs(runner.calls[-1][0], self.source)
        self.assertEqual(runner.calls[-1][2], 4)
        self.assertEqual(runner.helper.upscale_factor, 4)
        runner.run(self.source, background, lambda *_: None, region=(0, 0, 8, 8))
        self.assertIs(runner.calls[-1][0], background)
        self.assertEqual(runner.helper.upscale_factor, 1)

    def test_srgan_source_detector_and_metadata_use_correct_coordinate_system(self):
        landmarks = [24, 24, 40, 24, 32, 32, 24, 40, 40, 40]
        runner = GFPGANRunner(device="cpu")
        runner.model, runner.helper = Identity(), RegionHelper([[16, 16, 48, 48, .99, *landmarks]])
        background = Image.new("RGB", (160, 120), "blue")
        result, details = runner.run(self.source, background, lambda *_: None, region=(5, 6, 21, 22))
        self.assertEqual(result.size, (160, 120))
        self.assertEqual(runner.helper.original.shape, (120, 160, 3))
        np.testing.assert_array_equal(runner.helper.face_det.input[0, 0], [255, 0, 0])
        np.testing.assert_allclose(details["landmarks_lr"], np.array(landmarks).reshape(5, 2) / 4 + [5, 6])
        self.assertEqual(details["face_region"], [5, 6, 21, 22])
        self.assertEqual(details["face_source_scale"], 4)

    def test_multi_region_api_source_and_validation(self):
        faces = RegionalFaces()
        app = create_app(self.root, Background(), Background(), face_runner=faces, experimental_faces=True)
        try:
            submit = endpoint(app, "/api/jobs")
            job = immediate(submit(request(png(self.source)), mode=Mode.both, methods=["gfpgan"],
                                   filename="source.png", face_regions=[0, 0, 8, 8, 16, 0, 24, 8], face_source="lr"))
            app.state.jobs.close()
            result = app.state.jobs.get(job["id"])
            self.assertEqual(result["status"], "done", result)
            self.assertEqual(result["face_regions"], [[0, 0, 8, 8], [16, 0, 24, 8]])
            self.assertIsNone(result["face_region"])
            self.assertEqual(faces.received_source, "lr")
            for arguments in [{"face_regions": [0, 0, 8]},
                              {"face_regions": [0, 0, 8, 8], "face_region": [0, 0, 8, 8]},
                              {"face_regions": [0, 0, 10, 10, 5, 5, 15, 15]}, {"face_source": "hr"}]:
                with self.assertRaises(HTTPException) as caught:
                    immediate(submit(request(png(self.source)), mode=Mode.both, methods=["gfpgan"], **arguments))
                self.assertEqual(caught.exception.status_code, 422)
        finally:
            app.state.jobs.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
