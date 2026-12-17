from io import BytesIO
import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from fastapi import HTTPException
from starlette.requests import Request

from local_sr.app import JobStore, Mode, create_app
from local_sr.reference import DatasetReferences


def png(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def immediate(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as finished:
        return finished.value
    finally:
        coroutine.close()
    raise AssertionError("Endpoint unexpectedly requires asynchronous I/O")


def request(data, *, origin="http://127.0.0.1:8765", content_type="application/octet-stream"):
    async def receive():
        return {"type": "http.request", "body": data, "more_body": False}
    return Request({"type": "http", "method": "POST", "path": "/api/jobs", "query_string": b"",
                    "headers": [(b"content-type", content_type.encode()), (b"origin", origin.encode())]}, receive)


def endpoint(app, path):
    return next(route.endpoint for route in app.routes if route.path == path)


class ColorRunner:
    device = "cpu"
    model = None

    def __init__(self, color):
        self.color = color
        self.calls = 0

    def run(self, image, progress):
        self.calls += 1
        progress(1, "Fixture")
        return Image.new("RGB", (image.width * 4, image.height * 4), self.color)


class SelectionReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.lr = Image.fromarray(np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3))
        self.hr = Image.fromarray(np.random.default_rng(22).integers(0, 256, (21, 30, 3), dtype=np.uint8))
        for split, image_id in (("train", "0001"), ("valid", "0801")):
            low = self.data / f"DIV2K_{split}_LR_bicubic/X4/{image_id}x4.png"
            high = self.data / f"DIV2K_{split}_HR/{image_id}.png"
            low.parent.mkdir(parents=True, exist_ok=True)
            high.parent.mkdir(parents=True, exist_ok=True)
            self.lr.save(low)
            self.hr.save(high)
        self.references = DatasetReferences(self.data)

    def tearDown(self):
        self.temp.cleanup()

    def test_train_and_valid_reference_pixels_and_modcrop(self):
        for image_id, split in (("0001", "train"), ("0801", "valid")):
            match = self.references.resolve(self.lr, image_id + "x4.png")
            self.assertIsNotNone(match)
            self.assertEqual(match.image_id, image_id)
            self.assertEqual(match.dataset, split)
            self.assertEqual(match.image.size, (28, 20))
            np.testing.assert_array_equal(np.asarray(match.image), np.asarray(self.hr)[:20, :28])

    def test_unrelated_same_name_changed_pixels_hr_and_path_are_not_paired(self):
        changed = self.lr.copy()
        changed.putpixel((0, 0), (255, 255, 255))
        for image, name in ((changed, "0001x4.png"), (self.hr, "0001.png"),
                            (self.lr, "missing.png"), (self.lr, "../0001x4.png"),
                            (self.lr, "C:\\data\\0001x4.png")):
            self.assertIsNone(self.references.resolve(image, name), name)

    def test_missing_or_misaligned_hr_does_not_claim_reference(self):
        high = self.data / "DIV2K_train_HR/0001.png"
        Image.new("RGB", (29, 19)).save(high)
        self.assertIsNone(self.references.resolve(self.lr, "0001x4.png"))
        Image.new("RGB", (32, 20)).save(high)
        self.assertIsNone(self.references.resolve(self.lr, "0001x4.png"))
        high.unlink()
        self.assertIsNone(self.references.resolve(self.lr, "0001x4.png"))

    def test_every_nonempty_model_subset_runs_only_selected_models(self):
        names = ("srresnet", "srgan", "bicubic")
        for count in (1, 2, 3):
            for chosen in itertools.combinations(names, count):
                with self.subTest(chosen=chosen):
                    resnet, gan = ColorRunner("red"), ColorRunner("blue")
                    store = JobStore(self.root / "jobs", resnet, gan, references=self.references)
                    try:
                        job = store.submit(self.lr, tuple(reversed(chosen)), filename="0001x4.png")
                    finally:
                        store.close()
                    result = store.get(job["id"])
                    self.assertEqual(result["status"], "done", result)
                    self.assertEqual(result["methods"], list(chosen))
                    self.assertEqual([r["method"] for r in result["results"]], list(chosen))
                    self.assertEqual(resnet.calls, int("srresnet" in chosen))
                    self.assertEqual(gan.calls, int("srgan" in chosen))
                    self.assertEqual(result["reference"]["image_id"], "0001")
                    folder = store.jobs[job["id"]].folder
                    with Image.open(folder / "hr.png") as reference:
                        np.testing.assert_array_equal(np.asarray(reference), np.asarray(self.hr)[:20, :28])
                    for method in chosen:
                        with Image.open(folder / f"{method}.png") as image:
                            expected = (self.lr.resize((28, 20), Image.Resampling.BICUBIC) if method == "bicubic"
                                        else Image.new("RGB", (28, 20), "red" if method == "srresnet" else "blue"))
                            np.testing.assert_array_equal(np.asarray(image), np.asarray(expected))
                    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
                    self.assertEqual(set(metadata["provenance"]["models"]), set(chosen) - {"bicubic"})
                    self.assertEqual(metadata["reference"]["image_id"], "0001")

    def test_preview_before_inference_job_and_asset_whitelist(self):
        resnet, gan = ColorRunner("red"), ColorRunner("blue")
        app = create_app(self.root / "preview_jobs", resnet, gan, references=self.references)
        try:
            preview = immediate(endpoint(app, "/api/reference")(request(png(self.lr)), filename="0001x4.png"))
            self.assertEqual(preview["reference"]["image_id"], "0001")
            self.assertEqual((resnet.calls, gan.calls), (0, 0))
            job = immediate(endpoint(app, "/api/jobs")(request(png(self.lr)), mode=Mode.both,
                            methods=["srresnet", "srgan"], filename="0001x4.png"))
            app.state.jobs.close()
            result = app.state.jobs.get(job["id"])
            self.assertEqual([r["method"] for r in result["results"]], ["srresnet", "srgan"])
            asset = endpoint(app, "/api/jobs/{job_id}/{asset}")(job["id"], "hr.png")
            with Image.open(asset.path) as image:
                self.assertEqual(image.size, (28, 20))
            for name in ("bicubic.png", "best.pt", "../input.png"):
                with self.assertRaises(HTTPException) as caught:
                    endpoint(app, "/api/jobs/{job_id}/{asset}")(job["id"], name)
                self.assertEqual(caught.exception.status_code, 404)
        finally:
            app.state.jobs.close()

    def test_api_empty_unknown_methods_and_upload_boundaries(self):
        app = create_app(self.root / "errors", ColorRunner("red"), ColorRunner("blue"), references=self.references)
        try:
            for chosen in ([], [""], ["unrecognized"]):
                with self.subTest(methods=chosen), self.assertRaises(HTTPException) as caught:
                    immediate(endpoint(app, "/api/jobs")(request(png(self.lr)), mode=Mode.both,
                              methods=chosen, filename="0001x4.png"))
                self.assertEqual(caught.exception.status_code, 422)
            for req, status in ((request(png(self.lr), origin="https://example.com"), 403),
                                (request(b"invalid"), 400),
                                (request(png(self.lr), content_type="image/png"), 415)):
                with self.assertRaises(HTTPException) as caught:
                    immediate(endpoint(app, "/api/reference")(req, filename="0001x4.png"))
                self.assertEqual(caught.exception.status_code, status)
        finally:
            app.state.jobs.close()

    def test_duplicate_selection_is_deduplicated(self):
        store = JobStore(self.root / "duplicates", ColorRunner("red"), ColorRunner("blue"), references=self.references)
        try:
            job = store.submit(self.lr, ("srgan", "srresnet", "srgan"))
        finally:
            store.close()
        result = store.get(job["id"])
        self.assertEqual([r["method"] for r in result["results"]], ["srresnet", "srgan"])
        self.assertIsNone(result["reference"])


class ProjectDatasetReferenceTests(unittest.TestCase):
    def test_existing_train_and_valid_pairs(self):
        data = Path(__file__).resolve().parents[1] / "data/DIV2K"
        references = DatasetReferences(data)
        for split, image_id in (("train", "0001"), ("valid", "0801")):
            with self.subTest(split=split):
                lr = data / f"DIV2K_{split}_LR_bicubic/X4/{image_id}x4.png"
                hr = data / f"DIV2K_{split}_HR/{image_id}.png"
                if not (lr.is_file() and hr.is_file()):
                    self.skipTest(f"DIV2K {split} pair unavailable")
                with Image.open(data / f"DIV2K_{split}_LR_bicubic/X4/{image_id}x4.png") as source:
                    match = references.resolve(source.convert("RGB"), image_id + "x4.png")
                    self.assertIsNotNone(match)
                    self.assertEqual(match.dataset, split)
                    self.assertEqual(match.image.size, (source.width * 4, source.height * 4))
                    with Image.open(data / f"DIV2K_{split}_HR/{image_id}.png") as high:
                        expected = high.convert("RGB").crop((0, 0, source.width * 4, source.height * 4))
                        np.testing.assert_array_equal(np.asarray(match.image), np.asarray(expected))
                    print(f"Verified actual DIV2K {split} {image_id}, HR {match.image.size}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
