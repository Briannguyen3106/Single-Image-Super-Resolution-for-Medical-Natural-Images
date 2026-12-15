"""Guard the evaluation protocol and input alignment, without SR inference."""
import ast
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from tools.evaluate_project import ROOT, cpu_metrics, digest, load_pair, means, read, save


class EvaluationProtocolTests(unittest.TestCase):
    def test_cpu_metrics_match_executed_validation_source(self):
        source = next(path for path in [ROOT / "submission/source/training_executed/srgan/source_metrics.py",
                                        ROOT / "training_executed/srgan/source_metrics.py"] if path.is_file())
        tree = ast.parse(source.read_text("utf-8"))
        definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                       and node.name in ("psnr", "cpu_image_metrics")]
        namespace = {"np": np, "math": math, "structural_similarity": structural_similarity}
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), "exec"), namespace)
        rng = np.random.default_rng(20261210)
        hr = rng.random((29, 37, 3), dtype=np.float32)
        sr = np.clip(hr + rng.normal(0, .08, hr.shape).astype(np.float32), 0, 1)
        self.assertEqual(cpu_metrics(hr, sr), namespace["cpu_image_metrics"](hr, sr))

    def test_per_image_macro_average(self):
        rows = [{"PSNR_dB": 20, "SSIM": .4, "LPIPS": .3, "PSNR_RGB_u8_crop4_dB": 21},
                {"PSNR_dB": 30, "SSIM": .8, "LPIPS": .1, "PSNR_RGB_u8_crop4_dB": 31}]
        result = means(rows)
        self.assertEqual(result["PSNR_dB"], 25)
        self.assertAlmostEqual(result["SSIM"], .6)
        self.assertAlmostEqual(result["LPIPS"], .2)

    def test_pair_modcrop_and_reject_misalignment(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            low = root / "DIV2K_valid_LR_bicubic/X4/0801x4.png"
            high = root / "DIV2K_valid_HR/0801.png"
            low.parent.mkdir(parents=True)
            high.parent.mkdir(parents=True)
            Image.new("RGB", (13, 11), "red").save(low)
            Image.new("RGB", (53, 46), "blue").save(high)
            lr, hr = load_pair(root, "0801")
            self.assertEqual(lr.shape, (11, 13, 3))
            self.assertEqual(hr.shape, (44, 52, 3))
            Image.new("RGB", (56, 44), "blue").save(high)
            with self.assertRaises(AssertionError):
                load_pair(root, "0801")

    def test_atomic_json_roundtrip_and_no_nonfinite_numbers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows/0801_srgan.json"
            data = {"signature": "fixed", "LPIPS": .1}
            save(path, data)
            original = digest(path)
            self.assertEqual(read(path), data)
            with self.assertRaises(ValueError):
                save(path, {"score": float("nan")})
            self.assertEqual(digest(path), original)


if __name__ == "__main__":
    unittest.main(verbosity=2)
