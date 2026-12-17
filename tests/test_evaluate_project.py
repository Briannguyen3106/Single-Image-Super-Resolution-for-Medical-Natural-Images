"""Guard the evaluation protocol and input alignment, without SR inference."""
import ast
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from tools.evaluate_project import ROOT, cpu_metrics, load_pair, means, read, save


class EvaluationProtocolTests(unittest.TestCase):
    def test_cpu_metrics_match_reference_formula(self):
        rng = np.random.default_rng(20261210)
        hr = rng.random((29, 37, 3), dtype=np.float32)
        sr = np.clip(hr + rng.normal(0, .08, hr.shape).astype(np.float32), 0, 1)
        mse = float(np.mean((hr.astype(np.float64) - sr.astype(np.float64)) ** 2))
        expected_psnr = float(10 * math.log10(1.0 / mse))
        _, ssim_map = structural_similarity(hr, sr, data_range=1., channel_axis=-1,
            gaussian_weights=True, sigma=1.5, win_size=11, use_sample_covariance=False,
            K1=.01, K2=.03, full=True)
        got = cpu_metrics(hr, sr)
        self.assertAlmostEqual(got["PSNR_dB"], expected_psnr, places=10)
        self.assertAlmostEqual(got["SSIM"], float(np.mean(ssim_map, dtype=np.float64)), places=10)
        h8 = np.rint(hr * 255).astype(np.uint8)
        s8 = np.rint(sr * 255).astype(np.uint8)
        mse8 = float(np.mean((h8[4:-4, 4:-4].astype(np.float64) - s8[4:-4, 4:-4].astype(np.float64)) ** 2))
        self.assertAlmostEqual(got["PSNR_RGB_u8_crop4_dB"], float(10 * math.log10((255.0 ** 2) / mse8)), places=10)

    def test_per_image_macro_average(self):
        rows = [{"PSNR_dB": 20, "SSIM": .4, "LPIPS": .3, "PSNR_RGB_u8_crop4_dB": 21},
                {"PSNR_dB": 30, "SSIM": .8, "LPIPS": .1, "PSNR_RGB_u8_crop4_dB": 31}]
        result = means(rows)
        self.assertEqual(result["PSNR_dB"], 25)
        self.assertAlmostEqual(result["SSIM"], .6)
        self.assertAlmostEqual(result["LPIPS"], .2)

    def test_div2k_pair_loader_aligns_hr_lr(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            low = root / "DIV2K_valid_LR_bicubic/X4/0801x4.png"
            high = root / "DIV2K_valid_HR/0801.png"
            low.parent.mkdir(parents=True)
            high.parent.mkdir()
            Image.new("RGB", (7, 5), "red").save(low)
            pixels = np.random.default_rng(9).integers(0, 256, (23, 29, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(high)
            lr, hr = load_pair(root, "0801")
            self.assertEqual(lr.shape, (5, 7, 3))
            np.testing.assert_array_equal(lr[0, 0], [255, 0, 0])
            np.testing.assert_allclose(hr, pixels[:20, :28].astype(np.float32) / 255)

    def test_save_is_atomic(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.json"
            save(path, {"value": 1})
            (path.with_suffix(".json.tmp")).write_text("partial", encoding="utf-8")
            save(path, {"value": 2})
            self.assertEqual(read(path), {"value": 2})
            self.assertFalse((path.with_suffix(".json.tmp")).exists())

    def test_eval_image_set_excludes_training_and_internal_validation(self):
        split = ast.literal_eval((ROOT / "data/splits/div2k_750_50_seed42.json").read_text(encoding="utf-8"))
        internal = read(ROOT / "submission/results/srgan/split.json")
        eval_ids = set(range(801, 901))
        self.assertFalse(eval_ids.intersection(set(split["train_ids"])))
        self.assertFalse(eval_ids.intersection(set(split["val_ids"])))
        self.assertFalse(eval_ids.intersection(set(internal["train_ids"])))
        self.assertFalse(eval_ids.intersection(set(internal["val_ids"])))

    def test_source_has_no_training_codepaths(self):
        source = (ROOT / "tools/evaluate_project.py").read_text(encoding="utf-8")
        self.assertNotIn("optimizer.step", source)
        self.assertNotIn("loss.backward", source)
        self.assertNotIn("model.train(", source)
        self.assertIn("SRRunner", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
