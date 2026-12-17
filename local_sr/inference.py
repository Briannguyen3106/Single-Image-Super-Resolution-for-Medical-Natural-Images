from __future__ import annotations

import gc
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
import torch

from .model_arch import MSRResNet, MSRResNet25D

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REFERENCE_COMMIT = "b638e0e09efa150293423adab6f47a335fb8cd1a"

MODEL_SPECS = {
    "srresnet": {
        "label": "SRResNet best995k",
        "checkpoint": MODELS_DIR / "srresnet_best995k.pt",
        "step": 995000,
        "kind": "div2k_srresnet_x4_inference",
        "config_kind": "div2k_srresnet_x4_v1",
        "run_id": "2a65e9aa59954cc4adfb4c6f0f0973e7",
        "mri_25d": False,
    },
    "srgan": {
        "label": "SRGAN best145k",
        "checkpoint": MODELS_DIR / "srgan_best145k.pt",
        "step": 145000,
        "kind": "div2k_srgan_x4_inference",
        "config_kind": "div2k_srgan_x4_v1",
        "run_id": "d9b48f45ab3d4f64a938b5694b42e2f6",
        "mri_25d": False,
    },
    "srgan_face50k": {
        "label": "SRGAN-Face 50k",
        "checkpoint": MODELS_DIR / "srgan_face50k.pt",
        "step": 50000,
        "kind": "face_sr_G_inference_v1",
        "config_kind": "face_sr_frozen_geometry_v1",
        "run_id": "45341c03c2e84c50ca440e91",
        "mri_25d": False,
    },
    "srresnet_mri": {
        "label": "SRResNet-MRI 2.5D",
        "checkpoint": MODELS_DIR / "srresnet_mri_25d.pt",
        "step": 60000,
        "kind": "mri_msrresnet25d_ixi_t1_v1_inference",
        "config_kind": "mri_msrresnet25d_ixi_t1_v1",
        "run_id": "mri_srresnet_bicubic_v1",
        "mri_25d": True,
        "mri_2d": False,
    },
    "srresnet_mri_2d": {
        "label": "SRResNet-MRI 2D",
        "checkpoint": MODELS_DIR / "srresnet_mri_2d.pt",
        "step": 60000,
        "kind": "mri_msrresnet25d_ixi_t1_v1_inference",
        "config_kind": "mri_msrresnet25d_ixi_t1_v1",
        "run_id": "mri_srresnet_bicubic_2d_v1",
        "mri_25d": False,
        "mri_2d": True,
    },
    "srgan_mri": {
        "label": "SRGAN-MRI 2.5D",
        "checkpoint": MODELS_DIR / "srgan_mri_25d.pt",
        "step": 20000,
        "kind": "mri_srgan25d_ixi_t1_v1_inference",
        "config_kind": "mri_srgan25d_ixi_t1_v1",
        "run_id": "mri_srgan_bicubic_v1",
        "mri_25d": True,
    },
}


class SRRunner:
    def __init__(self, device: str | None = None, *, method: str = "srresnet"):
        self.spec = MODEL_SPECS[method]
        self.method = method
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.loaded_step: int | None = None

    def load(self):
        if self.model is not None:
            return self.model
        spec = self.spec
        checkpoint = torch.load(spec["checkpoint"], map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        if spec["mri_25d"]:
            expected = {"scale": 4, "features": 64, "blocks": 16, "in_ch": 3, "out_ch": 1}
            if checkpoint["kind"] != spec["kind"] or config["kind"] != spec["config_kind"]:
                raise RuntimeError(f"Checkpoint kind mismatch for {spec['label']}.")
            for key, value in expected.items():
                if config[key] != value:
                    raise RuntimeError(f"Checkpoint config mismatch for {spec['label']}.")
            if checkpoint["step"] != spec["step"]:
                raise RuntimeError(f"Checkpoint step mismatch for {spec['label']}.")
            model = MSRResNet25D(num_in_ch=3, num_out_ch=1, num_feat=64, num_block=16, upscale=4)
        elif spec.get("mri_2d"):
            expected = {"scale": 4, "features": 64, "blocks": 16, "in_ch": 1, "out_ch": 1}
            if checkpoint["kind"] != spec["kind"] or config["kind"] != spec["config_kind"]:
                raise RuntimeError(f"Checkpoint kind mismatch for {spec['label']}.")
            for key, value in expected.items():
                if config[key] != value:
                    raise RuntimeError(f"Checkpoint config mismatch for {spec['label']}.")
            if checkpoint["step"] != spec["step"]:
                raise RuntimeError(f"Checkpoint step mismatch for {spec['label']}.")
            model = MSRResNet25D(num_in_ch=1, num_out_ch=1, num_feat=64, num_block=16, upscale=4)
        else:
            expected = {"kind": spec["config_kind"], "scale": 4, "features": 64, "blocks": 16}
            if self.method == "srgan_face50k":
                expected.update({"run_id": spec["run_id"], "phase": "continue_face20k_to50k_v1"})
            else:
                expected.update({"precision": "IEEE_FP32", "ema": False, "reference_commit": REFERENCE_COMMIT})
            if self.method == "srgan":
                expected.update({"best_metric": "min_mean_LPIPS"})
            if checkpoint["kind"] != spec["kind"] or checkpoint["step"] != spec["step"]:
                raise RuntimeError(f"Checkpoint metadata mismatch for {spec['label']}.")
            for key, value in expected.items():
                if config[key] != value:
                    raise RuntimeError(f"Checkpoint config mismatch for {spec['label']}.")
            model = MSRResNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=16, upscale=4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model.load_state_dict(checkpoint["model"], strict=True)
        self.loaded_step = checkpoint["step"]
        del checkpoint
        self.model = model.eval().requires_grad_(False).to(self.device)
        return self.model

    @torch.inference_mode()
    def predict_patch(self, pixels: np.ndarray) -> np.ndarray:
        """Return float HWC (3-ch RGB) on CPU; only this patch lives on the GPU."""
        model = self.load()
        normalized = np.asarray(pixels, dtype=np.float32) / 255.0
        if self.spec.get("mri_25d") or self.spec.get("mri_2d"):
            # Convert RGB image to luminance. 2.5D repeats it across the 3 channels
            # [I, I, I]; 2D uses the single grayscale slice directly.
            if normalized.ndim == 3 and normalized.shape[2] == 3:
                gray = (0.299 * normalized[..., 0] + 0.587 * normalized[..., 1] + 0.114 * normalized[..., 2])
            else:
                gray = normalized.squeeze(-1) if normalized.ndim == 3 else normalized
            if self.spec.get("mri_2d"):
                stacked = gray[None, ...]
            else:
                stacked = np.stack([gray, gray, gray], axis=0)
            tensor = torch.from_numpy(np.ascontiguousarray(stacked)).unsqueeze(0).to(device=self.device, dtype=torch.float32)
            prediction = model(tensor)[0, 0].cpu().numpy()
            return np.repeat(prediction[..., None], 3, axis=2).copy()
        tensor = torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1)))
        tensor = tensor.unsqueeze(0).to(device=self.device, dtype=torch.float32)
        prediction = model(tensor)
        return prediction[0].permute(1, 2, 0).cpu().numpy().copy()

    def tiled(self, pixels: np.ndarray, core: int = 192, halo: int = 48,
              progress: Callable[[float, str], None] | None = None,
              float_output: bool = False) -> np.ndarray:
        height, width = pixels.shape[:2]
        output = np.empty((height * 4, width * 4, 3), dtype=np.float32 if float_output else np.uint8)
        total = ((height + core - 1) // core) * ((width + core - 1) // core)
        done = 0
        for y in range(0, height, core):
            for x in range(0, width, core):
                y1, x1 = min(y + core, height), min(x + core, width)
                top, left = max(0, y - halo), max(0, x - halo)
                bottom, right = min(height, y1 + halo), min(width, x1 + halo)
                patch = self.predict_patch(pixels[top:bottom, left:right])
                result = patch[(y-top)*4:(y1-top)*4, (x-left)*4:(x1-left)*4]
                if not float_output:
                    result = np.rint(np.clip(result, 0, 1) * 255).astype(np.uint8)
                output[y*4:y1*4, x*4:x1*4] = result
                del patch, result
                done += 1
                if progress:
                    progress(done / total, f"Đang xử lý {self.spec['label']} · vùng {done}/{total}")
        return output

    def run(self, image: Image.Image, progress: Callable[[float, str], None]) -> Image.Image:
        progress(0, f"Đang nạp và kiểm tra model {self.spec['label']}…")
        self.load()
        pixels = np.asarray(image, dtype=np.uint8)
        plans = [None, 192, 96, 48] if image.width * image.height <= 256 * 256 else [192, 96, 48]
        for index, core in enumerate(plans):
            try:
                if core is None:
                    prediction = self.predict_patch(pixels)
                    result = np.rint(np.clip(prediction, 0, 1) * 255).astype(np.uint8)
                    del prediction
                else:
                    result = self.tiled(pixels, core=core, progress=progress)
                progress(1, f"Đã xử lý {self.spec['label']}")
                return Image.fromarray(result)
            except torch.cuda.OutOfMemoryError:
                if self.device != "cuda" or index == len(plans) - 1:
                    raise RuntimeError("GPU không đủ bộ nhớ. Hãy đóng ứng dụng dùng GPU hoặc thử ảnh nhỏ hơn.") from None
            gc.collect()
            torch.cuda.empty_cache()
            progress(0, "GPU thiếu bộ nhớ, đang thử vùng xử lý nhỏ hơn…")
        raise RuntimeError("Không thể xử lý ảnh.")
