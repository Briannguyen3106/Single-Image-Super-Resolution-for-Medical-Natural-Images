from __future__ import annotations

import gc
import hashlib
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
import torch

from .model_arch import MSRResNet, MSRResNet25D

ROOT = Path(__file__).resolve().parents[1]


def _checkpoint_path(filename: str, original: str) -> Path:
    packaged = ROOT / "models" / filename
    return packaged if packaged.is_file() else ROOT / original

CHECKPOINT = _checkpoint_path("srresnet_best995k.pt", "outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/payload/best.pt")
CHECKPOINT_SHA256 = "be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664"
REFERENCE_COMMIT = "b638e0e09efa150293423adab6f47a335fb8cd1a"
SRGAN_CHECKPOINT = _checkpoint_path("srgan_best145k.pt", "outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261123T030650Z_u0169957/payload/best.pt")
SRGAN_SHA256 = "3f3902404cb7a3667b046097901f7de8de1d371f877a7cc67f5151e971229d33"
FACE50K_CHECKPOINT = _checkpoint_path("srgan_face50k.pt", "outputs/runs/face_sr/45341c03c2e84c50ca440e91/inference/best50k.pt")
FACE50K_SHA256 = "9c6bdec28ae25b1e45f9f1c737ef79c2fc099fa82c16a859cb54125ecedd96ff"
MRI_SRRESNET_CHECKPOINT = _checkpoint_path("srresnet_mri_25d.pt", "outputs/runs/srresnet_mri/bicubic_v1/best.pt")
MRI_SRRESNET_SHA256 = "a96c12e47134429c9c6e2d3d7400697bcc3ff128f8a19ca8d5eb7b084e3ed5f1"
MRI_SRGAN_CHECKPOINT = _checkpoint_path("srgan_mri_25d.pt", "outputs/runs/srgan_mri/bicubic_v1/best.pt")
MRI_SRGAN_SHA256 = "0063926e2f70a6880807a8012305cdb83888daf01164d74f453992a848479ede"
MODEL_SPECS = {
    "srresnet": {"label": "SRResNet best995k", "checkpoint": CHECKPOINT,
                 "sha256": CHECKPOINT_SHA256, "step": 995000,
                 "kind": "lesson24_G_inference", "config_kind": "lesson24_msrresnet_baseline_v1",
                 "run_id": "2a65e9aa59954cc4adfb4c6f0f0973e7", "mri_25d": False},
    "srgan": {"label": "SRGAN best145k", "checkpoint": SRGAN_CHECKPOINT,
              "sha256": SRGAN_SHA256, "step": 145000,
              "kind": "lesson25_G_inference", "config_kind": "lesson25_msrgan_v1",
              "run_id": "d9b48f45ab3d4f64a938b5694b42e2f6", "mri_25d": False},
    "srgan_face50k": {"label": "SRGAN-Face", "checkpoint": FACE50K_CHECKPOINT,
                      "sha256": FACE50K_SHA256, "step": 50000,
                      "kind": "face_sr_G_inference_v1", "config_kind": "face_sr_frozen_geometry_v1",
                      "run_id": "45341c03c2e84c50ca440e91", "mri_25d": False},
    "srresnet_mri": {"label": "SRResNet-MRI (2.5D)", "checkpoint": MRI_SRRESNET_CHECKPOINT,
                     "sha256": MRI_SRRESNET_SHA256, "step": 60000,
                     "kind": "mri_msrresnet25d_ixi_t1_v1_inference",
                     "config_kind": "mri_msrresnet25d_ixi_t1_v1",
                     "run_id": "mri_srresnet_bicubic_v1", "mri_25d": True},
    "srgan_mri": {"label": "SRGAN-MRI (2.5D)", "checkpoint": MRI_SRGAN_CHECKPOINT,
                  "sha256": MRI_SRGAN_SHA256, "step": 20000,
                  "kind": "mri_srgan25d_ixi_t1_v1_inference",
                  "config_kind": "mri_srgan25d_ixi_t1_v1",
                  "run_id": "mri_srgan_bicubic_v1", "mri_25d": True},
}


class SRRunner:
    def __init__(self, device: str | None = None, *, method: str = "srresnet"):
        self.spec = MODEL_SPECS[method]
        self.method = method
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.loaded_sha256: str | None = self.spec.get("sha256")
        self.loaded_step: int | None = self.spec.get("step")

    def load(self):
        if self.model is not None:
            return self.model
        spec = self.spec
        checkpoint_path = spec["checkpoint"]
        if not checkpoint_path.is_file():
            raise RuntimeError(f"Không tìm thấy checkpoint {spec['label']} trong project.")
        digest = hashlib.sha256()
        with checkpoint_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        actual_sha256 = digest.hexdigest()
        if spec["sha256"] is not None and actual_sha256 != spec["sha256"]:
            raise RuntimeError(f"Checkpoint không khớp SHA256 của {spec['label']} đã xác minh.")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        config = checkpoint.get("config", {})
        if spec.get("mri_25d"):
            expected = {"kind": spec["config_kind"], "scale": 4, "features": 64, "blocks": 16,
                        "in_ch": 3, "out_ch": 1}
            if (checkpoint.get("kind") != spec["kind"]
                    or any(config.get(key) != value for key, value in expected.items())):
                raise RuntimeError(f"Checkpoint không đúng cấu hình {spec['label']}.")
            model = MSRResNet25D(num_in_ch=3, num_out_ch=1, num_feat=64, num_block=16, upscale=4)
        else:
            expected = {"kind": spec["config_kind"], "scale": 4, "features": 64, "blocks": 16,
                        "precision": "IEEE_FP32", "ema": False, "reference_commit": REFERENCE_COMMIT}
            if self.method == "srgan":
                expected.update(pretrain_sha256=CHECKPOINT_SHA256, best_metric="min_mean_LPIPS")
            elif self.method == "srgan_face50k":
                expected = {"kind": spec["config_kind"], "scale": 4, "features": 64, "blocks": 16,
                            "run_id": spec["run_id"], "source_G_sha256": SRGAN_SHA256,
                            "phase": "continue_face20k_to50k_v1",
                            "parent_checkpoint_sha256": "dbff79d8613381ecc0db0f667f8c0581594ebc044203893366a91638d2c61657"}
            if (checkpoint.get("kind") != spec["kind"]
                    or checkpoint.get("step") != spec["step"]
                    or any(config.get(key) != value for key, value in expected.items())):
                raise RuntimeError(f"Checkpoint không đúng cấu hình {spec['label']}.")
            model = MSRResNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=16, upscale=4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model.load_state_dict(checkpoint["model"], strict=True)
        self.loaded_sha256 = actual_sha256
        self.loaded_step = checkpoint.get("step", spec["step"])
        del checkpoint
        try:
            self.model = model.eval().requires_grad_(False).to(self.device)
        except torch.cuda.OutOfMemoryError:
            raise RuntimeError("GPU không đủ bộ nhớ để nạp model. Hãy đóng ứng dụng dùng GPU rồi thử lại.") from None
        return self.model

    @torch.inference_mode()
    def predict_patch(self, pixels: np.ndarray) -> np.ndarray:
        """Return float HWC (3-ch RGB) on CPU; only this patch lives on the GPU."""
        model = self.load()
        normalized = np.asarray(pixels, dtype=np.float32) / 255.0
        if self.spec.get("mri_25d"):
            # Convert RGB image to luminance and repeat across the 3 2.5D channels [I, I, I]
            # for single-slice 2D PNG/JPEG demo inference.
            if normalized.ndim == 3 and normalized.shape[2] == 3:
                gray = (0.299 * normalized[..., 0] + 0.587 * normalized[..., 1] + 0.114 * normalized[..., 2])
            else:
                gray = normalized.squeeze(-1) if normalized.ndim == 3 else normalized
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
