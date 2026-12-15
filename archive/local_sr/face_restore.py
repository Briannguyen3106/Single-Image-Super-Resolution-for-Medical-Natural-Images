"""GFPGAN v1.4 face crops from selected SRGAN/LR source, on SRGAN background.

Based on TencentARC/GFPGAN gfpgan/utils.py (Apache-2.0), using the published
gfpgan 1.3.8 clean architecture and facexlib 0.3.0 alignment/parsing helpers.
The inference loop surfaces failures instead of silently returning an unrestored crop.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .face_assets import (WEIGHTS, asset_manifest, dependency_versions,
                          prepare_torchvision_compat, readiness, SETUP_HINT)
from .face_region import validate_face_regions


class FaceNotFoundError(RuntimeError):
    """The selected region has no face landmarks; other regions may still work."""


class GFPGANRunner:
    label = "GFPGAN"

    def __init__(self, device: str | None = None, *, weights: Path = WEIGHTS):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.weights = weights
        self.model = None
        self.helper = None
        self.manifest = None
        self.packages = None

    def availability(self):
        return readiness(self.weights)

    def _load(self):
        if self.model is not None:
            return
        self.packages = dependency_versions()
        self.manifest = asset_manifest(self.weights)
        try:
            prepare_torchvision_compat()
            from gfpgan.archs.gfpganv1_clean_arch import GFPGANv1Clean
            from facexlib.utils.face_restoration_helper import FaceRestoreHelper

            model = GFPGANv1Clean(
                out_size=512, num_style_feat=512, channel_multiplier=2,
                decoder_load_path=None, fix_decoder=False, num_mlp=8,
                input_is_latent=True, different_w=True, narrow=1, sft_half=True)
            state = torch.load(self.weights / "GFPGANv1.4.pth", map_location="cpu", weights_only=True)
            model.load_state_dict(state["params_ema"] if "params_ema" in state else state["params"], strict=True)
            model.eval().requires_grad_(False)
            helper = FaceRestoreHelper(
                4, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50",
                save_ext="png", use_parse=True, device=torch.device(self.device),
                model_rootpath=str(self.weights))
            self.model = model.to(self.device)
            self.helper = helper
        except ImportError as error:
            raise RuntimeError(f"Không nạp được thư viện GFPGAN: {error}. {SETUP_HINT}") from error

    def provenance(self):
        if self.manifest is None:
            return {"version": "1.4", "loaded": False}
        return {
            "version": "1.4", "origin": "TencentARC/GFPGAN authors-pretrained",
            "packages": self.packages, "assets": self.manifest["assets"],
            "face_source": "per-result face_source: SRGAN RGB x4 (default) or original LR RGB, converted to BGR uint8",
            "alignment": "facexlib RetinaFace ResNet50, confidence 0.97, eye distance >=5 source px in automatic mode; FFHQ 512x512",
            "face_preprocessing": "BGR -> RGB, float32 /255, normalize mean/std 0.5",
            "restoration": "GFPGANv1Clean params_ema, FP32, fixed stored noise (randomize_noise=False)",
            "paste": "facexlib inverse affine scale 1 for SRGAN source / 4 for LR source + ParseNet soft mask, over SRGAN best145k",
            "manual_region": "RetinaFace confidence 0.5 on selected source crop; native SRGAN crop / bicubic enlargement up to x4 for LR crop; nearest-center face; no 5px eye filter; metadata mapped to LR; paste clipped to each selection",
        }

    @torch.inference_mode()
    def run(self, image: Image.Image, background: Image.Image, progress, *, region=None, regions=None, face_source="srgan"):
        if face_source not in {"srgan", "lr"}:
            raise ValueError("Nguồn mặt GFPGAN phải là srgan hoặc lr.")
        if region is not None and regions is not None:
            raise ValueError("Chỉ truyền một dạng danh sách vùng mặt.")
        regions = validate_face_regions([region] if region is not None else regions, image.size)
        if background.size != (image.width * 4, image.height * 4):
            raise RuntimeError("Nền SRGAN không có kích thước x4 phù hợp để ghép khuôn mặt.")
        source_scale = 4 if face_source == "srgan" else 1
        working = background if face_source == "srgan" else image
        output_scale = 4 // source_scale

        def restore():
            self._load()
            self.helper.upscale_factor = output_scale
            result, details = self._restore_regions(working, background, progress, regions, source_scale)
            details.update(face_source=face_source, face_source_scale=source_scale)
            return result, details

        progress(0, f"Đang nạp {self.label} pretrained.")
        try:
            return restore()
        except torch.cuda.OutOfMemoryError:
            self.model = None
            self.helper = None
            torch.cuda.empty_cache()
            self.device = "cpu"
            progress(0, f"Thiếu VRAM cho {self.label}; đang thử lại phần khuôn mặt trên CPU.")
            return restore()
        finally:
            if self.helper is not None:
                self.helper.clean_all()

    def _restore_regions(self, image, background, progress, regions, source_scale=1):
        output_scale = 4 // source_scale
        if not regions:
            return self._restore(image, background, progress, output_scale=output_scale)
        combined = background.copy()
        records = []
        for index, region in enumerate(regions):
            def region_progress(value, message):
                progress((index + value) / len(regions), f"Vùng {index + 1}/{len(regions)} · {message}")
            try:
                source_region = tuple(value * source_scale for value in region)
                restored, details = self._restore(image, background, region_progress, source_region,
                                                  output_scale=output_scale)
            except FaceNotFoundError as error:
                records.append({"face_region": list(region), "status": "no_face", "message": str(error)})
                region_progress(1, "Chưa tìm được mặt; giữ nguyên vùng này.")
                continue
            details["face_region"] = list(region)
            details["face_box_lr"] = [value / source_scale for value in details["face_box_lr"]]
            details["landmarks_lr"] = [[value / source_scale for value in point] for point in details["landmarks_lr"]]
            box = tuple(value * 4 for value in region)
            combined.paste(restored.crop(box), box[:2])
            records.append({**details, "status": "restored"})
        successful = [record for record in records if record["status"] == "restored"]
        failed = [str(index + 1) for index, record in enumerate(records) if record["status"] != "restored"]
        if not successful:
            raise FaceNotFoundError("Chưa tìm và căn chỉnh được mặt trong các vùng đã khoanh. Hãy khoanh rộng hơn, chừa viền quanh đầu và thử lại.")
        details = dict(successful[0]) if len(regions) == 1 else {}
        details.pop("status", None)
        count = sum(record["faces_restored"] for record in successful)
        notice = f"{self.label} đã xử lý {len(successful)}/{len(regions)} vùng mặt."
        if failed:
            notice += f" Vùng {', '.join(failed)} chưa tìm được mặt và giữ nguyên SRGAN."
        notice += " Ngoài các vùng chọn giữ nguyên SRGAN."
        details.update(selection_mode="manual", face_regions=[list(region) for region in regions],
                       regions_selected=len(regions), regions_processed=len(successful),
                       region_results=records, faces_restored=count, face_status="restored", notice=notice)
        return combined, details

    def _manual_landmarks(self, image, region, *, max_scale=4):
        x0, y0, x1, y1 = region
        crop = image.crop(region)
        scale = max(1, min(max_scale, 1024 // max(crop.size)))
        enlarged = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.BICUBIC)
        bgr = np.array(enlarged.convert("RGB"))[:, :, ::-1].copy()
        detections = self.helper.face_det.detect_faces(bgr, 0.5)
        candidates = []
        for detection in detections:
            detection = np.asarray(detection, dtype=np.float32)
            if detection.shape != (15,) or not np.isfinite(detection).all() or detection[4] < 0.5:
                continue
            center = (detection[:2] + detection[2:4]) / (2 * scale)
            if not (0 <= center[0] < crop.width and 0 <= center[1] < crop.height):
                continue
            distance = np.linalg.norm((center - np.array(crop.size) / 2) / np.array(crop.size))
            candidates.append((distance, detection))
        if not candidates:
            raise FaceNotFoundError("Chưa tìm và căn chỉnh được mặt trong vùng đã khoanh. Hãy khoanh cả đầu, chừa thêm viền và thử lại; ảnh có thể quá nhỏ hoặc bị che.")
        detection = min(candidates, key=lambda candidate: candidate[0])[1]
        landmarks = detection[5:15].reshape(5, 2) / scale + np.array([x0, y0], dtype=np.float32)
        bounds = detection[:5].copy()
        bounds[:4] /= scale
        bounds[:4] += np.array([x0, y0, x0, y0], dtype=np.float32)
        self.helper.all_landmarks_5 = [landmarks]
        self.helper.det_faces = [bounds]
        return {"selection_mode": "manual", "face_region": list(region),
                "detection_scale": scale, "detections_in_region": len(candidates),
                "detection_confidence": float(detection[4]), "detection_threshold": 0.5,
                "face_box_lr": bounds[:4].tolist(), "landmarks_lr": landmarks.tolist()}

    def _restore(self, image, background, progress, region=None, *, output_scale=4):
        helper = self.helper
        helper.clean_all()
        helper.read_image(np.array(image.convert("RGB"))[:, :, ::-1].copy())
        progress(0.1, "Đang tìm mặt trong vùng đã khoanh." if region else "Đang tìm khuôn mặt trên ảnh nguồn đã chọn.")
        details = {"selection_mode": "automatic"}
        if region is None:
            helper.get_face_landmarks_5(only_center_face=False, eye_dist_threshold=5)
        else:
            details = self._manual_landmarks(image, region, max_scale=1 if output_scale == 1 else 4)
        if not helper.all_landmarks_5:
            progress(1, "Không phát hiện mặt đủ rõ; giữ nguyên nền SRGAN.")
            return background.copy(), {"faces_restored": 0, "face_status": "no_faces",
                                       "notice": "Không phát hiện mặt đủ rõ; kết quả giữ nguyên SRGAN."}
        helper.align_warp_face()
        count = len(helper.cropped_faces)
        if count != len(helper.all_landmarks_5):
            raise RuntimeError(f"Không căn chỉnh được đầy đủ khuôn mặt; chưa tạo kết quả {self.label}.")
        for index, crop in enumerate(helper.cropped_faces):
            rgb = np.ascontiguousarray(crop[:, :, ::-1].transpose(2, 0, 1))
            tensor = torch.from_numpy(rgb).to(device=self.device, dtype=torch.float32).div_(255)
            tensor.sub_(0.5).div_(0.5)
            output = self._predict(tensor.unsqueeze(0))
            if not torch.isfinite(output).all():
                raise RuntimeError(f"{self.label} trả pixel không hợp lệ; chưa tạo kết quả khuôn mặt.")
            restored = output.squeeze(0).clamp(-1, 1).add(1).div(2).cpu().numpy().transpose(1, 2, 0)
            bgr = np.ascontiguousarray(np.rint(restored[:, :, ::-1] * 255).astype(np.uint8))
            helper.add_restored_face(bgr)
            progress(0.2 + 0.65 * (index + 1) / count, f"Đã phục hồi {index + 1}/{count} khuôn mặt.")
            del tensor, output
        helper.get_inverse_affine(None)
        progress(0.9, "Đang ghép khuôn mặt lên nền SRGAN.")
        pasted = helper.paste_faces_to_input_image(upsample_img=np.array(background)[:, :, ::-1].copy())
        if pasted is None or pasted.shape != (image.height * output_scale, image.width * output_scale, 3):
            raise RuntimeError("Không ghép được khuôn mặt vào đúng kích thước ảnh x4.")
        result = Image.fromarray(np.ascontiguousarray(pasted[:, :, ::-1].astype(np.uint8)))
        if region is not None:
            output_box = tuple(value * output_scale for value in region)
            clipped = background.copy()
            clipped.paste(result.crop(output_box), output_box[:2])
            result = clipped
        progress(1, f"Đã phục hồi {count} khuôn mặt bằng {self.label}.")
        return result, {**details, "faces_restored": count, "face_status": "restored",
                        "notice": (f"{self.label} đã xử lý mặt trong vùng đã khoanh; ngoài vùng giữ nguyên SRGAN."
                                   if region else f"{self.label} pretrained · đã phục hồi {count} khuôn mặt.")}

    def _predict(self, tensor):
        return self.model(tensor, return_rgb=False, randomize_noise=False)[0]
