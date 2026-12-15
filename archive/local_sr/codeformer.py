"""Authors-pretrained CodeFormer, sharing GFPGAN alignment/region compositing."""
from __future__ import annotations

import math
from pathlib import Path

import torch

from . import codeformer_assets, face_assets
from .face_restore import GFPGANRunner


def validate_fidelity(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Mức bám sát ảnh nguồn CodeFormer phải nằm trong khoảng 0 đến 1.")
    return float(value)


class CodeFormerRunner(GFPGANRunner):
    label = "CodeFormer"

    def __init__(self, device=None, *, weights: Path = codeformer_assets.WEIGHTS,
                 alignment_weights: Path = face_assets.WEIGHTS):
        super().__init__(device=device, weights=alignment_weights)
        self.codeformer_weights = weights
        self.codeformer_manifest = None
        self.fidelity_weight = 0.5

    def availability(self):
        return codeformer_assets.readiness(self.codeformer_weights, self.weights)

    def _load(self):
        if self.model is not None:
            return
        self.packages = face_assets.dependency_versions()
        self.manifest = face_assets.asset_manifest(self.weights)
        self.codeformer_manifest = codeformer_assets.asset_manifest(self.codeformer_weights)
        face_assets.prepare_torchvision_compat()
        from facexlib.utils.face_restoration_helper import FaceRestoreHelper

        model = codeformer_assets.model_class(str(self.codeformer_weights))(
            dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
            connect_list=["32", "64", "128", "256"])
        state = torch.load(self.codeformer_weights / "codeformer.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(state["params_ema"], strict=True)
        model.eval().requires_grad_(False)
        helper = FaceRestoreHelper(
            4, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50",
            save_ext="png", use_parse=True, device=torch.device(self.device),
            model_rootpath=str(self.weights))
        self.model = model.to(self.device)
        self.helper = helper

    def run(self, image, background, progress, *, fidelity_weight=0.5, **options):
        # The web's single inference worker serializes calls for each runner.
        self.fidelity_weight = validate_fidelity(fidelity_weight)
        result, details = super().run(image, background, progress, **options)
        details["fidelity_weight"] = self.fidelity_weight
        return result, details

    def _predict(self, tensor):
        return self.model(tensor, w=self.fidelity_weight, adain=True)[0]

    def provenance(self):
        return {
            "origin": "sczhou/CodeFormer authors-pretrained", "release": "v0.1.0",
            "repository": codeformer_assets.REPOSITORY, "source_ref": codeformer_assets.SOURCE_REF,
            "loaded": self.model is not None, "packages": self.packages,
            "assets": self.codeformer_manifest["assets"] if self.codeformer_manifest else None,
            "alignment_assets": self.manifest["assets"] if self.manifest else None,
            "source_adapter": "private module; one absolute vqgan import changed to relative in memory",
            "alignment": "same facexlib RetinaFace/FFHQ 512x512 and manual regions as GFPGAN",
            "preprocessing": "BGR uint8 -> RGB FP32 [-1,1]",
            "inference": "params_ema strict load, eval, FP32, adain=True; w recorded per result",
            "postprocessing": "clamp[-1,1], round uint8; inverse affine and ParseNet paste over SRGAN",
            "manual_region": "paste clipped to LR selection x4; outside all regions exactly SRGAN",
            "license": "S-Lab license retained in asset directory",
        }
