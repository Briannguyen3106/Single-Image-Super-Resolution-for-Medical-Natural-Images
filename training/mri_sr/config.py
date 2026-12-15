"""Frozen versioned configurations for the standalone IXI T1 x4 MRI SR pipeline."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any


IXI_T1_URL = "https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T1.tar"
IXI_T1_EXPECTED_BYTES = 4840816640


@dataclass(frozen=True)
class MRIPrepareConfig:
    kind: str = "mri_prepare_ixi_t1_v1"
    dataset: str = "IXI_T1"
    source_url: str = IXI_T1_URL
    split_seed: int = 42
    train_frac: float = 0.80
    val_frac: float = 0.10
    percentile_low: float = 0.5
    percentile_high: float = 99.5
    fg_threshold: float = 0.05
    min_fg_fraction: float = 0.15
    roi_margin_px: int = 8
    scale: int = 4
    min_hr_size: int = 128
    storage_dtype: str = "uint16_0_65535"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


@dataclass(frozen=True)
class MRISrResNetConfig:
    kind: str = "mri_msrresnet25d_ixi_t1_v1"
    arch: str = "MSRResNet25D"
    degradation: str = "kspace"
    in_ch: int = 3
    out_ch: int = 1
    features: int = 64
    blocks: int = 16
    scale: int = 4
    seed: int = 0
    batch_size: int = 32
    lr_patch: int = 32
    hr_patch: int = 128
    fg_crop_prob: float = 0.80
    fg_min_ratio: float = 0.40
    lr: float = 2e-4
    min_lr: float = 1e-6
    warmup_steps: int = 500
    betas: tuple[float, float] = (0.9, 0.99)
    total_updates: int = 60000
    val_every: int = 5000
    save_every: int = 1000
    precision: str = "bf16_amp"
    ema_decay: float = 0.999
    fft_weight: float = 0.1
    ssim_weight: float = 0.1
    selection: str = "max_subject_macro_roi_PSNR"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["betas"] = list(self.betas)
        return d

    def digest(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


@dataclass(frozen=True)
class MRISrGanConfig:
    kind: str = "mri_srgan25d_ixi_t1_v1"
    arch: str = "MSRResNet25D"
    discriminator: str = "UNetDiscriminatorSN"
    perceptual_backbone: str = "shallow_vgg19"  # 'shallow_vgg19' or 'dists'
    degradation: str = "kspace"
    in_ch: int = 3
    out_ch: int = 1
    features: int = 64
    blocks: int = 16
    disc_features: int = 64
    scale: int = 4
    seed: int = 0
    batch_size: int = 32
    lr_patch: int = 32
    hr_patch: int = 128
    fg_crop_prob: float = 0.80
    fg_min_ratio: float = 0.40
    lr_g: float = 1e-4
    lr_d: float = 1e-4
    min_lr: float = 1e-6
    warmup_steps: int = 500
    betas: tuple[float, float] = (0.9, 0.99)
    grad_clip: float = 1.0
    total_updates: int = 25000
    val_every: int = 2500
    save_every: int = 1000
    precision: str = "bf16_amp"
    ema_decay: float = 0.999
    pixel_weight: float = 1.0
    fft_weight: float = 0.1
    perceptual_weight: float = 0.15
    gan_weight: float = 0.005
    selection: str = "min_subject_macro_roi_DISTS_guarded"
    pretrain_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["betas"] = list(self.betas)
        return d

    def digest(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


def save_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(p)
