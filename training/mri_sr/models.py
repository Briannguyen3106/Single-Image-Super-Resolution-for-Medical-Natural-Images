"""MRI Super-Resolution models, EMA, and losses."""
from __future__ import annotations

import copy
import random
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from local_sr.model_arch import MSRResNetMRI


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_gpu(deterministic: bool = True) -> None:
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    else:
        torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


class ModelEMA:
    """Exponential Moving Average shadow weights for stable validation and inference."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, ema_v in self.ema.state_dict().items():
            model_v = msd[k].detach()
            if ema_v.dtype.is_floating_point:
                ema_v.mul_(self.decay).add_(model_v, alpha=1.0 - self.decay)
            else:
                ema_v.copy_(model_v)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.ema.state_dict()

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.ema.load_state_dict(state, strict=True)


def charbonnier_fft_ssim_loss(
    sr: torch.Tensor,
    hr: torch.Tensor,
    fft_weight: float = 0.1,
    ssim_weight: float = 0.1,
    eps: float = 1e-3,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Strict FP32 anatomical reconstruction loss: Charbonnier + 2D k-space FFT L1 + (1 - SSIM).

    Disables CUDA autocast internally so piq.ssim's F.conv2d and rfft2 never silently downcast
    to BF16 (which causes catastrophic variance cancellation and 4x4 PixelShuffle artifacts).
    """
    with torch.amp.autocast("cuda", enabled=False):
        sr_f = sr.float()
        hr_f = hr.float()
        charb = torch.sqrt((sr_f - hr_f) ** 2 + eps * eps).mean()
        total = charb
        parts = {"charb": float(charb.detach())}

        if fft_weight > 0.0:
            fft_sr = torch.fft.rfft2(sr_f, norm="ortho")
            fft_hr = torch.fft.rfft2(hr_f, norm="ortho")
            diff_fft = fft_sr - fft_hr
            fft_l1 = torch.sqrt(diff_fft.real ** 2 + diff_fft.imag ** 2 + 1e-8).mean()
            total = total + fft_weight * fft_l1
            parts["fft"] = float(fft_l1.detach())

        if ssim_weight > 0.0:
            import piq
            ssim_val = piq.ssim(sr_f.clamp(0.0, 1.0), hr_f.clamp(0.0, 1.0), data_range=1.0)
            ssim_loss = 1.0 - ssim_val
            total = total + ssim_weight * ssim_loss
            parts["ssim_loss"] = float(ssim_loss.detach())

        parts["total"] = float(total.detach())
        return total, parts


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_updates: int,
    warmup_steps: int,
    base_lr: float,
    min_lr: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to min_lr."""
    import math

    min_ratio = min_lr / max(base_lr, 1e-12)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-3, float(step + 1) / float(warmup_steps))
        progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_updates - warmup_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
