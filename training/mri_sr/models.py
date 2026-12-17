"""MRI Super-Resolution models, discriminator, perceptual backbones, EMA, and losses."""
from __future__ import annotations

import copy
import hashlib
import random
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm
from torchvision.models import VGG19_Weights, vgg19

from local_sr.model_arch import ResidualBlockNoBN, default_init_weights, make_layer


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


def state_dict_sha256(model: nn.Module) -> str:
    h = hashlib.sha256()
    for key in sorted(model.state_dict()):
        tensor = model.state_dict()[key].detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


class MSRResNet25D(nn.Module):
    """Modified SRResNet adapted for 2.5D MRI (3 adjacent slices -> 1 center slice).

    Reuses BasicSR's ResidualBlockNoBN trunk and PixelShuffle x4 upsampler verbatim,
    while slicing the center channel for the bilinear residual skip connection.
    """

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 1,
        num_feat: int = 64,
        num_block: int = 16,
        upscale: int = 4,
    ) -> None:
        super().__init__()
        if upscale != 4:
            raise ValueError(f"MSRResNet25D only supports upscale=4, got {upscale}")
        self.num_in_ch = num_in_ch
        self.num_out_ch = num_out_ch
        self.upscale = upscale
        self.center_idx = num_in_ch // 2

        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = make_layer(ResidualBlockNoBN, num_block, num_feat=num_feat)
        self.upconv1 = nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1)
        self.upconv2 = nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1)
        self.pixel_shuffle = nn.PixelShuffle(2)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

        default_init_weights(
            [self.conv_first, self.upconv1, self.upconv2, self.conv_hr, self.conv_last],
            0.1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.lrelu(self.conv_first(x))
        out = self.body(feat)
        out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))
        out = self.lrelu(self.pixel_shuffle(self.upconv2(out)))
        out = self.conv_last(self.lrelu(self.conv_hr(out)))
        center = x[:, self.center_idx : self.center_idx + 1]
        if self.num_out_ch != 1:
            center = center.repeat(1, self.num_out_ch, 1, 1)
        base = F.interpolate(center, scale_factor=self.upscale, mode="bilinear", align_corners=False)
        return out + base


class UNetDiscriminatorSN(nn.Module):
    """Real-ESRGAN U-Net discriminator with spectral normalization (BasicSR)."""

    def __init__(self, num_in_ch: int = 1, num_feat: int = 64, skip_connection: bool = True) -> None:
        super().__init__()
        self.skip_connection = skip_connection
        self.conv0 = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.conv1 = spectral_norm(nn.Conv2d(num_feat, num_feat * 2, 4, 2, 1, bias=False))
        self.conv2 = spectral_norm(nn.Conv2d(num_feat * 2, num_feat * 4, 4, 2, 1, bias=False))
        self.conv3 = spectral_norm(nn.Conv2d(num_feat * 4, num_feat * 8, 4, 2, 1, bias=False))
        self.conv4 = spectral_norm(nn.Conv2d(num_feat * 8, num_feat * 4, 3, 1, 1, bias=False))
        self.conv5 = spectral_norm(nn.Conv2d(num_feat * 4, num_feat * 2, 3, 1, 1, bias=False))
        self.conv6 = spectral_norm(nn.Conv2d(num_feat * 2, num_feat, 3, 1, 1, bias=False))
        self.conv7 = spectral_norm(nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=False))
        self.conv8 = spectral_norm(nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=False))
        self.conv9 = nn.Conv2d(num_feat, 1, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = F.leaky_relu(self.conv0(x), 0.2, inplace=True)
        x1 = F.leaky_relu(self.conv1(x0), 0.2, inplace=True)
        x2 = F.leaky_relu(self.conv2(x1), 0.2, inplace=True)
        x3 = F.leaky_relu(self.conv3(x2), 0.2, inplace=True)

        x3 = F.interpolate(x3, scale_factor=2, mode="bilinear", align_corners=False)
        x4 = F.leaky_relu(self.conv4(x3), 0.2, inplace=True)
        if self.skip_connection:
            x4 = x4 + x2

        x4 = F.interpolate(x4, scale_factor=2, mode="bilinear", align_corners=False)
        x5 = F.leaky_relu(self.conv5(x4), 0.2, inplace=True)
        if self.skip_connection:
            x5 = x5 + x1

        x5 = F.interpolate(x5, scale_factor=2, mode="bilinear", align_corners=False)
        x6 = F.leaky_relu(self.conv6(x5), 0.2, inplace=True)
        if self.skip_connection:
            x6 = x6 + x0

        out = F.leaky_relu(self.conv7(x6), 0.2, inplace=True)
        out = F.leaky_relu(self.conv8(out), 0.2, inplace=True)
        return self.conv9(out)


class ShallowVGG19Perceptual(nn.Module):
    """Frozen local VGG19 feature loss. The in-place ReLU starting block_3_4 mutates f2, so the first L1 term uses post-ReLU conv2_2 and the second uses pre-ReLU conv3_4. Preserve this behavior for checkpoint reproduction."""

    def __init__(self) -> None:
        super().__init__()
        features = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features
        # Slice indices in torchvision VGG19 features:
        # 0..7 = up to conv2_2 (pre-ReLU at idx 7, ReLU at 8)
        # 8..16 = up to conv3_4 (pre-ReLU at idx 16, ReLU at 17)
        self.block_2_2 = features[:8]
        self.block_3_4 = features[8:17]
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _norm3(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return (x - self.mean) / self.std

    def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            sr_n = self._norm3(sr.float().clamp(0.0, 1.0))
            hr_n = self._norm3(hr.float().clamp(0.0, 1.0))
            f2_sr = self.block_2_2(sr_n)
            f3_sr = self.block_3_4(f2_sr)
            with torch.no_grad():
                f2_hr = self.block_2_2(hr_n)
                f3_hr = self.block_3_4(f2_hr)
            return 0.5 * F.l1_loss(f2_sr.float(), f2_hr.float()) + 0.5 * F.l1_loss(f3_sr.float(), f3_hr.float())


class DISTSPerceptualLoss(nn.Module):
    """Differentiable DISTS perceptual loss wrapper for 1-channel MRI."""

    def __init__(self) -> None:
        super().__init__()
        import piq
        self.dists = piq.DISTS().eval()
        for p in self.dists.parameters():
            p.requires_grad_(False)

    def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            sr3 = sr.float().clamp(0.0, 1.0).repeat(1, 3, 1, 1)
            hr3 = hr.float().clamp(0.0, 1.0).repeat(1, 3, 1, 1)
            return self.dists(sr3, hr3)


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
