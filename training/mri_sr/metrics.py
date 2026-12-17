"""Vectorized GPU/CPU MRI evaluation metrics, baselines, tiling, and subject-macro aggregation."""
from __future__ import annotations

from collections import defaultdict
import math
import time
from typing import Callable

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .dataset import MRIEvalDataset


def psnr_pair(hr: np.ndarray, sr: np.ndarray, data_range: float = 1.0) -> float:
    mse = float(np.mean((hr.astype(np.float64) - sr.astype(np.float64)) ** 2))
    return float("inf") if mse <= 0.0 else float(10.0 * math.log10((data_range * data_range) / mse))


def _log_kernel_15(device: torch.device) -> torch.Tensor:
    coords = torch.arange(-7, 8, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    r2 = xx * xx + yy * yy
    s2 = 1.5 * 1.5
    k = ((r2 - 2.0 * s2) / (s2 * s2)) * torch.exp(-r2 / (2.0 * s2))
    return (k - k.mean()).view(1, 1, 15, 15)


def _gaussian_kernel_11(device: torch.device, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(11, device=device, dtype=torch.float32) - 5.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, 11, 11)


@torch.inference_mode()
def ssim_map_batch(sr: torch.Tensor, hr: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Exact Gaussian 11x11 SSIM map [B, 1, H-10, W-10] matching piq.ssim (K1=0.01, K2=0.03, range=1)."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = F.conv2d(sr, kernel)
    mu_y = F.conv2d(hr, kernel)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sig_x2 = (F.conv2d(sr * sr, kernel) - mu_x2).clamp_min(0.0)
    sig_y2 = (F.conv2d(hr * hr, kernel) - mu_y2).clamp_min(0.0)
    sig_xy = F.conv2d(sr * hr, kernel) - mu_xy
    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    return num / den


@torch.inference_mode()
def bicubic_x4_batch(lr_center: torch.Tensor, scale: int = 4) -> torch.Tensor:
    """Pinned Pillow mode-F BICUBIC resize [B, 1, H_lr, W_lr] -> [B, 1, H_hr, W_hr]."""
    arr = lr_center.detach().cpu().numpy()
    b, _, lh, lw = arr.shape
    out = np.empty((b, 1, lh * scale, lw * scale), dtype=np.float32)
    for i in range(b):
        up = np.asarray(
            Image.fromarray(arr[i, 0], mode="F").resize((lw * scale, lh * scale), Image.Resampling.BICUBIC),
            dtype=np.float32,
        )
        out[i, 0] = np.clip(up, 0.0, 1.0)
    return torch.from_numpy(out).to(lr_center.device)


def kspace_zerofill_x4_batch(lr_center: torch.Tensor, scale: int = 4) -> torch.Tensor:
    """2D zero-filled k-space upsampling [B, 1, H_lr, W_lr] -> [B, 1, H_hr, W_hr] (for kspace LR)."""
    arr = lr_center.detach().cpu().numpy()[:, 0]
    b, lh, lw = arr.shape
    hh, hw = lh * scale, lw * scale
    out = np.empty((b, 1, hh, hw), dtype=np.float32)
    cy, cx = hh // 2, hw // 2
    for i in range(b):
        f_lr = np.fft.fftshift(np.fft.fft2(arr[i].astype(np.float64)))
        zf = np.zeros((hh, hw), dtype=np.complex128)
        zf[cy - lh // 2 : cy + lh // 2, cx - lw // 2 : cx + lw // 2] = f_lr * (scale * scale)
        img = np.abs(np.fft.ifft2(np.fft.ifftshift(zf)))
        out[i, 0] = np.clip(img, 0.0, 1.0).astype(np.float32)
    return torch.from_numpy(out).to(lr_center.device)


@torch.inference_mode()
def infer_float_batch(
    model: torch.nn.Module,
    lr_batch: torch.Tensor,
    scale: int = 4,
    core: int = 192,
    halo: int = 48,
    use_bf16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run float inference (batched direct when H,W <= core, else tiled) -> (sr_1ch, channel_disagreement)."""
    _, _, lh, lw = lr_batch.shape
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and lr_batch.is_cuda):
        if lh <= core and lw <= core:
            raw = model(lr_batch)
        else:
            b = lr_batch.shape[0]
            out_ch = model.conv_last.out_channels if hasattr(model, "conv_last") else 1
            raw = torch.empty((b, out_ch, lh * scale, lw * scale), dtype=torch.float32, device=lr_batch.device)
            for y in range(0, lh, core):
                for x in range(0, lw, core):
                    ye, xe = min(y + core, lh), min(x + core, lw)
                    y0, x0 = max(0, y - halo), max(0, x - halo)
                    y1, x1 = min(lh, ye + halo), min(lw, xe + halo)
                    patch = model(lr_batch[:, :, y0:y1, x0:x1])
                    crop = patch[:, :, scale * (y - y0) : scale * (ye - y0), scale * (x - x0) : scale * (xe - x0)]
                    raw[:, :, y * scale : ye * scale, x * scale : xe * scale] = crop.float()

    raw_f = raw.float().clamp(0.0, 1.0)
    if raw_f.shape[1] == 1:
        ch_diff = torch.zeros(raw_f.shape[0], dtype=torch.float32, device=raw_f.device)
        return raw_f, ch_diff
    ch_diff = (raw_f.max(dim=1).values - raw_f.min(dim=1).values).amax(dim=(1, 2))
    return raw_f.mean(dim=1, keepdim=True), ch_diff


class MRIComputeMetrics:
    """Fast vectorized GPU metric suite (PSNR, SSIM, DISTS, HFEN, FSIM, LPIPS) — zero per-slice GPU sync."""

    def __init__(self, device: torch.device, include_lpips: bool = True, include_fsim: bool = True) -> None:
        import piq
        self.device = device
        self._piq = piq
        self.log_kernel = _log_kernel_15(device)
        self.gauss_kernel = _gaussian_kernel_11(device)
        self.dists_fn = piq.DISTS(reduction="none").to(device).eval()
        for p in self.dists_fn.parameters():
            p.requires_grad_(False)
        self.lpips_fn = None
        if include_lpips:
            import lpips
            self.lpips_fn = lpips.LPIPS(net="alex", version="0.1").to(device).eval()
            for p in self.lpips_fn.parameters():
                p.requires_grad_(False)
        self.include_fsim = include_fsim

    @torch.inference_mode()
    def score_batch(
        self,
        sr_1ch: torch.Tensor,
        hr_1ch: torch.Tensor,
        rois: torch.Tensor,
        ch_diff: torch.Tensor | None = None,
    ) -> list[dict[str, float]]:
        sr_f = sr_1ch.float().clamp(0.0, 1.0)
        hr_f = hr_1ch.float().clamp(0.0, 1.0)
        b = sr_f.shape[0]

        # Single vectorized GPU pass for SSIM map, LoG response maps, DISTS, FSIM, LPIPS
        smap = ssim_map_batch(sr_f, hr_f, self.gauss_kernel)
        ssim_full = smap.mean(dim=(1, 2, 3))

        f_sr = F.conv2d(sr_f, self.log_kernel, padding=7)
        f_hr = F.conv2d(hr_f, self.log_kernel, padding=7)
        f_diff = f_sr - f_hr
        hfen_full = torch.linalg.vector_norm(f_diff.flatten(1), dim=1) / torch.linalg.vector_norm(
            f_hr.flatten(1), dim=1
        ).clamp_min(1e-8)

        sr3 = sr_f.repeat(1, 3, 1, 1)
        hr3 = hr_f.repeat(1, 3, 1, 1)
        dists_vals = self.dists_fn(sr3, hr3).view(b)

        if self.include_fsim:
            fsim_vals = self._piq.fsim(sr_f, hr_f, data_range=1.0, chromatic=False, reduction="none").view(b)
        else:
            fsim_vals = torch.full((b,), float("nan"), device=self.device)

        if self.lpips_fn is not None:
            lp_vals = self.lpips_fn(sr3 * 2.0 - 1.0, hr3 * 2.0 - 1.0).view(b)
        else:
            lp_vals = torch.full((b,), float("nan"), device=self.device)

        # Single batched CPU transfer (zero per-slice CUDA sync!)
        sr_np = sr_f.cpu().numpy()
        hr_np = hr_f.cpu().numpy()
        smap_np = smap.cpu().numpy()
        f_diff_np = f_diff.cpu().numpy()
        f_hr_np = f_hr.cpu().numpy()
        rois_np = rois.cpu().numpy()
        ssim_np = ssim_full.cpu().numpy()
        hfen_np = hfen_full.cpu().numpy()
        dists_np = dists_vals.cpu().numpy()
        fsim_np = fsim_vals.cpu().numpy()
        lp_np = lp_vals.cpu().numpy()
        diff_np = ch_diff.cpu().numpy() if ch_diff is not None else np.zeros(b, dtype=np.float32)

        rows: list[dict[str, float]] = []
        mh, mw = smap_np.shape[2], smap_np.shape[3]
        for i in range(b):
            y0, y1, x0, x1 = [int(v) for v in rois_np[i]]
            sy0, sy1 = min(y0, mh - 1), max(min(y1 - 10, mh), min(y0, mh - 1) + 1)
            sx0, sx1 = min(x0, mw - 1), max(min(x1 - 10, mw), min(x0, mw - 1) + 1)
            ssim_roi = float(smap_np[i, 0, sy0:sy1, sx0:sx1].mean())
            fd_roi = f_diff_np[i, 0, y0:y1, x0:x1]
            fh_roi = f_hr_np[i, 0, y0:y1, x0:x1]
            hfen_roi = float(np.linalg.norm(fd_roi) / max(float(np.linalg.norm(fh_roi)), 1e-8))

            rows.append(
                {
                    "PSNR_full": psnr_pair(hr_np[i, 0], sr_np[i, 0]),
                    "PSNR_roi": psnr_pair(hr_np[i, 0, y0:y1, x0:x1], sr_np[i, 0, y0:y1, x0:x1]),
                    "SSIM_full": float(ssim_np[i]),
                    "SSIM_roi": ssim_roi,
                    "DISTS": float(dists_np[i]),
                    "HFEN_full": float(hfen_np[i]),
                    "HFEN_roi": hfen_roi,
                    "FSIM": float(fsim_np[i]),
                    "LPIPS": float(lp_np[i]),
                    "ch_diff": float(diff_np[i]),
                }
            )
        return rows


def aggregate_subject_macro(per_slice_rows: list[dict]) -> dict:
    """Aggregate slice metrics -> per-subject means -> subject-macro mean/std + site breakdown."""
    metric_keys = [
        "PSNR_full",
        "PSNR_roi",
        "SSIM_full",
        "SSIM_roi",
        "DISTS",
        "HFEN_full",
        "HFEN_roi",
        "FSIM",
        "LPIPS",
        "ch_diff",
    ]
    by_subj: dict[str, list[dict]] = defaultdict(list)
    for row in per_slice_rows:
        by_subj[row["subject_id"]].append(row)

    per_subject: list[dict] = []
    for sid in sorted(by_subj):
        srows = by_subj[sid]
        rec: dict = {
            "subject_id": sid,
            "site": srows[0]["site"],
            "n_slices": len(srows),
        }
        for k in metric_keys:
            vals = [float(r[k]) for r in srows if math.isfinite(float(r[k]))]
            rec[k] = float(np.mean(vals)) if vals else float("nan")
        per_subject.append(rec)

    subject_macro: dict[str, float] = {}
    subject_std: dict[str, float] = {}
    slice_macro: dict[str, float] = {}
    for k in metric_keys:
        svals = [float(r[k]) for r in per_subject if math.isfinite(float(r[k]))]
        subject_macro[k] = float(np.mean(svals)) if svals else float("nan")
        subject_std[k] = float(np.std(svals, ddof=1)) if len(svals) > 1 else 0.0
        rvals = [float(r[k]) for r in per_slice_rows if math.isfinite(float(r[k]))]
        slice_macro[k] = float(np.mean(rvals)) if rvals else float("nan")

    by_site: dict[str, dict[str, float]] = {}
    sites = sorted({r["site"] for r in per_subject})
    for site in sites:
        s_subjs = [r for r in per_subject if r["site"] == site]
        site_stats: dict[str, float] = {"n_subjects": len(s_subjs), "n_slices": sum(r["n_slices"] for r in s_subjs)}
        for k in metric_keys:
            vals = [float(r[k]) for r in s_subjs if math.isfinite(float(r[k]))]
            site_stats[k] = float(np.mean(vals)) if vals else float("nan")
        by_site[site] = site_stats

    return {
        "n_subjects": len(per_subject),
        "n_slices": len(per_slice_rows),
        "subject_macro": subject_macro,
        "subject_std": subject_std,
        "slice_macro": slice_macro,
        "by_site": by_site,
        "per_subject": per_subject,
    }


def evaluate_predictor_on_dataset(
    dataset: MRIEvalDataset,
    predictor_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]],
    metric_engine: MRIComputeMetrics,
    batch_size: int = 64,
    log_prefix: str | None = None,
) -> dict:
    """Group slices by HR shape, run batched GPU prediction + metrics, return aggregated report."""
    shape_buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, item in enumerate(dataset.items):
        shape_buckets[item[4]].append(idx)

    per_slice_rows: list[dict] = []
    total = len(dataset.items)
    t0 = time.perf_counter()
    next_log = 2000
    for hw in sorted(shape_buckets):
        indices = shape_buckets[hw]
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            samples = [dataset[i] for i in batch_idx]
            lr_b = torch.stack([s["lr"] for s in samples], dim=0).to(metric_engine.device, non_blocking=True)
            hr_b = torch.stack([s["hr"] for s in samples], dim=0).to(metric_engine.device, non_blocking=True)
            roi_b = torch.stack([s["roi"] for s in samples], dim=0)
            sr_b, ch_diff = predictor_fn(lr_b)
            scores = metric_engine.score_batch(sr_b, hr_b, roi_b, ch_diff=ch_diff)
            for s, sc in zip(samples, scores):
                row = {
                    "subject_id": s["subject_id"],
                    "site": s["site"],
                    "slice_idx": s["slice_idx"],
                    "orig_idx": s["orig_idx"],
                }
                row.update(sc)
                per_slice_rows.append(row)
            if log_prefix and len(per_slice_rows) >= next_log:
                print(
                    f"  [{log_prefix}] {len(per_slice_rows)}/{total} slices ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
                next_log += 2000

    agg = aggregate_subject_macro(per_slice_rows)
    agg["per_slice"] = per_slice_rows
    return agg
