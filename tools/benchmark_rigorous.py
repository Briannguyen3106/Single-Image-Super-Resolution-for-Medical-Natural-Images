"""Rigorous latency (mean+-std, median, P95, 30 repeats), tiled vs full-image audit, and MACs/FLOPs counter."""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from local_sr.inference import SRRunner
from local_sr.model_arch import MSRResNet
from training.mri_sr.models import MSRResNet25D, UNetDiscriminatorSN


def count_macs_flops(model: nn.Module, input_shape: tuple[int, ...]) -> dict[str, float]:
    """Count exact Conv2d + Linear MACs (1 MAC = 2 FLOPs) via forward hooks."""
    total_macs = 0
    hooks = []

    def conv_hook(mod: nn.Conv2d, _inp, out: torch.Tensor) -> None:
        nonlocal total_macs
        # out: [B, Cout, Hout, Wout]
        _, cout, hout, wout = out.shape
        kh, kw = mod.kernel_size
        cin_g = mod.in_channels // mod.groups
        macs = hout * wout * cout * cin_g * kh * kw
        total_macs += int(macs)

    def linear_hook(mod: nn.Linear, _inp, _out) -> None:
        nonlocal total_macs
        total_macs += int(mod.in_features * mod.out_features)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    x = torch.zeros(input_shape, dtype=torch.float32)
    with torch.inference_mode():
        model.cpu().eval()(x)
    for h in hooks:
        h.remove()
    params = sum(p.numel() for p in model.parameters())
    return {
        "params": int(params),
        "macs": int(total_macs),
        "gmacs": round(total_macs / 1e9, 4),
        "gflops": round(2.0 * total_macs / 1e9, 4),
    }


def bench_callable(fn, device: str, warmup: int = 5, repeats: int = 30) -> dict:
    for _ in range(warmup):
        out = fn()
        del out
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    times_ms = []
    for _ in range(repeats):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = perf_counter()
        out = fn()
        if device == "cuda":
            torch.cuda.synchronize()
        times_ms.append((perf_counter() - t0) * 1000.0)
        del out

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "repeats": repeats,
        "mean_ms": round(float(arr.mean()), 3),
        "std_ms": round(float(arr.std(ddof=1)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(arr.min()), 3),
        "max_ms": round(float(arr.max()), 3),
        "cuda_peak_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2) if device == "cuda" else 0.0,
        "cuda_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024**2), 2) if device == "cuda" else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/evaluation/rigorous_benchmark.json",
    )
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sample_img = Image.open(ROOT / "local_sr/static/assets/div2k_0518_crop.png").convert("RGB")
    rng = np.random.default_rng(0)

    def make_pil(h: int, w: int) -> Image.Image:
        # Tile the sample image cleanly to reach target (h, w)
        base = np.asarray(sample_img, dtype=np.uint8)
        reps_y = (h + base.shape[0] - 1) // base.shape[0]
        reps_x = (w + base.shape[1] - 1) // base.shape[1]
        tiled = np.tile(base, (reps_y, reps_x, 1))[:h, :w]
        return Image.fromarray(tiled)

    latency_rows = []
    tiling_audit = []

    # 1. Bicubic (CPU)
    for h, w in [(64, 64), (128, 128), (256, 256), (384, 512)]:
        im = make_pil(h, w)
        res = bench_callable(lambda im=im, h=h, w=w: im.resize((w * 4, h * 4), Image.Resampling.BICUBIC), "cpu", args.warmup, args.repeats)
        latency_rows.append({"method": "bicubic", "device": "cpu", "mode": "cpu_pil", "lr_hw": [h, w], **res})

    # 2. Natural models via SRRunner
    for method in ("srresnet", "srgan", "srgan_face50k"):
        runner = SRRunner(device=device, method=method)
        runner.load()
        for h, w in [(64, 64), (128, 128), (256, 256)]:
            im = make_pil(h, w)
            px = np.asarray(im, dtype=np.uint8)
            res_full = bench_callable(lambda px=px, runner=runner: runner.predict_patch(px), device, args.warmup, args.repeats)
            latency_rows.append({"method": method, "device": device, "mode": "full_image", "lr_hw": [h, w], **res_full})

        # Tiled mode at 256x256 and realistic DIV2K 384x512
        for h, w in [(256, 256), (384, 512)]:
            im = make_pil(h, w)
            px = np.asarray(im, dtype=np.uint8)
            res_tiled = bench_callable(lambda px=px, runner=runner: runner.tiled(px, core=192, halo=48, float_output=False), device, args.warmup, args.repeats)
            latency_rows.append({"method": method, "device": device, "mode": "tiled_192_h48", "lr_hw": [h, w], **res_tiled})

            # Exact float numerical difference between full-image and tiled (core=192, halo=48)
            full_f = np.clip(runner.predict_patch(px), 0.0, 1.0)
            tiled_f = np.clip(runner.tiled(px, core=192, halo=48, float_output=True), 0.0, 1.0)
            diff = np.abs(full_f - tiled_f)
            full_u8 = np.rint(full_f * 255.0).astype(np.uint8)
            tiled_u8 = np.rint(tiled_f * 255.0).astype(np.uint8)
            tiling_audit.append(
                {
                    "method": method,
                    "lr_hw": [h, w],
                    "max_abs_diff_float": float(diff.max()),
                    "mean_abs_diff_float": float(diff.mean()),
                    "u8_exact_pixel_match_frac": float((full_u8 == tiled_u8).mean()),
                }
            )

        runner.model = None
        del runner
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    # 3. MRI 2.5D MSRResNet25D at 64x64 (FP32 and BF16)
    m_mri = MSRResNet25D(3, 1, 64, 16, 4).to(device).eval()
    x_mri = torch.rand(1, 3, 64, 64, device=device)
    for use_bf16, tag in [(False, "fp32"), (True, "bf16")]:
        if use_bf16 and (device != "cuda" or not torch.cuda.is_bf16_supported()):
            continue
        def run_mri(model=m_mri, image=x_mri):
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                return model(image)
        res_mri = bench_callable(run_mri, device, args.warmup, args.repeats)
        latency_rows.append({"method": "srresnet_mri_25d", "device": device, "mode": f"full_{tag}", "lr_hw": [64, 64], **res_mri})
    del m_mri, x_mri
    if device == "cuda":
        torch.cuda.empty_cache()

    # 4. Exact MACs / GFLOPs
    flops_table = []
    for name, ctor, shapes in [
        ("MSRResNet_3ch_16_64", lambda: MSRResNet(3, 3, 64, 16, 4), [(1, 3, 64, 64), (1, 3, 128, 128), (1, 3, 256, 256)]),
        ("MSRResNet25D_3to1_16_64", lambda: MSRResNet25D(3, 1, 64, 16, 4), [(1, 3, 64, 64), (1, 3, 128, 128)]),
        ("UNetDiscriminatorSN_1ch", lambda: UNetDiscriminatorSN(1, 64), [(1, 1, 128, 128)]),
    ]:
        for sh in shapes:
            stats = count_macs_flops(ctor(), sh)
            flops_table.append({"model": name, "input_shape": list(sh), **stats})

    # VGGStyleDiscriminator128 (BasicSR-style) used by natural SRGAN training.
    class VGGStyleDiscriminator128(nn.Module):
        def __init__(self, num_in_ch=3, num_feat=64):
            super().__init__()
            self.conv0_0 = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
            self.conv0_1 = nn.Conv2d(num_feat, num_feat, 4, 2, 1, bias=False)
            self.bn0_1 = nn.BatchNorm2d(num_feat)
            self.conv1_0 = nn.Conv2d(num_feat, num_feat * 2, 3, 1, 1, bias=False)
            self.bn1_0 = nn.BatchNorm2d(num_feat * 2)
            self.conv1_1 = nn.Conv2d(num_feat * 2, num_feat * 2, 4, 2, 1, bias=False)
            self.bn1_1 = nn.BatchNorm2d(num_feat * 2)
            self.conv2_0 = nn.Conv2d(num_feat * 2, num_feat * 4, 3, 1, 1, bias=False)
            self.bn2_0 = nn.BatchNorm2d(num_feat * 4)
            self.conv2_1 = nn.Conv2d(num_feat * 4, num_feat * 4, 4, 2, 1, bias=False)
            self.bn2_1 = nn.BatchNorm2d(num_feat * 4)
            self.conv3_0 = nn.Conv2d(num_feat * 4, num_feat * 8, 3, 1, 1, bias=False)
            self.bn3_0 = nn.BatchNorm2d(num_feat * 8)
            self.conv3_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
            self.bn3_1 = nn.BatchNorm2d(num_feat * 8)
            self.conv4_0 = nn.Conv2d(num_feat * 8, num_feat * 8, 3, 1, 1, bias=False)
            self.bn4_0 = nn.BatchNorm2d(num_feat * 8)
            self.conv4_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
            self.bn4_1 = nn.BatchNorm2d(num_feat * 8)
            self.linear1 = nn.Linear(num_feat * 8 * 4 * 4, 100)
            self.linear2 = nn.Linear(100, 1)
            self.lrelu = nn.LeakyReLU(0.2, inplace=True)

        def forward(self, x):
            feat = self.lrelu(self.conv0_0(x))
            feat = self.lrelu(self.bn0_1(self.conv0_1(feat)))
            feat = self.lrelu(self.bn1_0(self.conv1_0(feat)))
            feat = self.lrelu(self.bn1_1(self.conv1_1(feat)))
            feat = self.lrelu(self.bn2_0(self.conv2_0(feat)))
            feat = self.lrelu(self.bn2_1(self.conv2_1(feat)))
            feat = self.lrelu(self.bn3_0(self.conv3_0(feat)))
            feat = self.lrelu(self.bn3_1(self.conv3_1(feat)))
            feat = self.lrelu(self.bn4_0(self.conv4_0(feat)))
            feat = self.lrelu(self.bn4_1(self.conv4_1(feat)))
            feat = feat.flatten(1)
            feat = self.lrelu(self.linear1(feat))
            return self.linear2(feat)

    v_disc = VGGStyleDiscriminator128(3, 64)
    flops_table.append({"model": "VGGStyleDiscriminator128_3ch", "input_shape": [1, 3, 128, 128], **count_macs_flops(v_disc, (1, 3, 128, 128))})

    payload = {
        "device_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "latency_benchmarks": latency_rows,
        "tiling_equivalence_audit": tiling_audit,
        "flops_and_params": flops_table,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[benchmark] Saved to {args.output}")
    print(json.dumps({"tiling_audit": tiling_audit, "flops_and_params": flops_table}, indent=2))


if __name__ == "__main__":
    main()
