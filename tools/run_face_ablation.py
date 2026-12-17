"""Track C — SRGAN-Face Confounding Ablation (Review Major #2).

1. Cross-checks SRGAN best145k on the exact 5,000 FFHQ test faces (IDs 65000..69999)
   using the exact WFLW 98-point evaluator (fan98_arch.py + alignment_WFLW_4HG.pth).
2. Evaluates frozen SRResNet best995k on the exact same 5,000 FFHQ test faces (LR 12/16/24/32).
3. Trains an identical 20,000-update control fine-tune from SRGAN best145k with lambda_hm = 0
   (L1 + 0.01 VGG_multi + natural retention, NO heatmap loss) and evaluates it on both
   5,000 FFHQ test faces and 100 official DIV2K validation images.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path
import re
import sys
import time

import lpips
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.models import VGG19_Weights, vgg19

ROOT = Path(__file__).resolve().parents[1]
FACE_SR_DIR = ROOT / "training/face_sr"
for p in (str(ROOT), str(FACE_SR_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from local_sr.model_arch import MSRResNet
from training.face_sr.face_data import FaceBatches, FaceTraining, face_pair, image, tensor, validation_cases
from training.face_sr.face_models import IndependentLandmarks, cpu_quality, frozen, heatmap_points, perceptual_loss, point_errors, tiled


class TorchvisionVGGMulti(nn.Module):
    """Exact pre-ReLU conv1_2 (idx 2), conv2_2 (idx 7), conv3_4 (idx 16) VGG19 features."""

    def __init__(self) -> None:
        super().__init__()
        self.net = frozen(vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:17])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, img: torch.Tensor) -> list[torch.Tensor]:
        out = []
        x = (img.float().clamp(0.0, 1.0) - self.mean) / self.std
        for i, layer in enumerate(self.net):
            x = layer(x)
            if i in (2, 7, 16):
                out.append(x.clone())
        return out


def discover_ffhq(ffhq_root: Path, test_only: bool = False) -> dict[int, Path]:
    faces: dict[int, Path] = {}
    for p in ffhq_root.rglob("*.png"):
        if re.fullmatch(r"\d{5}", p.stem):
            faces[int(p.stem)] = p
    expected = set(range(65000,70000)) if test_only else set(range(70000))
    if not expected.issubset(faces):
        raise RuntimeError(f"Missing {len(expected-set(faces))} required FFHQ PNGs under {ffhq_root}")
    return faces


def build_natural_lr_patches(div2k_root: Path, split_path: Path, cache_path: Path) -> np.ndarray:
    if cache_path.is_file():
        return np.load(cache_path, mmap_mode="r")
    split = json.loads(split_path.read_text("utf-8"))
    lr_dir = div2k_root / "DIV2K_train_LR_bicubic/X4"
    rng = np.random.default_rng(42)
    patches = []
    for identifier in split["train_ids"]:
        im = np.asarray(image(lr_dir / f"{identifier}x4.png"), dtype=np.uint8)
        h, w = im.shape[:2]
        for _ in range(16):
            y = int(rng.integers(h - 31))
            x = int(rng.integers(w - 31))
            patches.append(im[y : y + 32, x : x + 32].copy())
    arr = np.stack(patches)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, arr)
    return np.load(cache_path, mmap_mode="r")


def load_generator(ckpt_path: Path, device: torch.device) -> nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m = MSRResNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=16, upscale=4)
    m.load_state_dict(ckpt["model"], strict=True)
    return m.to(device)


@torch.inference_mode()
def evaluate_faces_5000(
    model: nn.Module,
    faces: dict[int, Path],
    evaluator: IndependentLandmarks,
    lpips_fn: nn.Module,
    device: torch.device,
    ref_cache: dict[int, tuple[torch.Tensor, torch.Tensor]],
    label: str,
    batch_size: int = 32,
    per_case_dir: Path | None = None,
) -> dict:
    model.eval()
    cases = validation_cases(65000, 70000, [12, 16, 24, 32])
    rows = []
    t0 = time.perf_counter()
    j = 0
    while j < len(cases):
        size = cases[j]["size"]
        group = []
        while j < len(cases) and len(group) < batch_size and cases[j]["size"] == size:
            group.append(cases[j])
            j += 1
        pairs = [face_pair(faces[r["id"]], size) for r in group]
        low = torch.stack([p[0] for p in pairs]).to(device)
        high = torch.stack([p[1] for p in pairs]).to(device)
        sr = model(low).float().clamp(0.0, 1.0)

        hrxy_list, hrs_list = [], []
        missing_idx = []
        for idx, r in enumerate(group):
            if r["id"] not in ref_cache:
                missing_idx.append(idx)
        if missing_idx:
            sub_high = high[missing_idx]
            xy_m, sc_m = heatmap_points(evaluator(sub_high))
            for k, idx in enumerate(missing_idx):
                ref_cache[group[idx]["id"]] = (xy_m[k].cpu(), sc_m[k].cpu())
        for r in group:
            xy_c, sc_c = ref_cache[r["id"]]
            hrxy_list.append(xy_c)
            hrs_list.append(sc_c)
        hrxy = torch.stack(hrxy_list).to(device)
        hrs = torch.stack(hrs_list).to(device)

        srxy, srs = heatmap_points(evaluator(sr))
        geom = point_errors(hrxy, hrs, srxy, srs, threshold=0.15)
        dists = lpips_fn(high * 2.0 - 1.0, sr * 2.0 - 1.0).reshape(-1).cpu().tolist()

        for i, r in enumerate(group):
            h_np = high[i].permute(1, 2, 0).cpu().numpy()
            s_np = sr[i].permute(1, 2, 0).cpu().numpy()
            rows.append({"id": r["id"], "lr_size": size, **cpu_quality(h_np, s_np), "LPIPS": float(dists[i]), **geom[i]})

    dt = time.perf_counter() - t0
    overall = {}
    for k in ("face_nme", "nose_nme", "eyes_nme", "mouth_nme", "PSNR_dB", "SSIM", "LPIPS", "hr_point_coverage", "sr_point_failure_rate"):
        vals = [r[k] for r in rows if r.get(k) is not None]
        overall[k] = float(np.mean(vals, dtype=np.float64))
    by_size = {}
    for sz in (12, 16, 24, 32):
        sub = [r for r in rows if r["lr_size"] == sz]
        by_size[str(sz)] = {
            "count": len(sub),
            "face_nme": float(np.mean([r["face_nme"] for r in sub], dtype=np.float64)),
            "PSNR_dB": float(np.mean([r["PSNR_dB"] for r in sub], dtype=np.float64)),
            "SSIM": float(np.mean([r["SSIM"] for r in sub], dtype=np.float64)),
            "LPIPS": float(np.mean([r["LPIPS"] for r in sub], dtype=np.float64)),
        }
    print(
        f"[face5000:{label}] NME={overall['face_nme']:.5f} nose={overall['nose_nme']:.5f} "
        f"PSNR={overall['PSNR_dB']:.4f} SSIM={overall['SSIM']:.4f} LPIPS={overall['LPIPS']:.5f} ({dt:.1f}s)",
        flush=True,
    )
    if per_case_dir is not None:
        per_case_dir.mkdir(parents=True, exist_ok=True)
        fields = sorted({key for row in rows for key in row})
        with (per_case_dir / f'{label}_face_per_case.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader(); writer.writerows(rows)
    return {"overall": overall, "by_lr_size": by_size, "seconds": round(dt, 2), "n_cases": len(rows)}


@torch.inference_mode()
def evaluate_div2k_100(model: nn.Module, div2k_root: Path, lpips_fn: nn.Module, device: torch.device, label: str) -> dict:
    model.eval()
    lr_dir = div2k_root / "DIV2K_valid_LR_bicubic/X4"
    hr_dir = div2k_root / "DIV2K_valid_HR"
    rows = []
    t0 = time.perf_counter()
    for i in range(801, 901):
        img_id = f"{i:04d}"
        lr_np = np.asarray(image(lr_dir / f"{img_id}x4.png"), dtype=np.uint8)
        hr_np = np.asarray(image(hr_dir / f"{img_id}.png"), dtype=np.float32) / 255.0
        sr_np = tiled(model, lr_np, device, core=192, halo=48)
        h, w = sr_np.shape[:2]
        hr_np = hr_np[:h, :w]
        q = cpu_quality(hr_np, sr_np)
        t_hr = torch.from_numpy(hr_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
        t_sr = torch.from_numpy(sr_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
        lp = float(lpips_fn(t_hr * 2.0 - 1.0, t_sr * 2.0 - 1.0).item())
        rows.append({"id": img_id, **q, "LPIPS": lp})
    dt = time.perf_counter() - t0
    overall = {k: float(np.mean([r[k] for r in rows], dtype=np.float64)) for k in ("PSNR_dB", "SSIM", "LPIPS")}
    print(
        f"[div2k100:{label}] PSNR={overall['PSNR_dB']:.4f} SSIM={overall['SSIM']:.4f} LPIPS={overall['LPIPS']:.4f} ({dt:.1f}s)",
        flush=True,
    )
    return {"overall": overall, "seconds": round(dt, 2), "n_images": len(rows)}


def train_control_no_heatmap(
    faces: dict[int, Path],
    patches: np.ndarray,
    srgan_ckpt: Path,
    out_dir: Path,
    device: torch.device,
    total_updates: int = 20000,
) -> Path:
    """Identical recipe to training/face_sr/ (20k phase) with ONLY geometry_weight = 0.0."""
    ckpt_out = out_dir / "control_no_hm_20k.pt"
    if ckpt_out.is_file():
        print(f"[control] Reusing existing {ckpt_out}", flush=True)
        return ckpt_out

    torch.manual_seed(20261211)
    np.random.seed(20261211)
    student = load_generator(srgan_ckpt, device).train()
    baseline = frozen(load_generator(srgan_ckpt, device))
    vgg = TorchvisionVGGMulti().to(device)
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-5, betas=(0.9, 0.999))

    dataset = FaceTraining(faces, seed=20261211)
    batches = FaceBatches(0, total_updates, microbatches=6, batch=2, sizes=[12, 16, 24, 32])
    loader = DataLoader(dataset, batch_sampler=batches, num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2)
    iterator = iter(loader)

    total_micro = 8  # 6 face + 2 natural-retention microbatches
    t_win = time.perf_counter()
    win_pix, win_per, win_ret, win_n = 0.0, 0.0, 0.0, 0
    n_patches = len(patches)

    for step in range(total_updates):
        lr = 1e-6 + (1e-5 - 1e-6) * 0.5 * (1.0 + math.cos(math.pi * step / total_updates))
        for g in optimizer.param_groups:
            g["lr"] = lr
        optimizer.zero_grad(set_to_none=True)

        # 6 face microbatches (L1 + 0.01 VGG_multi, geometry_weight = 0.0!)
        for _ in range(6):
            low, high = next(iterator)
            low = low.to(device, non_blocking=True)
            high = high.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sr = student(low)
            with torch.no_grad():
                hr_feats = vgg(high)
            pix = F.l1_loss(sr.float(), high)
            per = perceptual_loss(vgg(sr.float()), hr_feats)
            loss = (pix + 0.01 * per) / total_micro
            loss.backward()
            win_pix += float(pix.detach()) / 6.0
            win_per += float(per.detach()) / 6.0

        # 2 natural retention microbatches (L1 to frozen SRGAN G0)
        rng_nat = np.random.default_rng(np.random.SeedSequence([20261211, step, 999]))
        for _ in range(2):
            idx = rng_nat.integers(0, n_patches, size=2)
            nat_lr = torch.from_numpy(np.ascontiguousarray(patches[idx].transpose(0, 3, 1, 2))).float().to(device) / 255.0
            with torch.no_grad():
                target_g0 = baseline(nat_lr).float()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = student(nat_lr)
            ret = F.l1_loss(pred.float(), target_g0)
            (ret / total_micro).backward()
            win_ret += float(ret.detach()) / 2.0

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        win_n += 1

        if step == 0 or (step + 1) % 1000 == 0 or step + 1 == total_updates:
            dt = time.perf_counter() - t_win
            sps = win_n / max(dt, 1e-6)
            eta = (total_updates - step - 1) / max(sps, 1e-6) / 60.0
            print(
                f"[control lam_hm=0] step {step+1:,}/{total_updates:,} | pix={win_pix/win_n:.4f} "
                f"vgg={win_per/win_n:.4f} ret={win_ret/win_n:.4f} | lr={lr:.2e} | {sps:.1f} step/s | ETA {eta:.1f}m",
                flush=True,
            )
            t_win = time.perf_counter()
            win_pix = win_per = win_ret = 0.0
            win_n = 0

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_out.with_suffix(".pt.tmp")
    torch.save(
        {
            "kind": "face_ablation_no_hm_20k",
            "step": total_updates,
            "geometry_weight": 0.0,
            "perceptual_weight": 0.01,
            "model": {k: v.detach().cpu() for k, v in student.state_dict().items()},
        },
        tmp,
    )
    tmp.replace(ckpt_out)
    return ckpt_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--fan98", type=Path, default=ROOT / "outputs/pretrained/face_sr/fan98.pth")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/evaluation/face_ablation")
    parser.add_argument("--control-updates", type=int, default=20000)
    parser.add_argument("--control-checkpoint", type=Path, help="Evaluate an archived no-heatmap checkpoint without retraining")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    faces = discover_ffhq(args.data_root / "FFHQ128", test_only=args.control_checkpoint is not None)
    div2k_root = args.data_root / "DIV2K"
    patches = None
    if args.control_checkpoint is None:
        patches = build_natural_lr_patches(
            div2k_root, ROOT / "data/splits/div2k_750_50_seed42.json", args.out_dir / "natural_lr32.npy"
        )

    evaluator = IndependentLandmarks(args.fan98).to(device).eval()
    lpips_fn = frozen(lpips.LPIPS(net="alex", version="0.1", verbose=False).to(device))
    ref_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    results: dict = {}

    # 1. Cross-check SRGAN best145k (published NME = 0.03062)
    m_gan = load_generator(ROOT / "models/srgan_best145k.pt", device)
    results["srgan_best145k_check"] = evaluate_faces_5000(m_gan, faces, evaluator, lpips_fn, device, ref_cache, "SRGAN_145k", per_case_dir=args.out_dir)
    del m_gan
    torch.cuda.empty_cache()

    # 2. Evaluate SRResNet best995k on exact 5,000 test faces
    m_res = load_generator(ROOT / "models/srresnet_best995k.pt", device)
    results["srresnet_best995k"] = evaluate_faces_5000(m_res, faces, evaluator, lpips_fn, device, ref_cache, "SRResNet_995k", per_case_dir=args.out_dir)
    del m_res
    torch.cuda.empty_cache()

    # 3. Evaluate SRGAN-Face 50k cross-check (optional consistency check)
    m_face50 = load_generator(ROOT / "models/srgan_face50k.pt", device)
    results["srgan_face50k_check"] = evaluate_faces_5000(m_face50, faces, evaluator, lpips_fn, device, ref_cache, "SRGAN_Face_50k", per_case_dir=args.out_dir)
    del m_face50
    torch.cuda.empty_cache()

    # 4. Control fine-tune with lambda_hm = 0 (20k updates)
    evaluator.cpu()
    lpips_fn.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    if args.control_checkpoint is None:
        ctrl_ckpt = train_control_no_heatmap(
            faces, patches, ROOT / "models/srgan_best145k.pt", args.out_dir, device, total_updates=args.control_updates
        )
    else:
        ctrl_ckpt = args.control_checkpoint
        meta = torch.load(ctrl_ckpt, map_location='cpu', weights_only=True)
        if meta.get('kind') != 'face_ablation_no_hm_20k' or meta.get('step') != args.control_updates or meta.get('geometry_weight') != 0:
            raise ValueError('Expected archived no-heatmap control at the requested update count')
        del meta
    evaluator.to(device)
    lpips_fn.to(device)
    m_ctrl = load_generator(ctrl_ckpt, device)
    results["control_no_hm_20k_faces"] = evaluate_faces_5000(m_ctrl, faces, evaluator, lpips_fn, device, ref_cache, "Control_noHM_20k", per_case_dir=args.out_dir)
    results["control_no_hm_20k_div2k"] = evaluate_div2k_100(m_ctrl, div2k_root, lpips_fn, device, "Control_noHM_20k")
    del m_ctrl
    torch.cuda.empty_cache()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[face_ablation] Complete! Saved to {args.out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
