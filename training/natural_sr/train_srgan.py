from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader
from torchvision.models import VGG19_Weights, vgg19

from local_sr.model_arch import MSRResNet
from training.mri_sr.checkpoint import (
    GracefulStopper,
    atomic_torch_save,
    capture_rng_state,
    cpu_state_dict,
    load_safe_checkpoint,
    restore_rng_state,
)
from .common import DIV2KTrainDataset, DIV2KValDataset, evaluate_generator, load_split, save_json, seed_everything


class UpdateSampler:
    def __init__(self, start_update: int, total_updates: int, batch_size: int):
        self.start = start_update
        self.total = total_updates
        self.batch_size = batch_size

    def __iter__(self):
        for step in range(self.start + 1, self.total + 1):
            base = (step - 1) * self.batch_size
            yield [base + i for i in range(self.batch_size)]

    def __len__(self):
        return max(0, self.total - self.start)


class VGGStyleDiscriminator128(nn.Module):
    """BasicSR-style VGG discriminator for 128x128 RGB patches."""

    def __init__(self, num_in_ch: int = 3, num_feat: int = 64):
        super().__init__()
        self.conv0_0 = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1, bias=True)
        self.conv0_1 = nn.Conv2d(num_feat, num_feat, 4, 2, 1, bias=False)
        self.bn0_1 = nn.BatchNorm2d(num_feat, affine=True)

        self.conv1_0 = nn.Conv2d(num_feat, num_feat * 2, 3, 1, 1, bias=False)
        self.bn1_0 = nn.BatchNorm2d(num_feat * 2, affine=True)
        self.conv1_1 = nn.Conv2d(num_feat * 2, num_feat * 2, 4, 2, 1, bias=False)
        self.bn1_1 = nn.BatchNorm2d(num_feat * 2, affine=True)

        self.conv2_0 = nn.Conv2d(num_feat * 2, num_feat * 4, 3, 1, 1, bias=False)
        self.bn2_0 = nn.BatchNorm2d(num_feat * 4, affine=True)
        self.conv2_1 = nn.Conv2d(num_feat * 4, num_feat * 4, 4, 2, 1, bias=False)
        self.bn2_1 = nn.BatchNorm2d(num_feat * 4, affine=True)

        self.conv3_0 = nn.Conv2d(num_feat * 4, num_feat * 8, 3, 1, 1, bias=False)
        self.bn3_0 = nn.BatchNorm2d(num_feat * 8, affine=True)
        self.conv3_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
        self.bn3_1 = nn.BatchNorm2d(num_feat * 8, affine=True)

        self.conv4_0 = nn.Conv2d(num_feat * 8, num_feat * 8, 3, 1, 1, bias=False)
        self.bn4_0 = nn.BatchNorm2d(num_feat * 8, affine=True)
        self.conv4_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
        self.bn4_1 = nn.BatchNorm2d(num_feat * 8, affine=True)

        self.linear1 = nn.Linear(num_feat * 8 * 4 * 4, 100)
        self.linear2 = nn.Linear(100, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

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


class VGG19FeatureLoss(nn.Module):
    def __init__(self, layer: int = 34):
        super().__init__()
        vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[: layer + 1].eval()
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.features = vgg
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.criterion = nn.L1Loss()

    def forward(self, sr, hr):
        sr = (sr - self.mean) / self.std
        hr = (hr - self.mean) / self.std
        return self.criterion(self.features(sr), self.features(hr))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DIV2K x4 SRGAN (report recipe, pure PyTorch script).")
    parser.add_argument("--data-root", type=Path, default=Path("data/DIV2K"))
    parser.add_argument("--split-json", type=Path, default=Path("data/splits/div2k_750_50_seed42.json"))
    parser.add_argument("--pretrain-g", type=Path, required=True, help="SRResNet best/last checkpoint (e.g. best995k).")
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/runs/srgan/div2k_x4"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-updates", type=int, default=400_000)
    parser.add_argument("--val-every", type=int, default=5000)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr-patch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--max-val-images", type=int, default=None)
    args = parser.parse_args()

    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    split = load_split(args.split_json)
    config = {
        "kind": "div2k_srgan_x4_v1",
        "data_root": str(args.data_root),
        "split_json": str(args.split_json),
        "pretrain_g": str(args.pretrain_g),
        "seed": args.seed,
        "scale": 4,
        "features": 64,
        "blocks": 16,
        "ema": False,
        "reference_commit": "b638e0e09efa150293423adab6f47a335fb8cd1a",
        "best_metric": "min_mean_LPIPS",
        "lr_patch": args.lr_patch,
        "hr_patch": args.lr_patch * 4,
        "batch_size": args.batch_size,
        "total_updates": args.total_updates,
        "val_every": args.val_every,
        "optimizer": {"name": "adam", "lr": args.lr, "betas": [0.9, 0.99]},
        "schedule": {"type": "multistep", "milestones": [50000, 100000, 200000, 300000], "gamma": 0.5},
        "loss": {"pixel_l1": 0.01, "vgg_l1_conv5_4": 1.0, "gan_bce": 0.005},
        "selection": "min_mean_lpips_internal_val",
        "precision": "IEEE_FP32",
    }
    save_json(run_dir / "config.json", config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)
    G = MSRResNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=16, upscale=4).to(device)
    D = VGGStyleDiscriminator128(num_in_ch=3, num_feat=64).to(device)
    pre = torch.load(args.pretrain_g, map_location="cpu", weights_only=True)
    G.load_state_dict(pre["model"] if "model" in pre else pre, strict=True)

    opt_g = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.9, 0.99))
    opt_d = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.9, 0.99))
    sched_g = torch.optim.lr_scheduler.MultiStepLR(opt_g, milestones=[50000, 100000, 200000, 300000], gamma=0.5)
    sched_d = torch.optim.lr_scheduler.MultiStepLR(opt_d, milestones=[50000, 100000, 200000, 300000], gamma=0.5)
    l1 = nn.L1Loss()
    bce = nn.BCEWithLogitsLoss()
    vgg_loss = VGG19FeatureLoss(layer=34).to(device)

    # LPIPS for validation selection (lazy import to keep train deps light).
    import lpips
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

    state = {"step": 0, "best_lpips": 1e9, "best_step": -1, "history": []}
    if args.resume is not None:
        ckpt = load_safe_checkpoint(args.resume, expected_kind="div2k_srgan_x4_last")
        G.load_state_dict(ckpt["G"], strict=True)
        D.load_state_dict(ckpt["D"], strict=True)
        opt_g.load_state_dict(ckpt["opt_g"])
        opt_d.load_state_dict(ckpt["opt_d"])
        sched_g.load_state_dict(ckpt["sched_g"])
        sched_d.load_state_dict(ckpt["sched_d"])
        restore_rng_state(ckpt["rng"])
        state.update(ckpt["state"])
        print(f"[resume] step={state['step']} best_lpips={state['best_lpips']:.5f}", flush=True)

    train_ds = DIV2KTrainDataset(args.data_root, split["train_ids"], lr_patch=args.lr_patch, scale=4, seed=args.seed)
    val_ds = DIV2KValDataset(args.data_root, split["val_ids"], scale=4)

    def save_last() -> None:
        atomic_torch_save({
            "kind": "div2k_srgan_x4_last",
            "config": config,
            "G": cpu_state_dict(G),
            "D": cpu_state_dict(D),
            "opt_g": opt_g.state_dict(),
            "opt_d": opt_d.state_dict(),
            "sched_g": sched_g.state_dict(),
            "sched_d": sched_d.state_dict(),
            "rng": capture_rng_state(),
            "state": state,
        }, run_dir / "last.pt")

    @torch.no_grad()
    def do_val(step: int) -> None:
        G.eval()
        rows = []
        n = len(val_ds) if args.max_val_images is None else min(len(val_ds), args.max_val_images)
        psum = ssum = lsum = 0.0
        for i in range(n):
            sample = val_ds[i]
            lr = sample["lr"].unsqueeze(0).to(device)
            hr = sample["hr"].unsqueeze(0).to(device)
            sr = G(lr).clamp(0.0, 1.0)
            # PSNR/SSIM quick metrics
            mse = torch.mean((sr - hr) ** 2).item()
            p = 99.0 if mse <= 0 else 10.0 * __import__("math").log10(1.0 / mse)
            # SSIM quick
            from .common import ssim_simple
            s = ssim_simple(sr[0].cpu(), sample["hr"])
            lp = float(lpips_fn(sr * 2 - 1, hr * 2 - 1).mean().item())
            psum += p; ssum += s; lsum += lp
            rows.append({"image_id": sample["id"], "psnr": p, "ssim": s, "lpips": lp})
        row = {"step": step, "mean_psnr": psum / n, "mean_ssim": ssum / n, "mean_lpips": lsum / n, "n": n}
        state["history"].append(row)
        save_json(run_dir / "history.json", state["history"])
        if row["mean_lpips"] < state["best_lpips"]:
            state["best_lpips"] = row["mean_lpips"]
            state["best_step"] = step
            atomic_torch_save({
                "kind": "div2k_srgan_x4_inference",
                "config": config,
                "step": step,
                "metrics": {"psnr": row["mean_psnr"], "ssim": row["mean_ssim"], "lpips": row["mean_lpips"]},
                "model": cpu_state_dict(G),
            }, run_dir / "best.pt")
            print(f"[best] step={step} lpips={row['mean_lpips']:.5f} psnr={row['mean_psnr']:.3f}", flush=True)
        else:
            print(f"[val]  step={step} lpips={row['mean_lpips']:.5f} psnr={row['mean_psnr']:.3f}", flush=True)
        save_last()
        G.train()

    if state["step"] == 0 and not state["history"]:
        do_val(0)
    if state["step"] >= args.total_updates:
        print("[done] target updates already reached", flush=True)
        return

    stopper = GracefulStopper(); stopper.install()
    loader = DataLoader(
        train_ds,
        batch_sampler=UpdateSampler(state["step"], args.total_updates, args.batch_size),
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )

    G.train(); D.train()
    running = {"l_g": 0.0, "l_d": 0.0, "l_pix": 0.0, "l_vgg": 0.0, "l_gan": 0.0}
    n = 0
    t0 = time.perf_counter()
    for batch in loader:
        step = state["step"] + 1
        lr_img = batch["lr"].to(device, non_blocking=True)
        hr_img = batch["hr"].to(device, non_blocking=True)

        # Train G
        for p in D.parameters():
            p.requires_grad_(False)
        opt_g.zero_grad(set_to_none=True)
        sr = G(lr_img)
        loss_pix = l1(sr, hr_img)
        loss_vgg = vgg_loss(sr, hr_img)
        pred_fake = D(sr)
        loss_gan = bce(pred_fake, torch.ones_like(pred_fake))
        loss_g = 0.01 * loss_pix + 1.0 * loss_vgg + 0.005 * loss_gan
        loss_g.backward()
        opt_g.step()

        # Train D
        for p in D.parameters():
            p.requires_grad_(True)
        opt_d.zero_grad(set_to_none=True)
        pred_real = D(hr_img)
        pred_fake_d = D(sr.detach())
        loss_d = bce(pred_real, torch.ones_like(pred_real)) + bce(pred_fake_d, torch.zeros_like(pred_fake_d))
        loss_d.backward()
        opt_d.step()

        sched_g.step(); sched_d.step()
        state["step"] = step
        running["l_g"] += loss_g.item(); running["l_d"] += loss_d.item()
        running["l_pix"] += loss_pix.item(); running["l_vgg"] += loss_vgg.item(); running["l_gan"] += loss_gan.item()
        n += 1

        if step % 100 == 0 or step == 1:
            dt = time.perf_counter() - t0
            lr_now = opt_g.param_groups[0]["lr"]
            print(f"[train] step={step}/{args.total_updates} lr={lr_now:.3e} G={running['l_g']/n:.4f} D={running['l_d']/n:.4f} pix={running['l_pix']/n:.4f} vgg={running['l_vgg']/n:.4f} gan={running['l_gan']/n:.4f} {dt:.1f}s", flush=True)
            for k in running: running[k] = 0.0
            n = 0
        if step % args.val_every == 0 or step == args.total_updates:
            do_val(step)
        elif step % args.save_every == 0:
            save_last()
        if stopper.stop_requested:
            print("[stop] graceful stop requested, saving last.pt", flush=True)
            save_last()
            return

    save_last()
    print(f"[done] best_step={state['best_step']} best_lpips={state['best_lpips']:.5f}", flush=True)


if __name__ == "__main__":
    main()
