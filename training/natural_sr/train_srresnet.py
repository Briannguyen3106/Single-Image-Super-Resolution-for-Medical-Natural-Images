from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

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


def cosine_restart_lr(step: int, total: int, periods: int, lr_max: float, lr_min: float) -> float:
    period_len = total // periods
    if period_len <= 0:
        return lr_max
    p = min((step - 1) // period_len, periods - 1)
    local = (step - 1) - p * period_len
    t = min(local / max(period_len - 1, 1), 1.0)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * t))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DIV2K x4 SRResNet baseline (L1, report recipe).")
    parser.add_argument("--data-root", type=Path, default=Path("data/DIV2K"))
    parser.add_argument("--split-json", type=Path, default=Path("data/splits/div2k_750_50_seed42.json"))
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/runs/srresnet/div2k_x4"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-updates", type=int, default=1_000_000)
    parser.add_argument("--val-every", type=int, default=5000)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr-patch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lr-min", type=float, default=1e-7)
    parser.add_argument("--cosine-periods", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--resume", type=Path, default=None, help="Path to last.pt to resume.")
    parser.add_argument("--max-val-images", type=int, default=None, help="Optional smoke-test limit.")
    args = parser.parse_args()

    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    split = load_split(args.split_json)
    config = {
        "kind": "div2k_srresnet_x4_v1",
        "data_root": str(args.data_root),
        "split_json": str(args.split_json),
        "seed": args.seed,
        "scale": 4,
        "features": 64,
        "blocks": 16,
        "ema": False,
        "reference_commit": "b638e0e09efa150293423adab6f47a335fb8cd1a",
        "lr_patch": args.lr_patch,
        "hr_patch": args.lr_patch * 4,
        "batch_size": args.batch_size,
        "total_updates": args.total_updates,
        "val_every": args.val_every,
        "optimizer": {"name": "adam", "lr": args.lr, "betas": [0.9, 0.99]},
        "schedule": {"type": "cosine_restarts", "periods": args.cosine_periods, "lr_min": args.lr_min},
        "loss": "l1",
        "selection": "max_mean_psnr_internal_val",
        "precision": "IEEE_FP32",
    }
    save_json(run_dir / "config.json", config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)
    model = MSRResNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=16, upscale=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.99))
    criterion = nn.L1Loss()

    state = {"step": 0, "best_psnr": -1.0, "best_step": -1, "history": []}
    if args.resume is not None:
        ckpt = load_safe_checkpoint(args.resume, expected_kind="div2k_srresnet_x4_last", expected_config_digest=None)
        model.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        restore_rng_state(ckpt["rng"])
        state.update(ckpt["state"])
        print(f"[resume] step={state['step']} best_psnr={state['best_psnr']:.4f}", flush=True)

    train_ds = DIV2KTrainDataset(args.data_root, split["train_ids"], lr_patch=args.lr_patch, scale=4, seed=args.seed)
    val_ds = DIV2KValDataset(args.data_root, split["val_ids"], scale=4)

    def save_last() -> None:
        atomic_torch_save({
            "kind": "div2k_srresnet_x4_last",
            "config": config,
            "model": cpu_state_dict(model),
            "optimizer": optimizer.state_dict(),
            "rng": capture_rng_state(),
            "state": state,
        }, run_dir / "last.pt")

    def do_val(step: int) -> None:
        metrics = evaluate_generator(model, val_ds, device, max_images=args.max_val_images)
        row = {"step": step, "mean_psnr": metrics["mean_psnr"], "mean_ssim": metrics["mean_ssim"], "n": metrics["n"]}
        state["history"].append(row)
        save_json(run_dir / "history.json", state["history"])
        if metrics["mean_psnr"] > state["best_psnr"]:
            state["best_psnr"] = metrics["mean_psnr"]
            state["best_step"] = step
            atomic_torch_save({
                "kind": "div2k_srresnet_x4_inference",
                "config": config,
                "step": step,
                "metrics": {"psnr": metrics["mean_psnr"], "ssim": metrics["mean_ssim"]},
                "model": cpu_state_dict(model),
            }, run_dir / "best.pt")
            print(f"[best] step={step} psnr={metrics['mean_psnr']:.4f} ssim={metrics['mean_ssim']:.4f}", flush=True)
        else:
            print(f"[val]  step={step} psnr={metrics['mean_psnr']:.4f} ssim={metrics['mean_ssim']:.4f}", flush=True)
        save_last()

    if state["step"] == 0 and not state["history"]:
        do_val(0)
    if state["step"] >= args.total_updates:
        print("[done] target updates already reached", flush=True)
        return

    stopper = GracefulStopper()
    stopper.install()
    loader = DataLoader(
        train_ds,
        batch_sampler=UpdateSampler(state["step"], args.total_updates, args.batch_size),
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )

    model.train()
    t0 = time.perf_counter()
    running = 0.0
    n = 0
    for batch in loader:
        step = state["step"] + 1
        lr = cosine_restart_lr(step, args.total_updates, args.cosine_periods, args.lr, args.lr_min)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        x = batch["lr"].to(device, non_blocking=True)
        y = batch["hr"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        sr = model(x)
        loss = criterion(sr, y)
        loss.backward()
        optimizer.step()
        state["step"] = step
        running += float(loss.detach().item())
        n += 1

        if step % 100 == 0 or step == 1:
            dt = time.perf_counter() - t0
            print(f"[train] step={step}/{args.total_updates} lr={lr:.3e} l1={running/max(n,1):.5f} {dt:.1f}s", flush=True)
            running = 0.0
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
    print(f"[done] best_step={state['best_step']} best_psnr={state['best_psnr']:.4f}", flush=True)


if __name__ == "__main__":
    main()
