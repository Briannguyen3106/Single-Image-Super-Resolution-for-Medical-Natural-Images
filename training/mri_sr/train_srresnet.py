"""Stage 1 MRI Reconstruction Training: 2.5D MSRResNet-16 (Charbonnier + 2D FFT + SSIM, BF16, EMA).

Usage:
  python -m training.mri_sr.train_srresnet \
    --h5-path Super/data/IXI/prepared/ixi_t1_x4.h5 \
    --run-dir Super/outputs/runs/srresnet_mri/kspace_v1 \
    --resume auto
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from .checkpoint import (
    GracefulStopper,
    atomic_torch_save,
    capture_rng_state,
    cpu_state_dict,
    load_safe_checkpoint,
    resolve_resume_path,
    restore_rng_state,
)
from .config import MRISrResNetConfig, save_json
from .dataset import MRIEvalDataset, MRITrainDataset, UpdateBatchSampler
from .metrics import MRIComputeMetrics, evaluate_predictor_on_dataset, infer_float_batch
from .models import (
    MSRResNet25D,
    ModelEMA,
    build_warmup_cosine_scheduler,
    charbonnier_fft_ssim_loss,
    configure_gpu,
    count_parameters,
    seed_everything,
    state_dict_sha256,
)


def _file_sha256_prefix(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_validation(
    ema_model: torch.nn.Module,
    val_ds: MRIEvalDataset,
    metric_engine: MRIComputeMetrics,
    step: int,
    eval_batch_size: int = 32,
    in_ch: int = 3,
) -> dict:
    ema_model.eval()
    t0 = time.perf_counter()
    res = evaluate_predictor_on_dataset(
        val_ds,
        lambda lr_b: infer_float_batch(ema_model, lr_b[:, 1:2] if in_ch == 1 else lr_b, scale=4, use_bf16=True),
        metric_engine,
        batch_size=eval_batch_size,
    )
    dt = time.perf_counter() - t0
    sm = res["subject_macro"]
    print(
        f"[val step={step:,}] subj={res['n_subjects']} slices={res['n_slices']} | "
        f"PSNR_roi={sm['PSNR_roi']:.3f} PSNR_full={sm['PSNR_full']:.3f} "
        f"SSIM_roi={sm['SSIM_roi']:.4f} DISTS={sm['DISTS']:.4f} HFEN={sm['HFEN_full']:.4f} "
        f"({dt:.1f}s)",
        flush=True,
    )
    return {
        "step": step,
        "seconds": round(dt, 2),
        "n_subjects": res["n_subjects"],
        "n_slices": res["n_slices"],
        "subject_macro": sm,
        "subject_std": res["subject_std"],
        "slice_macro": res["slice_macro"],
        "by_site": res["by_site"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 2.5D MSRResNet on IXI T1.")
    parser.add_argument("--h5-path", type=Path, default=Path("Super/data/IXI/prepared/ixi_t1_x4.h5"))
    parser.add_argument("--run-dir", type=Path, default=Path("Super/outputs/runs/srresnet_mri/kspace_v1"))
    parser.add_argument("--degradation", choices=("kspace", "bicubic"), default="kspace")
    parser.add_argument("--in-ch", type=int, choices=(1, 3), default=3, help="3 for 2.5D [z-1,z,z+1], 1 for 2D single-slice [z].")
    parser.add_argument("--total-updates", type=int, default=60000)
    parser.add_argument("--val-every", type=int, default=5000)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--resume", type=str, default="auto")
    parser.add_argument("--no-step0-val", action="store_true")
    args = parser.parse_args()

    cfg = MRISrResNetConfig(
        degradation=args.degradation,
        in_ch=args.in_ch,
        total_updates=args.total_updates,
        val_every=args.val_every,
        save_every=args.save_every,
        batch_size=args.batch_size,
    )
    cfg_digest = cfg.digest()
    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / "config.json", {"config": cfg.to_dict(), "config_digest": cfg_digest})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_gpu(deterministic=True)
    seed_everything(cfg.seed)

    model = MSRResNet25D(
        num_in_ch=cfg.in_ch,
        num_out_ch=cfg.out_ch,
        num_feat=cfg.features,
        num_block=cfg.blocks,
        upscale=cfg.scale,
    ).to(device)
    init_sha = state_dict_sha256(model)
    ema = ModelEMA(model, decay=cfg.ema_decay)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, betas=cfg.betas, eps=1e-8, weight_decay=0.0)
    scheduler = build_warmup_cosine_scheduler(
        optimizer, cfg.total_updates, cfg.warmup_steps, cfg.lr, cfg.min_lr
    )

    state: dict = {
        "step": 0,
        "best_roi_psnr": -float("inf"),
        "best_step": -1,
        "train_seconds": 0.0,
        "history": [],
    }

    resume_path = resolve_resume_path(args.resume, run_dir)
    if resume_path is not None:
        ckpt = load_safe_checkpoint(resume_path, expected_kind=f"{cfg.kind}_last", expected_config_digest=cfg_digest)
        model.load_state_dict(ckpt["model"], strict=True)
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        restore_rng_state(ckpt["rng"])
        state.update(ckpt["state"])
        print(
            f"[resume] Loaded {resume_path} at step={state['step']:,}, best_roi_psnr={state['best_roi_psnr']:.3f} @ {state['best_step']}",
            flush=True,
        )
    else:
        save_json(
            run_dir / "init_provenance.json",
            {
                "config_digest": cfg_digest,
                "params": count_parameters(model),
                "init_state_sha256": init_sha,
                "h5_path": str(args.h5_path),
                "h5_sha256": _file_sha256_prefix(args.h5_path),
            },
        )
        print(f"[init] Fresh MSRResNet25D ({count_parameters(model):,} params, init_sha={init_sha[:12]})", flush=True)

    train_ds = MRITrainDataset(
        args.h5_path,
        degradation=cfg.degradation,
        lr_patch=cfg.lr_patch,
        scale=cfg.scale,
        fg_crop_prob=cfg.fg_crop_prob,
        fg_min_ratio=cfg.fg_min_ratio,
        seed=cfg.seed,
    )
    val_ds = MRIEvalDataset(args.h5_path, split="val", degradation=cfg.degradation)
    metric_engine = MRIComputeMetrics(device, include_lpips=True, include_fsim=False)

    def save_last() -> None:
        atomic_torch_save(
            {
                "kind": f"{cfg.kind}_last",
                "config": cfg.to_dict(),
                "config_digest": cfg_digest,
                "model": cpu_state_dict(model),
                "ema": {k: v.detach().cpu() for k, v in ema.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng": capture_rng_state(),
                "state": state,
            },
            run_dir / "last.pt",
        )

    def record_validation(val_row: dict) -> None:
        state["history"].append(val_row)
        save_json(run_dir / "history.json", state["history"])
        roi_psnr = float(val_row["subject_macro"]["PSNR_roi"])
        if roi_psnr > state["best_roi_psnr"]:
            state["best_roi_psnr"] = roi_psnr
            state["best_step"] = val_row["step"]
            atomic_torch_save(
                {
                    "kind": f"{cfg.kind}_inference",
                    "config": cfg.to_dict(),
                    "config_digest": cfg_digest,
                    "step": val_row["step"],
                    "metrics": val_row["subject_macro"],
                    "model": {k: v.detach().cpu() for k, v in ema.state_dict().items()},
                },
                run_dir / "best.pt",
            )
            print(f"[best] New best.pt at step={val_row['step']:,} (PSNR_roi={roi_psnr:.3f})", flush=True)

    if state["step"] == 0 and not args.no_step0_val and not state["history"]:
        val0 = run_validation(ema.ema, val_ds, metric_engine, step=0, eval_batch_size=max(16, cfg.batch_size), in_ch=cfg.in_ch)
        record_validation(val0)
        save_last()

    if state["step"] >= cfg.total_updates:
        print(f"[done] Already reached {cfg.total_updates:,} updates.", flush=True)
        return

    stopper = GracefulStopper()
    stopper.install()

    dl_gen = torch.Generator(device="cpu").manual_seed(cfg.seed + state["step"])
    loader = DataLoader(
        train_ds,
        batch_sampler=UpdateBatchSampler(state["step"], cfg.total_updates, cfg.batch_size),
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
        generator=dl_gen,
    )

    model.train()
    t_win = time.perf_counter()
    win_steps = 0
    win_loss = 0.0

    for batch in loader:
        t0 = time.perf_counter()
        lr = batch["lr"].to(device, non_blocking=True)
        if cfg.in_ch == 1:
            lr = lr[:, 1:2]
        hr = batch["hr"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            sr = model(lr)
        loss, _ = charbonnier_fft_ssim_loss(sr.float(), hr.float(), fft_weight=cfg.fft_weight, ssim_weight=cfg.ssim_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        ema.update(model)

        val_f = float(loss.detach())
        if not math.isfinite(val_f):
            raise RuntimeError(f"Non-finite loss at step {state['step'] + 1}: {val_f}")

        state["step"] += 1
        state["train_seconds"] += time.perf_counter() - t0
        win_steps += 1
        win_loss += val_f
        step = state["step"]

        if step == 1 or step % 100 == 0 or step == cfg.total_updates:
            dt_win = time.perf_counter() - t_win
            sps = win_steps / max(dt_win, 1e-6)
            eta_min = (cfg.total_updates - step) / max(sps, 1e-6) / 60.0
            mean_loss = win_loss / win_steps
            print(
                f"step {step:,}/{cfg.total_updates:,} | loss={mean_loss:.5f} "
                f"| lr={optimizer.param_groups[0]['lr']:.2e} | {sps:.1f} step/s | ETA {eta_min:.1f}m",
                flush=True,
            )
            if step == 1 or step % 250 == 0 or step == cfg.total_updates:
                with (run_dir / "train_losses.jsonl").open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps({"step": step, "loss": round(mean_loss, 6), "lr": optimizer.param_groups[0]["lr"]}) + "\n")
            t_win = time.perf_counter()
            win_steps = 0
            win_loss = 0.0

        if step % cfg.val_every == 0 or step == cfg.total_updates:
            val_row = run_validation(ema.ema, val_ds, metric_engine, step=step, eval_batch_size=max(16, cfg.batch_size), in_ch=cfg.in_ch)
            record_validation(val_row)
            save_last()
            model.train()
        elif step % cfg.save_every == 0:
            save_last()

        if stopper.stop_requested:
            save_last()
            print(f"[stopped] Clean exit saved at step={step:,}.", flush=True)
            return

    save_last()
    print(f"[complete] Finished {cfg.total_updates:,} updates. Best step={state['best_step']:,} (PSNR_roi={state['best_roi_psnr']:.3f}).", flush=True)


if __name__ == "__main__":
    main()
