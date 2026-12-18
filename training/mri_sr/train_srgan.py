"""Stage 2 MRI Perceptual/GAN Training: 2D single-slice MSRResNet-MRI + UNetDiscriminatorSN (BF16, EMA).

Adapted from the 2.5D MRI SRGAN recipe (ShallowVGG19 + UNetDiscriminatorSN) to the
single-slice 2D pipeline: G is MSRResNetMRI (1->1 ch), initialized from the 2D
SRResNet-MRI inference checkpoint. Keeps Charbonnier + 2D FFT anchor active.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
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
from .config import MRISrGanConfig, save_json
from .dataset import MRIEvalDataset, MRITrainDataset, UpdateBatchSampler
from .metrics import MRIComputeMetrics, evaluate_predictor_on_dataset, infer_float_batch
from .models import (
    DISTSPerceptualLoss,
    ModelEMA,
    MSRResNetMRI,
    ShallowVGG19Perceptual,
    UNetDiscriminatorSN,
    build_warmup_cosine_scheduler,
    charbonnier_fft_ssim_loss,
    configure_gpu,
    count_parameters,
    seed_everything,
)


def _file_sha256(path: Path) -> str:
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
) -> dict:
    ema_model.eval()
    t0 = time.perf_counter()
    res = evaluate_predictor_on_dataset(
        val_ds,
        lambda lr_b: infer_float_batch(ema_model, lr_b, scale=4, use_bf16=True),
        metric_engine,
        batch_size=eval_batch_size,
    )
    dt = time.perf_counter() - t0
    sm = res["subject_macro"]
    print(
        f"[val step={step:,}] subj={res['n_subjects']} slices={res['n_slices']} | "
        f"DISTS={sm['DISTS']:.4f} PSNR_roi={sm['PSNR_roi']:.3f} SSIM_roi={sm['SSIM_roi']:.4f} "
        f"HFEN={sm['HFEN_full']:.4f} LPIPS={sm['LPIPS']:.4f} ({dt:.1f}s)",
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
    parser = argparse.ArgumentParser(description="Train Stage 2 2D MRI SRGAN from Stage 1 SRResNet-MRI best.pt.")
    parser.add_argument("--h5-path", type=Path, default=Path("data/IXI/prepared/ixi_t1_x4.h5"))
    parser.add_argument("--pretrain-g", type=Path, required=True, help="Stage 1 2D SRResNet-MRI checkpoint")
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/runs/srgan_mri/bicubic_2d_v1"))
    parser.add_argument("--degradation", choices=("kspace", "bicubic"), default="bicubic")
    parser.add_argument("--perceptual", choices=("shallow_vgg19", "dists"), default="shallow_vgg19")
    parser.add_argument("--perceptual-weight", type=float, default=0.15)
    parser.add_argument("--gan-weight", type=float, default=0.005)
    parser.add_argument("--total-updates", type=int, default=25000)
    parser.add_argument("--val-every", type=int, default=2500)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--resume", type=str, default="auto")
    parser.add_argument("--min-ssim-guard", type=float, default=-1.0, help="Min ROI SSIM guard (<=0 uses 0.90*step0 SSIM_roi)")
    args = parser.parse_args()

    if not args.h5_path.is_file():
        parser.error(f"Missing {args.h5_path}. Run prepare_ixi first.")
    pretrain_sha = _file_sha256(args.pretrain_g) if args.pretrain_g.is_file() else ""
    cfg = MRISrGanConfig(
        degradation=args.degradation,
        perceptual_backbone=args.perceptual,
        perceptual_weight=args.perceptual_weight,
        gan_weight=args.gan_weight,
        total_updates=args.total_updates,
        val_every=args.val_every,
        save_every=args.save_every,
        batch_size=args.batch_size,
        pretrain_sha256=pretrain_sha,
    )
    cfg_digest = cfg.digest()
    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / "config.json", {"config": cfg.to_dict(), "config_digest": cfg_digest})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_gpu(deterministic=True)
    seed_everything(cfg.seed)

    G = MSRResNetMRI(
        num_in_ch=cfg.in_ch,
        num_out_ch=cfg.out_ch,
        num_feat=cfg.features,
        num_block=cfg.blocks,
        upscale=cfg.scale,
    ).to(device)
    D = UNetDiscriminatorSN(num_in_ch=cfg.out_ch, num_feat=cfg.disc_features, skip_connection=True).to(device)
    perc_fn: nn.Module = (
        ShallowVGG19Perceptual().to(device) if cfg.perceptual_backbone == "shallow_vgg19" else DISTSPerceptualLoss().to(device)
    )
    bce = nn.BCEWithLogitsLoss()

    opt_g = torch.optim.Adam(G.parameters(), lr=cfg.lr_g, betas=cfg.betas, eps=1e-8, weight_decay=0.0)
    opt_d = torch.optim.Adam(D.parameters(), lr=cfg.lr_d, betas=cfg.betas, eps=1e-8, weight_decay=0.0)
    sch_g = build_warmup_cosine_scheduler(opt_g, cfg.total_updates, cfg.warmup_steps, cfg.lr_g, cfg.min_lr)
    sch_d = build_warmup_cosine_scheduler(opt_d, cfg.total_updates, cfg.warmup_steps, cfg.lr_d, cfg.min_lr)

    resume_path = resolve_resume_path(args.resume, run_dir)
    if resume_path is not None:
        ckpt = load_safe_checkpoint(resume_path, expected_kind=f"{cfg.kind}_last", expected_config_digest=cfg_digest)
        G.load_state_dict(ckpt["G"], strict=True)
        D.load_state_dict(ckpt["D"], strict=True)
        ema = ModelEMA(G, decay=cfg.ema_decay)
        ema.load_state_dict(ckpt["ema"])
        opt_g.load_state_dict(ckpt["opt_g"])
        opt_d.load_state_dict(ckpt["opt_d"])
        sch_g.load_state_dict(ckpt["sch_g"])
        sch_d.load_state_dict(ckpt["sch_d"])
        restore_rng_state(ckpt["rng"])
        state = ckpt["state"]
        print(
            f"[resume] Loaded {resume_path} at step={state['step']:,}, best_dists={state['best_dists']:.4f} @ {state['best_step']}",
            flush=True,
        )
    else:
        pre_ckpt = load_safe_checkpoint(args.pretrain_g, expected_kind="mri_msrresnet_ixi_t1_v1_inference")
        G.load_state_dict(pre_ckpt["model"], strict=True)
        ema = ModelEMA(G, decay=cfg.ema_decay)
        state = {
            "step": 0,
            "best_dists": float("inf"),
            "best_step": -1,
            "train_seconds": 0.0,
            "history": [],
        }
        print(
            f"[init] Initialized G from {args.pretrain_g} (step={pre_ckpt.get('step')}, sha={pretrain_sha[:12]}) | "
            f"D params={count_parameters(D):,} | perc={cfg.perceptual_backbone}",
            flush=True,
        )

    train_ds = MRITrainDataset(
        args.h5_path,
        degradation=cfg.degradation,
        lr_patch=cfg.lr_patch,
        scale=cfg.scale,
        fg_crop_prob=cfg.fg_crop_prob,
        fg_min_ratio=cfg.fg_min_ratio,
        seed=cfg.seed + 1000,  # Separate sampling seed stream from Stage 1
    )
    val_ds = MRIEvalDataset(args.h5_path, split="val", degradation=cfg.degradation)
    metric_engine = MRIComputeMetrics(device, include_lpips=True, include_fsim=False)

    def save_last() -> None:
        atomic_torch_save(
            {
                "kind": f"{cfg.kind}_last",
                "config": cfg.to_dict(),
                "config_digest": cfg_digest,
                "G": cpu_state_dict(G),
                "D": cpu_state_dict(D),
                "ema": {k: v.detach().cpu() for k, v in ema.state_dict().items()},
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
                "sch_g": sch_g.state_dict(),
                "sch_d": sch_d.state_dict(),
                "rng": capture_rng_state(),
                "state": state,
            },
            run_dir / "last.pt",
        )

    def record_validation(val_row: dict) -> None:
        state["history"].append(val_row)
        save_json(run_dir / "history.json", state["history"])
        dists_val = float(val_row["subject_macro"]["DISTS"])
        ssim_roi = float(val_row["subject_macro"]["SSIM_roi"])
        if val_row["step"] == 0 and "ssim_guard" not in state:
            state["ssim_guard"] = args.min_ssim_guard if args.min_ssim_guard > 0 else 0.90 * ssim_roi
            print(f"[guard] Set SRGAN selection SSIM_roi guardrail >= {state['ssim_guard']:.4f}", flush=True)
        guard = float(state.get("ssim_guard", max(0.60, args.min_ssim_guard)))
        if val_row["step"] > 0 and ssim_roi >= guard and dists_val < state["best_dists"]:
            state["best_dists"] = dists_val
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
            print(
                f"[best] New best.pt at step={val_row['step']:,} (DISTS={dists_val:.4f}, SSIM_roi={ssim_roi:.4f})",
                flush=True,
            )

    if state["step"] == 0 and not state["history"]:
        val0 = run_validation(ema.ema, val_ds, metric_engine, step=0, eval_batch_size=max(16, cfg.batch_size))
        record_validation(val0)
        save_last()

    if state["step"] >= cfg.total_updates:
        print(f"[done] Already reached {cfg.total_updates:,} updates.", flush=True)
        return

    stopper = GracefulStopper()
    stopper.install()

    dl_gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 1000 + state["step"])
    loader = DataLoader(
        train_ds,
        batch_sampler=UpdateBatchSampler(state["step"], cfg.total_updates, cfg.batch_size),
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
        generator=dl_gen,
    )

    G.train()
    D.train()
    t_win = time.perf_counter()
    win_steps = 0
    win_stats = {"pix": 0.0, "perc": 0.0, "gan": 0.0, "d_real": 0.0, "d_fake": 0.0}

    for batch in loader:
        t0 = time.perf_counter()
        lr = batch["lr"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)

        # --- Update Generator ---
        opt_g.zero_grad(set_to_none=True)
        D.requires_grad_(False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            sr = G(lr)
            fake_logits_g = D(sr) if cfg.gan_weight > 0 else None
        sr_f = sr.float()
        pix_loss, _ = charbonnier_fft_ssim_loss(sr_f, hr.float(), fft_weight=cfg.fft_weight, ssim_weight=0.0)
        perc_loss = perc_fn(sr_f, hr.float()) if cfg.perceptual_weight > 0 else sr_f.new_zeros(())
        gan_loss = (
            bce(fake_logits_g.float(), torch.ones_like(fake_logits_g, dtype=torch.float32))
            if cfg.gan_weight > 0 and fake_logits_g is not None
            else sr_f.new_zeros(())
        )
        total_g = cfg.pixel_weight * pix_loss + cfg.perceptual_weight * perc_loss + cfg.gan_weight * gan_loss
        total_g.backward()
        torch.nn.utils.clip_grad_norm_(G.parameters(), cfg.grad_clip)
        opt_g.step()

        # --- Update Discriminator ---
        if cfg.gan_weight > 0:
            fake_detached = sr.detach()
            opt_d.zero_grad(set_to_none=True)
            D.requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                real_logits = D(hr)
                fake_logits = D(fake_detached)
            real_loss = bce(real_logits.float(), torch.ones_like(real_logits, dtype=torch.float32))
            fake_loss = bce(fake_logits.float(), torch.zeros_like(fake_logits, dtype=torch.float32))
            total_d = 0.5 * (real_loss + fake_loss)
            total_d.backward()
            torch.nn.utils.clip_grad_norm_(D.parameters(), cfg.grad_clip)
            opt_d.step()
        else:
            real_loss = sr_f.new_zeros(())
            fake_loss = sr_f.new_zeros(())

        sch_g.step()
        sch_d.step()
        ema.update(G)

        vals = [
            float(pix_loss.detach()),
            float(perc_loss.detach()),
            float(gan_loss.detach()),
            float(real_loss.detach()),
            float(fake_loss.detach()),
        ]
        if not all(math.isfinite(v) for v in vals):
            raise RuntimeError(f"Non-finite GAN loss at step {state['step'] + 1}: {vals}")

        state["step"] += 1
        state["train_seconds"] += time.perf_counter() - t0
        win_steps += 1
        for k, v in zip(("pix", "perc", "gan", "d_real", "d_fake"), vals):
            win_stats[k] += v
        step = state["step"]

        if step == 1 or step % 100 == 0 or step == cfg.total_updates:
            dt_win = time.perf_counter() - t_win
            sps = win_steps / max(dt_win, 1e-6)
            eta_min = (cfg.total_updates - step) / max(sps, 1e-6) / 60.0
            avgs = {k: win_stats[k] / win_steps for k in win_stats}
            print(
                f"step {step:,}/{cfg.total_updates:,} | pix={avgs['pix']:.4f} "
                f"perc={avgs['perc']:.4f} gan={avgs['gan']:.4f} "
                f"D(r/f)={avgs['d_real']:.3f}/{avgs['d_fake']:.3f} "
                f"| lr={opt_g.param_groups[0]['lr']:.2e} | {sps:.1f} step/s | ETA {eta_min:.1f}m",
                flush=True,
            )
            if step == 1 or step % 250 == 0 or step == cfg.total_updates:
                with (run_dir / "train_losses.jsonl").open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps({"step": step, "lr": opt_g.param_groups[0]["lr"], **{k: round(v, 6) for k, v in avgs.items()}}) + "\n")
            t_win = time.perf_counter()
            win_steps = 0
            win_stats = dict.fromkeys(win_stats, 0.0)

        if step % cfg.val_every == 0 or step == cfg.total_updates:
            val_row = run_validation(ema.ema, val_ds, metric_engine, step=step, eval_batch_size=max(16, cfg.batch_size))
            record_validation(val_row)
            save_last()
            G.train()
            D.train()
        elif step % cfg.save_every == 0:
            save_last()

        if stopper.stop_requested:
            save_last()
            print(f"[stopped] Clean exit saved at step={step:,}.", flush=True)
            return

    save_last()
    print(f"[complete] Finished {cfg.total_updates:,} GAN updates. Best step={state['best_step']:,} (DISTS={state['best_dists']:.4f}).", flush=True)


if __name__ == "__main__":
    main()
