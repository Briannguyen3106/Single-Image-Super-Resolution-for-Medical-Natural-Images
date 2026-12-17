"""Local port of the two face phases from Git revision 4d187ba."""

import argparse
import json
import math
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from local_sr.model_arch import MSRResNet
from .face_data import (
    FaceTraining,
    FaceBatches,
    discover_ffhq,
    prepare_natural_lr_patches,
    read,
    save,
)
from .face_models import (
    Guidance,
    VGGFeatures,
    IndependentLandmarks,
    load_lpips,
    frozen,
    heatmap_loss,
    perceptual_loss,
    acceptance,
)
from .face_evaluation import evaluate
from . import policy


def phase_lr(config, step):
    if step < config["schedule_start"]:
        return 1e-6 + 4.5e-6 * (1 + math.cos(math.pi * step / 20000))
    return policy.learning_rate(config, step)


def atomic_torch(path, obj):
    path = Path(path)
    temporary = path.with_suffix(".pt.tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def save_resume(folder, model, optimizer, scaler, state, config):
    atomic_torch(
        folder / "last.pt",
        {
            "kind": "face_sr_resume_v1",
            "model": cpu_state(model),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "state": dict(state),
            "config": config,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(0),
        },
    )


def run_updates(
    student,
    baseline,
    guide,
    vgg,
    optimizer,
    scaler,
    state,
    config,
    inputs,
    folder,
    device,
    progress,
    commit_validation,
):
    dataset = FaceTraining(inputs["faces"], config["seed"])
    batches = FaceBatches(
        state["cursor"],
        config["total_updates"] * 3,
        config["face_microbatches"],
        config["micro_batch"],
        config["lr_sizes"],
    )
    loader = DataLoader(
        dataset,
        batch_sampler=batches,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        generator=torch.Generator().manual_seed(config["seed"]),
    )
    iterator = iter(loader)
    natural = np.load(inputs["patches"], mmap_mode="r")
    training_started = monotonic()
    first_step = state["step"]
    try:
        while state["step"] < config["total_updates"]:
            if state["cursor"] >= config["total_updates"] * 3:
                raise RuntimeError("Quá nhiều update overflow; dừng để kiểm log.")
            guide.to(device)
            vgg.to(device)
            student.train()
            lr = phase_lr(config, state["step"])
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            losses = {
                "pixel": 0.0,
                "perceptual": 0.0,
                "geometry": 0.0,
                "retention": 0.0,
            }
            total_micro = config["face_microbatches"] + config["natural_microbatches"]
            for _ in range(config["face_microbatches"]):
                low, high = next(iterator)
                low = low.to(device, non_blocking=True)
                high = high.to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    sr = student(low)
                with torch.no_grad():
                    target = guide(high)
                    hr_features = vgg(high)
                pix = F.l1_loss(sr.float(), high)
                per = perceptual_loss(vgg(sr.float()), hr_features)
                geom, coverage = heatmap_loss(
                    guide(sr.float()), target, config["landmark_peak"]
                )
                loss = (
                    pix
                    + config["perceptual_weight"] * per
                    + config["geometry_weight"] * geom
                ) / total_micro
                scaler.scale(loss).backward()
                for name, value in [
                    ("pixel", pix),
                    ("perceptual", per),
                    ("geometry", geom),
                ]:
                    losses[name] += float(value.detach()) / config["face_microbatches"]
                del low, high, sr, target, hr_features, pix, per, geom, loss
            rng = np.random.default_rng(
                np.random.SeedSequence([config["seed"], state["cursor"], 999])
            )
            for _ in range(config["natural_microbatches"]):
                idx = rng.integers(len(natural), size=config["micro_batch"])
                low = (
                    torch.from_numpy(
                        np.array(natural[idx]).transpose(0, 3, 1, 2).copy()
                    )
                    .float()
                    .to(device)
                    / 255
                )
                with torch.no_grad():
                    target = baseline(low)
                with torch.autocast("cuda", dtype=torch.float16):
                    sr = student(low)
                keep = F.l1_loss(sr.float(), target)
                scaler.scale(keep / total_micro).backward()
                losses["retention"] += (
                    float(keep.detach()) / config["natural_microbatches"]
                )
                del low, target, sr, keep
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(
                student.parameters(), config["gradient_clip"]
            )
            good = bool(torch.isfinite(norm))
            if good:
                scaler.step(optimizer)
                scaler.update()
                state["step"] += 1
            else:
                scaler.update(new_scale=max(float(scaler.get_scale()) * 0.5, 1.0))
                state["overflow_skips"] += 1
            state["cursor"] += 1
            if state["step"] % 25 == 0 or not good:
                logged = {k: v if math.isfinite(v) else None for k, v in losses.items()}
                with (folder / "training.jsonl").open("a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "step": state["step"],
                                "attempt": state["cursor"],
                                "lr": lr,
                                "finite": good,
                                "HR_point_coverage": coverage,
                                **logged,
                            }
                        )
                        + "\n"
                    )
                elapsed = monotonic() - training_started
                progress(
                    stage="training",
                    step=state["step"],
                    total=config["total_updates"],
                    losses=logged,
                    measured_updates_per_second=(state["step"] - first_step)
                    / max(elapsed, 1e-6),
                )
            if good and state["step"] % config["validate_every"] == 0:
                state["pending_eval"] = state["step"]
                save_resume(folder, student, optimizer, scaler, state, config)
                commit_validation()
            elif good and state["step"] % config["save_every"] == 0:
                save_resume(folder, student, optimizer, scaler, state, config)
        save_resume(folder, student, optimizer, scaler, state, config)
    finally:
        del iterator, loader, natural


def progress(**fields):
    print(json.dumps(fields), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffhq-root", type=Path, default=Path("data/FFHQ128"))
    parser.add_argument("--div2k-root", type=Path, default=Path("data/DIV2K"))
    parser.add_argument(
        "--assets", type=Path, default=Path("outputs/pretrained/face_sr")
    )
    parser.add_argument(
        "--run-dir", type=Path, default=Path("outputs/runs/face_sr/srgan_face50k")
    )
    parser.add_argument(
        "--resume", action="store_true", help="Continue last.pt in the run directory."
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("The recorded FP16 training protocol requires CUDA.")
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    folder = args.run_dir
    folder.mkdir(parents=True, exist_ok=True)
    config = read(Path(__file__).with_name("config.json"))
    config["paths"] = [
        str(p.resolve()) for p in (args.ffhq_root, args.div2k_root, args.assets)
    ]
    if args.resume:
        last = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        config["run_id"] = last["config"]["run_id"]
        if last["config"] != config:
            raise ValueError("Resume settings differ from last.pt")
    else:
        if any(folder.iterdir()):
            parser.error("Use an empty run directory or --resume.")
        config["run_id"] = uuid4().hex
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    original = torch.load(
        "models/srgan_best145k.pt", map_location="cpu", weights_only=True
    )
    if original["step"] != 145000 or original["kind"] != "div2k_srgan_x4_inference":
        raise ValueError("Expected SRGAN 145k")
    baseline = frozen(MSRResNet(upscale=4))
    student = MSRResNet(upscale=4)
    for model in (baseline, student):
        model.load_state_dict(original["model"])
        model.to(device)
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-5, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    guide = Guidance(args.assets / "fan68.pth")
    vgg = VGGFeatures(args.assets / "vgg19_block3.pth")
    evaluator = IndependentLandmarks(args.assets / "fan98.pth")
    metric = load_lpips(args.assets)
    split = Path("data/splits/div2k_750_50_seed42.json")
    inputs = dict(
        faces=discover_ffhq(args.ffhq_root),
        div2k=args.div2k_root,
        split=read(split),
        patches=folder / "natural_lr32.npy",
    )
    if args.resume:
        student.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        scaler.load_state_dict(last["scaler"])
        state = last["state"]
        torch.set_rng_state(last["torch_rng"])
        torch.cuda.set_rng_state(last["cuda_rng"])
    else:
        prepare_natural_lr_patches(args.div2k_root, split, inputs["patches"])
        state = dict(step=0, cursor=0, pending_eval=None, overflow_skips=0)
        save(folder / "run_config.json", config)
        save_resume(folder, student, optimizer, scaler, state, config)

    def validation(model, tag, final=False):
        guide.cpu()
        vgg.cpu()
        result = evaluate(
            model,
            baseline,
            inputs,
            evaluator,
            metric,
            folder / "evaluation",
            tag,
            config,
            progress,
            final,
        )
        evaluator.cpu()
        metric.cpu()
        return result

    base = validation(baseline, "baseline_validation")
    for key, tol in {"PSNR_dB": 0.02, "SSIM": 0.0002, "LPIPS": 0.0003}.items():
        if abs(base["natural"][key] - original["metrics"][key]) > tol:
            raise ValueError(f"Internal SRGAN baseline differs for {key}")
    if base["face"]["hr_point_coverage"] < 0.8:
        raise ValueError("Insufficient HR landmark coverage")
    weights = config["selection_weights"]

    def store_best(model, step, metrics):
        atomic_torch(
            folder / "best.pt",
            dict(
                kind="face_sr_G_inference_v1",
                model=cpu_state(model),
                step=step,
                config=config,
                metrics=metrics,
            ),
        )

    if not (folder / "best.pt").exists():
        store_best(baseline, 0, base)

    def commit_validation():
        step = state["pending_eval"]
        result = validation(student, f"update_{step:07d}")
        # Continuation starts a fresh competition against G145k at 20k.
        best = (
            base
            if step == 20000
            else torch.load(folder / "best.pt", map_location="cpu", weights_only=True)[
                "metrics"
            ]
        )
        scores = {}
        if step < 20000:
            accepted, checks = acceptance(base, result, best)
        else:
            accepted, checks, scores = policy.acceptance(base, result, best, weights)
        if step == 20000:
            atomic_torch(folder / "parent20k.pt", cpu_state(student))
            if not accepted:
                store_best(baseline, 0, base)
        if accepted:
            store_best(student, step, result)
        save(
            folder / f"selection_{step:07d}.json",
            dict(step=step, accepted=accepted, checks=checks, scores=scores),
        )
        state["pending_eval"] = None
        save_resume(folder, student, optimizer, scaler, state, config)

    if state["pending_eval"] is not None:
        commit_validation()
    if state["step"] < config["total_updates"]:
        run_updates(
            student,
            baseline,
            guide,
            vgg,
            optimizer,
            scaler,
            state,
            config,
            inputs,
            folder,
            device,
            progress,
            commit_validation,
        )
    best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    student.load_state_dict(best["model"])
    selected = validation(student, "best_final_test", True)
    student.load_state_dict(
        torch.load(folder / "parent20k.pt", map_location="cpu", weights_only=True)
    )
    save(
        folder / "final_report.json",
        dict(
            baseline=validation(baseline, "baseline_final_test", True),
            selected=selected,
            parent20k=validation(student, "parent20k_final_test", True),
            best_step=best["step"],
            selection_weights=weights,
            test_used_for_checkpoint_selection=False,
        ),
    )


if __name__ == "__main__":
    main()
