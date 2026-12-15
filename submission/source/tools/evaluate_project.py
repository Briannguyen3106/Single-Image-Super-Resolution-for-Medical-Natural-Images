"""Quiet, resumable evaluation of the fixed SR checkpoints; never trains.

python tools/evaluate_project.py --task all
Detailed logs/status/rows go to --output. Only the final summary is printed.
The benchmark and quality runs use separate processes to isolate LPIPS memory.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import csv
import gc
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
from time import perf_counter, sleep
import traceback
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
METHODS = ("bicubic", "srresnet", "srgan")
METRICS = ("PSNR_dB", "SSIM", "LPIPS", "PSNR_RGB_u8_crop4_dB")
PROTOCOL = "RGB_float_clamp_full_PSNR_fullmapSSIM_LPIPS_Alex_v0.1"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text("utf-8"))


def csv_save(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evidence_root():
    for candidate in (ROOT / "submission/results", ROOT.parent / "results"):
        if (candidate / "srresnet/history.json").is_file():
            return candidate
    raise FileNotFoundError("Need recorded results from the curated submission.")


def input_archive():
    for p in (ROOT / "deliverables/kaggle/lesson25_best995k_pretrain_input.zip",
              ROOT / "training_inputs/lesson25_best995k_pretrain_input.zip"):
        if p.is_file():
            return p
    raise FileNotFoundError("Missing GAN initialization evidence ZIP.")


def means(rows):
    return {key: sum(float(row[key]) for row in rows) / len(rows) for key in METRICS}


def collect_recorded(args):
    root = evidence_root()
    collected = []
    identifiers = None
    for method in ("srresnet", "srgan"):
        history = read(root / method / "history.json")
        selected = (max(history, key=lambda x: x["PSNR_dB"]) if method == "srresnet"
                    else min(history, key=lambda x: x["LPIPS"]))
        with (root / method / "best_per_image.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        ids = {str(row["image_id"]).zfill(4) for row in rows}
        assert len(rows) == len(ids) == 50
        assert ids == set(read(root / method / "split.json")["val_ids"])
        assert identifiers is None or ids == identifiers
        identifiers = ids
        scores = means(rows)
        assert all(abs(scores[key] - selected[key]) < 1e-9 for key in METRICS)
        collected.append({"method": method, "step": selected["step"], "n": len(rows),
                          **scores, "source": "recorded best_per_image.csv; checked against history"})
    with zipfile.ZipFile(input_archive()) as archive:
        baseline = json.loads(archive.read("bicubic.json"))
    assert baseline["config_protocol"] == PROTOCOL
    assert {str(row["image_id"]).zfill(4) for row in baseline["rows"]} == identifiers
    scores = means(baseline["rows"])
    assert all(abs(scores[key] - baseline["mean"][key]) < 1e-9 for key in METRICS)
    collected.insert(0, {"method": "bicubic", "step": 0, "n": 50, **scores,
                         "source": "recorded bicubic.json in GAN initialization archive"})
    result = {"status": "complete", "protocol": PROTOCOL,
              "scope": "internal validation used for checkpoint selection; not independent test",
              "image_ids": sorted(identifiers), "models": collected, "recomputed_inference": False}
    save(args.output / "recorded_validation.json", result)
    csv_save(args.output / "recorded_validation.csv", collected)
    return result


def configure(threads):
    import torch
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def environment():
    import torch
    import psutil
    versions = {}
    for name in ("torch", "torchvision", "Pillow", "numpy", "scikit-image", "lpips", "psutil"):
        versions[name] = metadata.version(name)
    return {"python": platform.python_version(), "platform": platform.platform(),
            "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
            "ram_bytes": psutil.virtual_memory().total,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
            "versions": versions}


def psnr(hr, sr, data_range=1.):
    import numpy as np
    mse = float(np.mean((hr.astype(np.float64) - sr.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else float(10 * math.log10(data_range ** 2 / mse))


def cpu_metrics(hr, sr):
    import numpy as np
    from skimage.metrics import structural_similarity
    _, mapping = structural_similarity(hr, sr, data_range=1., channel_axis=-1,
        gaussian_weights=True, sigma=1.5, win_size=11, use_sample_covariance=False,
        K1=.01, K2=.03, full=True)
    h8, s8 = np.rint(hr * 255).astype(np.uint8), np.rint(sr * 255).astype(np.uint8)
    return {"PSNR_dB": psnr(hr, sr), "SSIM": float(np.mean(mapping, dtype=np.float64)),
            "PSNR_RGB_u8_crop4_dB": psnr(h8[4:-4, 4:-4], s8[4:-4, 4:-4], 255.)}


def pair_paths(data, image_id):
    return (data / f"DIV2K_valid_LR_bicubic/X4/{image_id}x4.png",
            data / f"DIV2K_valid_HR/{image_id}.png")


def load_pair(data, image_id):
    import numpy as np
    from PIL import Image
    low, high = pair_paths(data, image_id)
    with Image.open(low) as image:
        lr = np.asarray(image.convert("RGB")).copy()
    with Image.open(high) as image:
        width, height = lr.shape[1] * 4, lr.shape[0] * 4
        assert 0 <= image.width - width < 4 and 0 <= image.height - height < 4
        hr = np.asarray(image.convert("RGB").crop((0, 0, width, height)), dtype=np.float32) / 255
    return lr, hr


def selected_image_ids(args):
    ids = [f"{i:04d}" for i in range(801, 901)]
    if args.limit:
        ids = ids[:args.limit]
    return ids


def quality(args):
    import numpy as np
    from PIL import Image, ImageDraw
    import torch
    import lpips
    from local_sr.inference import SRRunner, MODEL_SPECS

    configure(args.threads)
    ids = selected_image_ids(args)
    internal = read(evidence_root() / "srgan/split.json")
    assert not set(ids).intersection(internal["train_ids"] + internal["val_ids"])
    data_manifest = [{"id": i, "lr_sha256": digest(pair_paths(args.data_root, i)[0]),
                      "hr_sha256": digest(pair_paths(args.data_root, i)[1])} for i in ids]
    info = environment()
    config = {"dataset": "DIV2K official validation", "image_ids": ids, "protocol": PROTOCOL,
              "implementation_sha256": digest(__file__), "environment": info,
              "inference_sha256": digest(ROOT / "local_sr/inference.py"),
              "architecture_sha256": digest(ROOT / "local_sr/model_arch.py"),
              "checkpoints": {m: {"sha256": digest(MODEL_SPECS[m]["checkpoint"]),
                                     "step": MODEL_SPECS[m]["step"]} for m in ("srresnet", "srgan")},
              "input_manifest": data_manifest, "tile_core": 192, "halo_lr": 48,
              "lpips_device": "cpu", "threads": args.threads, "batch_size": 1,
              "output": "raw float32 G output clamp[0,1]; NOT uint8 PNG primary metrics"}
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config_file = args.output / "quality_config.json"
    if config_file.exists() and read(config_file)["signature"] != key:
        raise RuntimeError("Evaluation configuration/input changed; use a new --output directory.")
    save(config_file, {"signature": key, **config})
    # CPU LPIPS avoids mixing feature-network VRAM with SR inference and benchmarks.
    metric = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().requires_grad_(False)
    metric_weights = Path(lpips.__file__).parent / "weights/v0.1/alex.pth"
    backbone = Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth"
    lpips_provenance = {"learned_weights_sha256": digest(metric_weights),
                         "backbone_weights_sha256": digest(backbone)}
    runners = {m: SRRunner(method=m) for m in ("srresnet", "srgan")}
    for runner in runners.values():
        runner.load()  # SHA/config/strict state_dict validation; no training.
    all_rows = []
    started = perf_counter()
    for index, image_id in enumerate(ids):
        row_paths = [args.output / "rows" / f"{image_id}_{method}.json" for method in METHODS]
        if all(p.exists() for p in row_paths):
            for p in row_paths:
                row = read(p)
                assert row["signature"] == key
                all_rows.append(row)
            continue
        lr, hr = load_pair(args.data_root, image_id)
        h, w = lr.shape[:2]
        # Fixed center64x64 crops, chosen before seeing model results.
        crop_box = ((w - min(w, 64)) // 2 * 4, (h - min(h, 64)) // 2 * 4)
        for method, row_path in zip(METHODS, row_paths):
            if row_path.exists():
                row = read(row_path)
                assert row["signature"] == key
                all_rows.append(row)
                continue
            if method == "bicubic":
                sr = np.asarray(Image.fromarray(lr).resize((w * 4, h * 4), Image.Resampling.BICUBIC), dtype=np.float32) / 255
            else:
                sr = np.clip(runners[method].tiled(lr, core=192, halo=48, float_output=True), 0, 1)
            assert sr.shape == hr.shape and np.isfinite(sr).all()
            values = cpu_metrics(hr, sr)
            with torch.inference_mode():
                def tensor(array):
                    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).unsqueeze(0) * 2 - 1
                values["LPIPS"] = float(metric(tensor(hr), tensor(sr)).item())
            assert all(math.isfinite(value) for value in values.values())
            row = {"signature": key, "image_id": image_id, "method": method,
                   "lr_width": w, "lr_height": h, **values}
            save(row_path, row)
            all_rows.append(row)
            if image_id in ("0801", "0860", "0900"):
                folder = args.output / "previews" / image_id
                folder.mkdir(parents=True, exist_ok=True)
                x, y = crop_box
                box = (x, y, x + min(w, 64) * 4, y + min(h, 64) * 4)
                Image.fromarray(np.rint(sr * 255).astype(np.uint8)).crop(box).save(folder / f"{method}.png")
                Image.fromarray(np.rint(hr * 255).astype(np.uint8)).crop(box).save(folder / "hr.png")
                Image.fromarray(lr).resize((w * 4, h * 4), Image.Resampling.NEAREST).crop(box).save(folder / "input.png")
                save(folder / "crop.json", {"image_id": image_id, "hr_xyxy": box,
                                            "selection": "fixed center LR64x64, before model comparison"})
            del sr
        save(args.output / "status.json", {"stage": "quality", "completed_images": index + 1,
            "total_images": len(ids), "completed_rows": len(all_rows), "elapsed_seconds_this_process": perf_counter() - started})
    models = []
    for method in METHODS:
        rows = [row for row in all_rows if row["method"] == method]
        assert len(rows) == len(ids)
        models.append({"method": method, "n": len(rows), **means(rows)})
    csv_save(args.output / "quality_per_image.csv", all_rows)
    csv_save(args.output / "quality_summary.csv", models)
    for folder in sorted((args.output / "previews").glob("*")):
        if not all((folder / f"{m}.png").exists() for m in ("input", *METHODS, "hr")):
            continue
        canvas = Image.new("RGB", (256 * 5, 280), "white")
        draw = ImageDraw.Draw(canvas)
        for index, method in enumerate(("input", *METHODS, "hr")):
            with Image.open(folder / f"{method}.png") as image:
                canvas.paste(image, (index * 256, 24))
            draw.text((index * 256 + 6, 6), method, fill="black")
        canvas.save(folder / "comparison.png")
    summary = {"status": "complete", "signature": key, "n_images": len(ids), "models": models,
               "dataset": "DIV2K official validation0801–0900", "protocol": PROTOCOL,
               "lpips_weights": lpips_provenance, "environment": info,
               "full_official_100": len(ids) == 100,
               "scope": "not used for training/checkpoint selection; 0801/0860 previously viewed in web demos; not a blind test"}
    save(args.output / "quality_summary.json", summary)
    return summary


class RssSampler:
    """Sample this process RSS, including CPU output, every5ms."""
    def __enter__(self):
        import psutil
        self.process = psutil.Process()
        self.baseline = self.peak = self.process.memory_info().rss
        self.stop = threading.Event()
        def sample():
            while not self.stop.wait(.005):
                self.peak = max(self.peak, self.process.memory_info().rss)
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.stop.set()
        self.thread.join()


def benchmark(args):
    import numpy as np
    from PIL import Image
    import torch
    from local_sr.inference import SRRunner, MODEL_SPECS
    configure(args.threads)
    info = environment()
    source_path = pair_paths(args.data_root, "0801")[0]
    with Image.open(source_path) as image:
        source = image.convert("RGB").copy()
    rows = []
    loads = []
    methods = (*METHODS, "srgan_face50k") if args.benchmark_include_face else METHODS
    for method in methods:
        runner = None if method == "bicubic" else SRRunner(method=method)
        device = "cpu" if runner is None else runner.device
        if runner is not None:
            start = perf_counter()
            runner.load()
            if device == "cuda": torch.cuda.synchronize()
            loads.append({"method": method, "load_seconds": perf_counter() - start,
                          "sha256": MODEL_SPECS[method]["sha256"],
                          "checkpoint_bytes": MODEL_SPECS[method]["checkpoint"].stat().st_size,
                          "parameter_count": sum(p.numel() for p in runner.model.parameters()),
                          "parameter_bytes": sum(p.numel() * p.element_size() for p in runner.model.parameters()),
                          "scope": "SHA/config/weights loading and device transfer; one process measurement"})
        for size in (64, 128, 256):
            assert min(source.size) >= size
            x, y = (source.width - size) // 2, (source.height - size) // 2
            image = source.crop((x, y, x + size, y + size))
            progress_completions = 0

            def on_progress(fraction, _message):
                nonlocal progress_completions
                # Tiled inference reports each tile, then the runner reports completion.
                progress_completions += fraction == 1

            def predict():
                nonlocal progress_completions
                progress_completions = 0
                if runner is None:
                    return image.resize((size * 4, size * 4), Image.Resampling.BICUBIC)
                return runner.run(image, on_progress)
            for _ in range(args.warmup):
                result = predict()
                del result
            for repeat in range(args.repeats):
                gc.collect()
                if device == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                with RssSampler() as rss:
                    start = perf_counter()
                    result = predict()
                    if device == "cuda": torch.cuda.synchronize()
                    elapsed = perf_counter() - start
                    assert result.size == (size * 4, size * 4)
                rows.append({"method": method, "device": device, "lr_width": size,
                    "lr_height": size, "repeat": repeat, "seconds": elapsed,
                    "execution": "bicubic" if runner is None else
                                 "tiled" if progress_completions > 1 else "full_image",
                    "process_rss_baseline_bytes": rss.baseline, "process_rss_peak_bytes": rss.peak,
                    "process_rss_delta_bytes": max(0, rss.peak - rss.baseline),
                    "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
                    "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else None})
                del result
            save(args.output / "status.json", {"stage": "benchmark", "method": method, "lr_size": size})
        if runner is not None:
            runner.model = None
            del runner
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
    summary_rows = []
    for method in methods:
        for size in (64, 128, 256):
            group = [r for r in rows if r["method"] == method and r["lr_width"] == size]
            times = [r["seconds"] for r in group]
            summary_rows.append({"method": method, "device": group[0]["device"], "lr_size": size,
                "execution": ",".join(sorted({r["execution"] for r in group})),
                "n": len(group), "mean_ms": float(np.mean(times) * 1000),
                "median_ms": float(np.median(times) * 1000), "p95_ms": float(np.percentile(times, 95) * 1000),
                "min_ms": min(times) * 1000, "max_ms": max(times) * 1000,
                "process_rss_peak_bytes": max(r["process_rss_peak_bytes"] for r in group),
                "process_rss_delta_bytes": max(r["process_rss_delta_bytes"] for r in group),
                "cuda_peak_allocated_bytes": max(r["cuda_peak_allocated_bytes"] for r in group) if group[0]["device"] == "cuda" else None,
                "cuda_peak_reserved_bytes": max(r["cuda_peak_reserved_bytes"] for r in group) if group[0]["device"] == "cuda" else None})
    summary = {"status": "complete", "environment": info, "warmup_per_case": args.warmup,
        "repeats_per_case": args.repeats, "batch_size": 1, "threads": args.threads,
        "input": {"id": "0801", "lr_sha256": digest(source_path), "selection": "center crops64/128/256 LR"},
        "timing_scope": "loaded SRRunner.run/Pillow resize; includes input conversion, H2D, inference, D2H, clamp, uint8 and PIL output; excludes decode/model load/PNG save/HTTP",
        "cuda_synchronization": "before and after timed calls", "rss_sampling_interval_ms": 5,
        "memory_scope": "per-process sampled absolute RSS and positive delta; CUDA allocated/reserved peaks, not total device VRAM",
        "caveats": ["small sample p95 descriptive only", "not max4MP capacity or throughput benchmark", "model load measured separately once", "local development environment"],
        "model_load": loads, "cases": summary_rows}
    csv_save(args.output / "benchmark_samples.csv", rows)
    csv_save(args.output / "benchmark_summary.csv", summary_rows)
    save(args.output / "benchmark_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("all", "collect", "quality", "benchmark"), default="all")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/DIV2K")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/evaluation/final_20261210")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0, help="quality smoke test only;0 means all100")
    parser.add_argument("--benchmark-include-face", action="store_true",
                        help="Measure the deployed SRGAN-Face checkpoint alongside the baselines.")
    args = parser.parse_args()
    assert args.threads > 0 and args.repeats > 0 and args.warmup > 0 and 0 <= args.limit <= 100
    args.output = args.output.resolve()
    args.data_root = args.data_root.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / f"{args.task}.lock"
    try:
        with lock.open("x", encoding="utf-8") as stream:
            stream.write(str(os.getpid()))
    except FileExistsError:
        raise SystemExit("Evaluation lock exists; check the recorded PID before retrying.")
    final = {}
    exit_code = 0
    with (args.output / f"{args.task}.log").open("a", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        try:
            if args.task in ("collect", "all"):
                collect_recorded(args)
            if args.task == "all":
                for task in ("benchmark", "quality"):
                    arguments = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--task", task,
                        "--output", str(args.output), "--data-root", str(args.data_root),
                        "--threads", str(args.threads), "--warmup", str(args.warmup), "--repeats", str(args.repeats),
                        "--limit", str(args.limit)]
                    result = subprocess.run(arguments, stdout=log, stderr=log)
                    if result.returncode:
                        raise RuntimeError(f"{task} failed; inspect {task}.log")
                final = {"status": "complete", "output": str(args.output),
                         "internal_validation_models": read(args.output / "recorded_validation.json")["models"],
                         "official_validation": read(args.output / "quality_summary.json")["models"],
                         "benchmark_cases": len(read(args.output / "benchmark_summary.json")["cases"])}
                save(args.output / "summary.json", final)
                save(args.output / "status.json", {"stage": "complete"})
            elif args.task == "quality":
                result = quality(args)
                final = {"status": result["status"], "n_images": result["n_images"], "models": result["models"]}
            elif args.task == "benchmark":
                result = benchmark(args)
                final = {"status": result["status"], "cases": len(result["cases"])}
            else:
                final = {"status": "complete", "output": str(args.output / "recorded_validation.json")}
        except BaseException as error:
            traceback.print_exc()
            final = {"status": "failed", "task": args.task, "error": str(error), "log": str(args.output / f"{args.task}.log")}
            save(args.output / f"{args.task}_error.json", final)
            exit_code = 1
        finally:
            lock.unlink(missing_ok=True)
    print(json.dumps(final, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
