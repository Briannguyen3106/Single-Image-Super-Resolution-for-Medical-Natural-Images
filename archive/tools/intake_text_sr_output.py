"""Audit a downloaded text-SR run on CPU, without executing source, models or training."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
from io import BytesIO, StringIO
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
from statistics import mean
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded(value))


def safe_member(info):
    name = info.filename
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError("Unsafe ZIP member: " + name)
    if any(part.rstrip(" .") != part for part in path.parts):
        raise ValueError("Unsafe Windows component: " + name)
    mode = info.external_attr >> 16
    if stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR) or info.flag_bits & 1:
        raise ValueError("Unsupported ZIP member: " + name)


def main(source, summary_source):
    raw = source.read_bytes()
    sha = digest(raw)
    summary_bytes = summary_source.read_bytes()
    final = json.loads(summary_bytes.decode("utf-8-sig"))
    with ZipFile(BytesIO(raw)) as z:
        bundle = json.loads(z.read("bundle_manifest.json"))
    run_id = bundle["run_id"]
    assert re.fullmatch("[0-9a-f]{24}", run_id)
    run = ROOT / "outputs/runs/text_sr" / run_id
    for old in run.glob("sessions/*/intake.json"):
        record = json.loads(old.read_text("utf-8"))
        if record.get("archive_sha256") == sha and record.get("status") == "pass":
            print(json.dumps({"status": "already_received", "intake": str(old)}))
            return
    archive = run / "archives" / (sha + ".zip")
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        assert digest(archive.read_bytes()) == sha
    else:
        shutil.copyfile(source, archive)
        assert digest(archive.read_bytes()) == sha
    intake_id = "intake_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + sha[:8]
    session = run / "sessions" / intake_id
    payload = session / "payload"
    payload.mkdir(parents=True, exist_ok=False)
    (session / "final_summary_source.txt").write_bytes(summary_bytes)
    report = {"status": "running", "run_id": run_id, "session_id": intake_id,
              "session_id_origin": "UTC intake time, not a training-session timestamp",
              "source": str(source.resolve()), "summary_source": str(summary_source.resolve()),
              "archive": archive.relative_to(ROOT).as_posix(), "archive_sha256": sha, "archive_bytes": len(raw),
              "summary_sha256": digest(summary_bytes), "model_or_training_executed_during_intake": False}
    save_json(session / "intake.json", report)
    try:
        with ZipFile(BytesIO(raw)) as z:
            infos = z.infolist()
            for info in infos:
                safe_member(info)
            names = [i.filename.casefold().rstrip("/") for i in infos]
            assert len(names) == len(set(names)), "Duplicate ZIP members"
            actual_files = {i.filename for i in infos if not i.is_dir()}
            assert actual_files == set(bundle["files"]) | {"bundle_manifest.json"}
            for info in infos:
                if info.is_dir():
                    continue
                data = z.read(info)  # CRC verified by reading the entire member.
                if info.filename != "bundle_manifest.json":
                    record = bundle["files"][info.filename]
                    assert len(data) == record["bytes"] and digest(data) == record["sha256"], info.filename
                dest = payload / info.filename
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
        assert bundle["last_sha256"] == digest((payload / "last.pt").read_bytes())
        cfg = json.loads((payload / "config.json").read_text("utf-8"))
        local_cfg = json.loads((ROOT / "training/text_sr/finetune_config.json").read_text("utf-8"))
        assert all(cfg[k] == value for k, value in local_cfg.items())
        inputs = json.loads((payload / "inputs.json").read_text("utf-8"))
        fingerprints = inputs["fingerprints"]
        expected_inputs = json.loads((ROOT / "training/text_sr/finetune_input_verification.json").read_text("utf-8"))["fingerprints"]
        assert fingerprints == expected_inputs
        assert digest(encoded({"config": cfg, "inputs": fingerprints}))[:24] == run_id
        for name, expected_sha in cfg["implementation_sha256"].items():
            assert digest((payload / "source" / name).read_bytes()) == expected_sha
            local = ROOT / ("training/text_sr/finetune_runtime.py" if name == "text_sr_runtime.py" else "local_sr/model_arch.py")
            assert digest(local.read_text("utf-8").encode()) == expected_sha
        expected_ex = json.loads((ROOT / "training/text_sr/training_exclusions.json").read_text("utf-8"))
        assert json.loads((payload / "training_exclusions.json").read_text("utf-8")) == expected_ex
        assert digest(encoded(expected_ex)) == fingerprints["exclusions_sha256"]
        saved = torch.load(payload / "last.pt", map_location="cpu", weights_only=True)
        best = torch.load(payload / "best.pt", map_location="cpu", weights_only=True)
        history = json.loads((payload / "history.json").read_text("utf-8"))
        assert saved["kind"] == "text_sr_finetune_resume_v1" and best["kind"] == "text_sr_G_inference_v1"
        assert saved["run_id"] == best["run_id"] == run_id
        assert saved["config"] == best["config"] == cfg and saved["fingerprints"] == fingerprints
        assert saved["history"] == history and saved["baseline"] == history[0]["metrics"]
        assert saved["step"] == bundle["step"] == final["saved_step"] == cfg["total_updates"] == 20000
        assert final["status"] == "completed" and final["error"] is None and final["run_id"] == run_id
        assert final["total_updates"] == 20000
        assert saved["pending_validation"] is bundle["pending_validation"] is final["pending_validation"] is False
        assert [row["step"] for row in history] == list(range(0, 20001, 1000))
        status = json.loads((payload / "session_status.json").read_text("utf-8"))
        assert status["reason"] == "completed" and status["error"] is None
        assert abs(status["elapsed_minutes"] - final["elapsed_minutes"]) <= 0.1
        initial_path = ROOT / "outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261123T030650Z_u0169957/payload/best.pt"
        initial = torch.load(initial_path, map_location="cpu", weights_only=True)
        assert digest(initial_path.read_bytes()) == fingerprints["g_sha256"]
        assert set(initial["model"]) == set(best["model"]) == set(saved["model"])
        changed, state_count = [], len(best["model"])
        for name, tensor in best["model"].items():
            assert tensor.shape == initial["model"][name].shape and tensor.dtype == torch.float32
            assert torch.isfinite(tensor).all()
            assert torch.equal(tensor, saved["model"][name]), "Best20k and last20k weights differ"
            if not torch.equal(tensor, initial["model"][name]):
                changed.append(name)
        optimizer = saved["optimizer"]
        assert len(optimizer["state"]) == state_count == 74
        for state in optimizer["state"].values():
            assert int(state["step"]) == saved["step"]
            for name in ("exp_avg", "exp_avg_sq"):
                assert torch.isfinite(state[name]).all() and state[name].dtype == torch.float32
        assert saved["grad_scaler"]["scale"] > 0
        assert saved["sample_cursor"] == (saved["step"] + saved["overflow_skips"]) * cfg["batch_size"]
        assert saved["rng_cpu"].dtype == torch.uint8 and saved["rng_cuda"] and saved["rng_python"]
        ids = json.loads((payload / "validation_ids.json").read_text("utf-8"))
        split = json.loads((ROOT / "data/splits/div2k_750_50_seed42.json").read_text("utf-8"))
        assert ids["div2k"] == split["val_ids"] and len(ids["hiertext"]) == len(set(ids["hiertext"])) == 512
        text_meta = ROOT / "outputs/datasets/hiertext_latin_x4" / fingerprints["hiertext_signature"] / "payload/hiertext_sr_x4/manifests/validation.jsonl"
        exclude_ids = set(expected_ex["exclude_sample_ids"]["validation"])
        val_records = [json.loads(line) for line in text_meta.read_text("utf-8").splitlines()]
        val_records = [r for r in val_records if r["sample_id"] not in exclude_ids]
        ordered = sorted(val_records, key=lambda r: digest(f"{cfg['seed']}:{r['sample_id']}".encode()))
        selected, seen = [], set()
        for row in ordered:
            if row["source_image_id"] not in seen:
                selected.append(row["sample_id"])
                seen.add(row["source_image_id"])
                if len(selected) == 512:
                    break
        assert selected == ids["hiertext"]
        expected_keys = {(g, sample_id) for g in ("LR_bicubic", "LR_degraded") for sample_id in ids["hiertext"]}
        expected_keys |= {("DIV2K_center_patch", image_id) for image_id in ids["div2k"]}
        first_records, last_records = {}, {}
        curve = []
        best_score, best_step = float("inf"), None
        fields = ("L1", "gradient_L1", "objective", "PSNR_RGB_float_patch")
        for item in history:
            step = item["step"]
            folder = payload / "validation" / f"u{step:07d}"
            summary = json.loads((folder / "summary.json").read_text("utf-8"))
            assert summary == item["metrics"]
            records = list(csv.DictReader(StringIO((folder / "per_sample.csv").read_text("utf-8"))))
            mapping = {(r["group"], r["sample_id"]): r for r in records}
            assert len(mapping) == len(records) == len(expected_keys) == 1074
            assert set(mapping) == expected_keys
            for row in records:
                for key in fields:
                    row[key] = float(row[key])
                    assert math.isfinite(row[key])
                assert abs(row["objective"] - row["L1"] - cfg["edge_weight"] * row["gradient_L1"]) < 1e-7
            for group in ("LR_bicubic", "LR_degraded", "DIV2K_center_patch"):
                rows = [r for r in records if r["group"] == group]
                assert len(rows) == summary[group]["count"]
                for key in fields:
                    assert abs(mean(r[key] for r in rows) - summary[group][key]) < 1e-10
            score = (summary["LR_bicubic"]["objective"] + summary["LR_degraded"]["objective"]) * 0.5
            assert abs(score - summary["text_score"]) < 1e-12
            eligible = summary["DIV2K_center_patch"]["objective"] <= saved["baseline"]["DIV2K_center_patch"]["objective"] * cfg["natural_guard_ratio"]
            assert eligible == item["eligible"]
            if eligible and score < best_score:
                best_score, best_step = score, step
            curve.append({"step": step, "text_score": score, "eligible": eligible,
                          **{group + "_PSNR": summary[group]["PSNR_RGB_float_patch"] for group in ("LR_bicubic", "LR_degraded", "DIV2K_center_patch")}})
            if step == 0:
                first_records = mapping
            if step == 20000:
                last_records = mapping
        assert best["step"] == saved["best_step"] == final["best_step"] == best_step == 20000
        assert abs(saved["best_score"] - best_score) < 1e-12 and best["metrics"] == history[-1]["metrics"]
        group_changes = {}
        for group in ("LR_bicubic", "LR_degraded", "DIV2K_center_patch"):
            before, after = history[0]["metrics"][group], history[-1]["metrics"][group]
            group_changes[group] = {"before": before, "after": after,
                "PSNR_gain_dB": after["PSNR_RGB_float_patch"] - before["PSNR_RGB_float_patch"],
                "objective_reduction_percent": (1 - after["objective"] / before["objective"]) * 100,
                "L1_reduction_percent": (1 - after["L1"] / before["L1"]) * 100,
                "gradient_L1_reduction_percent": (1 - after["gradient_L1"] / before["gradient_L1"]) * 100,
                "samples_objective_improved": sum(last_records[key]["objective"] < first_records[key]["objective"] for key in expected_keys if key[0] == group)}
        analysis = session / "analysis"
        analysis.mkdir()
        preview_files = sorted((payload / "validation/u0000000").glob("*.png"))
        sheet = Image.new("RGB", (512, 156 * len(preview_files)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, before_path in enumerate(preview_files):
            with Image.open(before_path) as source_before, Image.open(payload / "validation/u0020000" / before_path.name) as source_after:
                before_image, after_image = source_before.convert("RGB"), source_after.convert("RGB")
                assert before_image.size == after_image.size == (384, 128)
                assert before_image.crop((0, 0, 128, 128)).tobytes() == after_image.crop((0, 0, 128, 128)).tobytes()
                assert before_image.crop((256, 0, 384, 128)).tobytes() == after_image.crop((256, 0, 384, 128)).tobytes()
                draw.text((3, index * 156 + 3), before_path.stem, fill="black")
                images = [before_image.crop((0, 0, 128, 128)), before_image.crop((128, 0, 256, 128)),
                          after_image.crop((128, 0, 256, 128)), before_image.crop((256, 0, 384, 128))]
                for column, image in enumerate(images):
                    sheet.paste(image, (column * 128, index * 156 + 25))
        sheet.resize((1024, sheet.height * 2), Image.Resampling.NEAREST).save(analysis / "before_after.png")
        save_json(analysis / "curve.json", curve)
        report.update(status="pass", checkpoint_step=saved["step"], best_step=best_step,
            pending_validation=False, file_crc_and_manifest_hashes_verified=len(actual_files),
            validation_milestones=len(history), csv_records_recomputed=len(history) * 1074,
            model_tensors_verified=state_count, tensors_changed_from_G145k=len(changed),
            optimizer_states_verified=len(optimizer["state"]), sample_cursor=saved["sample_cursor"],
            amp_overflow_skips=saved["overflow_skips"] , grad_scaler=saved["grad_scaler"],
            best_sha256=digest((payload / "best.pt").read_bytes()), last_sha256=bundle["last_sha256"],
            source_code_matches_delivery=True, inputs_and_exclusions_match_delivery=True,
            elapsed_minutes=final["elapsed_minutes"], environment=json.loads((payload / "environment.json").read_text("utf-8")),
            text_score_before=history[0]["metrics"]["text_score"], text_score_after=best_score,
            text_score_reduction_percent=(1 - best_score / history[0]["metrics"]["text_score"]) * 100,
            group_changes=group_changes,
            preview_comparison=(analysis / "before_after.png").relative_to(ROOT).as_posix(),
            limits=["No model inference, training or benchmark was executed during intake.",
                    "Scores are fixed512textpairs with2LRvariants and50DIV2Kcenterpatches, not full-image official metrics.",
                    "No OCR/content correctness metric, SSIM/LPIPS or final held-out test evaluation supplied.",
                    "Only the6paired previews saved by training are available for visual comparison; no original user book-cover inference."])
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        save_json(session / "intake.json", report)
        raise
    save_json(session / "intake.json", report)
    print(json.dumps({"status": report["status"], "session": session.relative_to(ROOT).as_posix(),
                      "best_step": best_step, "elapsed_minutes": final["elapsed_minutes"],
                      "text_score_reduction_percent": report["text_score_reduction_percent"],
                      "group_changes": group_changes}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    main(args.archive, args.summary)
