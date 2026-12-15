"""Kaggle-only fixed-recipe fidelity adaptation of the existing SRGAN generator.

No work runs on import. BasicSR architecture is shipped separately and unchanged.
"""
from collections import OrderedDict
from contextlib import redirect_stdout, redirect_stderr
import csv
import hashlib
from io import BytesIO
from itertools import count
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import shutil
import time
import traceback
import uuid
from zipfile import ZipFile, ZIP_STORED, BadZipFile

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".part")
    with temp.open("wb") as f:
        f.write(data)
    os.replace(temp, path)


def save_pt(path, value):
    buffer = BytesIO()
    torch.save(value, buffer)
    atomic(path, buffer.getvalue())


class Bundle:
    """Read only known members in an attached directory or ZIP; never extract code."""
    def __init__(self, path, prefix="", file_map=None, metadata=None):
        self.path, self.prefix = str(path), prefix
        self.file_map, self.metadata = file_map or {}, metadata or {}
        self._handle, self._pid = None, None

    def read(self, name):
        p = PurePosixPath(name)
        if p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name:
            raise ValueError("Unsafe member: " + name)
        if name in self.metadata:
            return self.metadata[name]
        if self.file_map:
            mapped = self.file_map[name]
            relative = PurePosixPath(mapped)
            if relative.is_absolute() or ".." in relative.parts or "\\" in mapped or ":" in mapped:
                raise ValueError("Unsafe mapped file")
            return (Path(self.path) / mapped).read_bytes()
        if Path(self.path).is_dir():
            return (Path(self.path) / self.prefix / name).read_bytes()
        if self._handle is None or self._pid != os.getpid():
            self._handle = ZipFile(self.path)
            self._pid = os.getpid()
        return self._handle.read(self.prefix + name)

    def info(self):
        return {"path": self.path, "prefix": self.prefix,
                "mapped_files": len(self.file_map),
                "metadata_origin": "notebook_pinned_reference" if self.file_map else "attached_input"}

    def __getstate__(self):
        return {"path": self.path, "prefix": self.prefix,
                "file_map": self.file_map, "metadata": self.metadata, "_handle": None, "_pid": None}


def discover(input_root, override=None, div_reference=None):
    candidates = {"hiertext": [], "div2k": [], "pretrain": [], "resume": []}
    markers = {"preparation_summary.json": "hiertext", "input_manifest.json": "div2k",
               "text_sr_pretrain_manifest.json": "pretrain", "bundle_manifest.json": "resume"}
    plain_div2k = {}
    for folder, _, files in os.walk(input_root):
        for name in files:
            path = Path(folder) / name
            if div_reference and len(name) in (8, 10) and name.lower().endswith(".png"):
                stem = path.stem
                ancestors = [parent for parent in path.parents if parent != Path(input_root) and Path(input_root) in parent.parents]
                roots = [parent for parent in ancestors if parent.name == "DIV2K_train_HR"] if len(stem) == 4 and stem.isdigit() else []
                canonical = f"DIV2K_train_HR/{stem}.png" if roots else None
                if len(stem) == 6 and stem[:4].isdigit() and stem.endswith("x4"):
                    roots = [parent for parent in ancestors if parent.name in ("DIV2K_train_LR_bicubic", "DIV2K_train_LR_bicubic_X4")]
                    canonical = f"DIV2K_train_LR_bicubic/X4/{stem}.png" if roots else None
                if canonical:
                    root = roots[-1].parent  # Outermost repeated folder: .../HR/HR or .../LR_X4/LR/X4.
                    entries = plain_div2k.setdefault(str(root), {})
                    if canonical in entries:
                        raise ValueError(f"Trùng ảnh DIV2K {canonical} tại {root}; chọn một bản dữ liệu.")
                    entries[canonical] = path.relative_to(root).as_posix()
            if name in markers:
                root = path.parent.parent if name == "preparation_summary.json" else path.parent
                candidate = Bundle(root)
                try:
                    data = json.loads(candidate.read("metadata/preparation_summary.json" if name == "preparation_summary.json" else name))
                    valid = (data.get("signature") is not None if name == "preparation_summary.json" else
                             data.get("kind") == {"input_manifest.json": "lesson24_div2k_data_only_v1",
                                                  "text_sr_pretrain_manifest.json": "text_sr_pretrain_input_v1",
                                                  "bundle_manifest.json": "text_sr_finetune_output_v1"}[name])
                    if valid:
                        candidates[markers[name]].append(candidate)
                except (OSError, ValueError, KeyError):
                    pass
            if name.lower().endswith(".zip"):
                try:
                    with ZipFile(path) as z:
                        names = set(z.namelist())
                        for marker, kind in markers.items():
                            matches = [n for n in names if n == marker or n.endswith("/" + marker)]
                            for member in matches:
                                data = json.loads(z.read(member))
                                if kind == "hiertext" and data.get("signature"):
                                    prefix = member.removesuffix("metadata/preparation_summary.json")
                                elif data.get("kind") == {"div2k": "lesson24_div2k_data_only_v1",
                                                          "pretrain": "text_sr_pretrain_input_v1",
                                                          "resume": "text_sr_finetune_output_v1"}.get(kind):
                                    prefix = member.removesuffix(marker)
                                else:
                                    continue
                                candidates[kind].append(Bundle(path, prefix))
                except (BadZipFile, OSError, ValueError):
                    pass
    if div_reference:
        known_dirs = {str(Path(b.path).resolve()) for b in candidates["div2k"] if Path(b.path).is_dir()}
        expected = {record["path"] for record in div_reference["inventory"]}
        for root, entries in plain_div2k.items():
            if str(Path(root).resolve()) in known_dirs:
                continue
            if expected.issubset(entries):
                # Metadata comes from the notebook's previously verified catalog, not this public Kaggle dataset.
                # Every image is checked against its pinned SHA256 on first decode, before entering training/cache.
                meta = {"kind": "lesson24_div2k_data_only_v1", "catalog_sha256": div_reference["catalog_sha256"],
                        "inventory": div_reference["inventory"], "reference_origin": "notebook_pinned_catalog"}
                candidates["div2k"].append(Bundle(root, file_map={name: entries[name] for name in expected}, metadata={
                    "input_manifest.json": json_bytes(meta),
                    "data/splits/div2k_750_50_seed42.json": div_reference["split_bytes"]}))
    result = {}
    for kind, options in candidates.items():
        options = list({(b.path, b.prefix): b for b in options}.values())
        requested = (override or {}).get(kind)
        if requested:
            matches = [b for b in options if b.path == str(Path(requested))]
            if len(matches) != 1:
                raise ValueError(f"Input {kind} không tìm được marker hợp lệ tại {requested}.")
            result[kind] = matches[0]
        else:
            marker = {"hiertext": "metadata/preparation_summary.json", "div2k": "input_manifest.json",
                      "pretrain": "text_sr_pretrain_manifest.json", "resume": "bundle_manifest.json"}[kind]
            unique = {}
            # A saved Kaggle Output may contain both the unpacked files and the same exported ZIP.
            for candidate in sorted(options, key=lambda b: not Path(b.path).is_dir()):
                unique.setdefault(digest(candidate.read(marker)), candidate)
            options = list(unique.values())
            if len(options) == 1:
                result[kind] = options[0]
            elif len(options) > 1:
                if kind == "resume":
                    result[kind] = options
                else:
                    raise ValueError(f"Có nhiều Input {kind}; đặt INPUT_PATHS['{kind}'] rõ ràng: {[b.path for b in options]}")
    for required in ("hiertext", "div2k", "pretrain"):
        if required not in result:
            raise ValueError(f"Thiếu Input {required}. Cần Output HierText, DIV2K HR/LR×4 đủ800cặp và gói SRGAN145k mới.")
    return result


def prepare_inputs(bundles, exclusions, accepted, split_bytes, expected_div_catalog):
    text, natural, pretrain = (bundles[k] for k in ("hiertext", "div2k", "pretrain"))
    config = json.loads(text.read("metadata/config.json"))
    summary = json.loads(text.read("metadata/preparation_summary.json"))
    if config["signature"] != accepted["signature"] or summary["status"] != "complete":
        raise ValueError("HierText không đúng Output đã kiểm.")
    identity = {k: config[k] for k in ("recipe", "sources", "processor_sha256")}
    if digest(json.dumps(identity, sort_keys=True).encode()) != accepted["signature"]:
        raise ValueError("HierText signature không hợp lệ.")
    if exclusions["signature"] != config["signature"]:
        raise ValueError("Danh sách loại trùng không thuộc bộ dữ liệu này.")
    rows = {}
    for split in ("train", "validation"):
        data = text.read(f"manifests/{split}.jsonl")
        if digest(data) != summary["splits"][split]["manifest_sha256"]:
            raise ValueError("HierText manifest đã thay đổi.")
        excluded = set(exclusions["exclude_sample_ids"][split])
        original = [json.loads(line) for line in data.splitlines()]
        if not excluded.issubset({r["sample_id"] for r in original}):
            raise ValueError("Không tìm được sample cần loại trong manifest.")
        rows[split] = [r for r in original if r["sample_id"] not in excluded]
        if len(rows[split]) != accepted["effective_counts"][split]:
            raise ValueError("HierText sốcặp sau lọc không khớp.")
    div_meta = json.loads(natural.read("input_manifest.json"))
    div_split_bytes = natural.read("data/splits/div2k_750_50_seed42.json")
    if digest(div_split_bytes) != digest(split_bytes) or div_meta["catalog_sha256"] != expected_div_catalog:
        raise ValueError("DIV2K phải là bộ Input24 với split750/50 đã chốt.")
    inventory = {r["path"]: r for r in div_meta["inventory"]}
    if len(inventory) != 1600:
        raise ValueError("DIV2K inventory không đủ800cặp.")
    split = json.loads(split_bytes)
    pre_meta = json.loads(pretrain.read("text_sr_pretrain_manifest.json"))
    checkpoint = pretrain.read("srgan145k.pt")
    if digest(checkpoint) != pre_meta["source_checkpoint_sha256"] or digest(checkpoint) != accepted["g_sha256"]:
        raise ValueError("G không đúng SRGAN145k đã kiểm.")
    return rows, split, inventory, checkpoint, {
        "hiertext_signature": config["signature"], "g_sha256": digest(checkpoint),
        "div2k_split_sha256": digest(split_bytes),
        "div2k_inventory_sha256": digest(json_bytes(div_meta["inventory"])),
        "exclusions_sha256": digest(json_bytes(exclusions))}


class Pixels:
    """Natural images use lazy uint8 .npy cache; small text patches stay in ZIP."""
    def __init__(self, bundle, cache_root=None):
        self.bundle, self.cache_root = bundle, Path(cache_root) if cache_root else None
        self.memory = OrderedDict()

    def get(self, path, expected_sha=None, expected_size=None):
        key = (path, expected_sha)
        if key in self.memory:
            self.memory.move_to_end(key)
            return self.memory[key]
        cache = self.cache_root / (expected_sha + ".npy") if self.cache_root and expected_sha else None
        if cache and cache.exists():
            try:
                value = np.load(cache, mmap_mode="r", allow_pickle=False)
                if value.dtype != np.uint8 or value.ndim != 3 or value.shape[2] != 3:
                    raise ValueError("Invalid cached RGB array")
            except (OSError, ValueError, EOFError):
                value = None
        else:
            value = None
        if value is None:
            data = self.bundle.read(path)
            if expected_sha and digest(data) != expected_sha or expected_size is not None and len(data) != expected_size:
                raise ValueError("Ảnh không khớp manifest: " + path)
            with Image.open(BytesIO(data)) as image:
                if image.mode != "RGB":
                    raise ValueError("Expected RGB: " + path)
                value = np.asarray(image).copy()
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                if shutil.disk_usage(cache.parent).free > value.nbytes + 2 * 1024**3:
                    tmp = cache.with_name(cache.name + f".{os.getpid()}.part")
                    try:
                        with tmp.open("wb") as f:
                            np.save(f, value, allow_pickle=False)
                        os.replace(tmp, cache)
                        value = np.load(cache, mmap_mode="r", allow_pickle=False)
                    except OSError:
                        if tmp.exists():
                            tmp.unlink()
        self.memory[key] = value
        if len(self.memory) > (16 if self.cache_root else 128):
            self.memory.popitem(last=False)
        return value


def as_tensor(array):
    return torch.from_numpy(np.array(array.transpose(2, 0, 1), dtype=np.float32, order="C", copy=True)) / 255.0


def text_pair(store, row, variant):
    arrays = []
    for kind in (variant, "HR"):
        record = row["files"][kind]
        arrays.append(store.get(record["path"], record["sha256"], record["bytes"]))
    if arrays[0].shape != (32, 32, 3) or arrays[1].shape != (128, 128, 3):
        raise ValueError("HierText phải làLR32/HR128.")
    return arrays


def natural_pair(store, image_id, inventory, rng=None):
    arrays = []
    for path in (f"DIV2K_train_LR_bicubic/X4/{image_id}x4.png", f"DIV2K_train_HR/{image_id}.png"):
        record = inventory[path]
        arrays.append(store.get(path, record["sha256"], record["bytes"]))
    lr, hr = arrays
    if hr.shape[:2] != (lr.shape[0] * 4, lr.shape[1] * 4) or min(lr.shape[:2]) < 32:
        raise ValueError("DIV2K không khớp×4.")
    y = int(rng.integers(lr.shape[0] - 31)) if rng is not None else (lr.shape[0] - 32) // 2
    x = int(rng.integers(lr.shape[1] - 31)) if rng is not None else (lr.shape[1] - 32) // 2
    return lr[y:y+32, x:x+32], hr[y*4:y*4+128, x*4:x*4+128]


class MixedTrain(Dataset):
    def __init__(self, cfg, text_store, natural_store, rows, train_ids, inventory):
        self.cfg, self.text_store, self.natural_store = cfg, text_store, natural_store
        self.rows, self.ids, self.inventory = rows, train_ids, inventory

    def __len__(self):
        return self.cfg["total_updates"] * self.cfg["batch_size"]

    def __getitem__(self, index):
        rng = np.random.default_rng(np.random.SeedSequence([self.cfg["seed"], int(index)]))
        if index % self.cfg["batch_size"] < self.cfg["text_per_batch"]:
            row = self.rows[int(rng.integers(len(self.rows)))]
            variant = "LR_bicubic" if rng.integers(2) == 0 else "LR_degraded"
            lr, hr = text_pair(self.text_store, row, variant)
            # Text is kept upright; do not teach mirrored glyphs.
        else:
            image_id = self.ids[int(rng.integers(len(self.ids)))]
            lr, hr = natural_pair(self.natural_store, image_id, self.inventory, rng)
            if rng.integers(2):
                lr, hr = lr[:, ::-1], hr[:, ::-1]
            turns = int(rng.integers(4))
            lr, hr = np.rot90(lr, turns), np.rot90(hr, turns)
        return as_tensor(lr), as_tensor(hr)


def losses(prediction, target, edge_weight):
    # AMP only covers generator convolutions. Reductions and spatial differences are FP32.
    prediction, target = prediction.float(), target.float()
    pixel = (prediction - target).abs().mean(dim=(1, 2, 3))
    dx = ((prediction[:, :, :, 1:] - prediction[:, :, :, :-1]) -
          (target[:, :, :, 1:] - target[:, :, :, :-1])).abs().mean(dim=(1, 2, 3))
    dy = ((prediction[:, :, 1:, :] - prediction[:, :, :-1, :]) -
          (target[:, :, 1:, :] - target[:, :, :-1, :])).abs().mean(dim=(1, 2, 3))
    edge = (dx + dy) * 0.5
    return pixel + edge_weight * edge, pixel, edge


def val_rows(rows, count, seed):
    # At most one crop/source image, chosen without consulting model outputs or test data.
    ordered = sorted(rows, key=lambda r: digest(f"{seed}:{r['sample_id']}".encode()))
    selected, sources = [], set()
    for row in ordered:
        if row["source_image_id"] not in sources:
            sources.add(row["source_image_id"])
            selected.append(row)
            if len(selected) == count:
                break
    if len(selected) != count:
        raise ValueError("Không đủ ảnh nguồn cho validation cố định.")
    return selected


@torch.inference_mode()
def validate(model, cfg, text_store, natural_store, rows, val_ids, inventory, folder):
    folder.mkdir(parents=True, exist_ok=True)
    model.eval()
    records, pending = [], []

    def flush():
        if not pending:
            return
        low = torch.stack([as_tensor(v[2]) for v in pending]).cuda()
        high = torch.stack([as_tensor(v[3]) for v in pending]).cuda()
        # Match exported PNG range; raw training predictions remain unclamped.
        output = model(low).clamp(0, 1)
        total, pixel, edge = losses(output, high, cfg["edge_weight"])
        mse = (output - high).square().mean(dim=(1, 2, 3))
        for j, (group, sample_id, lr, hr) in enumerate(pending):
            records.append({"group": group, "sample_id": sample_id, "L1": float(pixel[j]),
                            "gradient_L1": float(edge[j]), "objective": float(total[j]),
                            "PSNR_RGB_float_patch": float(-10 * torch.log10(mse[j].clamp_min(1e-12)))})
            if sum(r["group"] == group for r in records) <= 2:
                sr = np.rint(output[j].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                sheet = Image.new("RGB", (384, 128))
                for col, image in enumerate((Image.fromarray(lr).resize((128, 128), Image.Resampling.NEAREST), Image.fromarray(sr), Image.fromarray(hr))):
                    sheet.paste(image, (col * 128, 0))
                sheet.save(folder / f"{group}_{sample_id}.png")
        pending.clear()

    for variant in ("LR_bicubic", "LR_degraded"):
        for row in rows:
            lr, hr = text_pair(text_store, row, variant)
            pending.append((variant, row["sample_id"], lr, hr))
            if len(pending) == cfg["batch_size"]:
                flush()
        flush()
    for image_id in val_ids:
        lr, hr = natural_pair(natural_store, image_id, inventory)
        pending.append(("DIV2K_center_patch", image_id, lr, hr))
        if len(pending) == cfg["batch_size"]:
            flush()
    flush()
    with (folder / "per_sample.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    means = {}
    for group in ("LR_bicubic", "LR_degraded", "DIV2K_center_patch"):
        members = [r for r in records if r["group"] == group]
        means[group] = {k: float(np.mean([r[k] for r in members])) for k in ("L1", "gradient_L1", "objective", "PSNR_RGB_float_patch")}
        means[group]["count"] = len(members)
    means["text_score"] = (means["LR_bicubic"]["objective"] + means["LR_degraded"]["objective"]) * 0.5
    atomic(folder / "summary.json", json_bytes(means))
    return means


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def inference_state(model, cfg, step, metrics, run_id):
    return {"kind": "text_sr_G_inference_v1", "model": cpu_state(model), "step": step,
            "config": cfg, "metrics": metrics, "run_id": run_id,
            "origin": "SRGAN145k generator fidelity-adapted; no adversarial updates in this run"}


def export_bundle(run_dir, output_root):
    # Read the last atomic commit; never export potentially half-updated in-memory parameters.
    checkpoint = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
    files = {p.relative_to(run_dir).as_posix(): {"sha256": digest(p.read_bytes()), "bytes": p.stat().st_size}
             for p in run_dir.rglob("*") if p.is_file() and not p.name.endswith(".part") and p.name != "bundle_manifest.json"}
    manifest = {"kind": "text_sr_finetune_output_v1", "run_id": checkpoint["run_id"],
                "step": checkpoint["step"], "pending_validation": checkpoint["pending_validation"],
                "last_sha256": files["last.pt"]["sha256"], "files": files}
    atomic(run_dir / "bundle_manifest.json", json_bytes(manifest))
    target = Path(output_root) / f"text_sr_{checkpoint['run_id']}_u{checkpoint['step']:07d}.zip"
    temp = target.with_suffix(".zip.part")
    with ZipFile(temp, "w", ZIP_STORED) as z:
        for path in run_dir.rglob("*"):
            if path.is_file() and not path.name.endswith(".part"):
                z.write(path, path.relative_to(run_dir).as_posix())
    os.replace(temp, target)
    return target, checkpoint


def restore_files(bundle, run_dir):
    manifest = json.loads(bundle.read("bundle_manifest.json"))
    for name, meta in manifest["files"].items():
        data = bundle.read(name)
        if digest(data) != meta["sha256"] or len(data) != meta["bytes"]:
            raise ValueError("Resume bundle hash mismatch: " + name)
        if PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts or "\\" in name or ":" in name:
            raise ValueError("Unsafe resume path")
        atomic(run_dir / name, data)


def run(cfg, controls, assets, input_paths=None):
    if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available():
        raise RuntimeError("Dùng notebook trênKaggle vớiGPU; không chạy training local/CPU.")
    torch.cuda.set_device(0)
    from text_sr_model import MSRResNet
    started = time.perf_counter()
    output_root = Path(controls["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    bundles = discover("/kaggle/input", input_paths, {"inventory": assets["div_inventory"],
                        "split_bytes": assets["split_bytes"], "catalog_sha256": assets["div_catalog"]})
    rows, split, inventory, initial_bytes, fingerprints = prepare_inputs(
        bundles, assets["exclusions"], assets["accepted"], assets["split_bytes"], assets["div_catalog"])
    cfg = {**cfg, "implementation_sha256": {name: digest(Path(__file__).with_name(name).read_bytes())
                                          for name in ("text_sr_runtime.py", "text_sr_model.py")}}
    run_id = digest(json_bytes({"config": cfg, "inputs": fingerprints}))[:24]
    run_dir = output_root / ("run_" + run_id)
    resume = controls.get("resume_from")
    if resume is not None:
        if (run_dir / "last.pt").exists():
            pass
        else:
            candidate = bundles.get("resume")
            if isinstance(candidate, list):
                if resume == "auto":
                    raise ValueError("Có nhiều Output fine-tune; đặt INPUT_PATHS['resume'] đúng gói mới nhất.")
            if candidate is None:
                raise ValueError("Không có Output fine-tune đểresume. Phiên đầu đặt RESUME_FROM=None.")
            if not isinstance(candidate, Bundle):
                raise ValueError("Chọn rõ Input resume.")
            restore_files(candidate, run_dir)
    elif (run_dir / "last.pt").exists():
        raise ValueError("Lượt này đã cólast.pt; đặtRESUME_FROM='auto' để tiếp tục, không resetG.")
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in ("text_sr_runtime.py", "text_sr_model.py", "LICENSE.BasicSR.txt"):
        atomic(run_dir / "source" / name, Path(__file__).with_name(name).read_bytes())
    atomic(run_dir / "config.json", json_bytes(cfg))
    atomic(run_dir / "inputs.json", json_bytes({"fingerprints": fingerprints, "mounted": {k: b.info() for k, b in bundles.items() if isinstance(b, Bundle)}}))
    atomic(run_dir / "training_exclusions.json", json_bytes(assets["exclusions"]))
    atomic(run_dir / "validation_ids.json", json_bytes({"hiertext": [r["sample_id"] for r in val_rows(rows["validation"], cfg["validation_text_pairs"], cfg["seed"])],
                                                       "div2k": split["val_ids"], "note": "512textpairs, bothLRvariants;50natural centerpatches. Not full-image official evaluation."}))
    env = {"torch": torch.__version__, "numpy": np.__version__, "pillow": Image.__version__,
           "gpu": torch.cuda.get_device_name(0), "precision": cfg["precision"], "cuda": torch.version.cuda,
           "validation_precision": "IEEE_FP32"}
    atomic(run_dir / "environment.json", json_bytes(env))
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    torch.backends.cudnn.benchmark = True  # Fixed LR32/HR128 batches on T4.
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    model = MSRResNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=16, upscale=4).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], betas=(0.9, 0.99))
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    step, pending_validation, history, baseline = 0, True, [], None
    sample_cursor, overflow_skips = 0, 0
    best_score, best_step = float("inf"), 0
    if resume is not None:
        saved = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
        if saved["run_id"] != run_id or saved["config"] != cfg or saved["fingerprints"] != fingerprints or saved["kind"] != "text_sr_finetune_resume_v1":
            raise ValueError("Resume khác recipe/code/nguồn dữ liệu; không trộn lượt.")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["grad_scaler"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value) and key != "step":
                    state[key] = value.cuda()
        step, pending_validation = saved["step"], saved["pending_validation"]
        sample_cursor, overflow_skips = saved["sample_cursor"], saved["overflow_skips"]
        history, baseline = saved["history"], saved["baseline"]
        best_score, best_step = saved["best_score"], saved["best_step"]
        torch.set_rng_state(saved["rng_cpu"])
        torch.cuda.set_rng_state_all(saved["rng_cuda"])
        random.setstate(saved["rng_python"])
    else:
        initial = torch.load(BytesIO(initial_bytes), map_location="cpu", weights_only=True)
        if initial["kind"] != "lesson25_G_inference" or initial["step"] != 145000:
            raise ValueError("Expected sourceG145k.")
        model.load_state_dict(initial["model"], strict=True)
    del initial_bytes
    text_store = Pixels(bundles["hiertext"])
    natural_store = Pixels(bundles["div2k"], "/tmp/text_sr_natural_cache/" + fingerprints["div2k_inventory_sha256"])
    chosen = val_rows(rows["validation"], cfg["validation_text_pairs"], cfg["seed"])

    def commit():
        save_pt(run_dir / "last.pt", {"kind": "text_sr_finetune_resume_v1", "run_id": run_id, "config": cfg,
                "fingerprints": fingerprints, "model": cpu_state(model), "optimizer": optimizer.state_dict(),
                "step": step, "sample_cursor": sample_cursor, "pending_validation": pending_validation,
                "grad_scaler": scaler.state_dict(), "overflow_skips": overflow_skips,
                "history": history, "baseline": baseline, "best_score": best_score, "best_step": best_step,
                "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all(), "rng_python": random.getstate()})

    def evaluate_pending():
        nonlocal baseline, best_score, best_step, pending_validation
        values = validate(model, cfg, text_store, natural_store, chosen, split["val_ids"], inventory, run_dir / "validation" / f"u{step:07d}")
        if baseline is None:
            baseline = values
        eligible = values["DIV2K_center_patch"]["objective"] <= baseline["DIV2K_center_patch"]["objective"] * cfg["natural_guard_ratio"]
        if eligible and values["text_score"] < best_score:
            best_score, best_step = values["text_score"], step
            save_pt(run_dir / "best.pt", inference_state(model, cfg, step, values, run_id))
        history.append({"step": step, "eligible": eligible, "metrics": values})
        atomic(run_dir / "history.json", json_bytes(history))
        pending_validation = False
        commit()

    error, reason = None, "completed"
    log_path = run_dir / "training.log"
    with log_path.open("a", encoding="utf-8", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            if not (run_dir / "last.pt").exists():
                commit()
            if pending_validation:
                evaluate_pending()
            dataset = MixedTrain(cfg, text_store, natural_store, rows["train"], split["train_ids"], inventory)
            generator = torch.Generator().manual_seed(cfg["seed"])
            loader = DataLoader(dataset, batch_size=cfg["batch_size"], sampler=count(sample_cursor),
                                num_workers=controls["workers"], pin_memory=True, generator=generator,
                                **({"prefetch_factor": 2, "persistent_workers": True} if controls["workers"] else {}))
            model.train()
            consecutive_overflows = 0
            for low, high in loader:
                if step >= cfg["total_updates"]:
                    break
                if time.perf_counter() - started > controls["session_hours"] * 3600:
                    reason = "session_time_limit"
                    break
                lr = cfg["minimum_lr"] + (cfg["learning_rate"] - cfg["minimum_lr"]) * (1 + math.cos(math.pi * step / cfg["total_updates"])) * 0.5
                for group in optimizer.param_groups:
                    group["lr"] = lr
                low, high = low.cuda(non_blocking=True), high.cuda(non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    prediction = model(low)
                objective, pixel, edge = losses(prediction, high, cfg["edge_weight"])
                loss = objective.mean()
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Non-finite training loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"], error_if_nonfinite=False)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                sample_cursor += cfg["batch_size"]
                if scaler.get_scale() < old_scale:
                    overflow_skips += 1
                    consecutive_overflows += 1
                    print(json.dumps({"amp_overflow_skip": overflow_skips, "scale": scaler.get_scale()}), flush=True)
                    if consecutive_overflows >= 8:
                        raise FloatingPointError("AMP overflow8batch liên tiếp; giữlast đãcommit và gửilog.")
                    continue  # This was not an optimizer update; preserve the separate data cursor.
                consecutive_overflows = 0
                step += 1
                pending_validation = step % cfg["validate_every"] == 0 or step == cfg["total_updates"]
                if step % 100 == 0:
                    print(json.dumps({"step": step, "L1": float(pixel.mean()), "gradient_L1": float(edge.mean()), "loss": float(loss), "lr": lr}), flush=True)
                if step % cfg["save_every"] == 0 or pending_validation:
                    commit()
                if pending_validation:
                    evaluate_pending()
                    model.train()
            if not pending_validation:
                commit()
        except KeyboardInterrupt:
            reason = "interrupted_last_commit_preserved"
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
            reason = "failed_last_commit_preserved"
            traceback.print_exc()
        finally:
            # A failed or interrupted update may have partly modified RAM. Never commit it here.
            pass
    atomic(run_dir / "session_status.json", json_bytes({"reason": reason, "error": error, "elapsed_minutes": round((time.perf_counter() - started) / 60, 2)}))
    if not (run_dir / "last.pt").exists():
        raise RuntimeError(error or "Không có checkpoint đã commit.")
    archive, saved = export_bundle(run_dir, output_root)
    result = {"status": reason, "error": error, "run_id": run_id, "saved_step": saved["step"],
              "total_updates": cfg["total_updates"], "best_step": saved["best_step"],
              "pending_validation": saved["pending_validation"], "output_zip": str(archive),
              "log": str(log_path), "elapsed_minutes": round((time.perf_counter() - started) / 60, 2),
              "note": "Validation uses fixed text and natural patches; no test evaluation or automatic web replacement."}
    atomic(output_root / "final_summary.json", json_bytes(result))
    return result
