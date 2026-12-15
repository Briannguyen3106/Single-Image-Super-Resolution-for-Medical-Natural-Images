"""Acquire, QC, patient-split, and prepare IXI T1 NIfTI volumes into compact uint16 HDF5.

Usage:
  python -m training.mri_sr.prepare_ixi --data-root Super/data/IXI
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import tarfile
import urllib.request

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from PIL import Image

from .config import IXI_T1_EXPECTED_BYTES, IXI_T1_URL, MRIPrepareConfig, save_json

IXI_NAME_RE = re.compile(r"^(IXI\d+)-([A-Za-z0-9]+)-(\d+)-T1\.nii\.gz$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_ixi_tar(tar_path: Path, url: str = IXI_T1_URL) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    if tar_path.is_file() and tar_path.stat().st_size == IXI_T1_EXPECTED_BYTES:
        print(f"[download] Reusing complete {tar_path} ({tar_path.stat().st_size:,} bytes)", flush=True)
        return
    tmp = tar_path.with_suffix(".tar.part")
    existing = tmp.stat().st_size if tmp.is_file() else 0
    req = urllib.request.Request(url)
    if existing > 0:
        req.add_header("Range", f"bytes={existing}-")
        print(f"[download] Resuming {url} from {existing:,} bytes...", flush=True)
    else:
        print(f"[download] Fetching {url}...", flush=True)

    with urllib.request.urlopen(req, timeout=120) as resp:
        mode = "ab" if (existing > 0 and resp.status == 206) else "wb"
        downloaded = existing if mode == "ab" else 0
        last_mb = -1
        with tmp.open(mode) as out:
            while True:
                chunk = resp.read(4 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                mb = downloaded // (100 * 1024 * 1024)
                if mb != last_mb:
                    last_mb = mb
                    print(f"  downloaded {downloaded / (1024**3):.2f} GiB / {IXI_T1_EXPECTED_BYTES / (1024**3):.2f} GiB", flush=True)
    tmp.replace(tar_path)
    actual = tar_path.stat().st_size
    if actual != IXI_T1_EXPECTED_BYTES:
        raise RuntimeError(f"Expected {IXI_T1_EXPECTED_BYTES} bytes, got {actual}")


def safe_extract_tar(tar_path: Path, dest_dir: Path) -> list[str]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted = []
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            target = (dest_dir / member.name).resolve()
            if not str(target).startswith(str(dest_resolved) + "/") and target != dest_resolved:
                raise RuntimeError(f"Unsafe tar member path: {member.name}")
            if not target.is_file() or target.stat().st_size != member.size:
                tf.extract(member, dest_dir)
            extracted.append(member.name)
    return sorted(extracted)


def degrade_kspace_x4(hr: np.ndarray) -> np.ndarray:
    """2D central 1/4 x 1/4 k-space truncation -> (H//4, W//4) LR float32."""
    h, w = hr.shape
    kh, kw = h // 4, w // 4
    f = np.fft.fftshift(np.fft.fft2(hr.astype(np.float64)))
    cy, cx = h // 2, w // 2
    crop = f[cy - kh // 2 : cy + kh // 2, cx - kw // 2 : cx + kw // 2]
    lr = np.abs(np.fft.ifft2(np.fft.ifftshift(crop))) / 16.0
    return np.clip(lr, 0.0, 1.0).astype(np.float32)


def degrade_bicubic_x4(hr: np.ndarray) -> np.ndarray:
    """Pinned Pillow mode-F BICUBIC resize -> (H//4, W//4) LR float32."""
    h, w = hr.shape
    lr = np.asarray(
        Image.fromarray(hr.astype(np.float32), mode="F").resize((w // 4, h // 4), Image.Resampling.BICUBIC),
        dtype=np.float32,
    )
    return np.clip(lr, 0.0, 1.0).astype(np.float32)


def float_to_u16(arr: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(arr, 0.0, 1.0) * 65535.0).astype(np.uint16)


def parse_ixi_identity(path: Path) -> tuple[str, str]:
    m = IXI_NAME_RE.match(path.name)
    if m:
        return m.group(1), m.group(2)
    parts = path.name.split("-")
    subj = parts[0] if parts else path.stem
    site = parts[1] if len(parts) > 1 else "Unknown"
    return subj, site


def stratified_patient_split(
    records: list[dict],
    seed: int = 42,
    train_frac: float = 0.80,
    val_frac: float = 0.10,
) -> dict[str, list[dict]]:
    by_site: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_site[rec["site"]].append(rec)

    rng = random.Random(seed)
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for site in sorted(by_site):
        group = sorted(by_site[site], key=lambda r: r["subject_id"])
        rng.shuffle(group)
        n = len(group)
        n_train = int(math.floor(n * train_frac))
        n_val = int(math.floor(n * val_frac))
        if n >= 3:
            n_val = max(1, n_val)
            n_train = min(n_train, n - n_val - 1)
        splits["train"].extend(group[:n_train])
        splits["val"].extend(group[n_train : n_train + n_val])
        splits["test"].extend(group[n_train + n_val :])

    for k in splits:
        splits[k] = sorted(splits[k], key=lambda r: r["subject_id"])

    # Strict zero-leakage assertion
    sets = {k: {r["subject_id"] for r in v} for k, v in splits.items()}
    assert sets["train"].isdisjoint(sets["val"])
    assert sets["train"].isdisjoint(sets["test"])
    assert sets["val"].isdisjoint(sets["test"])
    return splits


def prepare_dataset(
    raw_dir: Path,
    prepared_dir: Path,
    cfg: MRIPrepareConfig,
    tar_path: Path | None = None,
    delete_tar: bool = False,
    limit_subjects: int | None = None,
) -> dict:
    raw_dir = Path(raw_dir)
    prepared_dir = Path(prepared_dir)
    prepared_dir.mkdir(parents=True, exist_ok=True)

    nifti_files = sorted(raw_dir.rglob("*.nii.gz"))
    if not nifti_files and tar_path is not None:
        download_ixi_tar(tar_path, cfg.source_url)
        tar_sha = sha256_file(tar_path)
        extracted = safe_extract_tar(tar_path, raw_dir)
        save_json(
            prepared_dir / "source_manifest.json",
            {
                "url": cfg.source_url,
                "tar_bytes": tar_path.stat().st_size,
                "tar_sha256": tar_sha,
                "extracted_count": len(extracted),
                "license": "CC BY-SA 3.0 (IXI Project)",
            },
        )
        if delete_tar and tar_path.is_file():
            tar_path.unlink()
            print(f"[cleanup] Removed archive {tar_path} after verified extraction.", flush=True)
        nifti_files = sorted(raw_dir.rglob("*.nii.gz"))

    if not nifti_files:
        raise FileNotFoundError(f"No .nii.gz volumes found under {raw_dir}")

    # Group by patient ID first (resolve duplicates deterministically)
    by_subject: dict[str, list[Path]] = defaultdict(list)
    for p in nifti_files:
        sid, _ = parse_ixi_identity(p)
        by_subject[sid].append(p)

    qc_valid: list[dict] = []
    quarantine: list[dict] = []

    subject_ids = sorted(by_subject)
    if limit_subjects is not None:
        subject_ids = subject_ids[:limit_subjects]

    print(f"[qc] Inspecting {len(subject_ids)} unique subjects from {len(nifti_files)} NIfTI files...", flush=True)
    for sid in subject_ids:
        candidates = sorted(by_subject[sid])
        chosen = candidates[0]
        _, site = parse_ixi_identity(chosen)
        try:
            img = nib.load(str(chosen))
            shape = img.shape
            if len(shape) == 4 and shape[3] == 1:
                pass
            elif len(shape) != 3:
                quarantine.append({"subject_id": sid, "file": chosen.name, "reason": f"unsupported_ndim_{len(shape)}_{shape}"})
                continue
            canon = nib.as_closest_canonical(img)
            zooms = tuple(float(z) for z in canon.header.get_zooms()[:3])
            vol = canon.get_fdata(dtype=np.float32)
            if vol.ndim == 4 and vol.shape[3] == 1:
                vol = vol[..., 0]
            if not np.isfinite(vol).all():
                quarantine.append({"subject_id": sid, "file": chosen.name, "reason": "nonfinite_values"})
                continue
            if float(np.std(vol)) <= 1e-8:
                quarantine.append({"subject_id": sid, "file": chosen.name, "reason": "zero_variance"})
                continue
            slice_axis = int(np.argmax(zooms))
            vol_s = np.moveaxis(vol, slice_axis, 0)  # (S, H, W)
            _, H, W = vol_s.shape
            H4, W4 = (H // cfg.scale) * cfg.scale, (W // cfg.scale) * cfg.scale
            if H4 < cfg.min_hr_size or W4 < cfg.min_hr_size:
                quarantine.append({"subject_id": sid, "file": chosen.name, "reason": f"small_inplane_{H4}x{W4}"})
                continue
            pos = vol_s[vol_s > 0]
            if pos.size == 0:
                quarantine.append({"subject_id": sid, "file": chosen.name, "reason": "no_positive_voxels"})
                continue
            p_low, p_high = [float(x) for x in np.percentile(pos, [cfg.percentile_low, cfg.percentile_high], method="linear")]
            if not (math.isfinite(p_low) and math.isfinite(p_high) and p_high > p_low):
                quarantine.append({"subject_id": sid, "file": chosen.name, "reason": f"bad_percentiles_{p_low}_{p_high}"})
                continue

            qc_valid.append(
                {
                    "subject_id": sid,
                    "site": site,
                    "file": str(chosen),
                    "file_name": chosen.name,
                    "duplicate_files": [p.name for p in candidates[1:]],
                    "orig_shape": [int(x) for x in shape],
                    "orig_axcodes": "".join(nib.aff2axcodes(img.affine)),
                    "canonical_axcodes": "".join(nib.aff2axcodes(canon.affine)),
                    "canonical_zooms": [round(z, 4) for z in zooms],
                    "slice_axis": slice_axis,
                    "inplane_hw": [H4, W4],
                    "p_low": p_low,
                    "p_high": p_high,
                }
            )
        except Exception as exc:
            quarantine.append({"subject_id": sid, "file": chosen.name, "reason": f"load_error: {exc}"})

    save_json(prepared_dir / "quarantine.json", quarantine)
    splits = stratified_patient_split(qc_valid, seed=cfg.split_seed, train_frac=cfg.train_frac, val_frac=cfg.val_frac)
    split_record = {
        "config": cfg.to_dict(),
        "counts": {k: len(v) for k, v in splits.items()},
        "site_counts": {
            k: {site: sum(1 for r in v if r["site"] == site) for site in sorted({r["site"] for r in qc_valid})}
            for k, v in splits.items()
        },
        "subjects": {k: [r["subject_id"] for r in v] for k, v in splits.items()},
    }
    save_json(prepared_dir / "split.json", split_record)

    h5_path = prepared_dir / "ixi_t1_x4.h5"
    tmp_h5 = prepared_dir / "ixi_t1_x4.h5.tmp"
    total_slices = 0
    eligible_slices = 0
    fg_fracs_all: list[float] = []
    preview_samples: dict[str, dict] = {}
    split_index: dict[str, list[tuple[str, int]]] = {"train": [], "val": [], "test": []}

    with h5py.File(tmp_h5, "w") as hf:
        hf.attrs["config_json"] = json.dumps(cfg.to_dict())
        hf.attrs["config_digest"] = cfg.digest()
        grp_subj = hf.create_group("subjects")

        for split_name in ("train", "val", "test"):
            for idx, rec in enumerate(splits[split_name]):
                sid = rec["subject_id"]
                img = nib.load(rec["file"])
                canon = nib.as_closest_canonical(img)
                vol = canon.get_fdata(dtype=np.float32)
                if vol.ndim == 4 and vol.shape[3] == 1:
                    vol = vol[..., 0]
                vol_s = np.moveaxis(vol, rec["slice_axis"], 0)
                H4, W4 = rec["inplane_hw"]
                vol_s = vol_s[:, :H4, :W4]
                vol_norm = np.clip((vol_s - rec["p_low"]) / (rec["p_high"] - rec["p_low"]), 0.0, 1.0).astype(np.float32)

                S = vol_norm.shape[0]
                total_slices += S
                hrs, lrs_k, lrs_b, rois, orig_idx, fg_list = [], [], [], [], [], []
                for s_i in range(S):
                    sl = vol_norm[s_i]
                    mask = sl > cfg.fg_threshold
                    fg_frac = float(mask.mean())
                    if fg_frac < cfg.min_fg_fraction:
                        continue
                    ys, xs = np.where(mask)
                    y0 = max(0, int(ys.min()) - cfg.roi_margin_px)
                    y1 = min(H4, int(ys.max()) + cfg.roi_margin_px + 1)
                    x0 = max(0, int(xs.min()) - cfg.roi_margin_px)
                    x1 = min(W4, int(xs.max()) + cfg.roi_margin_px + 1)
                    hrs.append(float_to_u16(sl))
                    lrs_k.append(float_to_u16(degrade_kspace_x4(sl)))
                    lrs_b.append(float_to_u16(degrade_bicubic_x4(sl)))
                    rois.append([y0, y1, x0, x1])
                    orig_idx.append(s_i)
                    fg_list.append(fg_frac)

                if not hrs:
                    quarantine.append({"subject_id": sid, "file": rec["file_name"], "reason": "zero_eligible_slices"})
                    continue

                eligible_slices += len(hrs)
                fg_fracs_all.extend(fg_list)
                sg = grp_subj.create_group(sid)
                sg.attrs["site"] = rec["site"]
                sg.attrs["split"] = split_name
                sg.attrs["inplane_hw"] = [H4, W4]
                sg.attrs["slice_axis"] = rec["slice_axis"]
                sg.attrs["p_low"] = rec["p_low"]
                sg.attrs["p_high"] = rec["p_high"]
                sg.create_dataset("hr", data=np.stack(hrs, axis=0), dtype=np.uint16, chunks=(1, H4, W4), compression="lzf")
                sg.create_dataset("lr_kspace", data=np.stack(lrs_k, axis=0), dtype=np.uint16, chunks=(1, H4 // 4, W4 // 4), compression="lzf")
                sg.create_dataset("lr_bicubic", data=np.stack(lrs_b, axis=0), dtype=np.uint16, chunks=(1, H4 // 4, W4 // 4), compression="lzf")
                sg.create_dataset("roi_boxes", data=np.asarray(rois, dtype=np.int32))
                sg.create_dataset("orig_indices", data=np.asarray(orig_idx, dtype=np.int32))
                sg.create_dataset("fg_fractions", data=np.asarray(fg_list, dtype=np.float32))

                for k in range(len(hrs)):
                    split_index[split_name].append((sid, k))

                if rec["site"] not in preview_samples:
                    mid = len(hrs) // 2
                    preview_samples[rec["site"]] = {
                        "subject_id": sid,
                        "site": rec["site"],
                        "hr": hrs[mid].astype(np.float32) / 65535.0,
                        "lr_kspace": lrs_k[mid].astype(np.float32) / 65535.0,
                        "lr_bicubic": lrs_b[mid].astype(np.float32) / 65535.0,
                        "roi": rois[mid],
                    }

                if (idx + 1) % 50 == 0:
                    print(f"  [prep:{split_name}] {idx + 1}/{len(splits[split_name])} subjects | total eligible slices: {eligible_slices}", flush=True)

        # Save split metadata into HDF5 for single-file self-containment
        grp_meta = hf.create_group("split_meta")
        for split_name, pairs in split_index.items():
            dt = h5py.string_dtype(encoding="utf-8")
            sids_arr = np.asarray([p[0] for p in pairs], dtype=object)
            k_arr = np.asarray([p[1] for p in pairs], dtype=np.int32)
            g = grp_meta.create_group(split_name)
            g.create_dataset("subject_ids", data=sids_arr, dtype=dt)
            g.create_dataset("slice_indices", data=k_arr, dtype=np.int32)

    tmp_h5.replace(h5_path)
    save_json(prepared_dir / "quarantine.json", quarantine)

    # Save QC preview figure across hospital sites
    if preview_samples:
        sites = sorted(preview_samples)
        fig, axes = plt.subplots(len(sites), 3, figsize=(10, 3.3 * len(sites)), dpi=140)
        if len(sites) == 1:
            axes = np.expand_dims(axes, axis=0)
        for row, site in enumerate(sites):
            item = preview_samples[site]
            y0, y1, x0, x1 = item["roi"]
            axes[row, 0].imshow(item["hr"].T, cmap="gray", origin="lower", vmin=0, vmax=1)
            axes[row, 0].plot([y0, y0, y1, y1, y0], [x0, x1, x1, x0, x0], color="lime", lw=1)
            axes[row, 0].set_title(f"{site}: {item['subject_id']} HR + ROI")
            axes[row, 1].imshow(item["lr_kspace"].T, cmap="gray", origin="lower", vmin=0, vmax=1)
            axes[row, 1].set_title("LR k-Space (1/4)")
            axes[row, 2].imshow(item["lr_bicubic"].T, cmap="gray", origin="lower", vmin=0, vmax=1)
            axes[row, 2].set_title("LR Bicubic (1/4)")
            for c in range(3):
                axes[row, c].axis("off")
        plt.tight_layout()
        plt.savefig(prepared_dir / "prepare_qc_previews.png")
        plt.close(fig)

    h5_sha = sha256_file(h5_path)
    audit = {
        "config": cfg.to_dict(),
        "config_digest": cfg.digest(),
        "h5_path": str(h5_path),
        "h5_bytes": h5_path.stat().st_size,
        "h5_gb": round(h5_path.stat().st_size / (1024**3), 3),
        "h5_sha256": h5_sha,
        "valid_subjects": len(qc_valid),
        "quarantined_count": len(quarantine),
        "split_subject_counts": split_record["counts"],
        "split_site_counts": split_record["site_counts"],
        "split_slice_counts": {k: len(v) for k, v in split_index.items()},
        "total_raw_slices": total_slices,
        "total_eligible_slices": eligible_slices,
        "mean_eligible_fg_fraction": round(float(np.mean(fg_fracs_all)), 4) if fg_fracs_all else 0.0,
    }
    save_json(prepared_dir / "prepare_audit.json", audit)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare IXI T1 dataset into compact uint16 HDF5.")
    parser.add_argument("--data-root", type=Path, default=Path("Super/data/IXI"))
    parser.add_argument("--keep-tar", action="store_true", help="Keep IXI-T1.tar after extraction")
    parser.add_argument("--limit-subjects", type=int, default=None, help="Optional limit for testing")
    args = parser.parse_args()

    cfg = MRIPrepareConfig()
    audit = prepare_dataset(
        raw_dir=args.data_root / "raw_nifti",
        prepared_dir=args.data_root / "prepared",
        cfg=cfg,
        tar_path=args.data_root / "IXI-T1.tar",
        delete_tar=not args.keep_tar,
        limit_subjects=args.limit_subjects,
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
