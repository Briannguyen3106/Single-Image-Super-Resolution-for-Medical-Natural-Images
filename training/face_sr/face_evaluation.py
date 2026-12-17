"""Resumable complete validation; independent geometry metric, fixed cases and PNG gallery."""

import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from .face_data import face_pair, image, save, read, validation_cases
from .face_models import cpu_quality, heatmap_points, point_errors, tiled

METRICS = [
    "PSNR_dB",
    "SSIM",
    "LPIPS",
    "face_nme",
    "eyes_nme",
    "nose_nme",
    "mouth_nme",
    "hr_point_coverage",
    "sr_point_failure_rate",
]


def model_digest(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def means(rows, names):
    out = {}
    for name in names:
        values = [r[name] for r in rows if r.get(name) is not None]
        if not values:
            raise RuntimeError("Không có giá trị hợp lệ cho metric " + name)
        out[name] = float(np.mean(values, dtype=np.float64))
        if not np.isfinite(out[name]):
            raise RuntimeError("Metric không hữu hạn: " + name)
    return out


def table(path, rows):
    fields = sorted(set().union(*(r.keys() for r in rows)))
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def checked_chunk(path, signature):
    if not path.exists():
        return None
    saved = read(path)
    if saved["signature"] != signature:
        raise ValueError("Validation chunk signature changed: " + str(path))
    return saved["rows"]


def preview(path, low, base, current, hr, label):
    width = hr.shape[-1]
    canvas = Image.new("RGB", (width * 4, width + 38), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (title, t) in enumerate(
        [("LR", low), ("G145k", base), ("candidate", current), ("HR", hr)]
    ):
        array = np.rint(
            t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255
        ).astype(np.uint8)
        im = Image.fromarray(array).resize((width, width), Image.Resampling.NEAREST)
        canvas.paste(im, (i * width, 18))
        draw.text((i * width + 2, 2), title, fill="black")
    draw.text((2, width + 22), label, fill="black")
    canvas.save(path)


@torch.inference_mode()
def evaluate(
    model, baseline, inputs, evaluator, lpips, root, tag, config, progress, final=False
):
    root = Path(root)
    folder = root / tag
    folder.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(
        (model_digest(model) + config["run_id"] + str(final)).encode()
    ).hexdigest()
    if (folder / "complete.json").exists():
        saved = read(folder / "complete.json")
        if saved["signature"] != signature:
            raise ValueError("Checkpoint differs from completed evaluation.")
        return saved
    device = next(model.parameters()).device
    evaluator.to(device).eval()
    lpips.to(device).eval()
    model.eval()
    baseline.eval()
    cases = validation_cases(
        65000 if final else 60000, 70000 if final else 65000, config["lr_sizes"]
    )
    refs = root / "reference98" / ("test" if final else "validation")
    refs.mkdir(parents=True, exist_ok=True)
    gallery = folder / "previews"
    gallery.mkdir(exist_ok=True)
    allrows = []
    batch = config["evaluation_batch"]
    chunk_size = 128
    for start in range(0, len(cases), chunk_size):
        path = folder / "face_chunks" / f"{start:05d}.json"
        path.parent.mkdir(exist_ok=True)
        existing = checked_chunk(path, signature)
        if existing is not None:
            allrows.extend(existing)
            continue
        rows = []
        chunk = cases[start : start + chunk_size]
        target_path = refs / f"{start:05d}.npz"
        targets = np.load(target_path) if target_path.exists() else None
        reference_xy = []
        reference_scores = []
        j = 0
        while j < len(chunk):
            group = [chunk[j]]
            while (
                len(group) < batch
                and j + len(group) < len(chunk)
                and chunk[j + len(group)]["size"] == group[0]["size"]
            ):
                group.append(chunk[j + len(group)])
            pairs = [face_pair(inputs["faces"][r["id"]], r["size"]) for r in group]
            low = torch.stack([p[0] for p in pairs]).to(device)
            high = torch.stack([p[1] for p in pairs]).to(device)
            sr = model(low).float().clamp(0, 1)
            if not torch.isfinite(sr).all():
                raise RuntimeError("SR không hữu hạn trong validation.")
            if targets is None:
                hrxy, hrs = heatmap_points(evaluator(high))
                reference_xy.extend(hrxy.cpu().numpy())
                reference_scores.extend(hrs.cpu().numpy())
            else:
                hrxy = torch.from_numpy(targets["xy"][j : j + len(group)]).to(device)
                hrs = torch.from_numpy(targets["scores"][j : j + len(group)]).to(device)
            srxy, srs = heatmap_points(evaluator(sr))
            geometry = point_errors(
                hrxy, hrs, srxy, srs, threshold=config["landmark_peak"]
            )
            distances = lpips(high * 2 - 1, sr * 2 - 1).reshape(-1).cpu().tolist()
            for i, record in enumerate(group):
                h = high[i].permute(1, 2, 0).cpu().numpy()
                s = sr[i].permute(1, 2, 0).cpu().numpy()
                rows.append(
                    {
                        "id": record["id"],
                        "lr_size": record["size"],
                        **cpu_quality(h, s),
                        "LPIPS": float(distances[i]),
                        **geometry[i],
                    }
                )
                # Fixed IDs chosen without inspecting outputs:20 previews per size.
                if (record["id"] - (65000 if final else 60000)) // len(
                    config["lr_sizes"]
                ) < 20:
                    base = baseline(low[i : i + 1])[0].float().clamp(0, 1)
                    preview(
                        gallery / f"{record['id']:05d}_lr{record['size']}.png",
                        low[i],
                        base,
                        sr[i],
                        high[i],
                        f"ID {record['id']:05d}, LR {record['size']}",
                    )
            j += len(group)
        if targets is None:
            temporary = target_path.with_suffix(".tmp.npz")
            np.savez_compressed(
                temporary, xy=np.stack(reference_xy), scores=np.stack(reference_scores)
            )
            temporary.replace(target_path)
        else:
            targets.close()
        save(path, {"signature": signature, "rows": rows})
        allrows.extend(rows)
        progress(
            stage="face_evaluation", tag=tag, completed=len(allrows), total=len(cases)
        )
    assert len(allrows) == 5000 and len({r["id"] for r in allrows}) == 5000
    natural_ids = (
        [f"{i:04d}" for i in range(801, 901)] if final else inputs["split"]["val_ids"]
    )
    natural_rows = []
    for identifier in natural_ids:
        path = folder / "natural_rows" / f"{identifier}.json"
        path.parent.mkdir(exist_ok=True)
        old = checked_chunk(path, signature)
        if old is not None:
            natural_rows.extend(old)
            continue
        partition = "valid" if final else "train"
        lrpath = inputs["div2k"] / f"DIV2K_{partition}_LR_bicubic/X4/{identifier}x4.png"
        hrpath = inputs["div2k"] / f"DIV2K_{partition}_HR/{identifier}.png"
        low = np.array(image(lrpath))
        h, w = low.shape[:2]
        high = (
            np.asarray(image(hrpath).crop((0, 0, w * 4, h * 4)), dtype=np.float32) / 255
        )
        sr = tiled(model, low, device)
        values = cpu_quality(high, sr)
        ht = torch.from_numpy(high.transpose(2, 0, 1).copy()).unsqueeze(0) * 2 - 1
        st = torch.from_numpy(sr.transpose(2, 0, 1).copy()).unsqueeze(0) * 2 - 1
        try:
            value = float(lpips(ht.to(device), st.to(device)).item())
            metric_device = str(device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            lpips.cpu()
            value = float(lpips(ht, st).item())
            metric_device = "cpu"
            lpips.to(device)
        row = {
            "id": identifier,
            **values,
            "LPIPS": value,
            "lpips_device": metric_device,
        }
        save(path, {"signature": signature, "rows": [row]})
        natural_rows.append(row)
        progress(
            stage="natural_evaluation",
            tag=tag,
            completed=len(natural_rows),
            total=len(natural_ids),
        )
    assert len(natural_rows) == len(natural_ids)
    result = {
        "complete": True,
        "signature": signature,
        "coverage": {"faces": 5000, "natural": len(natural_ids)},
        "geometry_evaluable_faces": sum(r["face_nme"] is not None for r in allrows),
        "geometry_missing_hr_reference_faces": sum(
            r["face_nme"] is None for r in allrows
        ),
        "geometry_evaluable_by_part": {
            n: sum(r[n + "_nme"] is not None for r in allrows)
            for n in ["eyes", "nose", "mouth"]
        },
        "face": means(allrows, METRICS),
        "natural": means(natural_rows, ["PSNR_dB", "SSIM", "LPIPS"]),
        "face_by_lr_size": {
            str(size): {
                "n": 1250,
                **means([r for r in allrows if r["lr_size"] == size], METRICS),
            }
            for size in config["lr_sizes"]
        },
        "source_split": "FFHQ test65000..69999 +DIV2K official100"
        if final
        else "FFHQ validation60000..64999 +DIV2K internal50",
        "protocol": "RGBfloat clamp; full-map GaussianSSIM; LPIPS-Alex0.1; independent WFLW98 geometry; no SR alignment",
        "geometry_note": "Automatic HR reference from independent evaluator, not manually annotated accuracy or identity guarantee",
    }
    table(folder / "face_per_case.csv", allrows)
    table(folder / "natural_per_image.csv", natural_rows)
    images = sorted(p.name for p in gallery.glob("*.png"))
    (folder / "gallery.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Face comparison</title>'
        + "<p>LR | G145k | candidate | HR. Fixed preview IDs; all5000cases in CSV.</p>"
        + "".join(
            '<figure><img loading="lazy" src="previews/'
            + name
            + '"><figcaption>'
            + name
            + "</figcaption></figure>"
            for name in images
        ),
        encoding="utf-8",
    )
    save(folder / "complete.json", result)
    return result
