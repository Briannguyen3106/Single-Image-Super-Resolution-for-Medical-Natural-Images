"""Prepare native-HR128 / LR32 Latin printed-text pairs on Kaggle, no training.

Reads an attached official raw bundle when supplied; otherwise downloads official
archives into scratch. Iterates tar members without extracting whole source images.
Per-image state makes crop generation resumable; only a final summary is returned.
"""
from __future__ import annotations

import gzip
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path, PurePosixPath
import re
import tarfile
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from download_hiertext import download, save, sha256, PINNED_COMMIT

SPLITS = ("train", "validation", "test")


def annotation_items(path):
    """Stream the official object.annotations array with bounded memory."""
    decoder = json.JSONDecoder()
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        buffer = ""
        while True:
            chunk = stream.read(65536)
            if not chunk:
                raise ValueError("Missing official annotations array")
            buffer += chunk
            match = re.search(r'"annotations"\s*:\s*\[', buffer)
            if match:
                buffer = buffer[match.end():]
                break
            if len(buffer) > 1024 * 1024:
                raise ValueError("Unexpected annotation header")
        while True:
            buffer = buffer.lstrip()
            if buffer.startswith(","):
                buffer = buffer[1:].lstrip()
            if buffer.startswith("]"):
                # Consume the complete gzip stream so its CRC is checked too.
                while stream.read(1024 * 1024):
                    pass
                return
            try:
                item, end = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                chunk = stream.read(65536)
                if not chunk:
                    raise ValueError("Truncated/invalid annotation JSON")
                buffer += chunk
                continue
            if not isinstance(item, dict) or "image_id" not in item or "paragraphs" not in item:
                raise ValueError("Unexpected HierText image annotation")
            yield item
            buffer = buffer[end:]


def latin_text(text, minimum=2):
    text = unicodedata.normalize("NFC", text.strip())
    if len(text) < minimum:
        return False
    alphanumeric = False
    for character in text:
        if character.isalpha():
            if "LATIN" not in unicodedata.name(character, ""):
                return False
            alphanumeric = True
        elif character.isdigit():
            if character not in "0123456789":
                return False
            alphanumeric = True
        elif character.isspace() or unicodedata.category(character).startswith(("P", "S")):
            continue
        else:
            return False
    return alphanumeric


def candidates(item, config):
    found = []
    for paragraph in item["paragraphs"]:
        for line in paragraph["lines"]:
            for word in line["words"]:
                if not word.get("legible") or word.get("handwritten") or word.get("vertical"):
                    continue
                text = unicodedata.normalize("NFC", word.get("text", "").strip())
                if not latin_text(text, config["minimum_text_characters"]):
                    continue
                points = np.asarray(word["vertices"], dtype=np.float64)
                if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
                    continue
                x0, y0 = np.floor(points.min(axis=0)).astype(int)
                x1, y1 = np.ceil(points.max(axis=0)).astype(int)
                width, height = int(x1 - x0), int(y1 - y0)
                if not (config["minimum_word_width"] <= width <= config["maximum_word_width"]
                        and config["minimum_word_height"] <= height <= config["maximum_word_height"]):
                    continue
                box = [int(x0), int(y0), int(x1), int(y1)]
                key = hashlib.sha256(f"{config['seed']}:{item['image_id']}:{box}:{text}".encode()).hexdigest()
                found.append({"text": text, "bbox": box, "vertices": word["vertices"], "selection_key": key})
    found.sort(key=lambda word: word["selection_key"])
    return found[:config["max_candidates_per_image"]]


def patch_box(box, size, image_size):
    width, height = image_size
    if min(width, height) < size:
        return None
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        return None
    left = min(max(0, round((x0 + x1 - size) / 2)), width - size)
    top = min(max(0, round((y0 + y1 - size) / 2)), height - size)
    if not (left + 2 <= x0 and x1 <= left + size - 2 and top + 2 <= y0 and y1 <= top + size - 2):
        return None
    return (left, top, left + size, top + size)


def intersection_over_union(first, second):
    intersection = max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(0, min(first[3], second[3]) - max(first[1], second[1]))
    area = (first[2] - first[0]) * (first[3] - first[1]) + (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (area - intersection)


def image_quality(image, box):
    pixels = np.asarray(image.crop(box), dtype=np.float32)
    gray = pixels @ np.asarray([.299, .587, .114], dtype=np.float32)
    contrast = float(np.percentile(gray, 95) - np.percentile(gray, 5))
    laplacian = (4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1]
                 - gray[1:-1, :-2] - gray[1:-1, 2:])
    return contrast, float(np.var(laplacian, dtype=np.float64))


def degraded(low, seed, config):
    rng = np.random.default_rng(seed)
    blur = float(rng.uniform(*config["blur_radius_range"]))
    noise = float(rng.uniform(*config["noise_sigma_range"]))
    quality = int(rng.integers(config["jpeg_quality_range"][0], config["jpeg_quality_range"][1] + 1))
    image = low.filter(ImageFilter.GaussianBlur(blur))
    array = np.asarray(image, dtype=np.float32)
    array += rng.normal(0, noise, array.shape).astype(np.float32)
    image = Image.fromarray(np.rint(np.clip(array, 0, 255)).astype(np.uint8))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality, subsampling=0)
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        result = compressed.convert("RGB").copy()
    return result, {"gaussian_blur_lr_radius": blur, "noise_lr_sigma_u8": noise, "jpeg_quality": quality, "jpeg_subsampling": 0}


def make_rows(split, image_id, contents, words, config, output, signature):
    state = output / "state" / split / f"{image_id}.json"
    if state.is_file():
        saved = json.loads(state.read_text("utf-8"))
        if saved["signature"] != signature:
            raise RuntimeError("Prepared state configuration changed; choose a new output directory.")
        if saved["source_image_sha256"] != hashlib.sha256(contents).hexdigest():
            raise RuntimeError("Source image changed since its prepared state; use another output directory.")
        for row in saved["rows"]:
            for entry in row["files"].values():
                path = output / entry["path"]
                if not path.is_file() or path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
                    raise RuntimeError(f"Prepared output modified/corrupted; preserve it and use another output: {path}")
        return saved
    source_sha = hashlib.sha256(contents).hexdigest()
    with Image.open(BytesIO(contents)) as original:
        # Annotation coordinates address the stored raster; never rotate HR independently.
        image = original.convert("RGB")
    selected_boxes, rows = [], []
    counts = {"bad_box": 0, "overlap": 0, "quality_rejected": 0}
    for word in words:
        box = patch_box(word["bbox"], config["hr_patch"], image.size)
        if box is None:
            counts["bad_box"] += 1
            continue
        if any(intersection_over_union(box, previous) > config["maximum_patch_iou"] for previous in selected_boxes):
            counts["overlap"] += 1
            continue
        contrast, sharpness = image_quality(image, word["bbox"])
        if contrast < config["minimum_contrast_p95_p05"] or sharpness < config["minimum_laplacian_variance"]:
            counts["quality_rejected"] += 1
            continue
        hr = image.crop(box)
        low = hr.resize((config["hr_patch"] // config["scale"],) * 2, Image.Resampling.BICUBIC)
        seed = int(word["selection_key"][:16], 16)
        low_degraded, degradation = degraded(low, seed, config["degraded_lr"])
        sample_id = f"{image_id}_{word['selection_key'][:12]}"
        files = {}
        for kind, value in [("HR", hr), ("LR_bicubic", low), ("LR_degraded", low_degraded)]:
            path = output / "pairs" / split / kind / f"{sample_id}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            value.save(path, format="PNG")
            files[kind] = {"path": path.relative_to(output).as_posix(), "sha256": sha256(path), "bytes": path.stat().st_size}
        focus = [word["bbox"][0] - box[0], word["bbox"][1] - box[1], word["bbox"][2] - box[0], word["bbox"][3] - box[1]]
        rows.append({"sample_id": sample_id, "source_image_id": image_id, "source_image_sha256": source_sha,
                     "split": split, "crop_hr_xyxy": box, "hr_size": list(hr.size), "lr_size": list(low.size),
                     "focus_text": word["text"], "focus_bbox_hr_xyxy": focus,
                     "focus_bbox_lr_xyxy": [coordinate / config["scale"] for coordinate in focus],
                     "note": "focus_text labels the enclosed focus word, not all text in the128x128 context crop",
                     "contrast_p95_p05": contrast, "laplacian_variance": sharpness,
                     "degradation_seed": seed, "degradation": degradation, "files": files})
        selected_boxes.append(box)
        if len(rows) == config["max_patches_per_image"][split]:
            break
    result = {"signature": signature, "image_id": image_id, "source_image_sha256": source_sha,
              "candidate_words": len(words), "rows": rows, "filter_counts": counts}
    save(state, result)
    return result


def find_attached_sources(root):
    """Accept complete raw archives or extracted image dirs plus annotations."""
    root = Path(root)
    if not root.is_dir():
        return None
    annotations = {}
    for split in SPLITS:
        matches = list(root.rglob(f"{split}.jsonl.gz"))
        if not matches:
            matches = list(root.rglob(f"{split}.jsonl"))
        if len(matches) != 1:
            return None
        annotations[split] = matches[0]
    archive_groups = []
    for train in root.rglob("train.tgz"):
        if all((train.parent / f"{split}.tgz").is_file() for split in SPLITS):
            archive_groups.append(train.parent)
    if len(archive_groups) > 1:
        raise RuntimeError("Multiple raw HierText archive bundles attached; set INPUT_SOURCE explicitly.")
    if archive_groups:
        return {split: {"archive": archive_groups[0] / f"{split}.tgz", "annotation": annotations[split]} for split in SPLITS}
    image_groups = [p.parent for p in root.rglob("train") if p.is_dir()
                    and all((p.parent / split).is_dir() for split in SPLITS)]
    if len(image_groups) > 1:
        raise RuntimeError("Multiple extracted image bundles attached; set INPUT_SOURCE explicitly.")
    if not image_groups:
        return None
    return {split: {"images": image_groups[0] / split, "annotation": annotations[split]} for split in SPLITS}


def source_metadata(path):
    path = Path(path)
    if path.is_file():
        return {"filename": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}
    fingerprint, count, total = hashlib.sha256(), 0, 0
    for image in sorted(path.rglob("*")):
        if image.is_file() and image.suffix.lower() in (".jpg", ".jpeg"):
            size = image.stat().st_size
            fingerprint.update(f"{image.relative_to(path).as_posix()}:{size}:{sha256(image)}\n".encode())
            count += 1
            total += size
    return {"directory": path.name, "files": count, "bytes": total, "index_sha256": fingerprint.hexdigest()}


def source_images(source, plans):
    if "images" in source:
        locations = {}
        for image in Path(source["images"]).rglob("*"):
            if image.is_file() and image.suffix.lower() in (".jpg", ".jpeg") and image.stem in plans:
                if image.stem in locations:
                    raise ValueError("Ambiguous image ID in extracted Input")
                if image.stat().st_size > 32 * 1024 * 1024:
                    raise ValueError("Oversized source image")
                locations[image.stem] = image
        for image_id in sorted(locations):
            yield image_id, locations[image_id].read_bytes()
        return
    with gzip.open(source["archive"], "rb") as compressed, tarfile.open(fileobj=compressed, mode="r|", bufsize=1024*1024) as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts or member.issym() or member.islnk():
                raise ValueError("Unsafe archive member")
            if not member.isfile() or name.suffix.lower() not in (".jpg", ".jpeg") or name.stem not in plans:
                continue
            if member.size > 32 * 1024 * 1024:
                raise ValueError("Oversized source image")
            yield name.stem, archive.extractfile(member).read()
        while compressed.read(1024 * 1024):
            pass


def contact_sheet(output, manifests):
    chosen = []
    for split, cap in [("train", 8), ("validation", 2), ("test", 2)]:
        with manifests[split].open(encoding="utf-8") as stream:
            for _, line in zip(range(cap), stream):
                chosen.append(json.loads(line))
    width, tile_height = 384, 154
    sheet = Image.new("RGB", (width * 3, tile_height * math.ceil(len(chosen) / 3)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(chosen):
        x, y = (index % 3) * width, (index // 3) * tile_height
        draw.text((x + 4, y + 3), f"{row['split']} | HR / LR bicubic / LR degraded", fill="black")
        for j, kind in enumerate(("HR", "LR_bicubic", "LR_degraded")):
            with Image.open(output / row["files"][kind]["path"]) as image:
                sheet.paste(image.resize((128, 128), Image.Resampling.NEAREST), (x + j * 128, y + 22))
    path = output / "preview/contact_sheet.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def prepare(config, output, scratch, input_source=None, only_attached=False):
    output, scratch = Path(output).resolve(), Path(scratch).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if config["hr_patch"] != 128 or config["scale"] != 4 or config["annotation_commit"] != PINNED_COMMIT:
        raise ValueError("This preparation recipe is nativeHR128/LR32×4 with pinned annotations.")
    sources = find_attached_sources(input_source) if input_source else None
    if sources is None:
        if only_attached:
            raise RuntimeError("No complete raw HierText bundle found; attach3archives+3annotation files or allow official download.")
        download(scratch)
        sources = {split: {"archive": scratch / "raw/archives" / f"{split}.tgz",
                           "annotation": scratch / "raw/annotations" / f"{split}.jsonl.gz"} for split in SPLITS}
        source_mode = "official_HTTPS_download_to_scratch"
    else:
        source_mode = "attached_read_only_raw_bundle"
    provenance = {split: {kind: source_metadata(path) for kind, path in item.items()} for split, item in sources.items()}
    references = config.get("expected_annotation_sha256", {})
    verified_annotations = {}
    for split in SPLITS:
        if split not in references:
            continue
        reference = references[split]
        path = sources[split]["annotation"]
        actual = provenance[split]["annotation"]["sha256"]
        if Path(path).suffix == ".gz" and actual == reference["gzip_sha256"]:
            verified_annotations[split] = "pinned_official_gzip"
        else:
            if Path(path).suffix == ".gz":
                content_digest = hashlib.sha256()
                with gzip.open(path, "rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        content_digest.update(block)
                actual = content_digest.hexdigest()
            if actual != reference["json_bytes_sha256"]:
                raise ValueError(f"{split} annotation does not match the pinned official release; choose the original source.")
            verified_annotations[split] = "pinned_official_JSON_content"
    identity = {"recipe": config, "sources": provenance, "processor_sha256": sha256(__file__)}
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    identity_file = output / "metadata/config.json"
    if identity_file.exists() and json.loads(identity_file.read_text("utf-8"))["signature"] != signature:
        raise RuntimeError("Preparation configuration or inputs changed; use a new output directory.")
    save(identity_file, {"signature": signature, **identity, "source_mode": source_mode,
                         "annotation_reference_verification": verified_annotations})
    all_ids, source_content_splits, summaries, manifests = set(), {}, {}, {}
    for split in SPLITS:
        plans, eligible_images, annotation_count = {}, 0, 0
        for item in annotation_items(sources[split]["annotation"]):
            image_id = item["image_id"]
            if not re.fullmatch(r"[0-9a-f]{16}", image_id):
                raise ValueError("Unexpected OpenImages image ID")
            if image_id in all_ids:
                raise ValueError(f"Repeated source image ID across official splits: {image_id}")
            all_ids.add(image_id)
            annotation_count += 1
            words = candidates(item, config)
            if words:
                eligible_images += 1
            plans[image_id] = words
        if annotation_count != config["expected_source_images"][split]:
            raise ValueError(f"Unexpected {split} annotation count: {annotation_count}")
        if config.get("image_limit_per_split"):
            plans = {key: plans[key] for key in sorted(plans)[:config["image_limit_per_split"]]}
        found, prepared_images, row_count = set(), 0, 0
        filter_counts = {"bad_box": 0, "overlap": 0, "quality_rejected": 0}
        manifest = output / "manifests" / f"{split}.jsonl"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        partial_manifest = manifest.with_suffix(".jsonl.part")
        with partial_manifest.open("w", encoding="utf-8", newline="\n") as stream:
            for image_id, contents in source_images(sources[split], plans):
                if image_id in found:
                    raise ValueError("Duplicate source image ID")
                found.add(image_id)
                result = make_rows(split, image_id, contents, plans[image_id], config, output, signature)
                fingerprint = result["source_image_sha256"]
                if fingerprint in source_content_splits and source_content_splits[fingerprint] != split:
                    raise ValueError("Same source JPEG content found across splits")
                source_content_splits[fingerprint] = split
                for row in result["rows"]:
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                row_count += len(result["rows"])
                prepared_images += bool(result["rows"])
                for key in filter_counts:
                    filter_counts[key] += result["filter_counts"][key]
                save(output / "metadata/status.json", {"stage": "preparing", "split": split,
                    "images_seen": len(found), "planned_images": len(plans), "pairs_created": row_count})
            if found != set(plans):
                raise ValueError(f"Missing {len(set(plans)-found)} annotated source images in {split} archive")
        if row_count == 0:
            raise ValueError(f"No usable Latin printed-text pairs in {split}")
        partial_manifest.replace(manifest)
        manifests[split] = manifest
        summaries[split] = {"official_source_images": annotation_count, "images_considered": len(plans),
            "annotation_eligible_images": eligible_images, "images_with_selected_pairs": prepared_images,
            "pairs": row_count, "filter_counts": filter_counts, "manifest_sha256": sha256(manifest)}
    contact_sheet(output, manifests)
    summary = {"status": "complete", "signature": signature, "splits": summaries,
               "total_pairs": sum(s["pairs"] for s in summaries.values()),
               "source_mode": source_mode, "full_official_source_split": (not bool(config.get("image_limit_per_split"))
                    and {key: value["official_source_images"] for key, value in summaries.items()} == {"train":8281,"validation":1724,"test":1634}),
               "hr_patch": [128, 128], "lr_patch": [32, 32], "lr_variants": ["LR_bicubic", "LR_degraded"],
               "split_source_ids_disjoint": True, "source_jpeg_cross_split_duplicate_check": "pass",
               "annotation_reference_verified": set(verified_annotations) == set(SPLITS),
               "model_or_training_executed": False,
               "quality_note": "Legibility/size/contrast/sharpness are candidate-HR filters; visual acceptance and fine-tuning quality remain unverified.",
               "kaggle_reuse": "Save this preparation notebook version, then Add Input -> Notebook Output in the future training notebook."}
    save(output / "metadata/preparation_summary.json", summary)
    save(output / "metadata/status.json", {"stage": "complete"})
    (output / "README.md").write_text(
        "# HierText Latin printed-text ×4\n\n"
        "Native HR128×128 crops; paired LR32×32. This is synthetic degradation from OCR images, not native paired real-SR data.\n\n"
        "Each split has pairs/<split>/HR, LR_bicubic, LR_degraded and manifests/<split>.jsonl.\n"
        "focus_text labels the fully enclosed focus word only, not all context text.\n"
        "Keep train/validation/test separated by original image. Choose the LR mixture in the future training recipe; do not use test for model selection.\n\n"
        "Source: https://github.com/google-research-datasets/hiertext\n"
        f"Annotation commit: {PINNED_COMMIT}\n"
        "Credit: Shangbang Long, Siyang Qin et al., Towards End-to-End Unified Scene Text Detection and Layout Analysis, CVPR2022.\n"
        "Official dataset and these derived crops: CC-BY-SA-4.0, https://creativecommons.org/licenses/by-sa/4.0/ ; retain attribution and applicable source-image terms.\n"
        "No generator/discriminator training or quality improvement claim is made by this preparation.\n", encoding="utf-8")
    return summary
