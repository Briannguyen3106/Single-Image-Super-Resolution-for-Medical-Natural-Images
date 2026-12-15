"""Quiet ZIP intake and data audit; never runs fetched code, models or training."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import struct
import time
from zipfile import ZipFile

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "hiertext_sr_x4/"
VARIANTS = ("HR", "LR_bicubic", "LR_degraded")


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def safe_name(info):
    name = info.filename
    path = PurePosixPath(name)
    assert name and not path.is_absolute() and ".." not in path.parts, name
    assert "\\" not in name and ":" not in name, name
    assert all(part.rstrip(" .") == part for part in path.parts), name
    mode = info.external_attr >> 16
    assert not stat.S_ISLNK(mode), name
    assert stat.S_IFMT(mode) in (0, stat.S_IFREG, stat.S_IFDIR), name
    assert not (info.flag_bits & 1), "Encrypted archive member"


def run(source):
    started = time.perf_counter()
    source = source.resolve(strict=True)
    archive_sha = sha_file(source)
    with ZipFile(source) as z:
        config = json.loads(z.read(PREFIX + "metadata/config.json"))
    signature = config["signature"]
    assert len(signature) == 64 and all(c in "0123456789abcdef" for c in signature)
    base = ROOT / "outputs/datasets/hiertext_latin_x4" / signature
    audit_path = base / "intake.json"
    if audit_path.exists():
        previous = json.loads(audit_path.read_text(encoding="utf-8"))
        if previous.get("archive_sha256") == archive_sha and previous.get("status") in ("pass", "pass_with_exclusions"):
            return {"status": "already_received", "intake": str(audit_path)}
    archive = base / "archives" / (archive_sha + ".zip")
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        assert sha_file(archive) == archive_sha, "Existing archive copy differs"
    else:
        temp = archive.with_suffix(".zip.part")
        shutil.copyfile(source, temp)
        assert sha_file(temp) == archive_sha, "Archive copy verification failed"
        temp.replace(archive)
    report = {"status": "running", "source": str(source), "archive": str(archive),
              "archive_sha256": archive_sha, "archive_bytes": source.stat().st_size,
              "received_utc": datetime.now(timezone.utc).isoformat(), "signature": signature,
              "model_or_training_executed": False,
              "storage": "Original ZIP copied and verified; image payload audited in ZIP, not extracted."}
    write_json(audit_path, report)
    try:
        with ZipFile(archive) as z:
            infos = z.infolist()
            for info in infos:
                safe_name(info)
            names = [i.filename.rstrip("/").casefold() for i in infos]
            assert len(names) == len(set(names)), "Duplicate or case-colliding ZIP members"
            summary = json.loads(z.read(PREFIX + "metadata/preparation_summary.json"))
            codes = json.loads(z.read(PREFIX + "metadata/source_code_sha256.json"))
            assert summary["status"] == "complete" and summary["signature"] == signature
            assert json.loads(z.read(PREFIX + "metadata/status.json"))["stage"] == "complete"
            local_recipe = json.loads((ROOT / "training/text_sr/dataset_config.json").read_text("utf-8"))
            assert config["recipe"] == local_recipe, "Dataset recipe differs from local agreed version"
            identity = {k: config[k] for k in ("recipe", "sources", "processor_sha256")}
            assert hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() == signature
            code_checks = {}
            for name, expected in codes.items():
                assert name in ("download_hiertext.py", "prepare_hiertext.py")
                data = z.read("hiertext_sr_tools/" + name)
                assert hashlib.sha256(data).hexdigest() == expected
                local_text = (ROOT / "tools" / name).read_text("utf-8")
                code_checks[name] = {"archived_hash_verified": True,
                                    "matches_local_text": data.decode("utf-8").replace("\r\n", "\n") == local_text}
            expected_files, source_ids, source_hashes, hr_hashes = {}, {}, {}, {}
            hr_references = []
            selected, split_results = {}, {}
            for split, stats in summary["splits"].items():
                assert split in ("train", "validation", "test")
                manifest_data = z.read(PREFIX + f"manifests/{split}.jsonl")
                assert hashlib.sha256(manifest_data).hexdigest() == stats["manifest_sha256"]
                rows = manifest_data.splitlines()
                assert len(rows) == stats["pairs"]
                source_ids[split], source_hashes[split], hr_hashes[split] = set(), set(), set()
                chosen = {round(i * (len(rows) - 1) / 5) for i in range(6)}
                for index, line in enumerate(rows):
                    row = json.loads(line)
                    assert row["split"] == split and row["hr_size"] == [128, 128] and row["lr_size"] == [32, 32]
                    box = row["focus_bbox_hr_xyxy"]
                    assert 0 <= box[0] < box[2] <= 128 and 0 <= box[1] < box[3] <= 128
                    assert row["focus_bbox_lr_xyxy"] == [v / 4 for v in box]
                    assert row["focus_text"].strip()
                    crop = row["crop_hr_xyxy"]
                    assert crop[2] - crop[0] == crop[3] - crop[1] == 128
                    source_ids[split].add(row["source_image_id"])
                    source_hashes[split].add(row["source_image_sha256"])
                    assert set(row["files"]) == set(VARIANTS)
                    for kind, record in row["files"].items():
                        name = PREFIX + record["path"]
                        assert record["path"] == f"pairs/{split}/{kind}/{row['sample_id']}.png"
                        assert name not in expected_files
                        expected_files[name] = (record["sha256"], record["bytes"], kind)
                    hr_hashes[split].add(row["files"]["HR"]["sha256"])
                    hr_references.append({"split": split, "sample_id": row["sample_id"],
                                          "source_image_id": row["source_image_id"],
                                          "hr_sha256": row["files"]["HR"]["sha256"]})
                    if index in chosen:
                        selected[(split, row["sample_id"])] = {"row": row, "images": {}}
                assert len(source_ids[split]) == stats["images_with_selected_pairs"]
                pinned = local_recipe["expected_annotation_sha256"][split]["gzip_sha256"]
                assert config["sources"][split]["annotation"]["sha256"] == pinned
                split_results[split] = {"pairs": len(rows), "selected_source_images": len(source_ids[split]),
                                        "manifest_sha256_verified": True}
            assert sum(v["pairs"] for v in split_results.values()) == summary["total_pairs"]
            assert len(expected_files) == summary["total_pairs"] * 3
            overlaps = {}
            for sets_name, group in (("source_id", source_ids), ("source_sha256", source_hashes), ("hr_png_sha256", hr_hashes)):
                for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
                    overlaps[f"{sets_name}:{a}:{b}"] = len(group[a] & group[b])
            assert not any(value for key, value in overlaps.items() if not key.startswith("hr_png")), f"Source split overlap: {overlaps}"
            # Preserve held-out test samples, then validation; never mutate the original ZIP.
            excluded = []
            for record in hr_references:
                split, digest = record["split"], record["hr_sha256"]
                heldouts = ("test", "validation") if split == "train" else ("test",) if split == "validation" else ()
                duplicates_in = [other for other in heldouts if digest in hr_hashes[other]]
                if duplicates_in:
                    excluded.append({**record, "reason": "Identical HR PNG in higher-priority held-out split", "duplicates_in": duplicates_in})
            exclusion_counts = Counter(row["split"] for row in excluded)
            exclusions = {"archive_sha256": archive_sha, "signature": signature,
                          "policy": "Keep test; remove matching validation; remove train matching original validation or test.",
                          "exclude_sample_ids": {split: [row["sample_id"] for row in excluded if row["split"] == split]
                                                 for split in split_results}, "details": excluded}
            write_json(base / "training_exclusions.json", exclusions)
            for split, stats in split_results.items():
                stats["excluded_identical_hr"] = exclusion_counts[split]
                stats["usable_pairs_after_exclusion"] = stats["pairs"] - exclusion_counts[split]
            selected_paths = {PREFIX + record["path"]: (key, kind)
                              for key, sample in selected.items() for kind, record in sample["row"]["files"].items()}
            checked, image_count, total_bytes = 0, 0, 0
            for info in infos:
                if info.is_dir():
                    continue
                data = z.read(info)  # Reading to EOF verifies the member CRC.
                total_bytes += len(data)
                name = info.filename
                if name in expected_files:
                    digest, size, kind = expected_files.pop(name)
                    assert len(data) == size and hashlib.sha256(data).hexdigest() == digest, name
                    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR", name
                    width, height = struct.unpack(">II", data[16:24])
                    assert (width, height) == ((128, 128) if kind == "HR" else (32, 32)), name
                    with Image.open(BytesIO(data)) as image:
                        assert image.mode == "RGB" and image.format == "PNG", name
                        if name in selected_paths:
                            image.load()
                            key, selected_kind = selected_paths[name]
                            selected[key]["images"][selected_kind] = image.copy()
                    image_count += 1
                elif name.startswith(PREFIX + "pairs/"):
                    raise AssertionError("Image not listed in manifest: " + name)
                if name.startswith(PREFIX + ("metadata/")) or "/manifests/" in name or name == PREFIX + "preview/contact_sheet.png" or name.startswith("hiertext_sr_tools/") and name.endswith(".py"):
                    dest = base / "payload" / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data)
                checked += 1
                if checked % 10000 == 0:
                    write_json(base / "audit_progress.json", {"files_checked": checked, "images_checked": image_count})
            assert not expected_files, "Referenced images missing from ZIP"
            sample_checks = []
            sheet = Image.new("RGB", (384, len(selected) * 152), "white")
            draw = ImageDraw.Draw(sheet)
            for index, (key, sample) in enumerate(selected.items()):
                images = sample["images"]
                assert set(images) == set(VARIANTS)
                resized = images["HR"].resize((32, 32), Image.Resampling.BICUBIC)
                assert resized.tobytes() == images["LR_bicubic"].tobytes(), str(key)
                sample_checks.append({"split": key[0], "sample_id": key[1], "decoded_three_variants": True,
                                      "lr_bicubic_pixel_exact": True})
                draw.text((3, index * 152 + 3), f"{key[0]} | HR / LR bicubic / LR degraded", fill="black")
                for j, kind in enumerate(VARIANTS):
                    sheet.paste(images[kind].resize((128, 128), Image.Resampling.NEAREST), (j * 128, index * 152 + 22))
            preview = base / "preview/audit_contact_sheet.png"
            preview.parent.mkdir(parents=True, exist_ok=True)
            sheet.save(preview)
            report.update(status="pass_with_exclusions" if excluded else "pass", files_crc_verified=checked, uncompressed_bytes=total_bytes,
                          images_sha256_size_rgb_png_header_verified=image_count,
                          split_results=split_results, cross_split_overlap_counts=overlaps,
                          training_exclusions=str(base / "training_exclusions.json"),
                          config_matches_local=True, signature_recomputed=True, source_code_checks=code_checks,
                          decoded_sample_checks=sample_checks, preview=str(preview),
                          raw_source_images_available=False,
                          limits=["Original HierText JPEGs and annotations are not included; original HR crops cannot be re-derived here.",
                                  "All ZIP CRCs and image hashes/headers verified; full image decoding and bicubic pixel checks cover18selected pairs.",
                                  "Degraded LR recipe/metadata checked; degraded pixel regeneration was not performed.",
                                  "Visual dataset suitability and model improvements are separate from file integrity."],
                          elapsed_seconds=round(time.perf_counter() - started, 2))
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(audit_path, report)
        raise
    write_json(audit_path, report)
    return {"status": report["status"], "archive_sha256": archive_sha, "splits": report["split_results"],
            "images_verified": image_count, "files_crc_verified": checked, "intake": str(audit_path),
            "preview": report["preview"], "elapsed_seconds": report["elapsed_seconds"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.source), ensure_ascii=False))
