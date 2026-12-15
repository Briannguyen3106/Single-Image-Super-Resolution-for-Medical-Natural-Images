"""Inspect saved cat PNGs without loading a model or changing an image.

Run from the project root with Python and Pillow/NumPy installed. The only output
is JSON. This is a deterministic pixel audit, not a quality or speed benchmark.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import struct

import numpy as np
from PIL import Image, __version__ as pillow_version


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JOB = ROOT / "outputs/local_web/8e48c5fed8014bc8a3047ab0a4a2d191"
REGIONS = {
    "white_chest_center": (655, 955, 805, 1020),
    "forehead_fine_fur": (600, 330, 800, 510),
    "left_cheek_fur": (360, 590, 570, 730),
    "lower_left_torso_fur": (350, 1100, 550, 1300),
    "upper_left_background": (50, 60, 250, 230),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def image_metadata(path: Path) -> dict:
    chunks = []
    with path.open("rb") as stream:
        if stream.read(8) != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Expected PNG: {path}")
        while header := stream.read(8):
            length, kind = struct.unpack(">I4s", header)
            chunks.append(kind.decode("ascii"))
            stream.seek(length + 4, 1)
            if kind == b"IEND":
                break
    with Image.open(path) as image:
        info = {
            key: ({"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
                  if isinstance(value, bytes) else value)
            for key, value in image.info.items()
        }
        return {
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "mode": image.mode,
            "size": list(image.size),
            "info": info,
            "png_chunk_types": sorted(set(chunks)),
        }


def summary(pixels: np.ndarray, reference: np.ndarray) -> dict:
    values = pixels.astype(np.float64)
    delta = values - reference.astype(np.float64)
    luma = values @ np.array([0.2126, 0.7152, 0.0722])
    ref_luma = reference.astype(np.float64) @ np.array([0.2126, 0.7152, 0.0722])
    q10, q50, q90 = np.percentile(luma, [10, 50, 90])
    gradient = (np.abs(np.diff(luma, axis=0)).mean()
                + np.abs(np.diff(luma, axis=1)).mean()) / 2
    return {
        "pixel_count": int(pixels.shape[0] * pixels.shape[1]),
        "mean_rgb": values.mean(axis=(0, 1)).tolist(),
        "mean_rgb_delta_vs_input": delta.mean(axis=(0, 1)).tolist(),
        "rgb_mae_vs_input": float(np.abs(delta).mean()),
        "rgb_mae_by_channel_vs_input": np.abs(delta).mean(axis=(0, 1)).tolist(),
        "max_abs_channel_delta_vs_input": int(np.abs(delta).max()),
        "luma_proxy_mean": float(luma.mean()),
        "luma_proxy_mean_delta_vs_input": float((luma - ref_luma).mean()),
        "luma_proxy_std": float(luma.std()),
        "luma_proxy_quantiles_p10_p50_p90": [float(q10), float(q50), float(q90)],
        "luma_proxy_p90_minus_p10": float(q90 - q10),
        "mean_abs_neighbor_luma_proxy_difference": float(gradient),
    }


def bicubic_exact(input_path: Path, output_path: Path) -> dict:
    with Image.open(input_path) as source, Image.open(output_path) as actual:
        size = (source.width * 4, source.height * 4)
        if actual.mode != "RGB" or actual.size != size:
            raise ValueError("Bicubic output has unexpected mode or dimensions")
        expected = source.convert("RGB").resize(size, Image.Resampling.BICUBIC)
        changed_pixels = 0
        abs_sum = 0
        max_error = 0
        try:
            for top in range(0, size[1], 128):
                box = (0, top, size[0], min(top + 128, size[1]))
                delta = (np.asarray(expected.crop(box)).astype(np.int16)
                         - np.asarray(actual.crop(box)).astype(np.int16))
                absolute = np.abs(delta)
                changed_pixels += int(np.any(delta != 0, axis=2).sum())
                abs_sum += int(absolute.sum())
                max_error = max(max_error, int(absolute.max()))
        finally:
            expected.close()
    return {
        "expected": "Pillow RGB uint8 input.resize((width*4,height*4), BICUBIC)",
        "pixels_compared": size[0] * size[1],
        "different_pixels": changed_pixels,
        "max_abs_channel_difference": max_error,
        "rgb_mae": abs_sum / (size[0] * size[1] * 3),
        "exact_pixel_match": changed_pixels == 0,
    }


def audit(job: Path) -> dict:
    paths = {name: job / f"{name}.png" for name in ("input", "bicubic", "srresnet")}
    metadata = {name: image_metadata(path) for name, path in paths.items()}
    with Image.open(paths["input"]) as image:
        if image.mode != "RGB":
            raise ValueError("Audit expects saved RGB input")
        size = image.size
        original = np.array(image)
    if size != (1356, 2040):
        raise ValueError("Fixed cat regions only apply to the 1356x2040 cat input")
    stats = {}
    for name, path in paths.items():
        with Image.open(path) as image:
            if image.mode != "RGB":
                raise ValueError(f"Expected RGB: {path}")
            if name != "input" and image.size != (size[0] * 4, size[1] * 4):
                raise ValueError(f"Expected x4 dimensions: {path}")
            pixels = (original if name == "input" else
                      np.array(image.resize(size, Image.Resampling.LANCZOS)))
        stats[name] = {"whole_image": summary(pixels, original), "regions": {}}
        for region, (left, top, right, bottom) in REGIONS.items():
            stats[name]["regions"][region] = summary(
                pixels[top:bottom, left:right], original[top:bottom, left:right])
    code_paths = [ROOT / "local_sr/app.py", ROOT / "local_sr/inference.py"]
    return {
        "schema": "local_web_cat_pixel_audit_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(), "pillow": pillow_version,
                        "numpy": np.__version__},
        "execution": {"model_loaded": False, "inference_run": False,
                      "notebook_cells_run": False, "training_run": False,
                      "performance_benchmark_run": False, "image_files_written": False},
        "job_metadata_sha256": sha256(job / "metadata.json"),
        "files": metadata,
        "protocol": {
            "comparison_size": list(size),
            "resampling": "Each saved x4 RGB output resized once with Pillow LANCZOS to exact input size; input left unchanged",
            "units": "8-bit encoded RGB code values, range 0..255; MAE over all channels and pixels",
            "luma_proxy": "0.2126 R + 0.7152 G + 0.0722 B on encoded RGB; not physical luminance",
            "region_selection": "Fixed rectangles visually selected from input before output statistics; not semantic fur masks",
            "regions_xyxy": {name: list(box) for name, box in REGIONS.items()},
            "contrast_scope": "Std, p90-p10 and absolute neighbor differences measure variation inside each box; no arbitrary whiteness threshold",
            "claim_under_test": "Are saved images darkened or recolored, independently of browser scaling? Pixel differences may exist without explaining the user's perception.",
        },
        "bicubic_exact_check": bicubic_exact(paths["input"], paths["bicubic"]),
        "same_resolution_statistics": stats,
        "backend_source": {path.relative_to(ROOT).as_posix(): sha256(path) for path in code_paths},
        "metadata_interpretation": {
            "saved_images_have_color_metadata": any(
                {"iCCP", "gAMA", "sRGB", "cHRM"}.intersection(item["png_chunk_types"])
                for item in metadata.values()),
            "static_code_observation": "decode_image applies EXIF transpose and RGB conversion, no ImageCms ICC transform; SRRunner creates fresh Image.fromarray; PNG save supplies no explicit profile/gamma",
            "original_upload_stored_by_backend": False,
            "limit": "This audit received only the job folder. Saved input is already decoded by the app. Original upload profile/gamma cannot be reconstructed from this folder. No saved-file ICC/gamma mismatch is present if all color chunks are absent.",
        },
        "limits": [
            "This compares one existing cat job. It does not judge general model quality.",
            "No x4 higher-resolution target is available for this HR-input test. MAE measures change against input, not restoration accuracy.",
            "LANCZOS downsampling is a common geometry control, not a reproduction of the browser resampling filter.",
            "Statistics cannot prove the cause of apparent fur loss or rule out localized detail changes outside the selected boxes.",
            "No model, loss, checkpoint, app code or original image has been changed by this audit.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, default=DEFAULT_JOB)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs/local_web_validation/cat_audit/audit.json")
    arguments = parser.parse_args()
    report = audit(arguments.job.resolve())
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(arguments.output),
                      "bicubic_exact_match": report["bicubic_exact_check"]["exact_pixel_match"]}))
