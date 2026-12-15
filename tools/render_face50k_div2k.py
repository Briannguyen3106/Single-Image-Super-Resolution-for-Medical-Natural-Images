"""Render SRGAN-Face on the three fixed DIV2K report regions."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate_project import ROOT, digest, pair_paths, read, save
from local_sr.inference import FACE50K_SHA256, SRRunner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    data = ROOT / "data/DIV2K"
    previews = ROOT / "submission/results/evaluation/previews"
    runner = SRRunner(method="srgan_face50k")
    cases = []
    for identifier in ("0801", "0860", "0900"):
        low, high = pair_paths(data, identifier)
        region = read(previews / identifier / "crop.json")["hr_xyxy"]
        with Image.open(low) as source:
            pixels = np.asarray(source.convert("RGB"))
        with Image.open(previews / identifier / "input.png") as old_input:
            x0, y0, x1, y1 = (position // 4 for position in region)
            region_lr = Image.fromarray(pixels[y0:y1, x0:x1])
            expected = region_lr.resize(old_input.size, Image.Resampling.NEAREST)
            assert np.array_equal(np.asarray(expected), np.asarray(old_input.convert("RGB")))
        restored = runner.tiled(pixels, core=192, halo=48)
        image = output / (identifier + ".png")
        Image.fromarray(restored).crop(region).save(image)
        cases.append({"id": identifier, "hr_xyxy": region, "lr_sha256": digest(low),
                      "hr_sha256": digest(high), "file": image.name, "sha256": digest(image)})
    save(output / "summary.json", {"dataset": "DIV2K official validation", "scale": 4,
         "method": "srgan_face50k", "checkpoint_step": 50000, "checkpoint_sha256": FACE50K_SHA256,
         "device": runner.device, "tile_core": 192, "halo_lr": 48, "cases": cases})
    print(f"Saved {len(cases)} aligned crops with {runner.device} inference.")


if __name__ == "__main__":
    main()
