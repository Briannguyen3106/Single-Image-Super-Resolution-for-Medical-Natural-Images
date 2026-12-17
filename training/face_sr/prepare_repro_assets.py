"""Reconstruct the verified Kaggle face-training input folder without repackaging datasets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = Path(__file__).resolve().parent / "repro/assets_template"


def verify(path: Path, expected: dict) -> None:
    if not path.is_file() or path.stat().st_size != expected["bytes"]:
        raise ValueError(f"Missing/wrong size: {path}")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected["sha256"]:
        raise ValueError(f"Wrong SHA-256: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--div2k-root", type=Path, default=ROOT / "data/DIV2K")
    parser.add_argument("--output", type=Path, default=ROOT / "data/face_sr_assets")
    parser.add_argument("--fan-cache", type=Path, help="Optional directory containing the exact FAN68/FAN98 files")
    parser.add_argument("--verify-only", action="store_true", help="Validate inputs without copying or downloading")
    args = parser.parse_args()

    manifest_file = TEMPLATE / "face_sr_manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    downloads = {entry["name"]: entry["url"] for entry in manifest["downloads"]}
    for name, expected in manifest["files"].items():
        dest = args.output / name
        if name.startswith("evaluation/"):
            source = args.div2k_root / name.removeprefix("evaluation/")
        elif name == "srgan145k.pt":
            source = ROOT / "models/srgan_best145k.pt"
        elif name in downloads:
            cached = args.fan_cache / name if args.fan_cache else dest
            if cached.is_file():
                source = cached
            elif args.verify_only:
                raise FileNotFoundError(f"Supply --fan-cache for {name}")
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                temporary = dest.with_suffix(dest.suffix + ".download")
                print(f"Downloading {name} from {downloads[name]}", flush=True)
                urlretrieve(downloads[name], temporary)
                verify(temporary, expected)
                temporary.replace(dest)
                source = dest
        else:
            source = TEMPLATE / name
        verify(source, expected)
        if not args.verify_only and source.resolve() != dest.resolve():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)

    inventory = json.loads((TEMPLATE / "div2k_inventory.json").read_text(encoding="utf-8"))
    for name, expected in inventory.items():
        directory = "DIV2K_train_LR_bicubic/X4" if name.endswith("x4.png") else "DIV2K_train_HR"
        verify(args.div2k_root / directory / name, expected)

    if not args.verify_only:
        # Byte-identical manifest is required by the original 20k resume checkpoint.
        shutil.copy2(manifest_file, args.output / "face_sr_manifest.json")
        for path in TEMPLATE.glob("LICENSE*.txt"):
            shutil.copy2(path, args.output / path.name)
    print(f"Verified {len(manifest['files'])} input assets and {len(inventory)} DIV2K train files.")
    if not args.verify_only:
        print(f"Kaggle input folder: {args.output.resolve()}")


if __name__ == "__main__":
    main()
