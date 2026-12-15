"""Local assets for the optional, authors-pretrained GFPGAN pipeline."""
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "outputs/pretrained/gfpgan-v1.4"
ASSETS = {
    "GFPGANv1.4.pth": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
    "detection_Resnet50_Final.pth": "https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth",
    "parsing_parsenet.pth": "https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth",
}
PACKAGES = {"gfpgan": "1.3.8", "facexlib": "0.3.0", "basicsr": "1.4.2"}
SETUP_HINT = "Chạy setup_gfpgan.cmd một lần, sau đó dừng và mở lại start_local_web.cmd."


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def asset_manifest(directory: Path = WEIGHTS, *, verify: bool = True) -> dict:
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for name, url in ASSETS.items():
            entry = manifest["assets"][name]
            path = directory / name
            if (entry["source_url"] != url or not path.is_file()
                    or entry["bytes"] != path.stat().st_size
                    or len(entry["sha256"]) != 64
                    or (verify and entry["sha256"] != sha256(path))):
                raise ValueError(name)
        return manifest
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError(f"GFPGAN thiếu trọng số hoặc file không khớp manifest. {SETUP_HINT}") from error


def dependency_versions() -> dict:
    versions = {}
    for name, expected in PACKAGES.items():
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as error:
            raise RuntimeError(f"Chưa cài {name} cho GFPGAN. {SETUP_HINT}") from error
        if versions[name] != expected:
            raise RuntimeError(f"GFPGAN cần {name}=={expected}. {SETUP_HINT}")
    if importlib.util.find_spec("cv2") is None:
        raise RuntimeError(f"Chưa cài OpenCV cho GFPGAN. {SETUP_HINT}")
    return versions


def readiness(directory: Path = WEIGHTS) -> dict:
    try:
        versions = dependency_versions()
        asset_manifest(directory, verify=False)
        return {"ready": True, "message": "GFPGAN v1.4 đã sẵn sàng.", "packages": versions}
    except RuntimeError as error:
        return {"ready": False, "message": str(error)}


def prepare_torchvision_compat():
    # BasicSR 1.4.2 imports an old module path; current torchvision retains this function.
    import sys
    import types
    import torchvision.transforms.functional as functional

    name = "torchvision.transforms.functional_tensor"
    if name not in sys.modules and importlib.util.find_spec(name) is None:
        compat = types.ModuleType(name)
        compat.rgb_to_grayscale = functional.rgb_to_grayscale
        sys.modules[name] = compat
