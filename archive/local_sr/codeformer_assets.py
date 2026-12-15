"""Pinned author code/weights, loaded privately without replacing BasicSR."""
from __future__ import annotations

from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import sys
import types

from . import face_assets

WEIGHTS = face_assets.ROOT / "outputs/pretrained/codeformer-v0.1.0"
REPOSITORY = "https://github.com/sczhou/CodeFormer"
SOURCE_REF = "b33cc7d"
ASSETS = {
    name: f"https://raw.githubusercontent.com/sczhou/CodeFormer/{SOURCE_REF}/{source}"
    for name, source in {
        "codeformer_arch.py": "basicsr/archs/codeformer_arch.py",
        "vqgan_arch.py": "basicsr/archs/vqgan_arch.py",
        "LICENSE": "LICENSE",
    }.items()
}
ASSETS["codeformer.pth"] = REPOSITORY + "/releases/download/v0.1.0/codeformer.pth"
SETUP_HINT = "Chạy setup_codeformer.cmd một lần, sau đó dừng và mở lại start_local_web.cmd."


def asset_manifest(directory: Path = WEIGHTS, *, verify: bool = True):
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest["source_ref"] != SOURCE_REF:
            raise ValueError("source_ref")
        for name, url in ASSETS.items():
            entry, path = manifest["assets"][name], directory / name
            if (entry["source_url"] != url or not path.is_file()
                    or entry["bytes"] != path.stat().st_size or len(entry["sha256"]) != 64
                    or (verify and entry["sha256"] != face_assets.sha256(path))):
                raise ValueError(name)
        return manifest
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError(f"CodeFormer thiếu file hoặc file không khớp manifest. {SETUP_HINT}") from error


def readiness(directory: Path = WEIGHTS, alignment_weights: Path = face_assets.WEIGHTS):
    try:
        versions = face_assets.dependency_versions()
        face_assets.asset_manifest(alignment_weights, verify=False)
        asset_manifest(directory, verify=False)
        marker = json.loads((directory / "setup_verified.json").read_text(encoding="utf-8"))
        if marker["manifest_sha256"] != face_assets.sha256(directory / "manifest.json"):
            raise ValueError("setup marker")
        return {"ready": True, "message": "CodeFormer đã sẵn sàng.", "packages": versions}
    except (RuntimeError, OSError, ValueError, KeyError, TypeError):
        return {"ready": False, "message": f"CodeFormer chưa được cài và kiểm tra đầy đủ. {SETUP_HINT}"}


@lru_cache(maxsize=1)
def model_class(directory: str):
    """Keep original downloaded sources; adapt one import in memory only."""
    root = Path(directory)
    asset_manifest(root)
    package_name = "_local_sr_codeformer"
    package = types.ModuleType(package_name)
    package.__path__ = [str(root)]
    sys.modules[package_name] = package
    name = package_name + ".vqgan_arch"
    spec = importlib.util.spec_from_file_location(name, root / "vqgan_arch.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    source = (root / "codeformer_arch.py").read_text(encoding="utf-8")
    original = "from basicsr.archs.vqgan_arch import *"
    if source.count(original) != 1:
        raise RuntimeError("CodeFormer source import không khớp bản đã đối chiếu.")
    module = types.ModuleType(package_name + ".codeformer_arch")
    module.__package__ = package_name
    module.__file__ = str(root / "codeformer_arch.py")
    sys.modules[module.__name__] = module
    exec(compile(source.replace(original, "from .vqgan_arch import *"), module.__file__, "exec"), module.__dict__)
    return module.CodeFormer
