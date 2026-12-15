"""One-time optional setup, isolated from the user's installed Torch/CUDA."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request
import venv

from local_sr.face_assets import ASSETS, ROOT, WEIGHTS, asset_manifest, prepare_torchvision_compat, sha256

ENVIRONMENT = ROOT / ".venv-gfpgan"
PYTHON = ENVIRONMENT / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
MARKER = ENVIRONMENT / "gfpgan-ready.json"


def checked(command, **options):
    print("Running:", " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), check=True, cwd=ROOT, **options)


def download_assets():
    import torch

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    manifest_path = WEIGHTS / "manifest.json"
    if manifest_path.exists():
        # Never silently replace an existing manifest or a changed checkpoint.
        asset_manifest(WEIGHTS)
        print("Existing assets match their recorded SHA256.", flush=True)
        return
    entries = {}
    for name, url in ASSETS.items():
        target = WEIGHTS / name
        if not target.exists():
            partial = WEIGHTS / (name + ".part")
            print(f"Downloading authors' checkpoint: {name}", flush=True)
            request = urllib.request.Request(url, headers={"User-Agent": "DeepLearning-local-SR/1.0"})
            received = 0
            with urllib.request.urlopen(request, timeout=30) as response, partial.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    received += len(chunk)
                    if received > 600 * 1024 * 1024:
                        raise RuntimeError(f"Unexpected checkpoint size: {name}")
                    output.write(chunk)
            # weights_only avoids executable pickle payloads. Validate before promoting a partial file.
            state = torch.load(partial, map_location="cpu", weights_only=True)
            if not isinstance(state, dict) or not state:
                raise RuntimeError(f"Invalid checkpoint dictionary: {name}")
            if name.startswith("GFPGAN") and not ({"params", "params_ema"} & state.keys()):
                raise RuntimeError("GFPGAN checkpoint has no generator state.")
            del state
            partial.replace(target)
        else:
            print(f"Recording existing local file without modifying it: {name}", flush=True)
            state = torch.load(target, map_location="cpu", weights_only=True)
            if not isinstance(state, dict) or not state:
                raise RuntimeError(f"Invalid existing checkpoint: {name}")
            del state
        entries[name] = {"source_url": url, "sha256": sha256(target), "bytes": target.stat().st_size}
    manifest = {"version": "1.4", "origin": "authors-pretrained; official GitHub release assets",
                "hash_policy": "SHA256 recorded on first download; not an author-published digest",
                "recorded_utc": datetime.now(timezone.utc).isoformat(), "assets": entries}
    temporary = WEIGHTS / "manifest.json.part"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)


def finish_setup():
    import torch
    import torchvision

    prepare_torchvision_compat()
    from local_sr.face_restore import GFPGANRunner

    download_assets()
    print("Strict-loading GFPGAN, RetinaFace and ParseNet on CPU (no training/inference).", flush=True)
    runner = GFPGANRunner(device="cpu")
    runner._load()
    record = {"completed_utc": datetime.now(timezone.utc).isoformat(), "python": sys.executable,
              "torch": torch.__version__, "torchvision": torchvision.__version__,
              "provenance": runner.provenance()}
    MARKER.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("GFPGAN ready. Stop the old web server, then open start_local_web.cmd.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inside-env", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--check", action="store_true", help="Read-only check; no install or download")
    args = parser.parse_args()
    if args.check:
        from local_sr.face_assets import readiness
        status = readiness()
        if status["ready"]:
            asset_manifest()
        print(json.dumps(status, ensure_ascii=True, indent=2))
        return 0 if status["ready"] else 1
    if args.inside_env:
        if Path(sys.prefix).resolve() != ENVIRONMENT.resolve():
            raise RuntimeError("Setup child must run inside the project GFPGAN environment.")
        finish_setup()
        return 0
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("Use the project's Python 3.11 interpreter for this setup.")
    import torch
    import torchvision
    print(f"Reusing installed torch {torch.__version__}, torchvision {torchvision.__version__}.", flush=True)
    if not PYTHON.is_file():
        venv.EnvBuilder(with_pip=True, system_site_packages=True).create(ENVIRONMENT)
    config = (ENVIRONMENT / "pyvenv.cfg").read_text(encoding="utf-8")
    if "include-system-site-packages = true" not in config:
        raise RuntimeError("Existing .venv-gfpgan must inherit the project's Torch installation.")
    env = dict(os.environ, BASICSR_EXT="False", BASICSR_JIT="False", PYTHONIOENCODING="utf-8")
    checked([PYTHON, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "--retries", "1",
             "--timeout", "20", "-r", ROOT / "requirements-gfpgan.txt"], env=env)
    checked([PYTHON, "-m", "tools.setup_gfpgan", "--inside-env"], env=env)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"GFPGAN setup incomplete: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
