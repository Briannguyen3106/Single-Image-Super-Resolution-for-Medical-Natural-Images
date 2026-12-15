"""Install pinned author assets into the existing GFPGAN environment; no pip changes."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from local_sr import codeformer_assets, face_assets
from local_sr.codeformer import CodeFormerRunner


def download_assets(directory=codeformer_assets.WEIGHTS):
    directory.mkdir(parents=True, exist_ok=True)
    try:
        return codeformer_assets.asset_manifest(directory)
    except RuntimeError:
        pass
    entries = {}
    for name, url in codeformer_assets.ASSETS.items():
        target = directory / name
        partial = directory / (name + ".part")
        limit = 600 * 1024 * 1024 if name.endswith(".pth") else 1024 * 1024
        print(f"Downloading {name} from {url}", flush=True)
        try:
            with urllib.request.urlopen(url, timeout=30) as response, partial.open("wb") as stream:
                total = 0
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > limit:
                        raise RuntimeError(f"Unexpected asset size: {name}")
                    stream.write(chunk)
            if not total:
                raise RuntimeError(f"Empty asset: {name}")
            if name.endswith(".py"):
                ast.parse(partial.read_text(encoding="utf-8"), filename=name)
            if name == "LICENSE" and "S-Lab" not in partial.read_text(encoding="utf-8"):
                raise RuntimeError("Unexpected CodeFormer license")
            partial.replace(target)
            entries[name] = {"source_url": url, "bytes": total, "sha256": face_assets.sha256(target)}
        finally:
            partial.unlink(missing_ok=True)
    manifest = {
        "repository": codeformer_assets.REPOSITORY, "source_ref": codeformer_assets.SOURCE_REF,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "hash_note": "Local SHA256 recorded at first download from official URL; not author-published hashes",
        "assets": entries,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return codeformer_assets.asset_manifest(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only report readiness; do not download/load")
    args = parser.parse_args()
    if args.check:
        status = codeformer_assets.readiness()
        print(json.dumps(status, ensure_ascii=False))
        return 0 if status["ready"] else 1
    face_assets.dependency_versions()
    face_assets.asset_manifest()
    download_assets()
    print("Verifying strict CPU checkpoint load and shared face helpers (no inference)...", flush=True)
    runner = CodeFormerRunner(device="cpu")
    runner._load()
    marker = {"manifest_sha256": face_assets.sha256(codeformer_assets.WEIGHTS / "manifest.json"),
              "verified_at": datetime.now(timezone.utc).isoformat(),
              "python": sys.executable, "verification": "strict CPU load; no inference",
              "provenance": runner.provenance()}
    (codeformer_assets.WEIGHTS / "setup_verified.json").write_text(
        json.dumps(marker, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("CodeFormer ready. Restart start_local_web.cmd, then Ctrl+F5 in the browser.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ImportError, ValueError, KeyError) as error:
        print(f"Setup failed: {error}", file=sys.stderr)
        raise SystemExit(1)
