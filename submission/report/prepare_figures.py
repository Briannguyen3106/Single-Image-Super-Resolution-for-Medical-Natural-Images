"""Refresh checksums for the self-contained report after regenerating figures.

Use tools/render_mri_figures.py for the IXI panels.
The natural-image figures include archived captures from the original runs.
"""
from pathlib import Path
import hashlib
import json
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest_path = HERE / "evidence_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["selected_face"]["test_report"] = "submission/results/face50k/final_report.json"
    benchmark = json.loads((ROOT / "submission/results/evaluation/face50k_benchmark/benchmark_summary.json").read_text())
    manifest["benchmark_checkpoints"] = {m["method"]: m["sha256"] for m in benchmark["model_load"]}
    tracked = subprocess.check_output(["git", "ls-files", "-z", "submission/results", "models",
                                       "local_sr", "training", "tools"], cwd=ROOT, text=True)
    manifest["sources"] = [{"path": name, "sha256": sha(ROOT / name)}
                           for name in tracked.split("\0") if name and (ROOT / name).is_file()]
    manifest["assets"] = [{"name": path.name, "sha256": sha(path)}
                          for path in sorted((HERE / "figures").iterdir()) if path.is_file()]
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
