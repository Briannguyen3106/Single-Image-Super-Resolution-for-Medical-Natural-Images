"""One quiet command: fixed-model evaluation -> generated report -> submission refresh."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from render_evaluation import render_report

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/DIV2K")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/evaluation/final_20261210")
    parser.add_argument("--reuse-completed", action="store_true", help="render/package an existing complete run, no inference")
    parser.add_argument("--wait-for-completion", action="store_true", help="with --reuse-completed, wait for an already running evaluator")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT.resolve()):
        raise SystemExit("Keep evaluation output inside the project so submission provenance remains relative.")
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "pipeline.log"
    try:
        with log_path.open("a", encoding="utf-8") as log:
            if args.wait_for_completion:
                if not args.reuse_completed:
                    raise ValueError("--wait-for-completion requires --reuse-completed")
                lock = output / "all.lock"
                started_at = lock.stat().st_mtime if lock.exists() else 0
                deadline = time.monotonic() + 7200
                while lock.exists():
                    if time.monotonic() > deadline:
                        raise TimeoutError("Evaluation did not finish within2hours; results and rows are preserved.")
                    time.sleep(2)
                summary = output / "summary.json"
                if not summary.exists() or summary.stat().st_mtime < started_at:
                    raise RuntimeError("The running evaluation stopped without a new complete summary; inspect task logs.")
            if not args.reuse_completed:
                result = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "tools/evaluate_project.py"),
                    "--task", "all", "--data-root", str(args.data_root.resolve()), "--output", str(output)],
                    cwd=ROOT, stdout=log, stderr=log)
                if result.returncode:
                    raise RuntimeError("Evaluation failed; see task logs. Successful image rows can be resumed.")
            config = json.loads((output / "quality_config.json").read_text("utf-8"))
            current = hashlib.sha256((ROOT / "tools/evaluate_project.py").read_bytes()).hexdigest()
            if config["implementation_sha256"] != current:
                raise RuntimeError("Completed run belongs to a different evaluator version; use a new output.")
            report = ROOT / "docs/reviews/2026-12-10-final-evaluation.md"
            prefix = os.path.relpath(output, report.parent).replace(os.sep, "/")
            report.write_bytes(render_report(output, prefix, "../../tools").encode("utf-8"))
            env = dict(os.environ, SR_EVALUATION_DIR=str(output))
            result = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "tools/build_submission.py")],
                                    cwd=ROOT, stdout=log, stderr=log, env=env)
            if result.returncode:
                raise RuntimeError("Report generated, but submission refresh stopped; see pipeline.log (manual edits are preserved).")
        result = {"status": "complete", "report": str(report), "submission": str(ROOT / "submission"),
                  "results": str(output), "new_training": False, "log": str(log_path)}
        (output / "pipeline_summary.json").write_bytes((json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except Exception as error:
        with log_path.open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)
        print(json.dumps({"status": "failed", "error": str(error), "log": str(log_path)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
