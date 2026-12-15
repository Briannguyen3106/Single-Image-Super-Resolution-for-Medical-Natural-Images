"""Analyze saved validation metrics only; never load a model or start training."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SESSION = ROOT / "outputs/runs/face_sr/fb0a02ab3aa6650fac5fd67c/sessions/intake_20261212T013541Z_4cde5256"


def main():
    source = SESSION / "analysis.json"
    rows = json.loads(source.read_text("utf-8"))["recorded_validation"]
    assert [r["step"] for r in rows] == [0, 5000, 10000, 15000, 20000]
    base, penultimate, last = rows[0], rows[-2], rows[-1]
    keys = ["face_nme", "face_LPIPS", "natural_LPIPS"]
    scenarios = []
    for weights in [(.5, .4, .1), (.6, .3, .1), (.7, .2, .1), (.8, .1, .1)]:
        scores = [{"step": row["step"], "score": sum(w * row[k] / base[k] for w, k in zip(weights, keys))}
                  for row in rows]
        scenarios.append({"weights": dict(zip(keys, weights)), "scores": scores,
                          "best_recorded_step": min(scores, key=lambda x: x["score"])["step"]})
    logs = [json.loads(line) for line in (SESSION / "payload/training.jsonl").read_text("utf-8").splitlines() if line.strip()]
    result = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "normalization": "Each metric divided by its fixed G145k validation baseline; lower is better.",
              "role": "Post-hoc decision analysis; not a published metric or an implemented training policy.",
              "proposed_weights": {"face_nme": .7, "face_LPIPS": .2, "natural_LPIPS": .1},
              "scenarios": scenarios,
              "change_15k_to_20k_percent": {k: (last[k] / penultimate[k] - 1) * 100 for k in keys + ["nose_nme"]},
              "change_10k_to_20k_NME_percent": (last["face_nme"] / rows[2]["face_nme"] - 1) * 100,
              "training_log_rows": len(logs), "last_training_step": logs[-1]["step"], "last_lr": logs[-1]["lr"],
              "recommendation": "Keep web last20k option; do not extend the same recipe now. Evaluate last20k on held-out test before final claims.",
              "training_code_changed": False, "new_model_inference_or_training": False}
    output = SESSION / "selection_review.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps({"output": str(output.relative_to(ROOT)), "proposed": scenarios[2],
                      "change_15k_to_20k_percent": result["change_15k_to_20k_percent"], "last_lr": logs[-1]["lr"]}))


if __name__ == "__main__":
    main()
