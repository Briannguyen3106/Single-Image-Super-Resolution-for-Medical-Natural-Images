"""Continuation policy; only saved validation metrics, no model execution."""

import math

WEIGHTS = {"face_nme": 0.7, "face_LPIPS": 0.2, "natural_LPIPS": 0.1}


def learning_rate(config, step):
    start, end = config["schedule_start"], config["total_updates"]
    if not start <= step <= end or end <= start:
        raise ValueError("Step ngoài giai đoạn continuation.")
    t = (step - start) / (end - start)
    return config["minimum_lr"] + (config["lr"] - config["minimum_lr"]) * 0.5 * (
        1 + math.cos(math.pi * t)
    )


def score(metrics, baseline, weights):
    values = {
        "face_nme": metrics["face"]["face_nme"],
        "face_LPIPS": metrics["face"]["LPIPS"],
        "natural_LPIPS": metrics["natural"]["LPIPS"],
    }
    reference = {
        "face_nme": baseline["face"]["face_nme"],
        "face_LPIPS": baseline["face"]["LPIPS"],
        "natural_LPIPS": baseline["natural"]["LPIPS"],
    }
    if (
        set(weights) != set(WEIGHTS)
        or abs(sum(weights.values()) - 1) > 1e-10
        or min(weights.values()) <= 0
    ):
        raise ValueError("Hệ số chọn checkpoint không hợp lệ.")
    if not all(math.isfinite(v) and v >= 0 for v in values.values()) or not all(
        math.isfinite(v) and v > 0 for v in reference.values()
    ):
        raise ValueError("Metric không hữu hạn hoặc baseline không dương.")
    return sum(weights[k] * values[k] / reference[k] for k in weights)


def acceptance(baseline, candidate, best, weights):
    f, b = candidate["face"], baseline["face"]
    checks = {
        "complete": bool(candidate.get("complete")),
        "same_cases": candidate.get("coverage") == baseline.get("coverage"),
        "hr_targets_reliable": f["hr_point_coverage"] >= 0.8,
        "face_structure_preserved": f["face_nme"] <= b["face_nme"] + 1e-6,
        "nose_preserved": f["nose_nme"] <= b["nose_nme"] + 1e-6,
        "eyes_preserved": f["eyes_nme"] <= b["eyes_nme"] + 1e-6,
        "mouth_preserved": f["mouth_nme"] <= b["mouth_nme"] + 1e-6,
        "failures_preserved": f["sr_point_failure_rate"]
        <= b["sr_point_failure_rate"] + 1e-6,
    }
    for size, row in baseline["face_by_lr_size"].items():
        checks["structure_lr" + size] = (
            candidate["face_by_lr_size"][size]["face_nme"] <= row["face_nme"] + 1e-6
        )
    candidate_score, best_score = (
        score(candidate, baseline, weights),
        score(best, baseline, weights),
    )
    checks["weighted_score_improved"] = candidate_score < best_score - 1e-10
    return (
        all(checks.values()),
        checks,
        {"candidate": candidate_score, "best_before": best_score},
    )
