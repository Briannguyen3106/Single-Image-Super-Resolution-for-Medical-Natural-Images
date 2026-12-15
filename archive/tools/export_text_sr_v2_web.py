"""Export only G from the audited v2 last checkpoint; never export best0 as the new trial."""
import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "cd769562ded56654083a6c1b"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    run = ROOT / "outputs/runs/text_sr_v2" / RUN_ID
    candidates = list(run.glob("sessions/*/intake.json"))
    assert len(candidates) == 1, "Choose an audited session explicitly if multiple exports exist."
    intake_path = candidates[0]
    intake = json.loads(intake_path.read_text("utf-8"))
    session = intake_path.parent
    source = session / "payload/last.pt"
    manifest = json.loads((session / "payload/bundle_manifest.json").read_text("utf-8"))
    assert sha(source) == manifest["files"]["last.pt"]["sha256"]
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    assert checkpoint["kind"] == "text_sr_v2_resume_v1" and checkpoint["step"] == 20000
    assert checkpoint["run_id"] == RUN_ID and not checkpoint["pending_validation"]
    assert all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in checkpoint["model"].values())
    provenance = {"precision":"IEEE_FP32", "ema":False,
                  "reference_commit":"b638e0e09efa150293423adab6f47a335fb8cd1a",
                  "source_checkpoint":"last.pt", "source_last_sha256":sha(source),
                  "source_archive_sha256":intake["source"]["sha256"],
                  "G_initialization_sha256":checkpoint["fingerprints"]["g_sha256"],
                  "validation_status":"Not accepted as a general upgrade; user requested an optional web trial."}
    export = {"kind":"text_sr_v2_G_inference_v1", "model":checkpoint["model"],
              "step":20000, "run_id":RUN_ID, "config":checkpoint["config"],
              "metrics":checkpoint["history"][-1]["metrics"], "inference":provenance}
    target = session / "exports/srgan_text20k.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        restored = torch.load(target, map_location="cpu", weights_only=True)
        assert restored["inference"] == provenance and restored["step"] == 20000
    else:
        torch.save(export, target)
        restored = torch.load(target, map_location="cpu", weights_only=True)
    assert set(restored["model"]) == set(checkpoint["model"])
    assert all(torch.equal(restored["model"][k],v) for k,v in checkpoint["model"].items())
    info = {"path":target.relative_to(ROOT).as_posix(),"sha256":sha(target),"bytes":target.stat().st_size,
            "step":20000,"run_id":RUN_ID,"weights_equal_to_last":True,"inference_executed":False,**provenance}
    (target.parent / "web_export.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(info,ensure_ascii=False))


if __name__ == "__main__":
    main()
