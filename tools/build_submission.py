"""Assemble a reviewable submission snapshot; never move/delete original work.

Only curated files are copied. No notebook execution, model inference or training.
Refuse to overwrite manual edits in a previously built submission.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import textwrap

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "submission"
SR = Path("outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/payload")
GAN_WEB = Path("outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261123T030650Z_u0169957/payload")
GAN = Path("outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261125T171208Z_u0400000/payload")
FACE = Path("outputs/runs/face_sr/45341c03c2e84c50ca440e91")
FACE_RUN = FACE / "sessions/intake_20261213T165547Z_a4d50d1e/payload"
FINAL_EVAL = Path("outputs/evaluation/final_20261215_submission")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def markdown(content):
    return textwrap.dedent(content).strip() + "\n"


def main():
    assert DEST.resolve().is_relative_to(ROOT.resolve())
    old_manifest = DEST / "MANIFEST.json"
    old = json.loads(old_manifest.read_text("utf-8")) if old_manifest.exists() else {}
    owned = {x["path"]: x for x in old.get("files", [])}
    # Complete preflight before any writes: preserve manual changes in staging.
    if DEST.exists():
        for p in DEST.rglob("*"):
            if not p.is_file() or p == old_manifest or "__pycache__" in p.parts:
                continue
            rel = p.relative_to(DEST).as_posix()
            # Running the packaged demo creates user uploads/results here. Preserve
            # them in place, but never treat them as curated submission source.
            if rel.startswith(("source/outputs/local_web/", "report/", "slides/")):
                continue
            if rel not in owned or sha(p) != owned[rel]["sha256"]:
                raise SystemExit(f"Submission contains an untracked/edited file; preserve it first: {rel}")

    files = {}

    def copy(source, target=None, role="source"):
        src = ROOT / source
        if not src.is_file():
            raise FileNotFoundError(src)
        rel = Path(target) if target else Path("source") / source
        files[rel.as_posix()] = (src, None, role)

    def write(target, content, role="documentation"):
        files[Path(target).as_posix()] = (None, markdown(content).encode("utf-8"), role)

    for name in ["__init__.py", "__main__.py", "app.py", "inference.py", "model_arch.py", "reference.py", "LICENSE.BasicSR.txt",
                 "portrait.py", "portrait_worker.py", "vendor/__init__.py", "vendor/restoreformerpp.py", "vendor/LICENSE.RestoreFormerPlusPlus.txt"]:
        copy(Path("local_sr") / name)
    for p in sorted((ROOT / "local_sr/static").rglob("*")):
        if p.is_file():copy(p.relative_to(ROOT))
    for name in ["start_local_web.cmd", "requirements-local-web.txt", "requirements-evaluation.txt", "pytest.ini",
                 "lesson_24_msrresnet_baseline_kaggle.ipynb", "lesson_25_msrgan_kaggle.ipynb"]:
        copy(name)
    for name in ["test_local_sr.py", "test_local_sr_store.py", "test_local_sr_selection_reference.py",
                 "test_local_sr_main_scope.py", "test_evaluate_project.py"]:
        copy(Path("tests") / name)
    for name in ["evaluate_project.py", "render_evaluation.py", "plot_training_curves.py"]:
        copy(Path("tools") / name)
    for p in (ROOT / "data/splits").glob("*.json"):copy(p.relative_to(ROOT),role="dataset_split")
    for p in [SR/"best.pt", GAN_WEB/"best.pt"]:copy(p,role="inference_checkpoint")
    copy(FACE/"inference/best50k.pt", role="inference_checkpoint")
    copy(FACE/"inference/manifest.json", role="checkpoint_provenance")
    for split,image_id in [("train","0001"),("valid","0801"),("valid","0860")]:
        for rel in [f"DIV2K_{split}_HR/{image_id}.png",f"DIV2K_{split}_LR_bicubic/X4/{image_id}x4.png"]:
            copy(Path("data/DIV2K")/rel,role="demo_dataset_sample")
    for name in ["lesson25_best995k_pretrain_input.zip","lesson25_pretrain_manifest.json","lesson24_input_manifest.json"]:
        copy(Path("deliverables/kaggle")/name,Path("source/training_inputs")/name,"training_input")

    rows=[]
    for label,payload,step,criterion in [("srresnet",SR,995000,"max_PSNR"),("srgan",GAN,145000,"min_LPIPS")]:
        history=json.loads((ROOT/payload/"history.json").read_text("utf-8"))
        best=next(r for r in history if r["step"]==step)
        base=Path("results")/label
        for name in ["config.json","runtime.json","reference.json","status.json","history.json","split.json","data_source.json"]:
            copy(payload/name,base/name,"recorded_training_evidence")
        copy(payload/best["metrics_dir"]/"per_image.csv",base/"best_per_image.csv","recorded_metrics")
        for p in sorted((ROOT/payload/best["metrics_dir"].replace("metrics/","previews/")).glob("*.png")):
            copy(p.relative_to(ROOT),base/"best_previews"/p.name,"recorded_preview")
        for p in sorted((ROOT/payload).glob("source*")):
            copy(p.relative_to(ROOT),Path("source/training_executed")/label/p.name,"executed_source_snapshot")
        rows.append({"model":label,"selected_step":step,"selection":criterion,
                     **{k:best[k] for k in ["PSNR_dB","SSIM","LPIPS"]},"evaluation_set":"DIV2K internal validation50"})
    from io import StringIO
    stream=StringIO(newline="");writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write("results/metrics_summary.csv",stream.getvalue(),"derived_from_existing_history")

    evaluation=ROOT/"outputs/evaluation/final_20261210"
    for name in ["recorded_validation.json","recorded_validation.csv","quality_config.json","quality_summary.json",
                 "quality_summary.csv","quality_per_image.csv","benchmark_summary.json","benchmark_summary.csv","benchmark_samples.csv"]:
        copy((evaluation/name).relative_to(ROOT),Path("results/evaluation")/name,"recorded_evaluation")
    for name in ["benchmark_summary.json", "benchmark_summary.csv", "benchmark_samples.csv"]:
        copy(FINAL_EVAL/name, Path("results/evaluation/face50k_benchmark")/name, "recorded_benchmark")
    for name in ["0801.png", "0860.png", "0900.png", "summary.json"]:
        copy(FINAL_EVAL/"div2k_previews"/name, Path("results/evaluation/face50k_previews")/name, "recorded_preview")
    copy(FACE_RUN/"final_report.json", "results/face50k/final_report.json", "recorded_evaluation")
    for case in ("baseline_final_test", "best_final_test"):
        for name in ("complete.json", "face_per_case.csv", "natural_per_image.csv"):
            copy(FACE_RUN/"evaluation"/case/name, Path("results/face50k")/case/name, "recorded_evaluation")
    face_source = Path("training/face_sr")
    for name in ("face_models.py", "face_workflow.py", "face_data.py", "face_evaluation.py", "model_arch.py",
                 "fan68_arch.py", "fan98_arch.py", "config.json", "asset_manifest.json", "LICENSE.BasicSR.txt",
                 "LICENSE.FaceXLib.txt", "LICENSE.FAN.txt", "continue_50k/continuation.py",
                 "continue_50k/config.json", "continue_50k/policy.py"):
        copy(face_source/name, Path("source/training_executed/face_sr")/name, "executed_source_snapshot")
    for directory in ["figures","previews"]:
        for p in sorted((evaluation/directory).rglob("*")):
            if p.is_file():copy(p.relative_to(ROOT),Path("results/evaluation")/p.relative_to(evaluation),"recorded_figure")
    for name in ["browser.json","browser.png"]:
        copy(Path("outputs/local_web_validation/final_scope_20261211")/name,Path("results/web")/name,"UI_verification")
    smoke = FINAL_EVAL/"packaged_demo.json"
    if (ROOT/smoke).is_file():
        copy(smoke, "results/web/packaged_demo.json", "HTTP_verification")
    for p in (ROOT/"tools/submission_templates").rglob("*.md.in"):
        target=Path(p.relative_to(ROOT/"tools/submission_templates").as_posix()[:-3])
        copy(p.relative_to(ROOT),target,"documentation")
    from render_evaluation import render_report
    write("docs/EVALUATION.md", render_report(evaluation) + "\n\n## SRGAN-Face 50k\n\n"
          "[Chất lượng](../results/face50k/final_report.json), "
          "[bảng benchmark chung](../results/evaluation/face50k_benchmark/benchmark_summary.csv) "
          "và [các lần đo](../results/evaluation/face50k_benchmark/benchmark_samples.csv).\n")
    # Track final authoring files in place. Exclude work-in-progress render and TeX cache directories.
    for directory in ("report", "slides"):
        base = DEST/directory
        for p in base.rglob("*"):
            rel = p.relative_to(base)
            allowed = (len(rel.parts) == 1 and p.suffix in (".pdf", ".pptx", ".tex", ".json", ".py", ".md", ".ps1", ".mjs")
                       or rel.parts[0] in ("figures", "sections"))
            if allowed and p.is_file() and (p.name != "README.md" or Path(directory, p.name).as_posix() not in files):
                copy(p.relative_to(ROOT), Path(directory)/rel, "report_or_slides")

    assert sha(ROOT/SR/"best.pt")=="be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664"
    assert sha(ROOT/GAN_WEB/"best.pt")=="3f3902404cb7a3667b046097901f7de8de1d371f877a7cc67f5151e971229d33"
    assert sha(ROOT/FACE/"inference/best50k.pt")=="9c6bdec28ae25b1e45f9f1c737ef79c2fc099fa82c16a859cb54125ecedd96ff"
    entries=[]
    for rel,(src,content,role) in sorted(files.items()):
        target=DEST/rel
        assert target.resolve().is_relative_to(DEST.resolve())
        target.parent.mkdir(parents=True,exist_ok=True)
        if src is not None:
            if src.resolve()!=target.resolve():shutil.copy2(src,target)
        else:target.write_bytes(content)
        entries.append({"path":rel,"bytes":target.stat().st_size,"sha256":sha(target),
                        "source":src.relative_to(ROOT).as_posix() if src else "generated_from_recorded_results","role":role})
    manifest={"kind":"sr_project_submission_staging_v1","date":"2026-12-15","status":"srgan_face50k_snapshot",
              "default_method":"srgan_face50k",
              "selected_models":{"srgan_face50k":50000,"srgan":145000,"srresnet":995000,"bicubic":None},
              "originals_moved_or_deleted":False,"training_or_inference_executed":False,
              "includes_separately_executed_final_evaluation":True,
              "mutable_runtime_excluded_from_manifest":"source/outputs/local_web/",
              "files":entries,"total_bytes":sum(r["bytes"] for r in entries)}
    old_manifest.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"folder":str(DEST),"files":len(entries),"MiB":round(manifest["total_bytes"]/1024**2,2)},ensure_ascii=False))


if __name__=="__main__":main()
