"""Audit local report dependencies and, when present, the compiled PDF.

No notebook execution, model inference, training, or benchmarking is performed.
"""
from pathlib import Path
import hashlib
import csv
import json
import re
import subprocess
import sys
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
files = sorted(HERE.glob("*.tex")) + sorted((HERE / "sections").glob("*.tex"))
text = "\n".join(p.read_text("utf-8") for p in files)
official_title = "Single-Image Super-Resolution for Medical/Natural Images"
assert f"pdftitle={{{official_title}}}" in text, "Incorrect official PDF title"
assert "chapterlead" not in text, "Question-led chapter introduction remains"
assert "Questions guiding the report" not in text, "Question-led outline remains"
assert not re.search(r"\\(?:chapter|section|subsection)\{[^}]*\?", text), "Question-form heading remains"
labels = re.findall(r"\\label\{([^}]+)\}", text)
refs = re.findall(r"\\(?:eqref|ref)\{([^}]+)\}", text)
cites = [c.strip() for group in re.findall(r"\\cite\{([^}]+)\}", text) for c in group.split(",")]
bib = re.findall(r"\\bibitem\{([^}]+)\}", text)
assert len(labels) == len(set(labels)), "Duplicate labels"
assert set(refs) <= set(labels), f"Unresolved labels: {set(refs)-set(labels)}"
assert set(cites) <= set(bib), f"Unresolved citations: {set(cites)-set(bib)}"
for name in re.findall(r"\\input\{([^}]+)\}", text):
    assert (HERE / (name + ".tex")).is_file(), name
images = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text)
for name in images:
    assert (HERE / "figures" / name).is_file(), name

manifest = json.loads((HERE / "evidence_manifest.json").read_text("utf-8"))
for item in manifest["sources"]:
    path = ROOT / item["path"]
    if "git_revision" in item:
        object_spec = f'{item["git_revision"]}:{item["path"]}'
        contents = subprocess.check_output(["git", "show", object_spec], cwd=ROOT)
    else:
        contents = path.read_bytes()
    assert hashlib.sha256(contents).hexdigest() == item["sha256"], path
for item in manifest["assets"]:
    path = HERE / "figures" / item["name"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], path

# Verify the current five-model HTTP evidence against its original samples,
# exact checkpoint digests, input dimensions and numbers presented in LaTeX.
service = json.loads((ROOT/'submission/results/web/service_latency_all_models.json').read_text('utf-8'))
models = json.loads((ROOT/'models/manifest.json').read_text('utf-8'))['models']
assert {r['method'] for r in service['workloads']} == set(models)
assert service['repeats_per_method'] == 10 and service['warmups_per_method'] == 2
for row in service['workloads']:
    assert row['output_size'] == [s*4 for s in row['input_size']]
    samples = [r for r in row['samples'] if not r['warmup']]
    assert len(samples) == 10 and len(row['samples']) == 12
    assert all(r['checkpoint_sha256'] == models[row['method']]['sha256'] for r in row['samples'])
    for key in ('runner_ms','upload_to_png_download_ms'):
        assert abs(statistics.median(r[key] for r in samples)-row['median'][key]) < 1e-9
        assert row['range'][key] == [min(r[key] for r in samples),max(r[key] for r in samples)]
        digits = 1 if key == 'runner_ms' else 2
        assert f"{row['median'][key]:.{digits}f}" in text
        if key == 'upload_to_png_download_ms':
            lo, hi = row['range'][key]
            assert f'{lo:.2f}--{hi:.2f}' in text
    assert hashlib.sha256((ROOT/row['input']).read_bytes()).hexdigest() == row['input_sha256']
for model in models.values():
    assert hashlib.sha256((ROOT/'models'/model['file']).read_bytes()).hexdigest() == model['sha256']

paired = json.loads((ROOT/'submission/results/face50k/feedback_paired_analysis.json').read_text('utf-8'))
for info in paired['sources'].values():
    assert hashlib.sha256((ROOT/info['path']).read_bytes()).hexdigest() == info['sha256']
assert paired['detector']['SRGAN']['failed_points'] == 2
assert paired['aggregate_detector']['srresnet_best995k']['failed_points_derived_from_aggregate'] == 8
assert paired['aggregate_detector']['control_no_hm_20k_faces']['failed_points_derived_from_aggregate'] == 0
assert paired['comparisons']['Face50k_minus_Face20k']['overall']['face_nme']['ci95'][1] < 0
worst_face = paired['worst_face50k_vs_srgan'][0]
assert worst_face['id'] == 68808 and worst_face['lr_size'] == 12
assert all(f"{worst_face[k]:.5f}" in text for k in ('srgan_nme','face50k_nme','srgan_lpips','face50k_lpips'))

snapshot = json.loads((HERE/'source_snapshot.json').read_text('utf-8'))
for rel, expected in snapshot['files'].items():
    h = hashlib.sha256()
    with (ROOT/rel).open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''): h.update(chunk)
    assert h.hexdigest() == expected, f'Snapshot changed: {rel}'
assert hashlib.sha256(json.dumps(snapshot['files'],sort_keys=True,separators=(',',':')).encode()).hexdigest() == snapshot['content_sha256']

from PIL import Image
for layout in manifest.get("panel_layouts", []):
    with Image.open(HERE / "figures" / layout["asset"]) as panel:
        panel=panel.convert("RGB")
        for col in range(layout["columns"]-1):
            left=layout["outer_padding"]+col*(layout["cell_width"]+layout["gutter_width"])+layout["cell_width"]
            top=layout["image_top"]
            gutter=panel.crop((left,top,left+layout["gutter_width"],top+layout["image_height"]))
            assert gutter.getextrema()==((255,255),(255,255),(255,255)), layout

quality=json.loads((ROOT / "submission/results/evaluation/quality_summary.json").read_text("utf-8"))
assert quality["n_images"] == 100
for model in quality["models"]:
    for metric in ("PSNR_dB", "SSIM", "LPIPS"):
        assert f"{model[metric]:.4f}" in text, (model["method"], metric)
selected = manifest["selected_face"]
assert selected["display_name"] == "SRGAN-Face" and selected["step"] == 50000
inference_manifest_path = ROOT / "outputs/runs/face_sr/45341c03c2e84c50ca440e91/inference/manifest.json"
inference_manifest = json.loads(inference_manifest_path.read_text("utf-8"))
assert inference_manifest["step"] == selected["step"]
assert inference_manifest["run_id"] == selected["run_id"]
assert hashlib.sha256((ROOT/inference_manifest["checkpoint"]).read_bytes()).hexdigest() == selected["checkpoint_sha256"]
final_path = ROOT / selected["test_report"]
final = json.loads(final_path.read_text("utf-8"))
assert final["best_step"] == 50000 and final["test_used_for_checkpoint_selection"] is False
baseline, adapted = final["baseline"], final["selected"]
for record, folder in [(baseline, "baseline_final_test"), (adapted, "best_final_test")]:
    assert record["complete"] and record["coverage"] == {"faces": 5000, "natural": 100}
    for group, filename, count, identifiers in [
            ("face", "face_per_case.csv", 5000, set(range(65000, 70000))),
            ("natural", "natural_per_image.csv", 100, set(range(801, 901)))]:
        with (final_path.parent / "evaluation" / folder / filename).open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == count and {int(row["id"]) for row in rows} == identifiers
        for metric in ["PSNR_dB", "SSIM", "LPIPS"] + (["face_nme", "nose_nme"] if group == "face" else []):
            mean = sum(float(row[metric]) for row in rows) / count
            assert abs(mean-record[group][metric]) < 1e-9, (folder, group, metric)
        if group == "face":
            assert all(sum(int(row["lr_size"]) == side for row in rows) == 1250 for side in [12,16,24,32])
    for metric, decimals in [("face_nme",5),("nose_nme",5),("PSNR_dB",4),("SSIM",4),("LPIPS",5)]:
        assert f"{record['face'][metric]:.{decimals}f}" in text, (folder, metric)
for metric in ["PSNR_dB", "SSIM", "LPIPS"]:
    assert f"{adapted['natural'][metric]:.4f}" in text, metric
base_rows = list(csv.DictReader((final_path.parent / "evaluation/baseline_final_test/face_per_case.csv").open(encoding="utf-8", newline="")))
face_rows = list(csv.DictReader((final_path.parent / "evaluation/best_final_test/face_per_case.csv").open(encoding="utf-8", newline="")))
base_by_id = {row["id"]: row for row in base_rows}
improved = sum(float(row["face_nme"]) < float(base_by_id[row["id"]]["face_nme"]) for row in face_rows)
assert improved == 4239 and "4,239" in text
for side in (12, 16, 24, 32):
    scores = [sum(float(row["face_nme"]) for row in records if int(row["lr_size"]) == side) / 1250
              for records in (base_rows, face_rows)]
    reduction = 100 * (1 - scores[1] / scores[0])
    assert f"{side} & {scores[0]:.5f} & {scores[1]:.5f} & {reduction:.1f}\\%" in text
benchmark_dir = ROOT / "submission/results/evaluation/face50k_benchmark"
benchmark = json.loads((benchmark_dir / "benchmark_summary.json").read_text("utf-8"))
with (benchmark_dir / "benchmark_samples.csv").open(encoding="utf-8", newline="") as handle:
    samples = list(csv.DictReader(handle))
from statistics import median
methods = ("bicubic", "srresnet", "srgan", "srgan_face50k")
sizes = (64, 128, 256)
assert {(r["method"], r["lr_size"]) for r in benchmark["cases"]} == {(m, s) for m in methods for s in sizes}
assert len(samples) == 60 and benchmark["warmup_per_case"] == 2 and benchmark["repeats_per_case"] == 5
for case in benchmark["cases"]:
    series = [float(s["seconds"]) for s in samples
              if s["method"] == case["method"] and int(s["lr_width"]) == case["lr_size"]]
    assert len(series) == 5 and abs(median(series)*1000 - case["median_ms"]) < 1e-8
    assert f"{case['median_ms']:.2f} / {case['p95_ms']:.2f}" in text
    if case["method"] != "bicubic":
        assert case["execution"] == "full_image"
        assert f"{case['cuda_peak_allocated_bytes']/2**20:.1f}" in text
    assert f"{case['process_rss_peak_bytes']/2**20:.1f}" in text
assert next(r for r in benchmark["model_load"] if r["method"] == "srgan_face50k")["sha256"] == selected["checkpoint_sha256"]
gallery_dir = ROOT / "submission/results/evaluation/face50k_previews"
gallery = json.loads((gallery_dir / "summary.json").read_text("utf-8"))
assert gallery["checkpoint_sha256"] == selected["checkpoint_sha256"]
assert [r["id"] for r in gallery["cases"]] == ["0801", "0860", "0900"]
for crop in gallery["cases"]:
    with Image.open(gallery_dir / crop["file"]) as im:
        assert im.size == (256, 256)
    assert hashlib.sha256((gallery_dir / crop["file"]).read_bytes()).hexdigest() == crop["sha256"]
initial_validation_path = next(s["path"] for s in manifest["sources"] if "/baseline_validation/complete.json" in s["path"])
selected_validation_path = next(s["path"] for s in manifest["sources"] if "/update_0050000/complete.json" in s["path"])
initial_validation = json.loads((ROOT/initial_validation_path).read_text("utf-8"))
selected_validation = json.loads((ROOT/selected_validation_path).read_text("utf-8"))
assert selected_validation["coverage"] == {"faces":5000,"natural":50}
selection_score = sum(w*selected_validation[group][key]/initial_validation[group][key]
                      for w,group,key in [(0.7,"face","face_nme"),(0.2,"face","LPIPS"),(0.1,"natural","LPIPS")])
assert f"{selection_score:.6f}" in text
assert "\\newcommand{\\Gbase}{\\model{SRGAN}}" in text
assert "\\newcommand{\\Gface}{\\model{SRGAN-Face}}" in text
for stale in ["Not yet reported", "no verified output", "has not yet completed a separate final test",
              "reserved-test evaluation", "G20k", "G145k"]:
    assert stale not in text, f"Stale report claim or display name: {stale}"
changes = {"face_nme_percent": 100*(adapted["face"]["face_nme"]/baseline["face"]["face_nme"]-1),
           "face_lpips_percent":100*(adapted["face"]["LPIPS"]/baseline["face"]["LPIPS"]-1),
           "natural_lpips_percent":100*(adapted["natural"]["LPIPS"]/baseline["natural"]["LPIPS"]-1)}
result = {"source_files": len(files), "labels": len(labels), "citations": len(set(cites)),
          "latex_source_sha256": {p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
          "figures_used": len(images), "source_and_asset_hashes_verified": True,
          "white_gutter_regions_verified": len(manifest.get("panel_layouts", [])),
          "adaptation_change_percent": changes, "training_executed": False,
          "adaptation_metric_population": "FFHQ test5000 and DIV2K official100",
          "selected_face_step": selected["step"],
          "selected_face_name": selected["display_name"],
          "final_CSV_means_and_partitions_verified": True,
          "selected_checkpoint_hash_verified": True,
          "validation_selection_score": selection_score,
          "inference_executed_by_audit": False, "benchmark_executed_by_audit": False,
          "recorded_benchmark_cases_verified": len(benchmark["cases"]),
          "recorded_gallery_crops_verified": len(gallery["cases"]),
          "five_model_service_benchmark_verified": True,
          "paired_face_analysis_sources_verified": True,
          "source_snapshot_sha256": snapshot['content_sha256'],
          "pdf_checked": False}
pdf = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else HERE / "report.pdf"
if pdf.is_file():
    try:
        from pypdf import PdfReader
    except ImportError:
        import pdfplumber
        with pdfplumber.open(pdf) as document:
            pages=[page.extract_text() or "" for page in document.pages]
            title=document.metadata.get("Title")
    else:
        reader=PdfReader(pdf)
        pages=[page.extract_text() or "" for page in reader.pages]
        title=reader.metadata.title
    joined="\n".join(pages)
    assert title == official_title, "Incorrect compiled PDF title"
    cover_text = re.sub(r"\s+", " ", pages[0])
    assert official_title in cover_text, "Official title missing from compiled cover"
    for phrase in ["202400094", "202400111", "202400093", "202416739", "29.0144", "0.1254", "194.30", "598.5", "53.6"]:
        assert phrase in joined, phrase
    assert not re.search(r"\?\?",joined), "Unresolved PDF references"
    result.update({"pdf_checked":True, "pdf_pages":len(pages),
                   "pdf_sha256":hashlib.sha256(pdf.read_bytes()).hexdigest(),
                   "pdf_bytes":pdf.stat().st_size,
                   "page_text_lengths":[len(p.strip()) for p in pages]})
    review=HERE/"review";review.mkdir(exist_ok=True)
    (review/"extracted_text.txt").write_text("\n\f\n".join(pages),encoding="utf-8")
    log=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE/"report.log"
    if len(sys.argv)==1 and not log.is_file():
        log=HERE/"build/pdftex/report.log"
    if log.is_file():
        contents=log.read_text("utf-8",errors="replace")
        assert "Output written on" in contents and "Fatal error occurred" not in contents, "Compiler did not complete successfully"
        assert not re.search(r"Overfull \\[hv]box",contents), "Layout overflow in final build"
        assert "Missing character:" not in contents, "Missing glyphs in final build"
        assert not re.search(r"(?:Reference|Citation).*undefined",contents), "Unresolved final references"
        result["compiler_log_checked"]=True
        result["compiler_log_path"]=str(log)
(HERE / "validation.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
print(json.dumps(result,indent=2))
