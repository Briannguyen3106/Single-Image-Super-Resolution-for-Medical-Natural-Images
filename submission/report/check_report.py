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
from collections import defaultdict
from math import isclose

import numpy as np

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

# Verify the recorded natural-image HTTP evidence against its original samples,
# exact checkpoint digests, input dimensions and numbers presented in LaTeX.
service = json.loads((ROOT/'submission/results/web/service_latency_all_models.json').read_text('utf-8'))
models = json.loads((ROOT/'models/manifest.json').read_text('utf-8'))['models']
assert {r['method'] for r in service['workloads']} == {'srresnet', 'srgan', 'srgan_face50k', 'srresnet_mri_2d', 'srgan_mri_2d'}
assert service['repeats_per_method'] == 10 and service['warmups_per_method'] == 2
for row in service['workloads']:
    assert row['output_size'] == [s*4 for s in row['input_size']]
    samples = [r for r in row['samples'] if not r['warmup']]
    assert len(samples) == 10 and len(row['samples']) == 12
    assert all(r['checkpoint_sha256'] == manifest['benchmark_checkpoints'][row['method']] for r in row['samples'])
    for key in ('runner_ms','upload_to_png_download_ms'):
        assert abs(statistics.median(r[key] for r in samples)-row['median'][key]) < 1e-9
        assert row['range'][key] == [min(r[key] for r in samples),max(r[key] for r in samples)]
        decimals = 1 if key == "runner_ms" else 2
        assert f"{row['median'][key]:.{decimals}f}" in text
    assert hashlib.sha256((ROOT/row['input']).read_bytes()).hexdigest() == row['input_sha256']
for model in models.values():
    assert hashlib.sha256((ROOT/'models'/model['file']).read_bytes()).hexdigest() == model['sha256']

paired = json.loads((ROOT/'submission/results/face50k/feedback_paired_analysis.json').read_text('utf-8'))
unavailable = ["Offline MRI model per-subject scores (archived intervals only)"]
for name, info in paired['sources'].items():
    if name == 'Face20k' and not (ROOT/info['path']).exists():
        unavailable.append('Face20k per-image archive')
        continue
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

mri = ROOT / "submission/results/mri"
offline = json.loads((mri / "srresnet_2d/summary.json").read_text())
deployed = json.loads((mri / "deployed/deployed_summary.json").read_text())
timing = json.loads((mri / "cpu_runner.json").read_text())
demo = json.loads((ROOT / "submission/results/web/mri_report_demo.json").read_text())
digest = models["srresnet_mri_2d"]["sha256"]
assert deployed["checkpoint"]["sha256"] == timing["checkpoint_sha256"] == demo["checkpoint_sha256"] == digest
crop = json.loads((mri / "crop_metrics.json").read_text())["fig1_hh_3t"]
assert crop["subject"] == "IXI363" and crop["z"] == 59
for method in ("srresnet_mri", "bicubic", "srresnet_div2k"):
    assert f"{crop['metrics'][method]['crop_mae']:.4f}" in text
assert demo["matches_runner"] and demo["output_size"] == [256, 256]
assert len(timing["samples_ms"]) == 30
assert statistics.median(timing["samples_ms"]) == timing["median_ms"]
assert f"{timing['median_ms']:.2f}" in text and f"{timing['p95_ms']:.2f}" in text
assert f"{timing['complexity'][0]['params']:,}" in text
with (mri / "srresnet_2d/site_summary.csv").open() as f:
    sites = list(csv.DictReader(f))
assert len(sites) == 15
for method in {row["method"] for row in sites}:
    rows = [row for row in sites if row["method"] == method]
    assert sum(int(row["n_subjects"]) for row in rows) == 60
    assert sum(int(row["n_slices"]) for row in rows) == 7059
    for key in ("PSNR_roi", "PSNR_full", "SSIM_roi", "DISTS", "HFEN_full", "FSIM", "LPIPS"):
        mean = sum(float(row[key]) * int(row["n_subjects"]) for row in rows) / 60
        if method == offline["method"]:
            assert isclose(mean, offline["subject_macro"][key], abs_tol=1e-10)
        decimals = 2 if key.startswith("PSNR") else 4
        assert f"{mean:.{decimals}f}" in text, (method, key, mean)
# Four archived baselines retain subject rows. The MRI model retains the
# original offline bootstrap summary and a separate complete deployment CSV.
for method in ("bicubic", "kspace_zf", "srresnet_div2k", "srgan_div2k"):
    with (mri / f"srresnet_2d/per_subject_{method}.csv").open() as f:
        records = list(csv.DictReader(f))
    assert len({row["subject_id"] for row in records}) == 60
    assert sum(int(row["n_slices"]) for row in records) == 7059
    indices = np.random.default_rng(42).integers(0, 60, size=(1000, 60))
    for metric in offline["ci95"]:
        if metric == "SSIM_full":  # Only foreground SSIM appears in the report.
            continue
        scores = np.array([float(row[metric]) for row in records])
        lo, hi = np.percentile(scores[indices].mean(axis=1), [2.5, 97.5])
        places = 2 if metric.startswith("PSNR") else 4
        assert f"{lo:.{places}f}, {hi:.{places}f}" in text, (method, metric)
for metric, stats in offline["ci95"].items():
    if metric == "SSIM_full":
        continue
    places = 2 if metric.startswith("PSNR") else 4
    assert f"{stats['ci95_low']:.{places}f}, {stats['ci95_high']:.{places}f}" in text, metric

gan_offline = json.loads((mri / "srgan_2d/summary.json").read_text())
assert gan_offline["step"] == models["srgan_mri_2d"]["step"]
with (mri / "srgan_2d/per_subject_srgan_mri_2d.csv").open() as f:
    gan_records = list(csv.DictReader(f))
assert len({row["subject_id"] for row in gan_records}) == 60
assert sum(int(row["n_slices"]) for row in gan_records) == 7059
for metric, stats in gan_offline["ci95"].items():
    if metric == "SSIM_full":
        continue
    places = 2 if metric.startswith("PSNR") else 4
    assert f"{stats['mean']:.{places}f}" in text, ("srgan_mri_2d", metric)
    assert f"{stats['ci95_low']:.{places}f}, {stats['ci95_high']:.{places}f}" in text, ("srgan_mri_2d", metric)
for site, site_stats in gan_offline["by_site"].items():
    assert f"{site_stats['PSNR_roi']:.2f}" in text, (site, "srgan_mri_2d")
    assert f"{site_stats['SSIM_roi']:.4f}" in text, (site, "srgan_mri_2d")
    assert f"{site_stats['DISTS']:.4f}" in text, (site, "srgan_mri_2d")
subjects_by_method = {}
for method, summary in deployed["results"].items():
    grouped = defaultdict(list)
    with (mri / f"deployed/{method}_per_slice.csv").open() as f:
        for row in csv.DictReader(f):
            grouped[row["subject_id"]].append(row)
    with (mri / f"deployed/{method}_per_subject.csv").open() as f:
        subjects = list(csv.DictReader(f))
    subjects_by_method[method] = subjects
    assert len(subjects) == len(grouped) == 60
    assert sum(map(len, grouped.values())) == 7059
    for key, expected in summary["subject_macro"].items():
        for row in subjects:
            slices = grouped[row["subject_id"]]
            assert len(slices) == int(row["n_slices"])
            assert isclose(statistics.mean(float(x[key]) for x in slices), float(row[key]), abs_tol=1e-9)
        assert isclose(statistics.mean(float(x[key]) for x in subjects), expected, abs_tol=1e-9)
for method, subjects in subjects_by_method.items():
    indices = np.random.default_rng(42).integers(0, 60, size=(1000, 60))
    for key, stats in deployed["results"][method]["ci95"].items():
        scores = np.array([float(row[key]) for row in subjects])
        bounds = np.percentile(scores[indices].mean(axis=1), [2.5, 97.5])
        np.testing.assert_allclose(bounds, [stats["ci95_low"], stats["ci95_high"]], atol=1e-10)
paired_psnr = deployed["paired_deltas"]["2d_minus_bicubic"]["PSNR_roi"]
for value in paired_psnr.values():
    assert f"{value:.2f}" in text
for key, places in (("PSNR_roi", 2), ("SSIM_roi", 4)):
    score = deployed["results"]["2d_single"]["subject_macro"][key]
    assert f"{score:.{places}f}" in text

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
assert models["srgan_face50k"]["run_id"] == selected["run_id"]
assert models["srgan_face50k"]["step"] == selected["step"]
final_path = ROOT / selected["test_report"]
final = json.loads(final_path.read_text("utf-8"))
assert final["best_step"] == 50000 and final["test_used_for_checkpoint_selection"] is False
baseline, adapted = final["baseline"], final["selected"]
ablation = json.loads((ROOT/"submission/results/face_ablation/summary.json").read_text())
resnet_nme = ablation["srresnet_best995k"]["overall"]["face_nme"]
relative_gain = 100 * (1 - adapted["face"]["face_nme"] / resnet_nme)
assert f"{relative_gain:.1f}\\% relative to SRResNet" in text
for record, folder in [(baseline, "baseline_final_test"), (adapted, "best_final_test")]:
    assert record["complete"] and record["coverage"] == {"faces": 5000, "natural": 100}
    for group, filename, count, identifiers in [
            ("face", "face_per_case.csv", 5000, set(range(65000, 70000))),
            ("natural", "natural_per_image.csv", 100, set(range(801, 901)))]:
        with (final_path.parent / folder / filename).open(encoding="utf-8", newline="") as handle:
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
base_rows = list(csv.DictReader((final_path.parent / "baseline_final_test/face_per_case.csv").open(encoding="utf-8", newline="")))
face_rows = list(csv.DictReader((final_path.parent / "best_final_test/face_per_case.csv").open(encoding="utf-8", newline="")))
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
unavailable.append("Face validation selection records")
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
          "unavailable_raw_evidence": unavailable,
          "inference_executed_by_audit": False, "benchmark_executed_by_audit": False,
          "recorded_benchmark_cases_verified": len(benchmark["cases"]),
          "recorded_gallery_crops_verified": len(gallery["cases"]),
          "service_benchmark_verified": True,
          "paired_face_sources_verified": [k for k, v in paired["sources"].items() if (ROOT/v["path"]).is_file()],
          "source_snapshot_sha256": snapshot['content_sha256'],
          "mri_deployed_slices_verified": 7059, "mri_offline_site_rows_verified": len(sites), "pdf_checked": False}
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
        result["compiler_log_name"]=log.name
(HERE / "validation.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
print(json.dumps(result,indent=2))
