"""Stream-audit received v2 results and saved previews. No SR/OCR inference or training."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from io import BytesIO, StringIO
import json
import math
from pathlib import Path
import re
import shutil
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from intake_text_sr_output import safe_member


def sha_file(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10), (a, b)


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def model_hash(state):
    result = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        result.update(name.encode())
        result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def recompute(records):
    groups, all_ocr = {}, []
    for name in ("LR_bicubic", "LR_degraded", "DIV2K_full"):
        rows = [r for r in records if r["group"] == name]
        values = {key: float(np.mean([r[key] for r in rows])) for key in ("PSNR_dB", "SSIM", "LPIPS")}
        values.update(count=len(rows), LPIPS_p95=float(np.percentile([r["LPIPS"] for r in rows], 95)))
        recognized = [r["ocr"] for r in rows if r.get("ocr")]
        if recognized:
            chars = sum(r["characters"] for r in recognized)
            values.update(CER=sum(r["edit_errors"] for r in recognized) / chars,
                          casefold_CER=sum(r["casefold_edit_errors"] for r in recognized) / chars,
                          word_accuracy=1 - sum(r["word_error"] for r in recognized) / len(recognized),
                          reference_characters=chars,
                          HR_recognizer_CER=sum(r["hr_ocr"]["edit_errors"] for r in rows if r.get("ocr")) / chars)
        groups[name] = values
        all_ocr.extend(recognized)
    groups["text_CER"] = sum(r["edit_errors"] for r in all_ocr) / sum(r["characters"] for r in all_ocr)
    groups["coverage"] = {k: v["count"] for k, v in groups.items() if isinstance(v, dict) and "count" in v}
    groups["ocr_coverage"] = {name: sum(r["group"] == name and bool(r.get("ocr")) for r in records) for name in groups["coverage"]}
    return groups


def check_ocr(row):
    for key in ("ocr", "hr_ocr"):
        item = row.get(key)
        if item:
            target, prediction = item["target"], item["prediction"]
            assert item["characters"] == len(target)
            assert item["edit_errors"] == distance(target, prediction)
            assert item["casefold_edit_errors"] == distance(target.casefold(), prediction.casefold())
            assert item["word_error"] == (target != prediction)


def charts(z, analysis, history, records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = [r["step"] for r in history]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for group, label in (("LR_bicubic", "Bicubic LR"), ("LR_degraded", "Degraded LR")):
        axes[0].plot(steps, [r["metrics"][group]["CER"] * 100 for r in history], "o-", label=label)
    axes[0].set(ylabel="Character error rate (%)", title="OCR: lower is better")
    axes[0].legend(fontsize=8)
    axes[1].plot(steps, [r["metrics"]["DIV2K_full"]["LPIPS"] for r in history], "o-")
    axes[1].set(title="50 full natural images", ylabel="LPIPS: lower is better")
    axes[2].plot(steps, [r["metrics"]["DIV2K_full"]["PSNR_dB"] for r in history], "o-")
    axes[2].set(title="50 full natural images", ylabel="PSNR (dB): higher is better")
    for axis in axes:
        axis.set_xlabel("Fine-tune updates")
        axis.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(analysis / "validation_curves.png", dpi=160); plt.close(fig)

    base = {(r["group"], r["sample_id"]): r for r in records[0]}
    end = {(r["group"], r["sample_id"]): r for r in records[20000]}

    def sr_comparison(group, ids, filename, detail=None):
        fig, axes = plt.subplots(len(ids), 4, figsize=(13, 3.2 * len(ids)), squeeze=False)
        for i, image_id in enumerate(ids):
            arrays = []
            for step in (0, 20000):
                rec = (base if step == 0 else end)[(group, image_id)]
                member = rec["preview"] if detail is None else rec["detail_previews"][detail]
                arrays.append(np.array(Image.open(BytesIO(z.read(f"validation/u{step:07d}/{member}"))).convert("RGB")))
            first, last = arrays
            assert first.shape == last.shape and first.shape[1] % 3 == 0
            width = first.shape[1] // 3
            panes = (first[:, :width], first[:, width:2*width], last[:, width:2*width], first[:, 2*width:])
            for j, pane in enumerate(panes):
                axes[i, j].imshow(pane, interpolation="nearest")
                axes[i, j].axis("off")
                if i == 0:
                    axes[i, j].set_title(("LR x4", "SRGAN145k", "GAN+OCR 20k", "HR")[j])
            if group != "DIV2K_full":
                a, b = base[(group,image_id)].get("ocr"), end[(group,image_id)].get("ocr")
                if a and b:
                    axes[i,0].set_title(f"Target: {a['target']}", fontsize=9)
                    axes[i,1].set_title(f"145k OCR: {a['prediction']}", fontsize=9)
                    axes[i,2].set_title(f"20k OCR: {b['prediction']}", fontsize=9)
            axes[i,0].text(0, -.04, image_id, transform=axes[i,0].transAxes, fontsize=7)
        fig.tight_layout(); fig.savefig(analysis / filename, dpi=160); plt.close(fig)

    natural = sorted(r["sample_id"] for r in records[0] if r["group"] == "DIV2K_full")
    deterministic = sorted(natural, key=lambda x: hashlib.sha256(x.encode()).hexdigest())[:3]
    worst = max(natural, key=lambda x: end[("DIV2K_full",x)]["LPIPS"] - base[("DIV2K_full",x)]["LPIPS"])
    natural_ids = list(dict.fromkeys(deterministic + [worst]))
    sr_comparison("DIV2K_full", natural_ids, "natural_details.png", detail=1)
    text = [r["sample_id"] for r in records[0] if r["group"] == "LR_bicubic" and r.get("ocr")]
    fixed = sorted(text, key=lambda x: hashlib.sha256(x.encode()).hexdigest())[:3]
    key = lambda x: end[("LR_bicubic",x)]["ocr"]["edit_errors"] - base[("LR_bicubic",x)]["ocr"]["edit_errors"]
    text_ids = list(dict.fromkeys(fixed + [min(text, key=key), max(text, key=key)]))
    sr_comparison("LR_bicubic", text_ids, "text_examples.png")
    return {"natural_fixed_hash_sample":deterministic,"natural_worst_LPIPS_delta":worst,
            "text_fixed_hash_sample":fixed,"text_best_ocr_error_delta":min(text,key=key),"text_worst_ocr_error_delta":max(text,key=key),
            "selection":"Fixed SHA256 order plus explicitly labelled metric extremes. Every case remains in the source ZIP."}


def main(source):
    sha = sha_file(source)
    with ZipFile(source) as z:
        bundle = json.loads(z.read("bundle_manifest.json"))
    assert bundle["kind"] == "text_sr_v2_output_v1"
    run_id = bundle["run_id"]
    assert re.fullmatch(r"[0-9a-f]{24}", run_id)
    run = ROOT / "outputs/runs/text_sr_v2" / run_id
    for old in run.glob("sessions/*/intake.json"):
        if json.loads(old.read_text("utf-8"))["source"]["sha256"] == sha:
            print(json.dumps({"duplicate":True,"intake":str(old)})); return
    archive = run / "archives" / (sha + ".zip")
    archive.parent.mkdir(parents=True,exist_ok=True)
    if not archive.exists(): shutil.copyfile(source,archive)
    assert sha_file(archive) == sha
    unfinished = sorted(p for p in (run / "sessions").glob("intake_*_" + sha[:8]) if not (p / "intake.json").exists())
    session = unfinished[0] if unfinished else run / "sessions" / ("intake_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + sha[:8])
    payload, analysis = session / "payload", session / "analysis"
    analysis.mkdir(parents=True,exist_ok=True)
    observed, images, html = {}, 0, 0
    with ZipFile(archive) as z:
        infos=z.infolist(); assert len({i.filename for i in infos})==len(infos)
        assert set(z.namelist())==set(bundle["files"])|{"bundle_manifest.json"}
        for info in infos:
            safe_member(info)
            name=info.filename; keep=not name.endswith((".jpg",".png",".html"))
            h=hashlib.sha256(); count=0
            target=payload/name
            if keep:target.parent.mkdir(parents=True,exist_ok=True)
            out=target.open("wb") if keep else None
            try:
                with z.open(info) as src:
                    for block in iter(lambda:src.read(1024**2),b""):
                        h.update(block);count+=len(block)
                        if out:out.write(block)
            finally:
                if out:out.close()
            if name!="bundle_manifest.json":
                assert bundle["files"][name]=={"bytes":count,"sha256":h.hexdigest()},name
            images+=name.endswith((".jpg",".png"));html+=name.endswith(".html")
        cfg=json.loads((payload/"configuration.json").read_text("utf-8"))
        assert hashlib.sha256((payload/"configuration.json").read_bytes()).hexdigest().startswith(run_id)
        final=json.loads((payload/"final_summary.json").read_text("utf-8"))
        history=json.loads((payload/"history.json").read_text("utf-8"))
        local_cfg=json.loads((ROOT/"training/text_sr_v2/config.json").read_text("utf-8"))
        if local_cfg is not None:assert cfg["config"]==local_cfg
        for name, expected in cfg["inputs"]["implementation"].items():
            assert hashlib.sha256((payload/"source"/name).read_bytes()).hexdigest()==expected
        delivery=json.loads((ROOT/"training/text_sr_v2/delivery.json").read_text("utf-8"))
        assert all(delivery["sources"][name]==value for name,value in cfg["inputs"]["implementation"].items())
        assert cfg["inputs"]["asset_identity"]==delivery["asset_identity"]
        metadata=ROOT/"outputs/datasets/hiertext_latin_x4"/cfg["inputs"]["hiertext_signature"]/"payload/hiertext_sr_x4/manifests/validation.jsonl"
        exclude=json.loads((ROOT/"training/text_sr/training_exclusions.json").read_text("utf-8"))["exclude_sample_ids"]["validation"]
        text_rows=[r for r in map(json.loads,metadata.read_text("utf-8").splitlines()) if r["sample_id"] not in exclude]
        split=json.loads((ROOT/"data/splits/div2k_750_50_seed42.json").read_text("utf-8"))
        expected={(g,r["sample_id"]) for g in ("LR_bicubic","LR_degraded") for r in text_rows}|{("DIV2K_full",i) for i in split["val_ids"]}
        assert len(expected)==10908
        records_by_step={};csv_rows=0;comparisons=[]
        assert [r["step"] for r in history]==[0,5000,10000,15000,20000]
        for entry in history:
            step=entry["step"]; folder=payload/f"validation/u{step:07d}"
            identity=json.loads((folder/"validation_identity.json").read_text("utf-8"))
            assert identity["text_ids"]==[r["sample_id"] for r in text_rows] and identity["natural_ids"]==split["val_ids"]
            assert identity["context"]["inputs"]==cfg["inputs"]
            rows=[]
            for path in sorted((folder/"chunks").glob("*.json")):rows.extend(json.loads(path.read_text("utf-8")))
            actual={(r["group"],r["sample_id"]) for r in rows}
            assert actual==expected and len(rows)==len(expected)
            for row in rows:check_ocr(row)
            calc=recompute(rows); summary=json.loads((folder/"summary.json").read_text("utf-8"))
            for group in ("LR_bicubic","LR_degraded","DIV2K_full"):
                for key,value in calc[group].items():close(value,summary[group][key])
                assert entry["metrics"][group]==summary[group]
            close(calc["text_CER"],summary["text_CER"])
            assert calc["coverage"]==summary["coverage"] and calc["ocr_coverage"]==summary["ocr_coverage"]
            complete=json.loads((folder/"complete.json").read_text("utf-8"));assert complete["complete"] and complete["evaluated_cases"]==len(expected)
            csv_data=list(csv.DictReader(StringIO((folder/"per_case.csv").read_text("utf-8"))))
            assert len(csv_data)==10908 and {(r["group"],r["sample_id"]) for r in csv_data}==expected
            by_id={(r["group"],r["sample_id"]):r for r in rows}
            for r in csv_data:
                ref=by_id[(r["group"],r["sample_id"])]
                for key in ("PSNR_dB","SSIM","LPIPS"):close(r[key],ref[key])
                assert (r["ocr_supported"]=="True")==bool(ref.get("ocr"))
                if ref.get("ocr"):
                    assert r["ocr_prediction"]==ref["ocr"]["prediction"] and r["ocr_target"]==ref["ocr"]["target"]
                    assert int(r["ocr_edit_errors"])==ref["ocr"]["edit_errors"]
            csv_rows+=len(csv_data); records_by_step[step]=rows
            base=history[0]["metrics"]
            checks={"complete_validation":calc["coverage"]==base["coverage"],
                    "OCR_coverage_same":calc["ocr_coverage"]==base["ocr_coverage"],
                    "natural_lpips_preserved":calc["DIV2K_full"]["LPIPS"]<=base["DIV2K_full"]["LPIPS"]+1e-6,
                    "text_lpips_preserved":all(calc[g]["LPIPS"]<=base[g]["LPIPS"]+1e-6 for g in ("LR_bicubic","LR_degraded")),
                    "text_CER_improved":calc["text_CER"]<base["text_CER"]}
            assert checks==entry["acceptance_checks"] and all(checks.values())==entry["eligible"]
            comparisons.append({"step":step,"CER":calc["text_CER"],"natural_LPIPS":calc["DIV2K_full"]["LPIPS"],"eligible":entry["eligible"]})
        selected=charts(z,analysis,history,records_by_step)

    last=torch.load(payload/"last.pt",map_location="cpu",weights_only=True)
    best=torch.load(payload/"best.pt",map_location="cpu",weights_only=True)
    original=torch.load(ROOT/"outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261123T030650Z_u0169957/payload/best.pt",map_location="cpu",weights_only=True)
    assert last["kind"]=="text_sr_v2_resume_v1" and best["kind"]=="text_sr_v2_G_inference_v1"
    assert last["run_id"]==best["run_id"]==run_id and last["config"]==cfg["config"] and last["fingerprints"]==cfg["inputs"]
    assert last["step"]==final["saved_step"]==20000 and not last["pending_validation"] and not final["pending_validation"]
    assert best["step"]==last["best_step"]==final["best_step"]==0
    assert last["history"]==history and best["metrics"]==last["baseline"]==history[0]["metrics"]
    assert set(last["model"])==set(best["model"])==set(original["model"])
    assert all(torch.equal(best["model"][k],v) for k,v in original["model"].items())
    for group in ("model","discriminator"):
        assert all(torch.isfinite(t).all() for t in last[group].values())
    changed=sum(not torch.equal(t,original["model"][k]) for k,t in last["model"].items())
    for step,state in ((0,best["model"]),(20000,last["model"])):
        identity=json.loads((payload/f"validation/u{step:07d}/validation_identity.json").read_text("utf-8"))
        assert model_hash(state)==identity["model_sha256"]
    optimizers={}
    for key in ("optimizer_g","optimizer_d"):
        state=last[key]["state"];steps=Counter(int(r["step"].item()) for r in state.values())
        assert set(steps)=={20000}
        assert all(torch.isfinite(r[field]).all() for r in state.values() for field in ("exp_avg","exp_avg_sq"))
        optimizers[key]={"states":len(state),"step_counts":dict(steps)}
    assert last["cursor"]==(20000+last["amp_pair_skips"])*cfg["config"]["batch_size"]
    assert final["status"]=="completed" and final["history_entries"]==len(history)
    log=(payload/"workflow.log").read_text("utf-8"); loss=[]
    for line in log.splitlines():
        try:r=json.loads(line)
        except ValueError:continue
        if "G" in r and "D" in r:loss.append(r)
    assert [r["step"] for r in loss]==list(range(100,20001,100))
    loss_windows=[]
    for lo,hi in ((100,1000),(10000,15000),(19000,20000)):
        chunk=[r for r in loss if lo<=r["step"]<=hi]
        loss_windows.append({"updates":[lo,hi],"logged_batches":len(chunk),**{k:float(np.median([r[k] for r in chunk])) for k in ("G","D","pixel","VGG","GAN","OCR_CTC")}})
    base_index={(r["group"],r["sample_id"]):r for r in records_by_step[0]}
    pair_stats={}
    for group in ("DIV2K_full","LR_bicubic","LR_degraded"):
        rows=[r for r in records_by_step[20000] if r["group"]==group]
        deltas=[r["LPIPS"]-base_index[(group,r["sample_id"])]["LPIPS"] for r in rows]
        stats={"count":len(rows),"LPIPS_better":sum(d<0 for d in deltas),"LPIPS_worse":sum(d>0 for d in deltas),"LPIPS_equal":sum(d==0 for d in deltas)}
        supported=[r for r in rows if r.get("ocr")]
        if supported:
            errors=[r["ocr"]["edit_errors"]-base_index[(group,r["sample_id"])]["ocr"]["edit_errors"] for r in supported]
            stats.update(OCR_fewer_errors=sum(d<0 for d in errors),OCR_more_errors=sum(d>0 for d in errors),OCR_same_errors=sum(d==0 for d in errors))
        pair_stats[group]=stats
    result={"source":{"path":str(source),"bytes":source.stat().st_size,"sha256":sha},"archive":str(archive.relative_to(ROOT)),
            "run_id":run_id,"received_utc":datetime.now(timezone.utc).isoformat(),"session_path":str(session.relative_to(ROOT)),
            "archive_audit":{"members":len(infos),"CRC_and_manifest_hashes_passed":True,"images_in_archive_not_bulk_extracted":images,"HTML_in_archive_not_extracted":html},
            "final":final,"history":history,"recomputed_validation_cases":csv_rows,"unique_cases_per_milestone":10908,
            "text_source_images":len({r["source_image_id"] for r in text_rows}),"G_tensors_changed":changed,
            "best0_identical_to_G145k":True,"amp_pair_skips":last["amp_pair_skips"],"cursor":last["cursor"],"optimizers":optimizers,
            "loss_windows":loss_windows,"pair_stats":pair_stats,"visual_selection":selected,
            "source_matches_delivered_notebook":True,"G_or_OCR_forward_executed_for_intake":False,"training_executed_for_intake":False,
            "decision":"No eligible general upgrade. Keep production G145k; do not extend the same recipe or replace web automatically."}
    save_json(session/"intake.json",result)
    print(json.dumps({"intake":str((session/"intake.json").relative_to(ROOT)),"CRC_hash_files":len(infos),"validation_rows_verified":csv_rows,
                      "step":last["step"],"best_step":best["step"],"amp_pair_skips":last["amp_pair_skips"],"loss_windows":loss_windows,"pair_stats":pair_stats},ensure_ascii=False))


if __name__ == "__main__":
    parser=argparse.ArgumentParser();parser.add_argument("source",type=Path)
    main(parser.parse_args().source)
