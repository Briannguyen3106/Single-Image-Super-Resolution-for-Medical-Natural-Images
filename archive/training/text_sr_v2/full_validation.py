"""Full validation, resumable per batch, with complete CSV and paginated visual evidence."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from text_sr_data import atomic, json_bytes, as_tensor, text_pair
from text_sr_components import pixel_metrics, tiled_prediction, ocr_errors


def tensor_image(tensor):
    return tensor.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def model_fingerprint(model):
    sha = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        sha.update(name.encode())
        sha.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


def save_comparison(path, low, sr, hr, max_side=768):
    pictures = []
    for array in (low, sr, hr):
        picture = Image.fromarray(np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8))
        if array is low:
            picture = picture.resize((hr.shape[1], hr.shape[0]), Image.Resampling.NEAREST)
        picture.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        pictures.append(picture)
    sheet = Image.new("RGB", (pictures[0].width * 3, pictures[0].height), "white")
    for i, image in enumerate(pictures):
        sheet.paste(image, (i * image.width, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=90, subsampling=0)


def write_gallery(folder, records):
    import html
    pages = []
    # Every evaluated case is included; no selection by apparent visual quality.
    for start in range(0, len(records), 50):
        page = folder / f"gallery_{start//50:04d}.html"
        parts = ['<!doctype html><meta charset="utf-8"><title>Full validation</title>',
                 '<style>body{font:16px sans-serif;background:#eee}article{background:white;padding:12px;margin:12px}img{max-width:100%;image-rendering:auto}</style>',
                 '<p>LR (nearest) | SR | HR. JPEG previews only; all metrics use the original clamped float predictions.</p>',
                 '<a href="gallery_index.html">All pages</a>']
        for row in records[start:start+50]:
            text = f"{row['group']} · {row['sample_id']} · PSNR {row['PSNR_dB']:.3f} · SSIM {row['SSIM']:.4f} · LPIPS {row['LPIPS']:.4f}"
            if row.get("ocr"):
                text += " · GT=" + row["ocr"]["target"] + " · OCR=" + row["ocr"]["prediction"]
            parts.append('<article><p>' + html.escape(text) + '</p><img loading="lazy" src="' + html.escape(row["preview"], quote=True) + '"></article>')
            for detail in row.get("detail_previews",[]):
                parts.append('<p>Fixed native-scale detail: LR | SR | HR</p><img loading="lazy" src="'+html.escape(detail,quote=True)+'">')
        atomic(page, "\n".join(parts).encode())
        pages.append(page.name)
    atomic(folder / "gallery_index.html", ('<!doctype html><meta charset="utf-8"><h1>All validation cases</h1><p>LR | SR | HR</p>' +
        ''.join(f'<p><a href="{page}">Cases {i*50+1}–{min((i+1)*50,len(records))}</a></p>' for i, page in enumerate(pages))).encode())


def summarize(records):
    groups = {}
    ocr_coverage = {}
    for name in ("LR_bicubic", "LR_degraded", "DIV2K_full"):
        rows = [r for r in records if r["group"] == name]
        groups[name] = {k: float(np.mean([r[k] for r in rows])) for k in ("PSNR_dB", "SSIM", "LPIPS")}
        groups[name]["count"] = len(rows)
        groups[name]["LPIPS_p95"] = float(np.quantile([r["LPIPS"] for r in rows],.95))
        recognized = [r["ocr"] for r in rows if r.get("ocr")]
        ocr_coverage[name] = len(recognized)
        if recognized:
            chars = sum(r["characters"] for r in recognized)
            groups[name].update(CER=sum(r["edit_errors"] for r in recognized) / chars,
                                casefold_CER=sum(r["casefold_edit_errors"] for r in recognized) / chars,
                                word_accuracy=1-sum(r["word_error"] for r in recognized)/len(recognized),
                                reference_characters=chars)
            hr_rows = [r["hr_ocr"] for r in rows if r.get("ocr")]
            groups[name]["HR_recognizer_CER"] = sum(r["edit_errors"] for r in hr_rows) / chars
    recognized = [r["ocr"] for r in records if r.get("ocr")]
    groups["text_CER"] = sum(r["edit_errors"] for r in recognized) / sum(r["characters"] for r in recognized)
    groups["coverage"] = {name: groups[name]["count"] for name in ("LR_bicubic", "LR_degraded", "DIV2K_full")}
    groups["ocr_coverage"] = ocr_coverage
    groups["protocol"] = "RGB float clamp[0,1], full spatial extent, project Gaussian SSIM; official LPIPS-Alex0.1; greedy case-sensitive OCR on focus-word ROI."
    return groups


@torch.inference_mode()
def evaluate_all(model, text_store, natural_store, text_rows, natural_ids, inventory,
                 recognizer, perceptual_metric, folder, context, device="cuda", batch_size=16):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.eval()
    perceptual_metric.to(device)
    identity = {"model_sha256": model_fingerprint(model), "context": context,
                "text_ids": [r["sample_id"] for r in text_rows], "natural_ids": natural_ids,
                "expected": {"LR_bicubic": len(text_rows), "LR_degraded": len(text_rows), "DIV2K_full": len(natural_ids)}}
    identity_file = folder / "validation_identity.json"
    if identity_file.exists() and json.loads(identity_file.read_text("utf-8")) != identity:
        raise ValueError("Validation model/data/protocol changed; use a separate folder.")
    atomic(identity_file, json_bytes(identity))
    records = []
    with ThreadPoolExecutor(max_workers=2) as cpu_pool:
        for variant in ("LR_bicubic", "LR_degraded"):
            for start in range(0, len(text_rows), batch_size):
                chosen = text_rows[start:start+batch_size]
                chunk = folder / "chunks" / f"{variant}_{start:06d}.json"
                if chunk.exists():
                    records.extend(json.loads(chunk.read_text("utf-8")))
                    continue
                pairs = [text_pair(text_store, row, variant) for row in chosen]
                low = torch.stack([as_tensor(pair[0]) for pair in pairs]).to(device)
                high = torch.stack([as_tensor(pair[1]) for pair in pairs]).to(device)
                predicted = model(low).float().clamp(0, 1)
                distances = perceptual_metric(predicted*2-1, high*2-1).flatten().cpu().tolist()
                words = recognizer.recognize(predicted, chosen)
                hr_words = recognizer.recognize(high, chosen)
                futures, result = [], []
                for j, (row, pair) in enumerate(zip(chosen, pairs)):
                    target, output = tensor_image(high[j]), tensor_image(predicted[j])
                    futures.append(cpu_pool.submit(pixel_metrics, target, output))
                    name = f"previews/{variant}/{row['sample_id']}.jpg"
                    save_comparison(folder / name, pair[0].astype(np.float32)/255, output, target, max_side=128)
                    result.append({"group": variant, "sample_id": row["sample_id"], "source_image_id": row["source_image_id"],
                                   "LPIPS": distances[j], "preview": name,
                                   "ocr": ocr_errors(row["focus_text"], words[j]) if words[j] is not None else None,
                                   "hr_ocr": ocr_errors(row["focus_text"], hr_words[j]) if hr_words[j] is not None else None,
                                   "ocr_unsupported": words[j] is None})
                for row, future in zip(result, futures):
                    row.update(future.result())
                atomic(chunk, json_bytes(result))
                records.extend(result)
                atomic(folder / "progress.json", json_bytes({"evaluated_cases": len(records), "expected_total": len(text_rows)*2+len(natural_ids)}))
        for image_id in natural_ids:
            chunk = folder / "chunks" / f"DIV2K_full_{image_id}.json"
            if chunk.exists():
                records.extend(json.loads(chunk.read_text("utf-8")))
                continue
            arrays = []
            for path in (f"DIV2K_train_LR_bicubic/X4/{image_id}x4.png", f"DIV2K_train_HR/{image_id}.png"):
                reference = inventory[path]
                arrays.append(natural_store.get(path, reference["sha256"], reference["bytes"]).astype(np.float32)/255)
            low, high = arrays
            if high.shape[:2] != (low.shape[0]*4, low.shape[1]*4):
                raise ValueError("DIV2K full-image alignment mismatch")
            output = tiled_prediction(model, low, device)
            cpu = cpu_pool.submit(pixel_metrics, high, output)
            hr_tensor = torch.from_numpy(np.ascontiguousarray(high.transpose(2,0,1))).unsqueeze(0)
            sr_tensor = torch.from_numpy(np.ascontiguousarray(output.transpose(2,0,1))).unsqueeze(0)
            try:
                metric_device=next(perceptual_metric.parameters()).device
                distance = float(perceptual_metric(sr_tensor.to(metric_device)*2-1,hr_tensor.to(metric_device)*2-1).item())
            except torch.cuda.OutOfMemoryError:
                # Only the METRIC moves to CPU. Never change metric or downsample an image to fit VRAM.
                perceptual_metric.cpu()
                distance = float(perceptual_metric(sr_tensor*2-1,hr_tensor*2-1).item())
            name = f"previews/DIV2K_full/{image_id}.jpg"
            save_comparison(folder/name, low, output, high)
            details=[]
            height,width=high.shape[:2];size=min(512,height//4*4,width//4*4)
            for i,(y,x) in enumerate(((0,0),((height-size)//8*4,(width-size)//8*4),((height-size)//4*4,(width-size)//4*4))):
                detail=f"previews/DIV2K_full/{image_id}_detail{i}.png"
                save_comparison(folder/detail,low[y//4:y//4+size//4,x//4:x//4+size//4],output[y:y+size,x:x+size],high[y:y+size,x:x+size],max_side=size)
                details.append(detail)
            result = [{"group": "DIV2K_full", "sample_id": image_id, "LPIPS": distance, "preview": name,"detail_previews":details, **cpu.result()}]
            atomic(chunk,json_bytes(result))
            records.extend(result)
            atomic(folder/"progress.json",json_bytes({"evaluated_cases":len(records),"expected_total":len(text_rows)*2+len(natural_ids),"phase":"DIV2K_full","image_id":image_id}))
    if {g:sum(r["group"]==g for r in records) for g in identity["expected"]} != identity["expected"]:
        raise ValueError("Incomplete validation; no checkpoint ranking allowed")
    keys = [(row["group"],row["sample_id"]) for row in records]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate validation cases")
    expected_keys={(group,row["sample_id"]) for group in ("LR_bicubic","LR_degraded") for row in text_rows}
    expected_keys|={("DIV2K_full",image_id) for image_id in natural_ids}
    if set(keys)!=expected_keys:
        raise ValueError("Validation identities do not match the full requested split")
    summary = summarize(records)
    stream=StringIO();writer=csv.DictWriter(stream,fieldnames=["group","sample_id","PSNR_dB","SSIM","LPIPS","ocr_target","ocr_prediction","ocr_edit_errors","ocr_characters","ocr_supported"])
    writer.writeheader()
    for row in records:
        writer.writerow({**{k:row[k] for k in ("group","sample_id","PSNR_dB","SSIM","LPIPS")},
            "ocr_target":row.get("ocr",{}).get("target","") if row.get("ocr") else "",
            "ocr_prediction":row.get("ocr",{}).get("prediction","") if row.get("ocr") else "",
            "ocr_edit_errors":row.get("ocr",{}).get("edit_errors","") if row.get("ocr") else "",
            "ocr_characters":row.get("ocr",{}).get("characters","") if row.get("ocr") else "",
            "ocr_supported":bool(row.get("ocr"))})
    atomic(folder/"per_case.csv",stream.getvalue().encode())
    atomic(folder/"summary.json",json_bytes(summary))
    write_gallery(folder,records)
    atomic(folder/"complete.json",json_bytes({"complete":True,"evaluated_cases":len(records),"expected":identity["expected"]}))
    perceptual_metric.to(device)
    return summary
