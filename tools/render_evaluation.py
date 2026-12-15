"""Render evaluation documentation from verified result files, without inference."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text("utf-8"))


def mib(value):
    return "—" if value is None else f"{value / 1024**2:.1f}"


def scores_table(rows):
    lines = ["| Phương pháp | Số ảnh | PSNR(dB) ↑ | SSIM ↑ | LPIPS ↓ |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for row in rows:
        lines.append(f"| {row['method']} | {row['n']} | {row['PSNR_dB']:.6f} | {row['SSIM']:.6f} | {row['LPIPS']:.6f} |")
    return "\n".join(lines)


def render_report(folder, result_prefix="../results/evaluation", code_prefix="../source/tools"):
    folder = Path(folder)
    recorded = load(folder / "recorded_validation.json")
    quality = load(folder / "quality_summary.json")
    bench = load(folder / "benchmark_summary.json")
    config = load(folder / "quality_config.json")
    assert recorded["status"] == quality["status"] == bench["status"] == "complete"
    assert quality["full_official_100"] and quality["n_images"] == 100
    assert all(row["n"] == 100 for row in quality["models"])
    with (folder / "quality_per_image.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 300
    by_image = {(r["image_id"], r["method"]): r for r in rows}
    expected = {(image_id, method) for image_id in config["image_ids"]
                for method in ("bicubic", "srresnet", "srgan")}
    assert len(expected) == 300 and set(by_image) == expected
    assert config["signature"] == quality["signature"]
    assert all(r["signature"] == quality["signature"] for r in rows)
    for summary in quality["models"]:
        group = [row for row in rows if row["method"] == summary["method"]]
        assert len(group) == 100
        for key in ("PSNR_dB", "SSIM", "LPIPS", "PSNR_RGB_u8_crop4_dB"):
            assert abs(sum(float(row[key]) for row in group) / len(group) - summary[key]) < 1e-9
    with (folder / "benchmark_samples.csv").open(encoding="utf-8") as stream:
        samples = list(csv.DictReader(stream))
    assert len(bench["cases"]) == 9
    for case in bench["cases"]:
        group = [row for row in samples if row["method"] == case["method"]
                 and int(row["lr_width"]) == case["lr_size"]]
        assert len(group) == case["n"] == bench["repeats_per_case"]
        assert abs(sum(float(row["seconds"]) for row in group) / len(group) * 1000 - case["mean_ms"]) < 1e-7
    lpips_wins = sum(float(by_image[(image_id, "srgan")]["LPIPS"]) <
                     float(by_image[(image_id, "srresnet")]["LPIPS"]) for image_id in config["image_ids"])
    scores = {row["method"]: row for row in quality["models"]}
    delta = scores["srgan"]["LPIPS"] - scores["srresnet"]["LPIPS"]
    psnr_delta = scores["srgan"]["PSNR_dB"] - scores["srresnet"]["PSNR_dB"]
    table = ["| Phương pháp | LR → output | Thiết bị | Median(ms) | P95(ms) | CUDA allocated(MiB) | CUDA reserved(MiB) | RSS process(MiB) |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for case in bench["cases"]:
        size = case["lr_size"]
        table.append(f"| {case['method']} | {size}² → {size*4}² | {case['device']} | {case['median_ms']:.2f} | {case['p95_ms']:.2f} | {mib(case['cuda_peak_allocated_bytes'])} | {mib(case['cuda_peak_reserved_bytes'])} | {mib(case['process_rss_peak_bytes'])} |")
    footprint = ["| G | Số tham số | Trọng số tensor(MiB) | File bestG(MiB) | Nạp model(ms) |",
                 "| --- | ---: | ---: | ---: | ---: |"]
    for row in bench["model_load"]:
        footprint.append(f"| {row['method']} | {row['parameter_count']:,} | {mib(row['parameter_bytes'])} | {mib(row['checkpoint_bytes'])} | {row['load_seconds']*1000:.2f} |")
    env = bench["environment"]
    return f"""# Đánh giá chất lượng và hiệu năng

SRResNet best995k và SRGAN best145k được đối chiếu với Bicubic trên cùng dữ liệu.
Các bảng được sinh từ JSON/CSV đã lưu.

## 1. Chọn checkpoint trên 50 ảnh nội bộ

{scores_table(recorded['models'])}

SRResNet chọn theo PSNR, SRGAN chọn theo LPIPS. [Dữ liệu validation]({result_prefix}/recorded_validation.csv).

## 2. Đánh giá trên 100 ảnh official validation

Ảnh0801–0900 được tách khỏi tập750/50 và dùng đánh giá sau khi chọn checkpoint.

{scores_table(quality['models'])}

![So sánh chất lượng]({result_prefix}/figures/official_validation_comparison.png)

SRResNet có PSNR/SSIM cao nhất; SRGAN có LPIPS thấp nhất trong ba phương pháp.
LPIPS của SRGAN thấp hơn SRResNet ở {lpips_wins}/100 ảnh.
[Metric từng ảnh]({result_prefix}/quality_per_image.csv), [summary]({result_prefix}/quality_summary.json).

## 3. Protocol

- RGB float32[0,1], clamp đầu ra; PSNR dùng MSEfloat64 và lấy trung bình theo ảnh.
- SSIM: Gaussian sigma1,5, win11, K1=0,01, K2=0,03; trung bình toàn bản đồ RGB.
- LPIPS Alexv0.1 với input[-1,1]. G suy luận FP32, tilecore192/halo48 LR, batch1.
- HR modcrop cạnh phải/dưới để khớp ×4. Bicubic dùng PillowBICUBIC.

[ID ảnh, nguồn weights và môi trường]({result_prefix}/quality_config.json).

## 4. Latency và memory

Thiết bị **{env['gpu']}**, VRAM{mib(env['gpu_memory_bytes'])}MiB; Python{env['python']}, PyTorch{env['versions']['torch']}.
Đo batch1, {bench['warmup_per_case']}warm-up và{bench['repeats_per_case']}lần lặp cho mỗi kích thước LR.

{chr(10).join(table)}

Timing dùng SRRunner.run khi model đã nạp, gồm chuyển input/GPU, inference, hậu xử lý và tạo ảnhPIL.
Decode file, nạp model, lưu PNG và HTTP được tính ngoài khoảng đo; CUDA synchronize trước/sau mỗi lần.
CUDAallocated/reserved là peakPyTorch; RSS là peak của process, lấy mẫu5ms.
[Raw timing]({result_prefix}/benchmark_samples.csv), [summary]({result_prefix}/benchmark_summary.json).

## 5. Trọng số và thời gian nạp

{chr(10).join(footprint)}

Thời gian nạp gồm kiểmSHA/config, đọcweights và chuyển device; mỗi model được đo một lần.

## 6. Ảnh kết quả

Crop center64×64LR, thứ tự LR/Bicubic/SRResNet/SRGAN/HR:
[0801]({result_prefix}/previews/0801/comparison.png),
[0860]({result_prefix}/previews/0860/comparison.png),
[0900]({result_prefix}/previews/0900/comparison.png).

## 7. Chạy đánh giá

Từ thư mục source, cài `requirements-evaluation.txt`, chuẩn bị100cặp officialvalidation rồi chạy:

```powershell
python tools/evaluate_project.py --task all --data-root "D:\\datasets\\DIV2K" --output outputs/evaluation/my_run
```

Script lưu log, metric từng ảnh và tổng kết trong thư mục output.
[Mã đánh giá]({code_prefix}/evaluate_project.py), [mã vẽ đường học]({code_prefix}/plot_training_curves.py).
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--result-prefix", default="../results/evaluation")
    parser.add_argument("--code-prefix", default="../source/tools")
    args = parser.parse_args()
    text = render_report(args.input, args.result_prefix, args.code_prefix)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(text.encode("utf-8"))
    print(json.dumps({"status": "complete", "document": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
