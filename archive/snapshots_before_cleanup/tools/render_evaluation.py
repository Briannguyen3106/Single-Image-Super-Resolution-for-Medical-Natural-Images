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

Tài liệu sinh tự động từ JSON/CSV; không nhập tay số liệu. Hai checkpoint cố định:
SRResNet995k và SRGAN145k. Không train lại hoặc chọn lại checkpoint bằng bộ đánh giá mới.

## 1. Validation nội bộ dùng để chọn checkpoint

{scores_table(recorded['models'])}

50 ảnh trong split750/50 của DIV2K train. Đây **không phải test độc lập**.
Script tính lại trung bình từ metric từng ảnh và đối chiếu history; Bicubic được đọc từ
gói khởi tạo GAN đã lưu. Không suy luận lại các model cho bảng này.
Nguồn: [recorded_validation.json]({result_prefix}/recorded_validation.json),
[CSV]({result_prefix}/recorded_validation.csv).

### Diễn biến metric trong quá trình train

![PSNR, SSIM, LPIPS theo từng giai đoạn train]({result_prefix}/figures/training_quality_curves.png)

201mốcvalidation của SRResNet và81mốc của SRGAN, không làm mượt đường học.
Chấm tím là checkpoint được chọn:SRResNet995k theoPSNR, SRGAN145k theoLPIPS;
không có nghĩa checkpoint này tối ưu cả ba metric. Đường ngang làBicubic.
Trụcupdate tính riêng trong từng giai đoạn, không ghép400kGAN thành phần tiếp của1MG.
[SVG]({result_prefix}/figures/training_quality_curves.svg),
[dữ liệu vẽ]({result_prefix}/figures/training_curve_data.csv),
[hash nguồn]({result_prefix}/figures/provenance.json).

![Loss huấn luyện và lịch learning rate]({result_prefix}/figures/training_loss_lr.png)

Loss là mean từ lầnvalidation trước. SRResNetL1 khác GAN_Gtotal nên không so trị số giữa hai giai đoạn.
History hiện có không lưu lossD theo từng mốc, nên không tạo đường lossD giả định.
Mã vẽ: [plot_training_curves.py]({code_prefix}/plot_training_curves.py); không chạy model để tạo hình này.

## 2. Đánh giá mới trên 100 ảnh official validation

{scores_table(quality['models'])}

![So sánh metric trên100ảnh officialvalidation]({result_prefix}/figures/official_validation_comparison.png)

Đủ100 ảnh0801–0900, ba phương pháp dùng cùng cặp LR/HR. Các ID không giao với750 ảnh train
hoặc50 ảnh chọn checkpoint. Đây là tập giữ ngoài quá trình train/chọn checkpoint;
0801/0860 từng được xem trong demo, nên **không gọi là test mù** hay đánh giá trên miền dữ liệu mới.
Không dùng kết quả này để tuning trong lần đánh giá này.

Nguồn: [300 dòng metric từng ảnh]({result_prefix}/quality_per_image.csv),
[summaryJSON]({result_prefix}/quality_summary.json), [summaryCSV]({result_prefix}/quality_summary.csv).
Danh sách ID, SHA256 đầu vào, checkpoint, mã nguồn và môi trường ở
[quality_config.json]({result_prefix}/quality_config.json).

SRGAN có chênh lệch meanLPIPS so với SRResNet là **{delta:+.6f}**,
chênh lệch meanPSNR **{psnr_delta:+.6f}dB**; LPIPS thấp hơn ở **{lpips_wins}/100 ảnh**.
Đây là đánh đổi giữa độ tương đồng pixel và metric cảm nhận; không kết luận SRGAN tốt hơn
ở mọi ảnh hoặc khôi phục đúng chi tiết thật. Metric không tự xác nhận khuôn mặt/texture là đúng.

## 3. Protocol chính xác

- RGBfloat32[0,1], outputG clamp[0,1], PSNR dùng MSEfloat64 và lấy mean theo ảnh.
- SSIM: scikit-image, gaussian sigma1,5, win11, K1=0,01/K2=0,03,
  use_sample_covariance=False, channel_axis=-1; mean toàn bản đồ SSIM gồm biên.
  Không thay bằng SSIMcrop hoặc Y-channel trong cùng bảng.
- LPIPSAlexv0.1, input chuyển[-1,1], CPUeval/no-grad; giữ hash weights/backbone.
- PSNRuint8crop4 là cột phụ trongCSV, không thay cho PSNRfloatfull trong bảng chính.
- G suy luậnFP32, tilecore192/halo48LR, batch1, ghépfloat trênCPU.
  Bicubic dùng PillowBICUBIC. HRmodcrop cạnh phải/dưới dưới4pixel nếu cần.
- Đây là metric trên outputfloat của model; PNG trên web có thêm lượng tửuint8.
  Phiên bản thư viện local khác Kaggle được ghi lại; không gộp hai tập thành một điểm số.

Công thức CPU đã được kiểm bằng fixture đối chiếu source_metrics.py thực sự dùng khi train.
Mã chạy lại: [evaluate_project.py]({code_prefix}/evaluate_project.py).

## 4. Latency và memory suy luận thực tế

Thiết bị: **{env['gpu']}**, VRAM{mib(env['gpu_memory_bytes'])}MiB,
RAM hệ thống{env['ram_bytes']/1024**3:.1f}GiB; Python{env['python']},
PyTorch{env['versions']['torch']}. Benchmark dùng{bench['threads']}CPUthread,
batch1; center crop của0801, {bench['warmup_per_case']}warm-up và
{bench['repeats_per_case']}lần đo cho mỗi trường hợp.

{chr(10).join(table)}

Timing dùng đường **SRRunner.run thực tế của web** khi model đã nạp, hoặc Pillowresize với Bicubic.
Gồm chuyển đổi input/H2D, inference, D2H, clamp/uint8 và tạo ảnhPIL;
không gồm decodefile, nạpmodel, lưuPNG, HTTP hoặc chờ hàng đợi.
CUDA synchronize trước/sau mỗi lần đo. Mean/min/max/rawsample ở
[benchmark_samples.csv]({result_prefix}/benchmark_samples.csv) và
[benchmark_summary.json]({result_prefix}/benchmark_summary.json).

CUDAallocated/reserved là peakPyTorch, **không phải toàn bộ VRAM thiết bị**.
RSS là peak bộ nhớ toàn process lấy mẫu5ms, gồmPython/thư viện/model/output;
có thể bỏ lỡ đỉnh rất ngắn. DeltaRSS có trongCSV, không coi RSS như riêng bộ nhớweights.
LPIPS được chạy trong process chất lượng riêng, không nằm trong process benchmark.
P95 từ5mẫu chỉ mang tính mô tả; chưa phải cam kếtSLA/throughput hoặc năng lực ảnh4MP.

### Footprint và nạp model

{chr(10).join(footprint)}

Nạp model chỉ đo một lần mỗiG, gồmSHA/config, đọcweights và chuyểndevice;
không so sánh hai số này như benchmark cold-start độc lập. HaiG cùng kiến trúc.

## 5. Ảnh minh họa và kiểm chức năng

Ba crop center64×64LR được cố định trước khi so kết quả, thứ tựinputnearest/Bicubic/SRResNet/SRGAN/HR:

- [0801]({result_prefix}/previews/0801/comparison.png)
- [0860]({result_prefix}/previews/0860/comparison.png)
- [0900]({result_prefix}/previews/0900/comparison.png)

Các ảnh này minh họa hữu hạn, không thay cho đánh giá trực quan đủ100ảnh.
KiểmUI bằngfixture và kiểm API/job trước đó là bằng chứng chức năng;
metric/benchmark trong tài liệu này là suy luận thực tế, không lấy số từfixture.

## 6. Những giới hạn còn lại

- Chưa kiểm cài đặt trên máy sạch khác hoặc suy luậnCPU thực tế đại diện.
- Benchmark chỉ ba kích thước64/128/256LR; chưa xác nhận ảnh sát4MP, nhiều người dùng hay tải đồng thời.
- Chưa có người dùng nghiệm thu chất lượng cuối, nhất là mặt nhỏ/texturegiả/sọc.
- Một seed và một dataset; chưa chứng minh tổng quát với nhòe/chụp/nén thực tế.
- Báo cáoPDF, slide và thông tin/phân công thành viên vẫn cần hoàn thiện.

## 7. Chạy tự động, ít output

Từ thư mục source/workspace, cài `requirements-evaluation.txt` trong môi trường phù hợpTorch/CUDA,
rồi chạy với đường dẫn đến **đủ100cặp** officialvalidation:

```powershell
python tools/evaluate_project.py --task all --data-root "D:\\datasets\\DIV2K" --output outputs/evaluation/my_run
```

Thay đường dẫn bằng vị trí dataset thật; bộ nộp chỉ kèm ba cặp để demo.
Script lưu log vào `all.log`, `quality.log`, `benchmark.log`; chỉ in tổng kết khi xong.
`status.json` ghi trạng thái; `rows/` lưu metric từngảnh/phươngpháp để resume.
Chạy lại cùnglệnh sẽ dùng lại row hợp lệ; nếu code/config/đầu vào thay đổi, phải dùng output mới.
Benchmark luôn đo lại để không trộn hai phiên đo.
`--limit 1` chỉ là smoke-test, không được trình bày như đánh giá100ảnh.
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
