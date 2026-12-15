"""Refresh current-status references after a complete final evaluation only.

Historical run/audit documents are deliberately left unchanged.
"""
from pathlib import Path


def refresh_current_references(root: Path):
    changes = {
        "README.md": [
            ("Đây là bản chuẩn bị nộp; báo cáo, slide và đánh giá cuối vẫn cần hoàn thiện theo",
             "Đây là bản chuẩn bị nộp; báo cáo, slide và nghiệm thu chất lượng vẫn cần hoàn thiện theo"),
            ("Tạo lại bản sao sau khi sửa source gốc bằng `python tools/build_submission.py`.",
             "Tạo lại bản sao sau khi sửa source gốc bằng `python tools/build_submission.py`.\nĐã có [đánh giá100ảnh và latency/memory](docs/reviews/2026-12-10-final-evaluation.md); [cách chạy tự động](docs/AUTOMATED_EVALUATION.md).")],
        "docs/MODELS.md": [
            ("- 100 ảnh official dành cho đánh giá cuối khi lựa chọn thực hiện phần mở rộng này.",
             "- Đã đánh giá100ảnh official0801–0900 cho cả ba phương pháp; [kết quả và benchmark](reviews/2026-12-10-final-evaluation.md), không dùng bộ này để chọn checkpoint."),
            ("Đã chạy đường tile thật263×251LR. Chưa xác minh ảnh sát4MP, CPU thật hoặc benchmark latency/memory.",
             "Đã chạy đường tile thật263×251LR. Ngày10/12 đã benchmarkCUDA/RSS và latency ởLR64/128/256; chưa xác minh ảnh sát4MP hoặc modelCPU thật.")],
        "plainning.md": [
            ("100 ảnh official validation dành cho đánh giá cuối nếu thực hiện phần mở rộng này.",
             "Đã đánh giá100ảnh officialvalidation0801–0900 sau khi cố định checkpoint; [kết quả](docs/reviews/2026-12-10-final-evaluation.md)."),
            ("Đánh giá PSNR/SSIM/LPIPS, latency và memory trên phạm vi đại diện vẫn thuộc phần cần hoàn thành.",
             "Đã đoPSNR/SSIM/LPIPS trên100ảnh và latency/memory tạiLR64/128/256; còn nghiệm thu chất lượng, kiểm máy sạch và báo cáo/slide.")],
        "docs/LOCAL_WEB.md": [
            ("Chưa chạy model trênCPU thật, ảnh sát4MP hoặc benchmark latency/memory theo nhiều kích thước.",
             "Ngày10/12 đã benchmarklatency/memoryCUDA/RSS tạiLR64/128/256; [protocol và kết quả](reviews/2026-12-10-final-evaluation.md). Chưa chạy modelCPU thật hoặc ảnh sát4MP.")],
        "PROGRESS.md": [
            ("Ưu tiên end-to-end/đánh giá/bàn giao; [bộ nộp](submission/README.md) đã gom source/model/kết quả/tài liệu,17test đạt/3bỏqua; report/slide/benchmark còn thiếu theo [checklist](submission/CHECKLIST.md).",
             "Đã tự động đánh giá100ảnh/3phươngpháp và benchmarkRTX2050 tạiLR64/128/256; [kết quả](docs/reviews/2026-12-10-final-evaluation.md) đã vào[bộ nộp](submission/README.md); còn report/slide/nghiệmthu theo[checklist](submission/CHECKLIST.md)."),
            ("- Kết quả trên100 ảnh official và benchmark chung ba phương pháp chưa được xác nhận.",
             "- Đã xác nhận metric100ảnh official và benchmarkba phươngpháp, không dùng fixture làm số đo; xem báo cáo10/12."),
            ("| K5 | Chưa đạt | Luồng web/ảnh nhỏ/tile/lỗi đã kiểm, chưa xác minh sát4MP hoặc đo latency/memory đại diện |",
             "| K5 | Chưa đạt toàn phạm vi | Đã đo latency/CUDA/RSS tạiLR64/128/256; chưa xác minh sát4MP hoặc modelCPU thật |")],
    }
    updated = []
    for name, replacements in changes.items():
        path = root / name
        if not path.is_file():
            continue
        original = text = path.read_text("utf-8")
        for before, after in replacements:
            if after not in text and text.count(before) == 1:
                text = text.replace(before, after)
        if text != original:
            path.write_bytes(text.encode("utf-8"))
            updated.append(name)
    return updated
