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
            if rel.startswith("source/outputs/local_web/"):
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

    # Main application: no face models, face setup scripts or experimental UI.
    for name in ["__init__.py", "__main__.py", "app.py", "inference.py", "model_arch.py",
                 "reference.py", "face_region.py", "LICENSE.BasicSR.txt"]:
        copy(Path("local_sr") / name)
    # face_region.py is a small validator imported by app.py, not a restoration model.
    for p in sorted((ROOT / "local_sr/static").rglob("*")):
        if p.is_file() and p.name != "face_selection.js":
            copy(p.relative_to(ROOT))
    for name in ["start_local_web.cmd", "requirements-local-web.txt",
                 "lesson_24_msrresnet_baseline_kaggle.ipynb", "lesson_25_msrgan_kaggle.ipynb"]:
        copy(name)
    for name in ["test_local_sr.py", "test_local_sr_store.py", "test_local_sr_selection_reference.py"]:
        copy(Path("tests") / name)
    for p in (ROOT / "data/splits").glob("*.json"):
        copy(p.relative_to(ROOT), role="dataset_split")
    # Preserve original checkpoint paths so the app runs without the parent workspace.
    for p in [SR / "best.pt", GAN_WEB / "best.pt"]:
        copy(p, role="inference_checkpoint")
    for split, image_id in [("train", "0001"), ("valid", "0801"), ("valid", "0860")]:
        for rel in [f"DIV2K_{split}_HR/{image_id}.png", f"DIV2K_{split}_LR_bicubic/X4/{image_id}x4.png"]:
            copy(Path("data/DIV2K") / rel, role="demo_dataset_sample")
    # Small, reusable GAN initialization package, not the multi-GB dataset ZIP.
    for name in ["lesson25_best995k_pretrain_input.zip", "lesson25_pretrain_manifest.json",
                 "lesson24_input_manifest.json"]:
        copy(Path("deliverables/kaggle") / name, Path("source/training_inputs") / name, "training_input")

    rows = []
    for label, payload, criterion in [("srresnet", SR, "max_PSNR"), ("srgan", GAN, "min_LPIPS")]:
        history = json.loads((ROOT / payload / "history.json").read_text("utf-8"))
        best = max(history, key=lambda x: x["PSNR_dB"]) if label == "srresnet" else min(history, key=lambda x: x["LPIPS"])
        base = Path("results") / label
        for name in ["config.json", "runtime.json", "reference.json", "status.json", "history.json", "split.json", "data_source.json"]:
            copy(payload / name, base / name, "recorded_training_evidence")
        copy(payload / best["metrics_dir"] / "per_image.csv", base / "best_per_image.csv", "recorded_metrics")
        preview_dir = ROOT / payload / best["metrics_dir"].replace("metrics/", "previews/")
        for p in sorted(preview_dir.glob("*.png")):
            copy(p.relative_to(ROOT), base / "best_previews" / p.name, "recorded_preview")
        # Executed source snapshots supplement editable notebooks with provenance.
        for p in sorted((ROOT / payload).glob("source*")):
            copy(p.relative_to(ROOT), Path("source/training_executed") / label / p.name, "executed_source_snapshot")
        rows.append({"model": label, "selected_step": best["step"], "selection": criterion,
                     "PSNR_dB": best["PSNR_dB"], "SSIM": best["SSIM"], "LPIPS": best["LPIPS"],
                     "evaluation_set": "DIV2K internal validation 50 (checkpoint selection set)"})
    from io import StringIO
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write("results/metrics_summary.csv", buffer.getvalue(), "derived_from_existing_history")
    for name in ["verification.json", "saved_result_preview.png"]:
        copy(Path("outputs/local_web_validation/before_after_20261210") / name,
             Path("results/web") / name, "recorded_ui_evidence")
    validation = Path("outputs/submission_validation/20261210/verification.json")
    if (ROOT / validation).is_file():
        copy(validation, "results/packaging_verification.json", "packaging_verification")

    write("README.md", """
        # Image Super-Resolution ×4 — bộ bàn giao dự kiến

        Ứng dụng web local phóng ảnh RGB ×4 bằng SRGAN, xem trước–sau bằng thanh kéo và tải PNG.
        Có SRResNet và Bicubic trong mục so sánh nâng cao. Phạm vi: ảnh tự nhiên DIV2K Bicubic ×4.
        Đây là bộ source và bằng chứng đã chọn lọc; **chưa phải bộ nộp hoàn tất**.

        ## Lộ trình đọc dành cho giảng viên

        | Mục đích | Đọc / mở |
        | --- | --- |
        | Chạy demo ngay | [Cài đặt và demo](docs/SETUP.md) |
        | Hiểu luồng hệ thống và vị trí source | [Kiến trúc](docs/ARCHITECTURE.md) |
        | Xem dataset, preprocessing và split | [Dữ liệu](docs/DATASET.md) |
        | Xem cách xây dựng và huấn luyện G/D | [Huấn luyện](docs/TRAINING.md) |
        | Xem metric, bằng chứng và giới hạn | [Đánh giá](docs/EVALUATION.md) |
        | Phân biệt phần tự làm và tái sử dụng | [Nguồn và giấy phép](docs/SOURCES.md) |
        | Kiểm tra những gì còn thiếu trước nộp | [Checklist](CHECKLIST.md) |

        ## Chạy nhanh

        1. Cài môi trường theo [SETUP.md](docs/SETUP.md).
        2. Mở [source/start_local_web.cmd](source/start_local_web.cmd).
        3. Truy cập http://127.0.0.1:8765, chọn ảnh, bấm phóng lớn, kéo so sánh và tải PNG.

        Ví dụ LR có HR: [0860x4.png](source/data/DIV2K/DIV2K_valid_LR_bicubic/X4/0860x4.png).
        [Ảnh giao diện đã lưu](results/web/saved_result_preview.png) dùng kết quả suy luận cũ;
        kiểm thử thanh kéo dùng API fixture, không phải phép đánh giá chất lượng mới.

        ## Nội dung bộ bàn giao

        | Thư mục / file | Nội dung |
        | --- | --- |
        | `source/` | Source web, hai notebook chính, snapshot mã đã chạy, checkpoint, mẫu dữ liệu và test |
        | `docs/` | Sáu tài liệu giúp đọc, chạy lại và kiểm tra phương pháp |
        | `results/` | History/config/runtime, metric từng ảnh, preview và bằng chứng UI đã có |
        | `report/` | Vị trí đặt báo cáo cuối; hiện chưa có báo cáo cuối |
        | `slides/` | Vị trí đặt slide; hiện chưa có slide cuối |
        | `MANIFEST.json` | Danh mục file, SHA256 và nguồn bản sao để đối chiếu |

        ## Trạng thái hiện tại

        SRResNet đã train đủ 1.000.000 update, dùng best995k. GAN đã train đủ 400.000 update,
        dùng best145k theo LPIPS; nghiệm thu chất lượng cuối còn mở. Metric hiện tại trên 50 ảnh
        validation dùng để chọn checkpoint, chưa là test độc lập. Chưa có benchmark inference
        latency/memory chuẩn hóa. Chưa có báo cáo và slide cuối.

        Không kèm bài học 01–23, GFPGAN/CodeFormer, môi trường Python, cache hoặc toàn bộ DIV2K.
        Các bản gốc được giữ trong workspace nghiên cứu. Bộ này được tạo bằng
        `python tools/build_submission.py` từ workspace, không phải bằng cách di chuyển bản gốc.
        Sau khi sửa source gốc cần tạo lại bộ bàn giao. Script sẽ dừng nếu phát hiện chỉnh tay
        hoặc file mới trong bộ cũ, để tránh ghi đè công việc.
        Ngoại lệ: `source/outputs/local_web/` là ảnh upload/kết quả sinh khi chạy demo;
        giữ nguyên khi cập nhật, không nằm trongMANIFEST. Khi đóngZIP nộp, chỉ lấy các file
        trongMANIFEST để không kèm lịch sử upload/kết quả riêng của người dùng.
    """)
    write("docs/SETUP.md", """
        # Cài đặt và chạy demo

        ## Môi trường

        Python 3.11 trở lên. Môi trường web đã dùng trên máy phát triển: Python 3.11,
        PyTorch 2.9.1+cu128, RTX 2050 4GB; xem [requirements](../source/requirements-local-web.txt).
        Chưa kiểm trên một máy sạch khác. Không cần GFPGAN, CodeFormer, Node.js hoặc CDN.

        Từ thư mục `submission/source`, PowerShell:

        ```powershell
        py -3.11 -m venv .venv
        .\.venv\Scripts\Activate.ps1
        python -m pip install -r requirements-local-web.txt
        python -m local_sr
        ```

        Nếu PowerShell chặn activate, gọi trực tiếp `.\.venv\Scripts\python.exe` thay cho `python`.
        PyTorch/CUDA phải phù hợp driver và GPU; requirements không bảo đảm chọn đúng CUDA build.
        CPU là đường dự phòng trong code, chưa có phép đo suy luận CPU thật đại diện.
        Khi môi trường đã cài và activate, có thể dùng `start_local_web.cmd`.

        ## Kịch bản demo

        1. Mở http://127.0.0.1:8765 và giữ terminal chạy.
        2. Chọn `data/DIV2K/DIV2K_valid_LR_bicubic/X4/0860x4.png`.
        3. Xác nhận web nhận HR tham chiếu; bấm **Phóng lớn ảnh ×4**.
        4. Kéo trước–sau, thử Vừa khung / 100% / 200%, tải PNG.
        5. Mở so sánh nâng cao, chọn thêm SRResNet/Bicubic và dùng **Nhiều ảnh**.
        6. Thử ảnh PNG/JPEG của người dùng; ảnh không có HR vẫn chạy được.

        Sau khi có kết quả, đặt con trỏ trên ảnh rồi mở/chụm hai ngón trên touchpad để zoom.
        Có thể giữCtrl và lăn chuột. Vùng dưới con trỏ được giữ cố định, các ảnh/HR phóng cùng mức;
        cuộn hai ngón di chuyển ảnh. Dùng Vừa khung để trở về toàn ảnh; nhãn cạnh nút cho biết phần trăm.

        Dừng bằng Ctrl+C. Kết quả mới ở `source/outputs/local_web/`.
        Mỗi chiều tăng 4 lần; ảnh 400×300 thành 1600×1200.

        ## Kiểm tra source không chạy model

        ```powershell
        python -m pip install httpx==0.28.1
        python -m unittest discover -s tests -p "test_local_sr*.py" -v
        ```

        Không đặt `LOCAL_SR_REAL=1` nếu chỉ cần kiểm chức năng bằng fixture.
        Các test suy luận thật được opt-in riêng, không phải benchmark.

        ## Lỗi thường gặp

        | Hiện tượng | Cách xử lý |
        | --- | --- |
        | Thiếu thư viện | Kiểm tra interpreter đang dùng và cài requirements vào đúng môi trường |
        | Không tìm thấy checkpoint / SHA sai | Đối chiếu MANIFEST; giữ nguyên cấu trúc `source/outputs/runs/` |
        | Port 8765 đang được dùng | Dừng bản web cũ bằng Ctrl+C rồi chạy lại |
        | Giao diện cũ sau cập nhật | Khởi động lại backend và Ctrl+F5 |
        | Không hiện HR | Chọn đúng LR nguyên bản; gói chỉ kèm 0001, 0801, 0860 |
        | GPU thiếu bộ nhớ | Đóng ứng dụng GPU khác hoặc thử ảnh nhỏ hơn |

        Giới hạn tiếp nhận: PNG/JPEG ≤25MiB, ≤4 triệu pixel. Đây không phải cam kết tốc độ
        hay bộ nhớ ở ảnh sát giới hạn; chưa kiểm đầy đủ phạm vi đó.
    """)
    write("docs/ARCHITECTURE.md", """
        # Kiến trúc và bản đồ source code

        ## Luồng xử lý

        Trình duyệt gửi ảnh → FastAPI kiểm định dạng/kích thước → áp dụng EXIF orientation,
        chuyển RGB (alpha trên nền trắng) → tạo job → chạy phương pháp được chọn → lưu PNG,
        metadata → trình duyệt lấy trạng thái và hiển thị / tải ảnh.

        Một worker xử lý tuần tự. Hai generator được nạp khi cần; chọn CUDA nếu sẵn sàng,
        nếu không dùng CPU. Model nhận float RGB [0,1], xuất ×4; đầu ra được clamp,
        làm tròn về uint8 rồi lưu PNG. Tile có halo48 LR, ghép lõi trên CPU; khi OOM thử tile nhỏ hơn.

        HR chỉ dùng đối chiếu: tên LR phải khớp và pixel đầu vào phải trùng LR trong dataset.
        HR không được đưa vào generator. 100%/200% tính theo pixel màn hình, có xét DPR.

        ## Source web trong `source/`

        | File | Trách nhiệm |
        | --- | --- |
        | [local_sr/__main__.py](../source/local_sr/__main__.py) | CLI, mở trình duyệt, chạy Uvicorn |
        | [local_sr/app.py](../source/local_sr/app.py) | API, kiểm đầu vào, hàng chờ, job, PNG và metadata |
        | [local_sr/inference.py](../source/local_sr/inference.py) | Kiểm SHA/config, nạp G, full/tiled inference |
        | [local_sr/model_arch.py](../source/local_sr/model_arch.py) | Modified SRResNet noBN, dùng cho cả hai G |
        | [local_sr/reference.py](../source/local_sr/reference.py) | Tìm đúng cặp HR theo tên và pixel |
        | [local_sr/static/app.js](../source/local_sr/static/app.js) | Upload, chọn phương pháp, trạng thái, zoom và bố cục |
        | [local_sr/static/before_after.js](../source/local_sr/static/before_after.js) | Thanh kéo chuột/cảm ứng/phím |
        | [local_sr/static/index.html](../source/local_sr/static/index.html) | Giao diện |
        | [local_sr/static/style.css](../source/local_sr/static/style.css) | Bố cục và trình bày |
        | [tests](../source/tests/) | Kiểm API/job/PNG, xử lý ảnh, chọn model và HR |

        `face_region.py` được giữ vì app còn import bộ kiểm tham số này; không chứa model mặt.
        API còn nhánh bảo vệ/tương thích của thử nghiệm cũ nhưng chạy với `experimental_faces=False`.
        Bộ nộp không chứa module/trọng số/UI mặt; không bật nhánh thử nghiệm trong bản này.

        ## Source huấn luyện

        [Notebook24](../source/lesson_24_msrresnet_baseline_kaggle.ipynb): G, reader, sampler,
        augmentation, L1, optimizer, scheduler, validation và checkpoint/resume.

        [Notebook25](../source/lesson_25_msrgan_kaggle.ipynb): thêm D, VGG perceptual loss,
        adversarial loss, hai optimizer và logic cập nhật G/D.

        [training_executed](../source/training_executed/) giữ snapshot từ Output thực tế,
        để đối chiếu implementation đã chạy. Đây là source provenance, không phải entry point
        thay cho notebook. Các notebook tự chứa mã cần thiết, không cần các bài học 01–23.
    """)
    write("docs/DATASET.md", """
        # Dữ liệu và preprocessing

        Dataset chính: [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/), ảnh tự nhiên RGB,
        LR Bicubic ×4 ghép với HR. Nhóm chưa triển khai nhánh MRI/IXI.

        ## Chia tập

        Từ 800 ảnh train chính thức, dùng 750 ảnh train và 50 ảnh validation nội bộ cố định.
        Manifest: [div2k_750_50_seed42.json](../source/data/splits/div2k_750_50_seed42.json).
        Split seed42 khác training seed0. Snapshot split dùng trong phiên chạy và cấu hình
        lưu ở [results/srresnet](../results/srresnet/) và [results/srgan](../results/srgan/).
        100 ảnh official validation chưa có kết quả đánh giá cuối trong bộ này.

        ## Chuẩn bị để train lại

        Tải DIV2K train HR và train LR Bicubic ×4 từ website dataset. Giữ cấu trúc
        `DIV2K_train_HR/0001.png` và `DIV2K_train_LR_bicubic/X4/0001x4.png`.
        Đưa thư mục/ZIP tương ứng vào Kaggle Input, đặt `DATA_ROOT_OVERRIDE` nếu cần.
        [Manifest gói dữ liệu cũ](../source/training_inputs/lesson24_input_manifest.json)
        ghi nguồn/hash tham chiếu; ZIP gốc nhiều GB không kèm bộ nộp.

        Sampler chọn ảnh đều có hoàn lại; paired crop LR32×32 / HR128×128,
        hflip/vflip/transpose đồng bộ với xác suất0,5. Reader cache uint8 lossless,
        chuyển float [0,1] khi cần. Chi tiết thực thi nằm trong hai notebook.

        Validation dùng ảnh đầy đủ theo protocol đã ghi, không áp augmentation train.
        Khi ghép HR trên web, crop cạnh phải/dưới dưới4pixel nếu cần khớp kích thước ×4.

        ## Dữ liệu kèm để demo

        Chỉ có ba cặp nguyên bản: train0001, valid0801 và valid0860; cùng crop0518
        cho nút ảnh mẫu, có [provenance](../source/local_sr/static/assets/div2k_0518_crop.provenance.json).
        Ba cặp không phải một tập test mới, crop0518 không phải ví dụ độc lập khỏi train.
        Ảnh valid0860 từng dùng để xem thử web; không dùng bộ demo để tuyên bố test mù.
        Ảnh crop mẫu không tự ghép HR toàn ảnh. Giữ attribution DIV2K; tham khảo điều khoản
        dataset trước khi phân phối rộng hơn bộ bàn giao học phần.
    """)
    write("docs/TRAINING.md", """
        # Xây dựng và huấn luyện mô hình

        Nhóm dùng Modified SRResNet noBN 16block/64feature ×4 tham chiếu BasicSR,
        không phải bản tái lập nguyên xi kiến trúc SRResNet có BN trong paper SRGAN gốc.
        [Nguồn và phần thích nghi](SOURCES.md).

        ## Hai giai đoạn đã hoàn tất

        | Giai đoạn | Khởi tạo / mục tiêu | Cấu hình chính | Chọn checkpoint |
        | --- | --- | --- | --- |
        | SRResNet | G train từ đầu, L1 reconstruction | 1M update, batch16, Adam2e-4, cosine4×250k | Max meanPSNR:995k |
        | SRGAN | G từ best995k; D khởi tạo mới, VGG19 pretrained cố định | 400k update, batch16, hai Adam1e-4, LR×0,5 tại50k/100k/200k/300k | Min meanLPIPS:145k |

        GAN cập nhật **cả G và D**, VGG không học. Objective G:
        `0.01 × L1_pixel + 1.0 × L1_VGG19_conv5_4_preReLU + 0.005 × GAN_BCE`.
        D là VGGStyleDiscriminator128, phân biệt HR thật và ảnh G sinh ra;
        GAN dùng BCEWithLogits. VGG nhận ImageNet normalization.
        Cả hai giai đoạn FP32, Adam betas(0.9,0.99), không EMA, validation mỗi5k.
        [Config SRResNet](../results/srresnet/config.json), [config SRGAN](../results/srgan/config.json)
        là căn cứ tham số chính xác.

        ## Chạy lại trên Kaggle

        1. Import [Notebook24](../source/lesson_24_msrresnet_baseline_kaggle.ipynb), gắn DIV2K
           theo [DATASET](DATASET.md). Dùng GPU T4. Cài phần phụ thuộc khi notebook yêu cầu.
        2. Fresh: đặt `RESUME_FROM=None` rõ ràng trước setup. Chạy tuần tự các cell,
           chỉ bật `RUN_LONG_TRAINING=True` khi muốn huấn luyện. Xuất Output cuối phiên.
        3. Resume: gắn ZIP Output đúng lượt vào Input, chọn `RESUME_FROM` đúng nguồn.
           Last giữ optimizer/scheduler/RNG/cursor/pending validation; best chỉ dùng inference.
        4. GAN fresh: import [Notebook25](../source/lesson_25_msrgan_kaggle.ipynb), gắn cùng DIV2K
           và [lesson25_best995k_pretrain_input.zip](../source/training_inputs/lesson25_best995k_pretrain_input.zip).
           Đặt `RESUME_FROM=None`, `G_PRETRAIN_FROM='auto'` khi chỉ có một nguồn phù hợp.
        5. Kiểm nguồn best995k, chạy tuần tự và bật training có chủ đích. Nếu train lại baseline
           tạo checkpoint mới thì cần tạo lại gói khởi tạo tương ứng, không dùng nhầm best của lượt cũ.
        6. GAN resume cần OutputGAN đầy đủ và nguồn VGG. Không dùng bestG để resume.

        Hai notebook có thể giữ lựa chọn resume từ quá trình nghiên cứu; kiểm cell thiết lập
        trước khi chạy. Bộ bàn giao **không kèm last.pt/optimizer để nối lượt cũ**; có source
        để chạy mới và bestG để demo. Trọng số VGG/LPIPS có thể cần tải phụ thuộc/Internet;
        gói khởi tạo đã kèm VGG19 features. Web chỉ cần G, không cần D/VGG.

        ## Bằng chứng thực tế

        [History SRResNet](../results/srresnet/history.json) có201mốc0–1M;
        [history GAN](../results/srgan/history.json) có81mốc0–400k.
        Runtime ở mỗi thư mục ghi phiên bản thực tế trên Kaggle; khác môi trường web local.
        GPU được ghi là T4, device_count2 không có nghĩa code đã train đaGPU.
        BestGAN145k không thay đổi đến400k; chọn theo tiêu chí LPIPS đã đặt trước.
        Việc đóng gói này không chạy notebook, train hoặc benchmark mới.
    """)
    write("docs/EVALUATION.md", """
        # Kết quả, protocol và giới hạn

        ## Chất lượng đã đo

        | Checkpoint | PSNR(dB) ↑ | SSIM ↑ | LPIPS ↓ |
        | --- | ---: | ---: | ---: |
        | SRResNet995k | 28.364258 | 0.819229 | 0.256957 |
        | SRGAN145k | 26.028791 | 0.743978 | 0.131102 |

        Nguồn: [bảng CSV](../results/metrics_summary.csv), history và best_per_image.csv
        trong [SRResNet](../results/srresnet/) / [SRGAN](../results/srgan/).
        Không phải số mới suy luận trong lúc đóng gói. Chưa thêm số Bicubic vào bảng này
        khi chưa trích đối chiếu cùng protocol; giữ dữ liệu baseline trong gói khởi tạo GAN.

        **Đây là 50 ảnh validation nội bộ dùng chọn checkpoint, không phải test độc lập.**
        Primary protocol: RGB float clamp [0,1], full-image PSNR, SSIM trung bình full map,
        LPIPS Alex v0.1. Protocol phụ PSNR uint8 crop4 được ghi riêng trong history;
        không trộn hai protocol. Xem implementation metric trong
        [source_metrics.py](../source/training_executed/srgan/source_metrics.py).
        Web chưa tính metric tham chiếu cho từng job.

        GAN có LPIPS thấp hơn nhưng PSNR/SSIM thấp hơn; không kết luận GAN tốt hơn ở mọi ảnh.
        Các [preview SRResNet](../results/srresnet/best_previews/) và
        [preview GAN](../results/srgan/best_previews/) dùng ảnh0007/0518/0575 của tập nội bộ.
        Cần nghiệm thu đại diện thêm về texture giả, sọc, biên, màu và khuôn mặt nhỏ.
        Model học Bicubic ×4, không bảo đảm phục hồi mọi dạng nhòe/nén hoặc chi tiết thật đã mất.

        ## Kiểm chức năng đã có

        Test trong [source/tests](../source/tests/) kiểm đầu vào, job, PNG×4, chọn phương pháp,
        tìm HR, alpha/EXIF, hàng chờ và OOM fixture. Test model thật là opt-in.
        [verification.json](../results/web/verification.json) ghi kiểm thanh kéo bằng Chrome/CDP
        với API fixture: chuột/cảm ứng/phím, mask trái/phải, DPR/zoom và xóa cặp cũ.
        [Ảnh minh họa](../results/web/saved_result_preview.png) dùng kết quả thật lưu từ lần chạy trước.
        Không đồng nhất kiểm UI bằng fixture với inference hoặc đánh giá chất lượng mới.

        Kiểm đóng gói10/12 từ chính `submission/source`:17test đạt,3test suy luận thật bỏ qua;
        hash và linkMD đã kiểm. Biên bản ở `results/packaging_verification.json` khi đã kiểm bộ.
        Đây là kiểm trên máy phát triển, chưa chứng minh cài được trên máy sạch khác.

        ## Những gì chưa đo / chưa hoàn tất

        - Chưa có báo cáo test cuối độc lập/official100 cho cả ba phương pháp.
        - Chưa có benchmark inference latency/memory chuẩn hóa theo kích thước ảnh và thiết bị.
        - Thời gian web có thể gồm nạp model lần đầu; không thay cho latency benchmark.
        - CUDA peak trong runtimeGAN là số từ phiên training/validation, không phải inference footprint.
        - Chưa kiểm máy sạch khác, CPU thật đại diện hoặc ảnh sát4MP.
        - Chưa chốt nghiệm thu chất lượng và model cuối cho bản nộp.

        Bước đánh giá tiếp theo cần công bố tập ảnh, thiết bị, warm-up/số lần đo, phạm vi timing,
        batch, tile, xử lý CUDA synchronization và peak allocated/reserved hoặc RAM tương ứng.
        Đây là phần còn phải thực hiện, không phải kết quả đã có.
    """)
    write("docs/SOURCES.md", """
        # Nguồn tham chiếu, đóng góp và giấy phép

        ## Phần nhóm triển khai / thích nghi

        Pipeline Kaggle chia750/50, reader/cache lossless, sampler/crop/augmentation,
        điều phối phiên/resume/checkpoint, lựa chọn checkpoint và lưu provenance;
        huấn luyện SRResNet từ đầu rồi fine-tune G cùng D; web FastAPI, upload/job,
        tiled inference/OOM, so sánh/HR/zoom/thanh kéo và xuất PNG.
        Không tuyên bố nhóm sáng tạo kiến trúc MSRResNet, VGG19 hoặc metricLPIPS.

        ## Thành phần tái sử dụng

        | Thành phần | Nguồn / định danh |
        | --- | --- |
        | SRGAN, ý tưởng perceptual/adversarial SR | [Ledig et al., CVPR2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Ledig_Photo-Realistic_Single_Image_CVPR_2017_paper.html) |
        | Modified SRResNet noBN / recipe tham chiếu | [BasicSR commit b638e0e](https://github.com/XPixelGroup/BasicSR/tree/b638e0e09efa150293423adab6f47a335fb8cd1a) |
        | D VGGStyleDiscriminator128 | BasicSR, discriminator_commit trong [referenceGAN](../results/srgan/reference.json) |
        | VGG19 pretrained ImageNet | [PyTorch weights](https://download.pytorch.org/models/vgg19-dcbb9e9d.pth), frozen features conv5_4 |
        | DIV2K | [Trang dataset](https://data.vision.ee.ethz.ch/cvl/DIV2K/) |
        | LPIPS Alex v0.1 | [Tác giả / implementation](https://github.com/richzhang/PerceptualSimilarity) |
        | Web / tính toán | FastAPI, Uvicorn, PyTorch, Pillow, NumPy theo requirements |

        Source BasicSR giữ copyright và [Apache-2.0](../source/local_sr/LICENSE.BasicSR.txt).
        Nguồn/hash chi tiết: [referenceSRResNet](../results/srresnet/reference.json),
        [referenceGAN](../results/srgan/reference.json),
        [manifest khởi tạo](../source/training_inputs/lesson25_pretrain_manifest.json).
        Không tự gán một giấy phép mới cho toàn project hoặc dataset/trọng số bên thứ ba.

        ## Checkpoint trong web

        | G | Update | SHA256 |
        | --- | ---: | --- |
        | SRResNet | 995000 | `be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664` |
        | SRGAN | 145000 | `3f3902404cb7a3667b046097901f7de8de1d371f877a7cc67f5151e971229d33` |

        Hai file giữ nguyên byte, không đổi weights hoặc serialize lại. Nguồn bản sao ở MANIFEST.
        Trọng số G do nhóm train theo adaptation đã công bố; VGG là pretrained bên ngoài.
        GFPGAN/CodeFormer đã tạm dừng và không thuộc bộ sản phẩm bàn giao này.

        ## Đối chiếu đề

        Đề yêu cầu source code, report, slides; Track1 cần pipeline end-to-end và đánh giá thực tế.
        TopicSR yêu cầu SRResNet/SRGAN ×4, perceptualVGG/adversarial, PSNR/SSIM/LPIPS.
        Nhóm chọn nhánh ảnh tự nhiên DIV2K. Bộ này cung cấp source chứ không chỉ checkpoint;
        report/slide và phần đánh giá còn thiếu được theo dõi ở [CHECKLIST](../CHECKLIST.md).
    """)
    write("CHECKLIST.md", """
        # Checklist trước khi nộp

        Đây là danh mục hoàn thiện nội bộ, không phải rubric bổ sung của giảng viên.

        - [x] Gom source web HTML/CSS/JS/Python, launcher và dependency.
        - [x] Kèm hai notebook chính24/25 và snapshot mã huấn luyện thực tế.
        - [x] Kèm bestG SRResNet995k / SRGAN145k, nguồn và SHA256.
        - [x] Kèm split, mẫuLR/HR, cấu hình, history, metric và preview hiện có.
        - [x] Tách tài liệu theo cách chạy, kiến trúc, dữ liệu, train, đánh giá và nguồn.
        - [x] Loại thử nghiệm mặt, bài học cũ, cache, môi trường và dataset đầy đủ khỏi bộ nộp.
        - [ ] Điền tên đề tài cuối, thành viên/MSSV và phân công thật vàoREADME/report.
        - [ ] Chốt model và nghiệm thu chất lượng trên tập ảnh đại diện.
        - [ ] Hoàn tất bảng đánh giá cùng protocol cho Bicubic/SRResNet/SRGAN.
        - [ ] Đo inference latency và memory trên thiết bị/phạm vi công bố.
        - [ ] Kiểm cài đặt từ bộ nộp trên môi trường sạch / máy khác.
        - [ ] Hoàn thiện báo cáoPDF trong `report/`.
        - [ ] Hoàn thiện slidePDF/PPTX trong `slides/`.
        - [ ] Chuẩn bị kịch bản demo/video theo chỉ dẫn nộp chính thức nếu có.
        - [ ] Kiểm link, manifest/hash và tạo ZIP cuối sau khi các file đã hoàn thiện.

        Không xóa bản gốc trong workspace khi đóng gói. Không đưa notebook thử nghiệm,
        history huấn luyện cũ chưa chọn hoặc GFPGAN/CodeFormer vào nội dung kết luận chính.
        Trước khi công bố kết quả, giữ rõ validation chọn checkpoint khác với test độc lập.
    """)
    write("report/README.md", """
        # Báo cáo cuối — chưa có

        Đặt báo cáoPDF cuối ở đây khi hoàn thiện. CácMD hiện có là tài liệu kỹ thuật,
        chưa thay thế báo cáo học phần. Gợi ý nội dung: bài toán/giá trị sử dụng, dữ liệu,
        phương pháp và nguồn, huấn luyện, hệ thống, protocol/kết quả, latency/memory,
        demo, hạn chế và phân công thành viên.
    """)
    write("slides/README.md", """
        # Slide cuối — chưa có

        Đặt PDF/PPTX thuyết trình ở đây. Nên đi từ nhu cầu người dùng → demo → pipeline
        → cách train → kết quả/chi phí → giới hạn/đóng góp. Chưa tạo slide trong lượt sắp xếp này.
    """)
    write("source/requirements-test.txt", """
        -r requirements-local-web.txt
        httpx==0.28.1
    """, "test_dependency")
    write("source/.gitignore", """
        .venv/
        __pycache__/
        *.py[cod]
        .ipynb_checkpoints/
        outputs/local_web/
    """, "source")
    pinch_evidence = ROOT / "outputs/local_web_validation/touchpad_20261210/verification.json"
    if pinch_evidence.is_file():
        copy(pinch_evidence.relative_to(ROOT), "results/web/touchpad_verification.json", "recorded_ui_evidence")

    # Generate evaluation sections only from complete, machine-readable evidence.
    evaluation = Path(os.environ.get("SR_EVALUATION_DIR", ROOT / "outputs/evaluation/final_20261210"))
    quality_file = evaluation / "quality_summary.json"
    benchmark_file = evaluation / "benchmark_summary.json"
    evaluation_complete = False
    if quality_file.is_file() and benchmark_file.is_file():
        quality_candidate = json.loads(quality_file.read_text("utf-8"))
        if quality_candidate.get("full_official_100") and quality_candidate.get("status") == "complete":
            from plot_training_curves import build_curves
            build_curves(evaluation, DEST / "results")
    if (evaluation / "figures/provenance.json").is_file():
        for p in sorted((evaluation / "figures").rglob("*")):
            if p.is_file():
                copy(p.relative_to(ROOT), Path("results/evaluation/figures") / p.relative_to(evaluation / "figures"),
                     "plots_from_recorded_training_histories")
        for name in ["recorded_validation.json", "recorded_validation.csv"]:
            copy((evaluation / name).relative_to(ROOT), Path("results/evaluation") / name, "recorded_validation_aggregate")
        copy("tools/plot_training_curves.py")
        copy("requirements-evaluation.txt")
        figures_note = """\n## Biểu đồ theo tiến trình huấn luyện\n\n![PSNR, SSIM, LPIPS trên50ảnh nội bộ theo update](../results/evaluation/figures/training_quality_curves.png)\n\nChấm tím là checkpoint được chọn:SRResNet995k theoPSNR vàSRGAN145k theoLPIPS. Đường ngang làBicubic.\n50ảnh này dùng chọn checkpoint, không phải100ảnh officialvalidation.\n\n![Training loss và lịch learning rate](../results/evaluation/figures/training_loss_lr.png)\n\nLoss hai giai đoạn có định nghĩa khác nhau, không so trị số trực tiếp. History này chỉ có L1baseline/Gtotal, không có đường lossD.\n[CSV vẽ hình](../results/evaluation/figures/training_curve_data.csv), [provenance](../results/evaluation/figures/provenance.json).\n"""
        for document in ["docs/TRAINING.md", "docs/EVALUATION.md"]:
            _, content, role = files[document]
            files[document] = (None, content + figures_note.encode("utf-8"), role)
    if quality_file.is_file() and benchmark_file.is_file():
        quality_result = json.loads(quality_file.read_text("utf-8"))
        benchmark_result = json.loads(benchmark_file.read_text("utf-8"))
        evaluation_complete = (quality_result.get("status") == benchmark_result.get("status") == "complete"
                               and quality_result.get("full_official_100") is True)
    if evaluation_complete:
        from render_evaluation import render_report
        for name in ["evaluate_project.py", "render_evaluation.py", "plot_training_curves.py"]:
            copy(Path("tools") / name)
        copy("requirements-evaluation.txt")
        copy("tests/test_evaluate_project.py")
        for name in ["recorded_validation.json", "recorded_validation.csv", "quality_config.json",
                     "quality_summary.json", "quality_summary.csv", "quality_per_image.csv",
                     "benchmark_summary.json", "benchmark_summary.csv", "benchmark_samples.csv"]:
            copy((evaluation / name).relative_to(ROOT), Path("results/evaluation") / name,
                 "automated_final_evaluation")
        for p in sorted((evaluation / "previews").rglob("*")):
            if p.is_file():
                copy(p.relative_to(ROOT), Path("results/evaluation/previews") / p.relative_to(evaluation / "previews"),
                     "fixed_evaluation_crop")
        write("docs/EVALUATION.md", render_report(evaluation))
        current_report = ROOT / "docs/reviews/2026-12-10-final-evaluation.md"
        current_report.write_bytes(render_report(evaluation,
            os.path.relpath(evaluation, current_report.parent).replace(os.sep, "/"), "../../tools").encode("utf-8"))

        def amend(name, old_text, new_text):
            _, content, role = files[name]
            text = content.decode("utf-8")
            if text.count(old_text) != 1:
                raise ValueError(f"Expected one documentation section in {name}: {old_text}")
            files[name] = (None, text.replace(old_text, new_text).encode("utf-8"), role)

        amend("README.md", "Metric hiện tại trên 50 ảnh\nvalidation dùng để chọn checkpoint, chưa là test độc lập. Chưa có benchmark inference\nlatency/memory chuẩn hóa. Chưa có báo cáo và slide cuối.",
              "Đã tự động đối chiếu metric50ảnh nội bộ và đánh giá đủ100ảnh officialvalidation cho cả ba phương pháp.\nĐã đo latency/memory tại LR64/128/256 trên máy local; xem EVALUATION để biết protocol/phạm vi.\nChưa có báo cáo, slide cuối hoặc xác nhận cài trên máy sạch khác.")
        amend("CHECKLIST.md", "- [ ] Hoàn tất bảng đánh giá cùng protocol cho Bicubic/SRResNet/SRGAN.",
              "- [x] Hoàn tất bảng PSNR/SSIM/LPIPS cùng protocol cho cả ba phương pháp trên100ảnh officialvalidation.")
        amend("CHECKLIST.md", "- [ ] Đo inference latency và memory trên thiết bị/phạm vi công bố.",
              "- [x] Đo inference latency/memory trên RTX2050, LR64/128/256; không suy rộng đến ảnh4MP.")
        amend("docs/DATASET.md", "100 ảnh official validation chưa có kết quả đánh giá cuối trong bộ này.",
              "Đã đánh giá100ảnh officialvalidation0801–0900 với cả ba phương pháp; [kết quả và protocol](EVALUATION.md).")
        amend("docs/SOURCES.md", "report/slide và phần đánh giá còn thiếu được theo dõi ở",
              "report/slide và phần nghiệm thu còn thiếu được theo dõi ở")
        note = ("\n## Đánh giá tự động bổ sung\n\nSource chạy metric/benchmark nằm trong `tools/evaluate_project.py`, "
                "dependency ở `requirements-evaluation.txt`. Cần đủ100cặp officialvalidation ngoài ba cặp demo. "
                "[Protocol, lệnh chạy và kết quả](EVALUATION.md).\n")
        _, content, role = files["docs/SETUP.md"]
        files["docs/SETUP.md"] = (None, content + note.encode("utf-8"), role)

    # The user closed model experiments on11/12. Preserve evaluation evidence, then
    # freeze the product scope without marking report/slides or clean-machine setup complete.
    write("docs/FINAL_SCOPE.md", """
        # Phiên bản sản phẩm đã chốt ngày11/12/2026

        Người dùng đã dùng thử bảnGAN+OCR20k, nhận xét kém hơn và yêu cầu bỏ để chuyển sang báo cáo/slide.
        Luồng chính dùng **SRGAN best145k**. Mục nâng cao chỉ cóSRResNet995k/SRGAN145k/Bicubic.
        [Nguồn/hash hai checkpoint](SOURCES.md), [kết quả và protocol](EVALUATION.md).

        Web nhậnPNG/JPEG → xử lýRGB×4 bằngG/tile → xemtrước–sau/zoom/tảiPNG.
        Chọn nhiều phương pháp có ảnh cạnh nhau, HR đúng cặp ở ngoài cùng phải nếu có trongdata.
        Không nạpD/VGG/OCR khi suy luận, không có lựa chọnSRGAN20k hoặc các module mặt.

        SRResNet đã train1Mupdate, chọn995k theoPSNR; GAN đã train400kupdate, chọn145k theoLPIPS
        trên50ảnh nội bộ. Giữ nguyên các tiêu chí đó; không chọn lại theo100ảnh officialvalidation.
        Kết quả100ảnh và benchmarkRTX2050 tạiLR64/128/256 đã có, không chạy lại trong bước đóng gói.

        ## Giới hạn phải nêu trong báo cáo

        Chữ và khuôn mặt nhỏ có thể bị méo; chi tiết sinh ra không bảo đảm là chi tiết thật.
        Ảnh chụp thực tế có thể khác giả thiếtLRbicubic; không suy rộng sang OCR/ảnh y tế/phục hồi chân dung chuyên dụng.
        Giới hạn nhận file4MP không có nghĩa đã benchmark đủ mọi ảnh đến4MP.
        PSNR/SSIM vàLPIPS có đánh đổi; không tuyên bốSRGAN tốt hơn mọi ảnh hoặc mọi tiêu chí.

        ## Thử nghiệm đã loại

        Hai lượt fine-tune chữ20k không được chọn. VớiGAN+OCRv2, CER tổng83,23%→82,31%,
        nhưng meanLPIPS50ảnh tự nhiên0,131102→0,159439; cả50ảnh đều kém hơn theoLPIPS.
        Best vẫn là mốc0=G145k. Người dùng đã trực tiếp dùng thử rồi yêu cầu gỡ.
        Đây là kết quả không thành công nếu đưa vào phần thảo luận, không phải cải tiến đã đạt.
        ZIP/checkpoint thử nghiệm giữ trong workspace nghiên cứu, không đưa vào bộ sản phẩm này.

        ## Giai đoạn tiếp theo

        Dừng tuning/training. Viết báo cáo, làm slide và chuẩn bị demo theo [dàn ý](REPORT_SLIDES_PLAN.md).
        Chưa có báo cáo/slide cuối; kiểm máy sạch và đóngZIP cuối còn trong[checklist](../CHECKLIST.md).
    """)
    plan = (ROOT / "docs/REPORT_SLIDES_PLAN.md").read_text("utf-8")
    remap = {
        "decisions/2026-12-11-final-model-freeze.md":"FINAL_SCOPE.md",
        "PROJECT_REQUIREMENTS.md":"SOURCES.md", "../submission/README.md":"../README.md",
        "../submission/CHECKLIST.md":"../CHECKLIST.md", "reviews/2026-12-10-final-evaluation.md":"EVALUATION.md",
        "AUTOMATED_EVALUATION.md":"EVALUATION.md", "MODELS.md":"SOURCES.md", "LOCAL_WEB.md":"SETUP.md",
        "runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7.md":"TRAINING.md",
        "runs/srgan_d9b48f45ab3d4f64a938b5694b42e2f6_completion400k.md":"TRAINING.md",
        "runs/text_sr_v2_cd769562ded56654083a6c1b.md":"FINAL_SCOPE.md"}
    for source_link, target_link in remap.items():
        plan = plan.replace("("+source_link+")", "("+target_link+")")
    write("docs/REPORT_SLIDES_PLAN.md", plan)
    for name, old_text, new_text in [
        ("README.md", "dùng best145k theo LPIPS; nghiệm thu chất lượng cuối còn mở.",
         "dùng best145k theo LPIPS; người dùng đã chốt model ngày11/12, giữ rõ các giới hạn về chữ/khuôn mặt."),
        ("CHECKLIST.md", "- [ ] Chốt model và nghiệm thu chất lượng trên tập ảnh đại diện.",
         "- [x] Chốt model/phạm vi theo người dùng:SRGAN145k, SRResNet995k/Bicubic; công bố rõ giới hạn chất lượng.")]:
        src, content, role = files[name]
        assert src is None and old_text in content.decode("utf-8"), name
        files[name] = (None, content.decode("utf-8").replace(old_text,new_text).encode("utf-8"), role)
    for name in ["README.md", "docs/TRAINING.md", "docs/EVALUATION.md"]:
        src, content, role = files[name]
        link = "docs/FINAL_SCOPE.md" if name == "README.md" else "FINAL_SCOPE.md"
        files[name] = (src, content + ("\nPhiên bản sản phẩm đã chốt11/12; xem [quyết định và giới hạn]("+link+").\n").encode("utf-8"), role)
    for name in ["browser.json", "browser.png"]:
        copy(Path("outputs/local_web_validation/final_scope_20261211")/name,
             Path("results/web/final_scope_20261211")/name, "final_three_method_UI_verification")

    # Checkpoint byte identity and completeness before creating the snapshot.
    assert sha(ROOT / SR / "best.pt") == "be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664"
    assert sha(ROOT / GAN_WEB / "best.pt") == "3f3902404cb7a3667b046097901f7de8de1d371f877a7cc67f5151e971229d33"
    entries = []
    for rel, (src, content, role) in sorted(files.items()):
        target = DEST / rel
        assert target.resolve().is_relative_to(DEST.resolve())
        target.parent.mkdir(parents=True, exist_ok=True)
        if src is not None:
            shutil.copy2(src, target)
        else:
            target.write_bytes(content)
        entries.append({"path": rel, "bytes": target.stat().st_size, "sha256": sha(target),
                        "source": src.relative_to(ROOT).as_posix() if src else "generated_documentation_or_summary",
                        "role": role})
    manifest = {"kind": "sr_project_submission_staging_v1", "date": "2026-12-11",
                "status": "source_frozen_report_slides_pending", "originals_moved_or_deleted": False,
                "selected_models": {"srgan":145000,"srresnet":995000,"bicubic":None},
                "training_or_inference_executed": False,
                "includes_separately_executed_final_evaluation": bool(evaluation_complete),
                "mutable_runtime_excluded_from_manifest": "source/outputs/local_web/",
                "files": entries, "total_bytes": sum(x["bytes"] for x in entries)}
    old_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if evaluation_complete:
        from evaluation_documentation import refresh_current_references
        refresh_current_references(ROOT)
    print(json.dumps({"folder": str(DEST), "files": len(entries), "MiB": round(manifest["total_bytes"] / 1024**2, 2)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
