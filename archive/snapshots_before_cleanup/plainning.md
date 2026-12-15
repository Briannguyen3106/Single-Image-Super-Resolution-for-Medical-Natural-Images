# Mục tiêu và tiêu chí hoàn thành

Cập nhật ngày11/12/2026. Project #28 thuộc IT3320E, Application Track; đã chốt model, chuyển sang báo cáo/slide.
Đã đối chiếu PDF đề chính thức do người dùng cung cấp, trang1/7/15.
Nguồn, định danh và phân loại yêu cầu ở [PROJECT_REQUIREMENTS.md](docs/PROJECT_REQUIREMENTS.md).

## Yêu cầu chính thức và lựa chọn của nhóm

- Đề nêu xây SRResNet/SRGAN upscale×4, VGG perceptual/adversarial, PSNR/SSIM/LPIPS.
- Application Track yêu cầu end-to-end và đánh giá thực tế, gồm latency/memory.
- Báo cáo, slide và source code là các đầu ra phải nộp.
- DIV2K/IXI được liệt kê; phần chung cho phép chọn dataset phù hợp. Nhóm chọn ảnh tự nhiên DIV2K.
- RGB/Bicubic×4, split750/50, Bicubic baseline và luồng giao diện bên dưới là lựa chọn của nhóm.
- K1–K7 là tiêu chí nghiệm thu nội bộ đã thống nhất, không phải rubric nguyên văn của giảng viên.
- Ablation/cải tiến hoặc tái lập toàn paper là phần tự chọn của nhóm; không áp yêu cầu Research Track.

Ưu tiên pipeline end-to-end có giá trị sử dụng. Thực nghiệm phục vụ chọn giải pháp và giải thích chất lượng.
Theo yêu cầu mới: [research kinh nghiệm/giải pháp đã có trước](docs/ENGINEERING_WORKFLOW.md), ưu tiên hiệu quả và khả năng tích hợp; fine-tune hoặc tự tìm hướng mới khi đã xác định khoảng trống cần giải quyết.

## Phạm vi sản phẩm

Ứng dụng nhận ảnhRGB, mặcđịnh dùngSRGAN upscale×4, xemtrước–sau bằngthanhkéo và tảiPNG.
SRResNet/Bicubic và so nhiềuảnh được giữ trong mục nângcao để đánhgiá/đốichiếu.
Ngày10/12 người dùng yêu cầu **tạm hoãn thử nghiệm để hoàn thiện project**.
GFPGAN/CodeFormer, chọn vùng mặt và hướng thu thập crop/fine-tune đã tạm dừng, bỏ khỏi luồng web chính.
Giữ mã/trọng số/kết quả cũ để quay lại sau; chỉ mở lại khi có yêu cầu mới.
Ưu tiên hoàn thiện luồng tải ảnh → phóng lớn → xem/tải kết quả, đánh giá và bàn giao ba phương pháp hiện có.
[Phạm vi và quyết định tạm dừng](docs/decisions/2026-12-10-pause-face-experiments.md).
Luồng sử dụng gồm tải ảnh → kiểm tra → preprocessing theo model → inference
→ hậu xử lý → xem so sánh/thời gian → tải ảnh kết quả.

- Tận dụng thành phần và checkpoint đã có hoặc giải pháp công khai có nguồn rõ.
- Ghi rõ phần tự triển khai, tự train và phần tái sử dụng.
- Chọn model theo chất lượng, chi phí chạy và khả năng tích hợp.
- Giải thích được các quyết định kỹ thuật và giới hạn của ứng dụng.

## Kết quả cuối cùng

Bảng này cụ thể hóa yêu cầu bằng quyết định của nhóm; không tự thay thế nội dung đề chính thức.

| Mã | Kết quả mong muốn | Bằng chứng nghiệm thu |
| --- | --- | --- |
| K1 | Ứng dụng end-to-end sử dụng được | Tải ảnh, chọn phương pháp, chạy upscale, xem trước–sau/thời gian và tải kết quả qua giao diện |
| K2 | Ba phương pháp cùng hoạt động | Nhận cùng ảnh nguồn, trả kích thước đúng×4, đúng quy ước màu, range và định dạng đã công bố |
| K3 | Chọn SRGAN có cơ sở kỹ thuật | Nguồn/định danh code, cấu hình, checkpoint rõ, preprocessing/inference tương thích, có kết quả và lý do chọn |
| K4 | Chất lượng ảnh có ích | SRGAN có thêm chi tiết hữu ích trên một số ảnh đại diện so với SRResNet, kiểm tra giữ màu/biên và sọc/texture giả, lưu nhận xét và quyết định chấp nhận |
| K5 | Chạy ổn định trong phạm vi hỗ trợ | Công bố thiết bị, định dạng/kích thước đã kiểm tra, xử lý ảnh lớn/thiếu bộ nhớ, báo lỗi dễ hiểu, có thời gian và bộ nhớ đo thực tế |
| K6 | Chạy lại và bàn giao được | Code, môi trường/phụ thuộc, cấu hình, checkpoint hoặc cách lấy đúng file, hướng dẫn và ví dụ được kiểm tra |
| K7 | Báo cáo và demo giải thích được | Pipeline, nguồn tham chiếu, phần tự làm/tái sử dụng, lý do chọn, ảnh minh họa, hiệu năng, giới hạn và demo toàn luồng |

## Cách xác nhận chất lượng

- Chọn và ghi lại trước một bộ ảnh đại diện có vùng trơn, đường biên, chữ và texture.
- So cùng input, vị trí crop và tỷ lệ hiển thị.
- Dùng PSNR/SSIM/LPIPS hỗ trợ nhận xét khi có HR tham chiếu.
- Thống nhất mức sọc, lệch màu và biến dạng chấp nhận được bằng ảnh thực tế.
- Ghi trường hợp có lợi ích và trường hợp còn hạn chế.
- Metric trung bình được đọc cùng ảnh và protocol tương ứng.
- Model được chọn phải phù hợp pipeline và phạm vi phần cứng đã kiểm tra.

## Quy ước dữ liệu

DIV2K Bicubic×4 là bài toán chính.
Split750/50 từ800 ảnh train phục vụ training và validation nội bộ.
Đã đánh giá100ảnh officialvalidation0801–0900 sau khi cố định checkpoint; [kết quả](docs/reviews/2026-12-10-final-evaluation.md).
Chọn hyperparameter bằng dữ liệu dành cho tuning.
Nguồn dữ liệu và protocol chi tiết xem [MODELS.md](docs/MODELS.md).
Ảnh người dùng tải lên thường thiếu HR, nên giao diện chỉ hiển thị metric tham chiếu khi có HR hợp lệ.

## Phần mở rộng theo ngân sách

- Benchmark đầy đủ100 ảnh và phân tích sâu bộ nhớ theo nhiều kích thước/thiết bị.
- Ablation bổ sung hoặc tái lập đầy đủ recipe training tham chiếu.
- Ảnh ngoài dataset và tương tác so sánh nâng cao.
- Cảhai bản fine-tune chữ20k đã loại; người dùng dùng thửV2 và xác nhận tệ hơn. [ChốtG145k và ba phương pháp chính](docs/decisions/2026-12-11-final-model-freeze.md), dừng tuning; chuẩn bị [báo cáo và slide](docs/REPORT_SLIDES_PLAN.md).

ESRGAN/Real-ESRGAN, diffusion, blind degradation và ảnh y tế cần quyết định mở rộng phạm vi riêng.
Đã đoPSNR/SSIM/LPIPS trên100ảnh và latency/memory tạiLR64/128/256, người dùng đã chốtmodel; còn kiểm máy sạch và báo cáo/slide.
Đề không quy định số epoch/update, cấu hình BN/noBN hoặc yêu cầu đạt SOTA.
Lộ trình học tám phase ban đầu tra tại [lịch sử kế hoạch](docs/history/2026-11-16-before-reorganization/plainning.before.md).

## Hướng đã chốt cho giai đoạn xây lại

Xét lại quy trình xây dựng cả SRResNet/SRGAN; đã hoàn tất train/validation baseline Modified SRResNet noBN1M từ đầu.
Người dùng đã đồng ý recipe1Mupdate trên Kaggle T4, checkpoint đầy đủ để nối phiên.
[Quyết định cấu hình](docs/decisions/2026-11-16-srresnet-baseline-rebuild.md) là chuẩn triển khai lượt mới.
Ngày20/11 người dùng yêu cầu bỏ preflight lặp lại và rà dữ liệu đã xác minh trong Notebook24;
[quyết định vận hành](docs/decisions/2026-11-20-lesson24-runtime-streamlining.md) giữ nguyên recipe và protocol.
Ngày22/11 đã kiểm đủ bốn phiên: last1M/pending=False, best995k theoPSNR đã chốt.
[Tổng kết baseline](docs/runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7.md). Giữ best995k làm mốc reconstruction.
Ngày22/11 người dùng đồng ý [MSRGAN400k từ best995k](docs/decisions/2026-11-22-lesson25-msrgan.md).
[Notebook25](lesson_25_msrgan_kaggle.ipynb) đã [hoàn tất400k qua năm gói](docs/runs/srgan_d9b48f45ab3d4f64a938b5694b42e2f6_completion400k.md): last400k/pending=False, đủ81validation, bestLPIPS145k giữ nguyên.
Dừng lượt này, giữ145k/last400k và các gói gốc. Ngày11/12 người dùng chốtG145k sau khi dùng thử và loạifine-tune chữ.
[Hướng dẫn Input, chạy và nối phiên](docs/experiments/lesson25-msrgan-kaggle.md) lưu để tái hiện; không phải yêu cầu mở thêm training.
Ngày22/11 người dùng đồng ý làm web local để thử model trước khi phát triển tiếp.
Bản thử có SRResNet, Bicubic và cả hai. Dùng best995k, cho xem cùng vùng và tải PNG×4.
[Hướng dẫn và xác minh](docs/LOCAL_WEB.md). Ngày23/11 đã cập nhật SRGANbest145k từ phiên2; suy luận/jobPNG thật và11testbackend đạt.
Model cuốiG145k đã chốt, metric/benchmark đã có; còn báo cáo, slide, kịch bảndemo và kiểm bộnộp/máy sạch.
Giữ kết quả cũ như lịch sử. Hoàn tất baseline1M dựa trên Output mới đã đối chiếu, không dựa vào kết quả cũ.

## Cách quản lý công việc

- Mỗi đầu việc gắn K1–K7, có đầu ra và cách kiểm tra.
- Trạng thái gồm đã đạt, chưa đạt hoặc đang bị chặn bởi điều kiện cụ thể.
- Đánh dấu đạt từ bằng chứng đã quan sát/chạy hoặc người dùng xác nhận.
- Đề xuất train thêm cần vấn đề cụ thể, lý do, nguồn/version, chi phí, ngân sách và điều kiện kết thúc.
- Thay đổi tiêu chí/phạm vi cần lưu quyết định cùng lý do ở [docs/decisions](docs/decisions/README.md).
- Việc đang làm và các quyết định còn mở cập nhật tại [PROGRESS.md](PROGRESS.md).
