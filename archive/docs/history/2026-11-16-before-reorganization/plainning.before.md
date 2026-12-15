# Project #28 — High-Level Implementation & Learning Plan

**Course:** IT3320E — Introduction to Deep Learning

**Project Title:** Design and Evaluation of an End-to-End Deep Learning System for 4× Image Super-Resolution

**Track:** Application Track

**Status:** Cập nhật ưu tiên Application Track ngày 16/11/2026 theo hướng dẫn giảng viên do người dùng báo lại.

## Ưu tiên triển khai hiện tại

Đích chính là một pipeline end-to-end mà người dùng sử dụng được. Chọn một giải pháp đã có cơ sở triển khai, kiểm tra đầu vào/đầu ra và tích hợp thành ứng dụng. Phần thực nghiệm phục vụ quyết định kỹ thuật và minh họa chất lượng.

- Pipeline cần có đọc và kiểm tra ảnh → preprocessing theo model → upscale ×4 → hậu xử lý → hiển thị so sánh và tải kết quả.
- Tận dụng checkpoint và thành phần đã có, hoặc giải pháp công khai có nguồn gốc rõ và quy trình sử dụng phù hợp. Ghi rõ phần tự triển khai, tự train và phần tái sử dụng.
- Việc chọn model dựa trên chất lượng phù hợp mục đích, chi phí chạy, khả năng tích hợp và tái sử dụng. Mọi lượt train thêm cần có vấn đề cụ thể ảnh hưởng đến ứng dụng, ngân sách và tiêu chí kết thúc.
- Đầu việc hiện tại là chọn giải pháp SRGAN có chất lượng phù hợp trước khi chốt bản tích hợp. B260/B833 còn sọc ở ảnh đã xem và chưa được chọn làm bản cuối. Tiếp theo là đóng gói inference và demo. Kiểm tra ảnh, kích thước ×4, xử lý ảnh lớn/lỗi đầu vào, thời gian và xuất file là tiêu chí nghiệm thu sản phẩm.
- Bộ đánh giá100 ảnh, ablation và việc tái lập đầy đủ một recipe là phần mở rộng theo thời gian còn lại. Dùng tập đã tách theo mục đích đã ghi nếu thực hiện. Phần đánh giá hỗ trợ có thể tận dụng kết quả nội bộ đã kiểm tra và ví dụ minh họa.
- Các phase dưới đây giữ vai trò lộ trình học và danh sách công việc tham khảo. Thứ tự và độ sâu thực nghiệm theo ưu tiên Application Track trong mục này.

## Kết quả cuối cùng và tiêu chí nghiệm thu

Bộ kết quả này được ghi lại theo yêu cầu người dùng để các chat sau làm việc nhất quán. Dùng bảng này làm căn cứ lập đầu việc, lựa chọn giải pháp và báo cáo tiến độ.

| Mã | Kết quả mong muốn | Bằng chứng để nghiệm thu |
| --- | --- | --- |
| K1 | Ứng dụng end-to-end sử dụng được | Qua giao diện, người dùng tải ảnh, chọn phương pháp, chạy upscale, xem trước–sau, xem thời gian và tải ảnh kết quả |
| K2 | Bicubic, SRResNet và SRGAN cùng hoạt động trong ứng dụng | Ba phương pháp nhận cùng ảnh nguồn, trả kích thước đúng4 lần mỗi chiều và tuân thủ quy ước màu, miền giá trị, định dạng đã công bố |
| K3 | Giải pháp SRGAN được chọn có cơ sở kỹ thuật | Có nguồn code/cấu hình/checkpoint và phiên bản hoặc định danh rõ, preprocessing/inference tương thích, kết quả kiểm tra và lý do chọn gắn với chất lượng, tài nguyên và khả năng tích hợp |
| K4 | Chất lượng ảnh có ích cho mục đích ứng dụng | Trên bộ ảnh đại diện cố định, SRGAN thể hiện thêm chi tiết hữu ích ở một số trường hợp so với SRResNet, đồng thời được xem xét về giữ màu, biên, sọc/lưới và texture giả. Lưu ảnh cùng vùng, cùng tỷ lệ cùng nhận xét và quyết định chấp nhận |
| K5 | Luồng sử dụng chạy ổn định trong phạm vi hỗ trợ | Công bố thiết bị, định dạng và kích thước ảnh hỗ trợ sau kiểm tra. Chạy được các trường hợp đã công bố, có cách xử lý ảnh lớn/thiếu bộ nhớ, thông báo lỗi dễ hiểu và thời gian xử lý đo thực tế |
| K6 | Có thể chạy lại và bàn giao | Có code, môi trường/phụ thuộc, cấu hình, checkpoint hoặc cách lấy đúng checkpoint, hướng dẫn khởi chạy và ảnh ví dụ. Kiểm tra chạy theo hướng dẫn trong môi trường hỗ trợ |
| K7 | Báo cáo và demo giải thích được giải pháp | Có sơ đồ pipeline, nguồn tham chiếu, phân định phần tự làm/tái sử dụng, lý do chọn model, ảnh minh họa, thời gian xử lý, giới hạn và demo toàn bộ luồng input→output |

### Cách xác nhận chất lượng SRGAN

- Chọn và ghi lại trước một bộ ảnh nhỏ đại diện cho vùng trơn, đường biên, chữ và texture. Ưu tiên dữ liệu nội bộ đã tách đúng mục đích.
- So ảnh từ cùng đầu vào, tọa độ crop và tỷ lệ hiển thị. PSNR/SSIM/LPIPS hỗ trợ nhận xét khi có HR tham chiếu.
- Mức sọc, lệch màu và biến dạng chấp nhận được cần được thống nhất bằng ảnh thực tế. Ghi rõ trường hợp có lợi ích và trường hợp còn hạn chế.
- B260/B833 là checkpoint đã đo còn vân giả ở ảnh đã xem. Trạng thái lựa chọn SRGAN cuối là chưa chốt.

### Các chi tiết cần chốt trước khi nghiệm thu

- ID và vị trí crop của bộ ảnh đại diện, mức lỗi thị giác chấp nhận được.
- Model/checkpoint SRGAN cuối và pipeline sử dụng tương ứng.
- Thiết bị chạy ứng dụng, định dạng ảnh hỗ trợ và giới hạn kích thước.
- Mức thời gian xử lý chấp nhận được, dựa trên phép đo trong phạm vi phần cứng đã chọn.

Các chi tiết này đang mở. Những con số trong lịch sử thí nghiệm là bằng chứng hiện có, chưa tự trở thành ngưỡng nghiệm thu.

### Cách theo dõi công việc

- Mỗi đầu việc gắn với một hoặc nhiều mã K1–K7, có đầu ra cụ thể và cách kiểm tra.
- Dùng trạng thái đã đạt, chưa đạt hoặc đang bị chặn. Trạng thái bị chặn cần ghi điều kiện cụ thể phải giải quyết.
- Đánh dấu đạt từ kết quả thực sự đã chạy, quan sát hoặc được người dùng xác nhận. Việc soạn notebook/code và kiểm tra cú pháp được ghi theo đúng phạm vi đó.
- Đề xuất thay đổi hoặc train thêm cần chỉ ra tiêu chí còn thiếu, lý do giải pháp hiện tại chưa đáp ứng, chi phí, ngân sách và điều kiện kết thúc. Thay đổi mục tiêu/tiêu chí cần ghi lại quyết định cùng lý do.

---

## 1. Project Overview

### 1.1. Problem Statement

Single-Image Super-Resolution (SISR) là bài toán tái tạo ảnh độ phân giải cao (High Resolution — HR) từ một ảnh đầu vào có độ phân giải thấp (Low Resolution — LR).

Trong project này, nhóm xây dựng một hệ thống Deep Learning có khả năng upscale ảnh tự nhiên lên **4 lần kích thước mỗi chiều (×4)**.

Ví dụ:

- Input: ảnh RGB 256 × 256.
- Output: ảnh RGB 1024 × 1024.

Hai kiến trúc chính được triển khai là SRResNet và SRGAN.

### 1.2. Project Objectives

**Application Objective**

Xây dựng một ứng dụng end-to-end cho phép người dùng:

1. Upload ảnh có độ phân giải thấp.
2. Lựa chọn phương pháp Super-Resolution.
3. Thực hiện upscale ảnh ×4.
4. Quan sát và so sánh kết quả từ các mô hình.
5. Xem thời gian inference và tải xuống ảnh kết quả.

**Technical Objective**

Triển khai và đánh giá ba phương pháp:

- Bicubic Interpolation — classical baseline.
- SRResNet — deep reconstruction model.
- SRGAN — GAN-based perceptual reconstruction.

**Supporting Evaluation Objective**

Phân tích sự khác biệt giữa các phương pháp về:

- Reconstruction fidelity.
- Perceptual similarity.
- Computational efficiency.

Một câu hỏi kỹ thuật xuyên suốt project là:

*How do different training objectives affect the reconstruction quality and perceptual characteristics of super-resolved images?*

Đây là phần phân tích hỗ trợ việc lựa chọn giải pháp cho ứng dụng, không thay thế mục tiêu Application Track.

---

## 2. Dataset & Experimental Setup

### 2.1. Dataset chính: DIV2K

**Source:** DIV2K Official Dataset

Sử dụng cấu hình **DIV2K Bicubic ×4** do giảng viên đề xuất.

Dataset gồm:

- 800 ảnh training có cặp LR–HR.
- 100 ảnh official validation có cặp LR–HR.
- Official test set không được sử dụng cho việc đánh giá offline trong project này.

Không cần gán nhãn thủ công vì ảnh HR đóng vai trò ground truth.

### 2.2. Data Splitting Strategy

| Dataset split       | Số ảnh | Mục đích                                         |
| ------------------- | -----: | ------------------------------------------------ |
| Internal Training   |    750 | Huấn luyện model                                 |
| Internal Validation |     50 | Theo dõi training, chọn checkpoint, tuning       |
| Final Evaluation    |    100 | Official DIV2K validation, dùng để đánh giá cuối |

Việc chia 750/50 được thực hiện từ 800 ảnh training gốc, sử dụng random seed cố định.

Không sử dụng 100 ảnh final evaluation để chọn hyperparameters.

### 2.3. Data Processing

Các công việc chính:

- Download và kiểm tra cặp LR–HR.
- Kiểm tra alignment và tỷ lệ upscale ×4.
- Crop thành paired training patches.
- Áp dụng augmentation đồng bộ giữa LR và HR.
- Xây dựng PyTorch Dataset và DataLoader.

**Out of scope ban đầu:** IXI Brain MRI, các degradation models phức tạp và real-world blind super-resolution.

---

## 3. Learning & Implementation Roadmap

Chúng ta sẽ triển khai theo 8 giai đoạn có thứ tự phụ thuộc.

**Nguyên tắc cho mỗi giai đoạn:**

Learn → Implement → Experiment → Explain → Complete.

Một giai đoạn chỉ được xem là hoàn thành khi kết quả chạy được, có thể kiểm chứng và bạn giải thích được những lựa chọn kỹ thuật quan trọng.

### Phase 0 — Environment Setup & Problem Understanding

**Mục tiêu:** Hiểu bài toán và chuẩn bị môi trường trước khi bắt đầu phát triển.

**Kiến thức cần học**

- Khái niệm Image Super-Resolution.
- Sự khác biệt giữa LR và HR.
- Supervised Learning và ground truth.
- Tensor, GPU, CUDA và cơ chế training cơ bản trong PyTorch.

**Công việc triển khai**

- Hoàn thiện PyTorch CUDA trong VS Code.
- Kiểm tra GPU NVIDIA RTX 2050 (4 GB VRAM).
- Khởi tạo Git repository và cấu trúc project.
- Thử một phép tính tensor và một training loop nhỏ trên GPU.
- Đọc phần giới thiệu của SRGAN paper để hiểu bài toán tổng thể.

**Completion criteria**

Có môi trường Python hoạt động ổn định, GPU được PyTorch nhận diện và một thử nghiệm tính toán trên GPU thành công.

### Phase 1 — Data Pipeline & Classical Baseline

**Mục tiêu:** Hiểu dữ liệu và có baseline đầu tiên trước khi huấn luyện neural network.

**Kiến thức cần học**

- Image representation: RGB channels, pixel values và image tensors.
- Image interpolation, đặc biệt là Bicubic.
- Dataset, DataLoader và augmentation.
- Loss functions và evaluation metrics cơ bản.

**Công việc triển khai**

- Download DIV2K Bicubic ×4.
- Tạo pipeline đọc paired LR–HR images.
- Hiển thị các cặp ảnh để kiểm tra.
- Implement Bicubic Interpolation.
- Implement PSNR, SSIM và LPIPS bằng các thư viện đáng tin cậy.
- Kiểm tra metric implementations trên các ảnh mẫu.

**Completion criteria**

Có thể lấy một ảnh LR, upscale bằng Bicubic và tính metrics bằng cách so sánh với ảnh HR.

**Deliverable:** Working dataset pipeline + Bicubic baseline + evaluation module.

### Phase 2 — Deep Learning Foundations & SRResNet Architecture

**Mục tiêu:** Hiểu và xây dựng mô hình Super-Resolution đầu tiên.

**Kiến thức cần học**

- Forward propagation và backpropagation.
- Convolutional Neural Networks.
- Residual connections.
- Upsampling và PixelShuffle.
- Pixel-wise reconstruction loss.
- Gradient descent và Adam optimizer.

**Công việc triển khai**

- Nghiên cứu kiến trúc SRResNet.
- Implement generator architecture bằng PyTorch.
- Kiểm tra input/output tensor shapes.
- Xây dựng training loop với reconstruction loss.
- Thử overfit một tập dữ liệu rất nhỏ để phát hiện lỗi implementation.
- Quan sát gradient, loss và ảnh kết quả qua các bước training.

**Completion criteria**

SRResNet có thể học trên tập dữ liệu nhỏ, giảm reconstruction loss và sinh ra ảnh đúng kích thước ×4.

**Deliverable:** Implemented SRResNet + functional training pipeline.

### Phase 3 — Train & Evaluate SRResNet

**Mục tiêu:** Huấn luyện mô hình DL đầu tiên trên dataset chính và tạo baseline học sâu đáng tin cậy.

**Kiến thức cần học**

- Training vs. Validation.
- Overfitting và Generalization.
- Learning rate scheduling.
- Checkpointing.
- Mixed precision và các kỹ thuật tiết kiệm GPU memory.

**Công việc triển khai**

- Huấn luyện SRResNet trên DIV2K training split.
- Theo dõi training/validation losses.
- Đo PSNR và SSIM trên internal validation.
- Lưu checkpoint tốt nhất theo tiêu chí được định nghĩa trước.
- So sánh ảnh SRResNet với Bicubic.
- Phân tích những trường hợp SRResNet chưa tái tạo tốt.

**Completion criteria**

Có một SRResNet checkpoint ổn định, kết quả validation và bằng chứng mô hình đã học được chức năng Super-Resolution. So sánh với Bicubic để xác định có cải thiện thực sự hay không.

**Deliverable:** Trained SRResNet + training curves + baseline comparison.

### Phase 4 — SRGAN & Perceptual Learning

**Mục tiêu:** Mở rộng từ reconstruction learning sang generative adversarial learning.

Đây là giai đoạn học tập và triển khai khó nhất của project.

**Kiến thức cần học**

- Generative Adversarial Networks: Generator và Discriminator.
- Adversarial training.
- VGG-based perceptual loss.
- Sự khác biệt giữa pixel loss và feature-space loss.
- GAN training instability.

**Công việc triển khai**

- Tìm hiểu kiến trúc SRGAN trong paper gốc.
- Sử dụng SRResNet checkpoint để khởi tạo Generator.
- Implement Discriminator.
- Tích hợp pretrained VGG feature extractor.
- Implement perceptual/content loss và adversarial loss.
- Xây dựng GAN training loop.
- Theo dõi riêng Generator/Discriminator losses.
- Kiểm tra ảnh đầu ra định kỳ trong quá trình training.

**Completion criteria**

SRGAN có thể huấn luyện ổn định ở quy mô phù hợp, tạo được ảnh Super-Resolution và lưu được checkpoints để đánh giá độc lập.

**Deliverable:** Trained SRGAN + GAN training logs + image samples.

### Phase 5 — Comparative Evaluation & Technical Analysis

**Mục tiêu:** Đánh giá một cách công bằng và có hệ thống, từ đó hiểu ưu và nhược điểm của từng phương pháp.

**Kiến thức cần học**

- Quantitative vs. qualitative evaluation.
- Reconstruction fidelity vs. perceptual similarity.
- Experimental fairness.
- Failure analysis.
- Computational performance measurement.

**Các phương pháp được đánh giá**

| Method   | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Latency ↓ |
| -------- | ------ | ------ | ------- | --------- |
| Bicubic  | TBD    | TBD    | TBD     | TBD       |
| SRResNet | TBD    | TBD    | TBD     | TBD       |
| SRGAN    | TBD    | TBD    | TBD     | TBD       |

**Công việc triển khai**

- Đánh giá chất lượng ba phương pháp bằng kết quả đã kiểm tra và ví dụ ảnh cùng đầu vào. Có thể mở rộng lên100 ảnh final evaluation khi thời gian cho phép.
- Cố định quy trình tính metrics, xử lý màu sắc và vùng biên.
- Đo inference latency và mức sử dụng GPU memory.
- So sánh ảnh đầu ra ở cùng tỷ lệ và cùng vùng crop.
- Phân tích failure cases: texture, edges, smooth regions, fine details.
- Tìm hiểu nguyên nhân khi các metrics đưa ra kết luận khác nhau.

**Optional controlled experiment**

Thử một ablation về adversarial loss hoặc perceptual loss, nếu tài nguyên tính toán cho phép.

Ablation này không được ưu tiên hơn việc hoàn thành đủ ba phương pháp và benchmark chính.

**Completion criteria**

Có bảng định lượng, hình ảnh so sánh, phân tích sai số và các kết luận được hỗ trợ bởi kết quả thực nghiệm.

**Deliverable:** Phần đánh giá hỗ trợ quyết định kỹ thuật, hình so sánh và phân tích giới hạn. Có thể thực hiện song song với ứng dụng.

### Phase 6 — End-to-End Application Development

**Mục tiêu:** Chuyển các mô hình đã huấn luyện thành một ứng dụng Super-Resolution có thể sử dụng.

**Công nghệ dự kiến**

- Python.
- PyTorch.
- Gradio hoặc Streamlit.
- Pillow/OpenCV cho image processing.

**Các tính năng cốt lõi**

1. Upload low-resolution image.
2. Chọn Bicubic, SRResNet hoặc SRGAN.
3. Thực hiện inference.
4. Hiển thị ảnh gốc và kết quả upscale.
5. So sánh các kết quả và thời gian inference.
6. Download ảnh đã xử lý.

Đối với ảnh benchmark có ground truth, có thể hiển thị thêm PSNR/SSIM/LPIPS. Đối với ảnh tự tải lên không có ground truth, không hiển thị các metric tham chiếu này.

Cần kiểm tra khả năng xử lý ảnh lớn bằng tiled inference nếu GPU không đủ VRAM.

**Completion criteria**

Ứng dụng hoạt động end-to-end, có thể chạy demo và xử lý lỗi đầu vào cơ bản.

**Deliverable:** Working Super-Resolution application.

### Phase 7 — Final Report, Presentation & Defense

**Mục tiêu:** Trình bày được một sản phẩm ứng dụng hoàn chỉnh và chứng minh sự hiểu biết kỹ thuật phía sau nó.

**Report structure dự kiến**

1. Introduction & Problem Statement.
2. Related Background & Technical Foundations.
3. System Architecture & Dataset.
4. SRResNet Implementation.
5. SRGAN Implementation.
6. Experimental Setup & Evaluation Metrics.
7. Results, Comparison & Discussion.
8. Application Demonstration.
9. Limitations & Future Work.
10. Conclusion.

**Yêu cầu đối với phần trình bày**

- Giải thích rõ bài toán ứng dụng và system workflow.
- Làm rõ vai trò của các kiến trúc và loss functions.
- Trình bày kết quả thực nghiệm, kể cả kết quả không như kỳ vọng.
- Giải thích khi nào nên ưu tiên SRResNet hoặc SRGAN dựa trên bằng chứng.
- Demo hệ thống và thừa nhận những giới hạn thực tế.

**Final Deliverables**

- Source code repository.
- Trained model checkpoints.
- Experimental results.
- Technical report.
- Presentation slides.
- End-to-end application demo.

---

## 4. Compute & Resource Strategy

**Local GPU:** NVIDIA GeForce RTX 2050, 4 GB VRAM.

Môi trường này được ưu tiên cho việc học, debug, chạy thử và huấn luyện quy mô nhỏ.

Cấu hình thử nghiệm ban đầu:

- HR patches: 96 × 96.
- LR patches: 24 × 24.
- Batch size: thử từ 1–4.
- Mixed precision: sử dụng khi phù hợp và ổn định.
- Checkpointing: hỗ trợ resume training.

Các cấu hình này phải được benchmark thực tế trước khi quyết định.

Nếu SRGAN huấn luyện quá chậm hoặc vượt VRAM, nhóm có thể sử dụng Google Colab/Kaggle GPU cho những training runs nặng, trong khi giữ nguyên codebase và quy trình đánh giá.

Không đặt mục tiêu reproduce chính xác toàn bộ benchmark SOTA của paper gốc trong điều kiện GPU hạn chế.

---

## 5. Project Priorities & Scope Control

### Must Have

- DIV2K Bicubic ×4 dataset pipeline.
- Bicubic baseline.
- SRResNet training và evaluation.
- SRGAN training với VGG perceptual và adversarial losses.
- PSNR, SSIM, LPIPS.
- Đo thời gian inference cho luồng sử dụng ứng dụng.
- End-to-end application.
- Hướng dẫn chạy lại ứng dụng, nguồn model/cấu hình và final report.

### Nice to Have

- Một controlled ablation study.
- Bộ benchmark100 ảnh đầy đủ và phân tích bộ nhớ theo protocol chi tiết.
- Tái lập đầy đủ một recipe training tham chiếu.
- Phân tích riêng các ảnh có texture phức tạp.
- So sánh chất lượng trên ảnh ngoài dataset.
- Demo tương tác zoom/crop và side-by-side comparison.

### Out of Scope

- ESRGAN / Real-ESRGAN.
- Diffusion-based Super-Resolution.
- Blind degradation estimation.
- Khôi phục ảnh y tế làm hướng chính.
- Huấn luyện nhiều kiến trúc không cần thiết.

Mọi extension chỉ được xem xét sau khi hoàn thành core requirements.

---

## 6. Learning Principles

Project này đồng thời là lộ trình học Deep Learning.

Vì vậy, chúng ta áp dụng các nguyên tắc sau trong suốt quá trình:

**1. Learn before implementing**

Trước khi triển khai một thành phần chính, phải hiểu nó giải quyết vấn đề gì, input/output, loss và cơ chế hoạt động.

**2. Start with a small working example**

Không chạy full training ngay. Kiểm tra bằng dữ liệu nhỏ, model nhỏ và những thử nghiệm dễ debug.

**3. Keep experiments reproducible**

Ghi lại dataset split, model configurations, hyperparameters, random seeds, training logs và checkpoints.

**4. Distinguish expectations from evidence**

Không mặc định SRGAN sẽ đẹp hơn hoặc SRResNet sẽ luôn có PSNR cao hơn. Mọi kết luận phải dựa trên các thí nghiệm của nhóm.

**5. Understand every major implementation decision**

AI có thể hỗ trợ viết code và debug, nhưng nhóm phải giải thích được model architecture, training objectives, evaluation protocol và những quyết định kỹ thuật quan trọng.

---

## 7. Overall Project Flow

**Environment & Foundations**

↓

**DIV2K Data Pipeline + Bicubic Baseline**

↓

**Learn CNN / Residual Learning → Implement SRResNet**

↓

**Train, Debug & Validate SRResNet**

↓

**Learn GAN / Perceptual Loss → Implement SRGAN**

↓

**Train, Debug & Validate SRGAN**

↓

**Comparative Evaluation & Technical Analysis**

↓

**Integrate Models into End-to-End Application**

↓

**Report, Presentation & Demo**

---

## 8. Definition of Project Success

Project được xem là thành công khi đáp ứng đồng thời ba mục tiêu:

**Application:** Một hệ thống có thể upscale ảnh ×4, cung cấp các lựa chọn phương pháp và hoạt động ổn định trong điều kiện đã kiểm thử.

**Deep Learning:** Nhóm hiểu và triển khai được SRResNet, SRGAN, reconstruction losses, perceptual loss và adversarial training.

**Evaluation:** Nhóm dùng kết quả và ảnh đã kiểm tra để giải thích lựa chọn giải pháp, minh họa chất lượng, thời gian xử lý và giới hạn của ứng dụng.

**Quan trọng nhất:** Chúng ta không chỉ hoàn thành một ứng dụng Deep Learning mà còn hiểu được quá trình xây dựng, huấn luyện, đánh giá và cải thiện một hệ thống DL thực tế.
