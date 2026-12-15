# Chạy fine-tune chữ từ SRGAN145k trên Kaggle T4

Bản bàn giao11/12/2026: một cấu hình cố định, không mở nhiều nhánh thử nghiệm.
Giữ hướng [G145k + L1/gradient](../decisions/2026-12-11-text-sr-direction.md).
Người dùng đã chạy trênT4 và gửi[Output20k](../runs/text_sr_b783cb8efe2ec13b40d37d0c.md). Assistant đã auditCPU; không thực thi model/traininglocal.

## Bạn cần làm

1. Import [finetune_srgan_text_kaggle.ipynb](../../training/text_sr/finetune_srgan_text_kaggle.ipynb) vào Kaggle.
2. Tạo Dataset/Input từ gói mới [text_sr_srgan145k_input.zip](../../deliverables/kaggle/text_sr_srgan145k_input.zip),6.108.429byte.
   Gói này chứa đúng G145k đang dùng trên web, giữ nguyên bytes; không chứaD/VGG hoặc optimizer cũ.
3. Gắn baInput theo bảng bên dưới.
4. Chọn GPU T4. Nếu Kaggle hiển thịT4×2 thì vẫn dùng được; notebook dùng `cuda:0`.
5. Phiên đầu giữ `RESUME_FROM=None`, `RUN_FINETUNE=True`; chạy toàn bộ notebook.
6. Khi xong, tải ZIP `text_sr_<run_id>_uXXXXXXX.zip` trong `text_sr_finetune/`, gửi đường dẫn để kiểm kết quả.

| Input | Cách lấy | Notebook cần gì |
| --- | --- | --- |
| HierText | Add Input → Notebook Output, chọn notebook chuẩn bị bạn đã chạy | Thư mục `hiertext_sr_x4` hoặc ZIP chứa thư mục đó; không tải lại ảnh nguồn |
| DIV2K | Dùng lại Input dữ liệu của Notebook24/25 | Dataset `div2k-bicubic-x4-training` với HR/LR lồng cấp như ảnh, hoặc gói Input24 có manifest |
| G145k | Upload gói mới6,1MB ở trên | `text_sr_pretrain_manifest.json` và `srgan145k.pt` |

Notebook hỗ trợ ZIP và thư mục đã giải nén. BộDIV2K công khai không cần manifest riêng: notebook ghép HR/LR theo tên0001…0800, dùng danh mục hash đóng kèm và split750/50 đã chốt; hash ảnh kiểm khi đọc lần đầu.
Nếu có cả thư mục và ZIP tương ứng cùng nội dung marker, chỉ tính là một nguồn.
Nếu thiếuInput hoặc có nhiều nguồn khác nhau, code dừng và báo rõ thay vì chọn tùy tiện.
Có thể đặt `INPUT_PATHS={'hiertext':'/kaggle/input/.../_output_.zip'}` khi cần chỉ định rõ.
Không cần cài repoOCR/BasicSR, đổiTorch/CUDA hoặc bậtInternet để tảiweights.

## Cấu hình đã chọn cho T4

| Thành phần | Cấu hình |
| --- | --- |
| G | MSRResNet noBN16block/64feature×4, nạp SRGAN145k strict |
| Khởi tạo | SHA256 `3f3902404cb7a3667b046097901f7de8de1d371f877a7cc67f5151e971229d33` |
| Batch |32;24text +8DIV2K, LR32/HR128 |
| Text |37.386train sau lọc; chọnBicubic/degraded50/50; không lậtgương hoặc xoay chữ |
| DIV2K |750ảnh train, paired crop ngẫu nhiên, lậtngang/xoay90° |
| Loss |1L1meanRGB +0,1×mean(L1gradientngang,L1gradientdọc), khôngD/VGG |
| Optimizer |Adam, betas0,9/0,99; LR1e-5→1e-6cosine20k; clipnorm1 |
| Precision |ForwardG autocastFP16; weights/optimizer/lossFP32; GradScaler |
| Số bước |Tối đa20.000optimizer update thành công; batchAMPoverflow không đếm làupdate |
| Ngân sách phiên |3giờ tính từsetup; có thể nối cùng lượt nếu chưa đủ20k |
| Lưu |last mỗi250update và trước/sauvalidation |
| Validation |Mốc0 và mỗi1.000update;512textcrop từ512ảnhnguồn, cả haiLRvariant;50centerpatchDIV2K |
| Best |Textobjective thấp nhất, khi naturalpatchobjective không tăng quá5% so vớiG145k ởmốc0 |

Các hệ số, tỷ lệ và ngân sách là lựa chọn engineering hữu hạn của project, không phải recipe của paper đã được chứng minh tối ưu cho model này.
Đổi từ lựa chọn FP32 ban đầu sangAMP là theo yêu cầu tối ưuT4 mới nhất.
Không đo/khẳng định tốc độ, VRAM hoặc thời gian đạt20k trước khi có runtimeT4 thực tế.

## Tối ưu và trạng thái nối phiên

- Không nạpD, VGG, LPIPS hoặc OCR ở lượt này; chỉ mộtG trênGPU.
- AMPFP16 theo hướng dẫn PyTorch; unscale trướcclip, rồi `scaler.step/update`.
  Lưu cả GradScaler và số batch bỏ qua để không nhầm iteration với optimizer update.
- Dataloader2worker, pinmemory, prefetch2, truyềnGPU nonblocking, cuDNNbenchmark cho patch cố định.
- ẢnhDIV2K được cacheuint8`.npy` khi cần, mởmemmap và giới hạn cacheRAM.
  Giữ2GiB dung lượng trống trước khi ghi thêmcache; nếu không đủ thì giữ bảnRAM cógiớihạn và đọc lạiPNG khi cần.
  Cache ở`/tmp`, không đưa vàoOutput.
- Ảnhtext128/32 đọc trực tiếp từInput/ZIP, không giải nén toàn bộ rồi đóng gói lại dữ liệu.
- Traininglog ghi mỗi100update vào file; notebook chỉ in tổngkết cuối.
- Statelesssampler dùng seed +samplecursor nên không bỏ/lặp dữ liệu chỉ vì workerprefetch khiresume.
  cuDNNbenchmark có thể gây sai khác số học; không hứa bit-exact giữa phiên/thiếtbị.
- Khi cóloss không hữu hạn/OOM hoặc ngắt giữaupdate, không ghiRAM dở lênlast đãcommit.
  GóiOutput xuất từ checkpoint trênđĩa. Khivalidationpending, phiên sau đánhgiá xong mới học tiếp.

## Đọc kết quả và nối phiên

`best.pt` làG ứng viên inference; `last.pt` chứaG/Adam/GradScaler/cursor/RNG/history/baseline/pending.
`best_step=0` nghĩa chưa cócheckpointfine-tune tốt hơnG145k theo tiêu chí đã định; không tự đổi sanglast.
Validation là cropRGBfloat cóclamp, không lượngtử8bit, khôngSSIM/LPIPS/OCR.
Không so các sốPSNRpatch này trực tiếp với bảngfull-image của baseline.
Previewmỗi hàng: LRnearest | SR | HR. CSV giữ riêngBicubic/degraded/DIV2Kcenterpatch.

Nếu dừng3giờ khi chưa20k: lưuOutput, gắnOutput đó vào notebook phiên tiếp theo cùng baInput,
đặt `RESUME_FROM='auto'`, giữ nguyênCONFIG và chạy lại.
Nếu có nhiềugóiOutput khác nhau, chỉ định `INPUT_PATHS['resume']` trỏ đúng thư mục/ZIP cần nối.
Code khóa recipe/hashsource/input/runid và khôi phục optimizer/scaler/cursor, không dùngbest đểresume.
NếuKaggle dừngcứng trước xuấtZIP, giữ nguyên thư mục cólast; gửi lại để kiểm phục hồi trước khi khởi tạo.

Tậptest không được dùng đểtrain/chọncheckpoint trong notebook. Đã kiểmCSV/previewtrongOutput; chưa chấmfull-image/test hoặc thaycheckpointweb.

## Bằng chứng bàn giao

- [Manifest notebook/gói](../../training/text_sr/finetune_delivery.json): hash, cúpháp và CRC; chưa thực thi cell.
- [Đối chiếu Input thật](../../training/text_sr/finetune_input_verification.json):37.386train/5.429validation,750/50DIV2K, G145k hash đúng.
- 10 kiểm tra CPU đạt về gradientloss/precision, cropaligned, samplecursor, valnguồn duy nhất,
  hash/cache, góiresume và nhậnInputZIP/thư mục trùngmarker. Không dựng/chạy SRmodel hoặc updateoptimizer.
- [Source runtime](../../training/text_sr/finetune_runtime.py), [builder](../../tools/build_text_finetune_notebook.py).
- [Nguồn AMP chính thức](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html),
  [gradientprofilelossTSRN mục4.4](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123550647.pdf).

## Sửa theo cấu trúc Input trên ảnh11/12

Bản cập nhật nhận trực tiếp `DIV2K_train_HR/DIV2K_train_HR` và
`DIV2K_train_LR_bicubic_X4/DIV2K_train_LR_bicubic/X4` của dataset đang gắn.
Không yêu cầu upload lại DIV2K/G145k. Cần dùng notebook cập nhật vì code được nhúng trong cell setup.
Đã kiểm fixture đúng cấu trúc lồng cấp, ghép cặp/hash pixel đọc vào và chặn thiếu LR; chưa chạy Kaggle/model/training.
