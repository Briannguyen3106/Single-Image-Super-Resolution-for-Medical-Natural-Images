# Kết quả fine-tune cấu trúc mặt — 20.000 update

Kiểm tra ngày 12/12/2026. Run `fb0a02ab3aa6650fac5fd67c` đã hoàn tất trên Tesla T4. Không cần resume. Web và bộ nộp giữ nguyên.

## 1. Dữ liệu đánh giá

Validation gồm 5.000 mặt FFHQ (ID 60000–64999), chia đều 1.250 mặt cho mỗi kích thước LR 12/16/24/32, và 50 ảnh DIV2K tự nhiên đầy đủ. Cùng các ca được đánh giá ở mốc 0, 5k, 10k, 15k và 20k.

NME đo sai lệch vị trí ngũ quan so với điểm tham chiếu tự động trên HR bằng FAN98 độc lập với FAN68 dùng hướng dẫn training. Đây là chỉ số cấu trúc tự động, không phải nhãn thủ công hoặc bảo đảm giữ danh tính. LPIPS đo khác biệt cảm nhận so với HR. Các chỉ số trong bảng đều càng thấp càng tốt.

## 2. Kết quả validation

| Chỉ số | G145k gốc | Fine-tune 20k | Thay đổi |
|---|---:|---:|---:|
| NME ngũ quan | 0,03032 | 0,01857 | Giảm 38,8% |
| NME mũi | 0,02904 | 0,01910 | Giảm 34,2% |
| NME nhóm LR12 | 0,05811 | 0,02751 | Giảm 52,7% |
| LPIPS mặt | 0,06944 | 0,10758 | Tăng 54,9% |
| LPIPS ảnh tự nhiên | 0,13110 | 0,13892 | Tăng 6,0% |

Trong 5.000 ca, NME ngũ quan giảm ở 4.197 ca (83,94%); LPIPS mặt tăng ở 4.644 ca. PSNR mặt tăng từ 23,598 lên 25,272 dB và SSIM từ 0,717 lên 0,788. Kết quả cho thấy cấu trúc và độ khớp pixel cải thiện, nhưng độ tương đồng cảm nhận không cùng cải thiện.

Quan sát bốn preview đã lưu (FFHQ 60000, 60004, 60005, 60009): bản 20k giảm nét nhiễu quanh ngũ quan nhưng mờ và mất chi tiết tóc, da, kính. Chưa kiểm chứng bản 20k trên các ảnh sân khấu 0033/0173 người dùng từng cung cấp; không suy rộng rằng đã sửa được các ca đó.

## 3. Vì sao best vẫn là 0

Các checkpoint 5k/10k/15k/20k đều đạt điều kiện cấu trúc, nhưng không đạt hai điều kiện giữ LPIPS mặt và ảnh tự nhiên. Vì vậy `best.pt` vẫn là step 0, có tensor giống hệt G145k gốc. `last.pt` mới chứa trọng số fine-tune 20k (74 tensor thay đổi, tất cả hữu hạn).

Báo cáo final test đánh giá checkpoint được chọn. Do best là 0, kết quả 5.000 mặt test và 100 ảnh DIV2K trong `final_report.json` là của G145k gốc, không phải bản 20k. Bản 20k hiện chỉ có kết quả validation nêu trên.

## 4. Quyết định

Giữ G145k làm model mặc định. Không tiếp tục train cùng cấu hình chỉ để tăng số update: cải thiện NME từ 10k đến 20k nhỏ, trong khi đánh đổi LPIPS vẫn tồn tại. Không tự sửa điều kiện best để coi bản 20k đã đạt.

Bản 20k là ứng viên ưu tiên cấu trúc mặt, không phải bản nâng cấp toàn ảnh đã được xác nhận. Nếu tiếp tục tích hợp, bước có ý nghĩa là đối chiếu trực tiếp các mặt 0033/0173 và chỉ cân nhắc dùng cho vùng mặt; cần kiểm chứng riêng trước khi thay đổi web.

## 5. Bằng chứng

- [Phân tích và kiểm tra toàn bộ CSV](../../outputs/runs/face_sr/fb0a02ab3aa6650fac5fd67c/sessions/intake_20261212T013541Z_4cde5256/analysis.json)
- [Đối chiếu hai mặt LR12](../../outputs/runs/face_sr/fb0a02ab3aa6650fac5fd67c/sessions/intake_20261212T013541Z_4cde5256/comparison_first_two.png)
- [Đối chiếu hai mặt LR16](../../outputs/runs/face_sr/fb0a02ab3aa6650fac5fd67c/sessions/intake_20261212T013541Z_4cde5256/comparison_last_two.png)
- [Bản ghi tiếp nhận](../../outputs/runs/face_sr/fb0a02ab3aa6650fac5fd67c/sessions/intake_20261212T013541Z_4cde5256/intake.json)

Toàn bộ thành viên trong export manifest đã kiểm tra hash/kích thước; code xuất khớp code đã giao; trung bình từng CSV khớp summary. Tiếp nhận này chỉ đọc checkpoint trên CPU và các kết quả đã có, không chạy thêm training hoặc suy luận model.

## 6. Cập nhật theo yêu cầu người dùng

Đã tích hợp last20k thành lựa chọn riêng **SRGAN mặt20k** (`srgan_face20k`) trên web. G145k vẫn là mặc định; bộ nộp giữ nguyên. Bản inference giữ tensor giống hệt last20k, bỏ optimizer và RNG. Không sửa best0 của recipe cũ.

Kiểm tra tích hợp:19test backend đạt,1test opt-in bỏ qua;2job HTTP thật trên CUDA với crop demo192×128→768×512 đạt (20k riêng và cùng SRGAN), tải PNG được, metadata đúng hash/step. Chrome kiểm31tổ hợp bằng API fixture, HR cuối hàng, zoom/cuộn/thanh kéo bản20k đạt. Bằng chứng: `outputs/local_web_checks/face20k_20261212T014720Z/summary.json` và `outputs/local_web_validation/face20k_portrait_20261212/browser.json`.

Đã [nghiên cứu và tính điểm kết hợp](../decisions/2026-12-12-face-checkpoint-selection.md). Đề xuất70/20/10cho NME/LPIPS mặt/LPIPS tự nhiên sau chuẩn hóa; chưa sửa notebook hoặc chính sách chọn best. Giữ20k đang dùng, không nối train cùng cấu hình hiện tại.
