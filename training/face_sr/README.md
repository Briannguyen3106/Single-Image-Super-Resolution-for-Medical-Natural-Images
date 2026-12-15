# Fine-tune ngũ quan từ SRGAN145k

**Đã hoàn tất20k và muốn học thêm30k:** dùng [notebook20k→50k](continue_50k/README.md).
Không tăng total_updates hoặc đổi CONFIG của notebook20k cũ để nối giai đoạn mới.

1. Import `srgan_face_finetune_kaggle.ipynb` lên Kaggle, chọn GPU T4.
2. Gắn ba Input:
   - [FFHQ128](https://www.kaggle.com/datasets/greatgamedota/ffhq-face-data-set), đủ70.000ảnh.
   - DIV2K train HR/LR Bicubic×4 đang dùng, đủ800cặp.
   - `deliverables/kaggle/face_sr_inputs.zip` mới, khoảng796MB.
3. Giữ `ACTION='train'`, `RESUME_FROM=None`, `SESSION_HOURS=9.0`, chọn Run All.
4. Tải ZIP `face_sr_<run_id>_uXXXXXXX.zip` và `final_summary.json` từ Output rồi gửi lại.

Gói đã có G145k, FAN68 cung cấp loss, WFLW98 chấm cấu trúc, VGG/LPIPS và100cặp DIV2K validation. Không cần Internet hoặc cài lại Torch. T4×2 dùng một GPU `cuda:0`.

Recipe giữ kiến trúc ×4, chỉ học G từ checkpoint145k;12mặt +4patch tự nhiên/update, microbatch2 và accumulation. Giữ đầu ra G0 trên patch tự nhiên để hạn chế mất texture. Hệ số loss là adaptation của project; không tái lập đầy đủ Super-FAN.

Validation5.000mặt +50ảnh tự nhiên để chọn checkpoint; đánh giá cuối5.000mặt khác +100ảnh DIV2K. Số5.000là tổngID, mỗiID một kích thước LR cố định,1250ID/size. Không chỉ chấm80ảnh preview. NME là proxy từ evaluator tự động, không phải nhãn vẽ tay hay bảo đảm ngũ quan luôn đúng.

`best_step=0` nghĩa là chưa có checkpoint mới vượt các điều kiện giữ cấu trúc và chất lượng. Không dùng last thay best hoặc tự thay model web.

Nếu `status=paused`: Save Version giữ Output, gắn Output mới nhất cùng baInput ở phiên sau, đổi `RESUME_FROM='auto'`, chạy lại. Checkpoint gồm G/Adam/GradScaler/RNG/cursor; validation đã chấm tiếp tục từ chunk cũ.

Nếu `status=error/setup_error`: gửi file lỗi ghi trong summary; không chạy lại bằng cách bỏ kiểm tra. Tiến độ ở `progress.json`, log ở `session.log`. Ngân sách9giờ không phải tốc độ đã đo; một lượt có thể cần nối phiên.

Nguồn và quyết định: [đối chiếu paper/code](../../docs/decisions/2026-12-11-face-structure-research.md).
Notebook tự chứa source. Các script trong thư mục này phục vụ tạo gói và kiểm tra; người dùng chỉ cần notebook và ZIP đầu vào.
