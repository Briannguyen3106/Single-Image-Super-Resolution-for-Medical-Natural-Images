# Học tiếp mặt20k→50k

Người dùng yêu cầu thêm30.000update sau khi quan sát bản20k cải thiện ngũ quan trên web. Đây là giai đoạn nối riêng; giữ nguyên run20k và model đang dùng.

1. Import **srgan_face_continue_20k_to50k_kaggle.ipynb** lên Kaggle, chọn GPU T4.
2. Giữ baInput cũ: FFHQ128, DIV2K train HR/LR×4, dataset chứa face_sr_inputs.zip.
3. Gắn thêm Output đã hoàn tất chứa **face_sr_fb0a02ab3aa6650fac5fd67c_u0020000.zip** (hoặc raw run folder). Không cần ZIP input mới.
4. Giữ ACTION='train', PARENT_FROM='auto', RESUME_FROM=None, SESSION_HOURS=9.0. Run All.
5. Nếu paused: Save Version giữ Output, gắn Output mới nhất vào phiên sau cùng baInput dữ liệu/asset, đổi RESUME_FROM='auto'. Giữ CONFIG nguyên vẹn.
6. Gửi ZIP face_sr_<run_id_mới>_uXXXXXXX.zip và final_summary.json trong face_sr_continue/. Complete nghĩa là đã đạt50k và chấm test xong.

Khôi phục G/Adam/GradScaler/RNG/cursor từ last20k. SHA256 parent: `dbff79d8613381ecc0db0f667f8c0581594ebc044203893366a91638d2c61657`. Không dùng best0, checkpoint web hoặc bản chữ.

Giữ nguyên L1/VGG/heatmap, batch và dữ liệu. LR cosine riêng cho20k→50k:1e-6→5e-7; không bật lại LR1e-5. G145k vẫn là teacher giữ ảnh tự nhiên. Chỉ train G, một T4 cuda:0, microbatch2, AMP và accumulation như lượt trước.

Chọn best bằng0,70NME+0,20LPIPS mặt+0,10LPIPS tự nhiên, mỗi chỉ số chia baseline G145k; vẫn kiểm mắt/mũi/miệng, từng size và tỷ lệ thất bại. Đây là ưu tiên ứng dụng, không phải hệ số loss hoặc bộ hệ số tối ưu do paper xác nhận. [Cơ sở](../../../docs/decisions/2026-12-12-face-checkpoint-selection.md).

Validation5.000mặt+50ảnh tự nhiên tại20k/25k/30k/35k/40k/45k/50k. Lưu inference từng mốc trong checkpoints/, best.pt để dùng và last.pt để resume. Nếu không cải thiện điểm kết hợp, best giữ20k; có thể best0 nếu parent không qua kiểm tra tính lại. Không mặc định last50k tốt nhất.

Sau50k mới chấm5.000mặt test+100DIV2K cho G145k/G20k/best. Không thay web tự động. Ngân sách9giờ/phiên có thể cần nối nhiều phiên; chưa đo tốc độ continuation50k trên T4.

Đã soạn source/notebook, kiểm hợp đồng và strict-load parent trên CPU theo audit.json. Chưa chạy cell, pretrained forward, optimizer step hoặc training mới. Không chỉnh notebook/run20k cũ.
