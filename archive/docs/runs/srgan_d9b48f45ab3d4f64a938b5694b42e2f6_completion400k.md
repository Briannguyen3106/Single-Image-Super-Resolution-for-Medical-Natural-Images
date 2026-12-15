# Tổng kết lượt MSRGAN 400k

Ngày26/11/2026. Đã tiếp nhận hai gói mới đến336.667 và400.000update.
Lượt `d9b48f45ab3d4f64a938b5694b42e2f6` đã hoàn tất recipe400k, validation cuối đã commit, không còn pending hoặc update cần nối.
Best theo meanLPIPS vẫn là145k, trùng nguyên file đang dùng trongweb. Không thay checkpointweb hoặc chạy thêm training.

## Định danh và tiếp nhận

Người dùng gọi hai gói mới là phiên3 và4. Hồ sơ trước đã nhận ba gói85k/169957/260k;
vì vậy bảng này dùng mốcupdate vàsessionID gốc để tránh nhập nhằng, không đổi số trong báo cáo cũ.
Tổng lượt có năm gói nối tiếp nhau, không phải năm lượt train độc lập.

| Mốc cuối | SessionID UTC | Update mới trong phiên | Validation mới | Trạng thái cuối |
| --- | --- | ---: | --- | --- |
|85.000 |20261122T150048Z_u0085000 |85.000 |0..80k,17mốc |Pending85k |
|169.957 |20261123T030650Z_u0169957 |84.957 |85..165k,17mốc |Không pending |
|260.000 |20261124T031821Z_u0260000 |90.043 |170..255k,18mốc |Pending260k |
|336.667 |20261125T001535Z_u0336667 |76.667 |260..335k,16mốc |Không pending |
|400.000 |20261125T171208Z_u0400000 |63.333 |340..400k,13mốc |Hoàn tất |

- Nguồn mới336667: `F:/Downloads/lesson25_d9b48f45_u0336667_28e303e2.zip`,282.537.448byte,301file.
- SHA256ZIP `742d03c896ad17678c84900cdf6d08119f91b2df85b843a8ffda90d0d53f7ae7`.
- [ZIP336667](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/archives/742d03c896ad17678c84900cdf6d08119f91b2df85b843a8ffda90d0d53f7ae7.zip), [receipt](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261125T001535Z_u0336667/intake.json), [audit](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261125T001535Z_u0336667/audit.json).
- Nguồn mới400000: `F:/Downloads/lesson25_d9b48f45_u0400000_2bc5bf89.zip`,298.810.255byte,354file.
- SHA256ZIP `32118bc7df07ac7e996c2c00469536a2c2fed96bf4903cea78a7db10b823ce1c`.
- [ZIP400k](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/archives/32118bc7df07ac7e996c2c00469536a2c2fed96bf4903cea78a7db10b823ce1c.zip), [receipt](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261125T171208Z_u0400000/intake.json), [audit](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261125T171208Z_u0400000/audit.json).

Đã sao chép nguyên gói, đối chiếu hash, CRC và đường dẫn giải nén. Giữ nguồnDownloads cùng tất cả gói/checkpoint cũ.
Mỗi gói mới đạt29/29mục CPU bằng [công cụaudit](../../tools/audit_lesson25_bundle.py); không chạy model, cell, training, validation mới hoặc benchmark.

## Chuỗi nối và kiểm tra hoàn tất

Gói336667 nối đúnglast260k SHA `a4bf54e08c48ed33bddc38d837e2bcd8a151cfdc8c9fc75b9bafa9c3ae9e14cd`,
bắt đầu vớipending=True, commit260k rồi học thêm76.667update. Giữ210artifact metric/preview/audit cũ nguyênSHA.
Gói400k nối đúnglast336667 SHA `a1a50ae01e97b7e3eb252a2cf610cf77f05be6acf729af3b603c3dd0d1da687c`,
bắt đầu không pending, học thêm63.333update; giữ274artifact cũ nguyênSHA.
Các record history đã commit được giữ nguyên ở cả hai lần nối, cùng logicalrun/recipe/dataset/split750/50.

Gói cuối có81validation0,5k,...400k; mỗiCSV đúng50ID, metric hữu hạn và mean tính lại khớp history; đủ243preview.
Last400k cópending=False, remaining_updates=0, next_validation_step=None; loss tail đã được xử lý khi commit400k.
G/D/best và momentAdam hữu hạn; mọi stateAdam và hai scheduler đúng400k; cursor6.400.000=400.000×16.
LR cảG/D cuối6,25e-6, đúng lịch giảm50k/100k/200k/300k; RNG đầy đủ.
Pretrain995k,CONFIG,split,catalog và9snapshot cell ngữ nghĩa khớp notebook bàn giao.

| Vai trò | Mốc | SHA256 |
| --- | ---: | --- |
| BestG inference, tiếp tục dùng trênweb |145.000 |`3f3902404cb7a3667b046097901f7de8de1d371f877a7cc67f5151e971229d33` |
| Last đầy đủ G/D/Adam/scheduler/RNG, lưu đối chiếu |400.000 |`ffbbae7e12a1e5bebcce760c164cd603959112f44f962ba4bb68ed2a4a8a2045` |

[Best145k](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261125T171208Z_u0400000/payload/best.pt)
khớp weights/metric best nhúng tronglast và trùngSHA phiên2/web. Không cần thay cùng một trọng số vàoweb.
[Last400k](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261125T171208Z_u0400000/payload/last.pt)
được giữ để tái lập/đối chiếu, không là đề xuất nối thêm sau recipe đã hoàn tất.

## Chất lượng trên50ảnh validation nội bộ

| Mốc | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
|G khởi tạo, SRResNet995k |28,364258 |0,819229 |0,256957 |
|75k, best phiên đầu |26,040439 |0,744325 |0,134665 |
|145k, best toàn lượt |26,028791 |0,743978 |0,131102 |
|290k, tốt nhất trong29validation mới |26,069401 |0,745808 |0,131225 |
|335k, cuối đã chấm của gói336667 |25,944650 |0,741433 |0,132407 |
|395k |26,046008 |0,744404 |0,131339 |
|400k, validation cuối |26,054639 |0,746313 |0,132399 |

So145k,400k cóLPIPS cao hơn0,00129654 tương đương0,989%;19ảnh tốt hơn,31ảnh kém hơn vềLPIPS.
PSNR cao hơn0,025847dB vàSSIM cao hơn0,002336; vì vậy không gọi145k tốt hơn400k theo mọi metric/mọi ảnh.
290k chỉ kém145k0,0933% vềmeanLPIPS, có26ảnh tốt hơn và24ảnh kém hơn. Chênh lệch mean không là chứng minh khác biệt thống kê.
Best145k được chọn đúng tiêu chí minmeanLPIPS đã đồng ý; không đổi tiêu chí sau khi thấy kết quả.
Có51validation150k..400k liên tiếp không lậpbest mới, kể cả sau giảmLR300k. Chưa thấy cơ sở từ lượt này để kéo dài cùngrecipe.

[Số liệu tổng kết](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261125T171208Z_u0400000/completion_summary.json),
[đồ thị đến400k](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261125T171208Z_u0400000/lpips_complete400k.png),
[crop145k/290k/400k/HR](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261125T171208Z_u0400000/preview145k_290k_400k.png).
Đã xem ba crop0007vỏ cây,0518cửa xe,0575lông ở cùng vị trí/kích thước. Chưa thấy400k cải thiện rõ so145k;
texture/hạt và biên vẫn khácHR. Không thấy ảnh rỗng/hỏng toàn ảnh trong ba crop đã xem; không khái quát thành không cócollapse trên mọi ảnh.
Montage chỉ cắt panelG/HR từpreview có sẵn, không chạy lạimodel hoặc sinh chi tiết mới.
Các crop này không đánh giá trực tiếp mặt/biểu cảm0860 đã báo trước đó.

## Chi phí đã ghi nhận và bước tiếp theo

Wall gói336667 là37.620,37giây≈10giờ27phút; gói400k là26.572,65giây≈7giờ22phút53giây.
Tổng hai gói mới64.193,03giây≈17giờ49phút53giây; tổng năm phiên176.307,23giây≈48giờ58phút27giây.
Đây là counterhost đã lưu, không là GPUactive thuần hoặc benchmark tốc độ. Cache_errors0 ở cả hai phiên mới.
RuntimeTeslaT4/Torch2.11.0+cu130; haiCUDAdevice hiển thị không chứng minh train haiGPU, source dùngcuda:0.

Dừng lượt này ở400k theo kế hoạch, giữ145k làm checkpoint chọn theoLPIPS và giữlast400k/gói gốc.
Đề xuất bước kế tiếp là đánh giá hữu hạn các ảnh/crop đại diện giữaSRResNet995k/SRGAN145k/HR, có khuôn mặt nhỏ,
để chọn mứcartifact chấp nhận được và hoàn thànhK3/K4. Chưa soạn notebook hoặc chạy phép đánh giá mới trong lượt tiếp nhận này.
GFPGAN vẫn là mở rộng thử nghiệm đã có, chưa được người dùng chấp nhận về biểu cảm/ngũ quan.
Không tự train thêm, đổi loss/LR, thêm EMA hay mở lượt tuning mới.

Giới hạn:50ảnh dùng để chọn checkpoint, chưa làtest độc lập/100ảnh official. Mộtseed không chứng minh cấu hình tối ưu.
Snapshot không là notebook cóoutput thực thi; không xác minh mọi setupoverride hoặc mọi bước trung gian.
Kiểm state/CSV hữu hạn không thay cho nghiệm thu chất lượng toàn bộ ảnh hoặc giải thích đầy đủ nguyên nhân plateau.
Gitlocal chưa stage/commit được vì `.git/index.lock` bị từ chối quyền ghi. Giữ nguyên quyền và các sửa đổi khác, không push.
