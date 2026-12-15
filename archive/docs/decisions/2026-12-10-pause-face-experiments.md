# Tạm dừng thử nghiệm phục hồi mặt

Ngày10/12/2026, người dùng yêu cầu tạm hoãn các thử nghiệm, bỏ module đang thử để hoàn thiện project.
Quyết định này tạm thay thế phạm vi dùng thử trong quyết địnhGFPGAN23/11 vàCodeFormer03/12.

- Web chính chỉ có SRResNetbest995k, SRGANbest145k vàBicubic.
- Bỏ checkbox/điều chỉnhCodeFormer/nguồn mặt/chọn vùng vàscriptkhởi tạoeditor khỏi trang chính.
- Backend mặc định không nhập/nạp/kiểm traGFPGAN/CodeFormer/facexlib/BasicSR; từ chối phương pháp mặt với422.
- Launcher dùng Python chính, không tự chọn `.venv-gfpgan` theo marker.
- Giữ nguyên checkpointSR, trainingoutputs, assetmặt, setup và mã/backend thử nghiệm.
- Lưu giao diện thử nghiệm tại `local_sr/experimental_static/`, không mount thành trang trongwebchính.
- Chỉ nhà phát triển chủ động bật `experimental_faces=True` khi có yêu cầu tiếp tục; không có nút bật trênweb.
- Hoãn thu thập crop và fine-tune. Chưa tạo nút xuấtdataset hay notebooktraining mới.

Giữ chọn nhiều phương pháp, HR thamchiếu ởcộtphải, ảnh cùnghàng, zoom/cuộn đồngbộ và tảiPNG.
Giữ các giới hạn/recipe/checkpoint; việc tạm dừng không chứng minh chất lượng model hay hoàn thành project.
Ưu tiên tiếp theo là hoàn thiện luồng end-to-end, đánh giá thực tế và tài liệu/demo cho ba phương pháp đã có.

Các test hồi quy mặt được giữ để bảo tồn mã nhưng phải opt-in rõ ràng;
chạyfixture không đồng nghĩa tiếp tục thử nghiệm/chạy model mặt thật.

## Xác minh10/12

`python -X utf8 -m unittest discover -s tests -p "test_local_sr*.py" -v`:44đạt/3opt-in bỏ qua.
Processmới xác nhận không import module mặt/facexlib/BasicSR và không khởi tạo các runner này.
Chặn methods/regions cũ trước khi tạojob; hồi quy upload/HR/PNG/selection/queue đạt.
Chromeheadless thật dùngHTML/JS/CSS chính vàAPIfixture: đủ7tổhợp3checkbox,
HRcuối, tải4PNG khi chọncả3+HR, zoom100/200%, cuộnđồngbộ, ảnhcùnghàng, khônglỗiJS.
`node --check`, testJS khoanhmặt lưu lịch sử và compilePython đạt.
ArtifactUI `outputs/local_web_validation/main_scope_20261210/`, công cụ `tools/check_main_web_scope.py`.
Không chạy model/checkpoint thật, training, benchmark hoặcHTTPserver mới trong lần thu gọn này.
