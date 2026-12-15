from pathlib import Path
from datetime import datetime, timezone
import ast
import copy
import hashlib
import json
import sys
import nbformat

sys.stdout.reconfigure(encoding='utf-8')
root = Path(__file__).resolve().parents[1]
paths = [root/'lesson_24_msrresnet_baseline_kaggle.ipynb',root/'deliverables/kaggle/lesson24_session01_fresh.ipynb']
backup = root/'outputs/notebook_backups/lesson24_before_streamline_20261120'
backup.mkdir(parents=True,exist_ok=True)
sections = {i:(root/'tmp'/name).read_text(encoding='utf-8') for i,name in {
    5:'lesson24_fast_data.py',13:'lesson24_fast_metrics.py',15:'lesson24_fast_validation.py',
    17:'lesson24_fast_training.py',19:'lesson24_fast_export.py'}.items()}
markdown = {
0:'''# Lesson24 · Baseline Modified SRResNet ×4 trên Kaggle T4

Baseline đã chốt: MSRResNet noBN,16block/64feature, LR32/HR128,batch16, FP32, L1 mean;
Adam2e-4/betas(0.9,0.99), cosine restart4×250k, eta_min1e-7, tổng1Mupdate. Không EMA/VGG/GAN/AMP.
Giữ750/50 và sampling từ ảnh gốc; đây là adaptation của BasicSR001, không hứa đạt model zoo.

Luồng: **setup → dữ liệu → model/resume → inference/metric → validation nếu đến mốc → training → xuất ZIP**.
Đã bỏ các bài preflight, train thử model phụ, so save/load và so backend trước mỗi phiên theo yêu cầu người dùng.
Gói Input đã kiểm trước khi bàn giao; không rà lại800ảnh/header/CRC trên Kaggle.
Phiên đầu RESUME_FROM=None; phiên sau dùng last.pt/ZIP đúng lượt mới. Cell training dài mặc địnhFalse;
đặt True ở mục7 khi muốn chạy. Assistant chỉ soạn và kiểm tra code, chưa chạy notebook/model/training.
''',
4:'''## 2. Chuẩn bị đường dẫn và cách đọc dữ liệu

Dùng gói DIV2K Input đã bàn giao; chia750ảnh train/50ảnh validation theo manifest đã nhúng.
Nếu Input là PNG thì đọc trực tiếp. Nếu còn ZIP thì chỉ giải nén ảnh, dùng lại file đã chép xong;
không mở toàn bộ ảnh, kiểm header, quét CRC hoặc tính lại catalog. Mã catalog lấy từ gói đã xác minh trước.
Đây là danh tính nguồn dữ liệu đã khai báo, không phải kết quả kiểm nội dung ảnh của phiên hiện tại.

Khi training cần mẫu, seed+sample_index quyết định ID/crop/flip/transpose như bản trước.
Mỗi batch16mẫu LR32/HR128. Cache uint8 có giới hạn RAM cho mỗi worker, chỉ đọc ảnh khi cần.
Giữ đúng bộ ảnh đã cung cấp; nếu đổi bộ dữ liệu thì phải lập lại danh tính nguồn trước khi nối checkpoint.
''',
8:'''## 4. Tạo lượt mới hoặc nạp checkpoint

Fresh: RESUME_FROM=None. Nối phiên: last.pt hoặc ZIP của chính lượt Lesson24 mới.
Nạp đủ model/Adam/scheduler/RNG/sample_index; giữ kiểm tra tương thích recipe và checkpoint.
Tên thư mục phiên mới, logical_run_id giữ xuyên các phiên. Last giữ history và bản best để phục hồi.
Không chạy lại mục4 trong một lượt đang học; thao tác đó khởi tạo/nạp lại model.
''',
12:'''## 5. Inference và metric

Định nghĩa hàm để dùng lúc validation; không chạy bài kiểm tra tile hoặc LPIPS CPU/GPU.
Ghép tile trên GPU rồi chuyển SR về CPU một lần; OOM thì core64 và ghépCPU.
PSNR/SSIM chạy ở một CPU worker chồng với công việc GPU. LPIPS chấm toàn ảnh, CPU fallback tạo khi cần.
Giữ protocol: RGBfloat clamp toàn ảnh, SSIM mean full Gaussian map, LPIPS AlexNet0.1;
secondary là PSNR RGBuint8 crop4. Model và cách tính từng metric giữ như bản trước.
''',
14:'''## 6. Validation và baseline Bicubic

Fresh chỉ đánh giá update0 một lần. Resume đã hoàn tất validation sẽ bỏ qua cell này;
pending_validation=True thì hoàn tất lượt đang dở trước training. Đây là chấm kết quả, không phải preflight.
Mỗi5.000update chấm đủ50ảnh rồi mới commit history/best/last. Bicubic tính một lần mỗi logical run.
Khi đã có điểm Bicubic, chỉ dựng lại ảnh Bicubic cho các preview đã chọn.
CPU chấm ảnh trước trong lúc GPU suy luận ảnh kế tiếp; thứ tự50ID và protocol giữ nguyên.
''',
16:'''## 7. Training chính

Đặt RUN_LONG_TRAINING=True để chạy hoặc tiếp tục; không có bài kiểm tra trước training.
Giữ batch/crop/FP32/optimizer/scheduler đã chốt. Log mỗi100update, last mỗi1.000update,
validation mỗi5.000update, G chu kỳ mỗi250k. Không đổi recipe hoặc tự early-stop0,02dB.
Bỏ vòng kiểm toàn bộ gradient từng update; lấy loss vềCPU một lần cho thống kê và phát hiện loss không hữu hạn.
Ngắt/lỗi giữa update: nạp last đã lưu, không ghi RAM dở đè checkpoint. Dừng phiên10,5giờ để còn xuất gói.
''',
18:'''## 8. Xuất gói nối phiên

Đọc last đã commit trên đĩa; giữ lịch sử, best, trạng thái pending và SHA256 của last để truy vết.
Đóng ZIP không nén lại PNG/tensor, không giải nén/kiểm lại cả ZIP hoặc hash lại ZIP sau khi ghi.
Tải gói trong Output và đưa cho assistant tiếp nhận. Phiên sau dùng chính gói này, không dùng Input model cũ.
ZIP chỉ chứa checkpoint/log/ảnh/nguồn, không có DIV2K hoặc weights LPIPS.
''',
20:'''## 9. Kết thúc baseline

Đủ1Mupdate rồi đọc đường học, bestPSNR, SSIM/LPIPS và preview trước khi chọn refinement/cải tiến/SRGAN.
Không gọi là tối ưu toàn cục, không đổi recipe trong cùng logical run.
Khi báo kết quả, gửi update đã lưu, best/metrics, preview và gói ZIP; ghi rõ nếu phiên bị ngắt hoặc còn pending.
'''}
reports=[]
for path in paths:
    before=path.read_bytes(); original=json.loads(before);n=copy.deepcopy(original)
    assert len(n['cells'])==21,'This authoring patch applies to the pre-streamlined version only.'
    for index,text in markdown.items(): n['cells'][index]['source']=text.splitlines(keepends=True)
    if path!=paths[0]:
        n['cells'][0]['source']=('**BẢN PHIÊN01 · KHỞI TẠO TỪ ĐẦU · RESUME_FROM=None**\n\n'+markdown[0]).splitlines(keepends=True)
    setup=''.join(n['cells'][3]['source'])
    setup=setup.replace('import io\n','').replace('import copy\n','')
    setup=setup.replace('from datetime import datetime, timezone\n','from datetime import datetime, timezone\nfrom concurrent.futures import ThreadPoolExecutor\n')
    setup=setup.replace('NUM_WORKERS = 2\n','NUM_WORKERS = 2\nTRAIN_CACHE_MB = 512  # mỗi DataLoader worker; chỉ giữ ảnh đã đọc\nVAL_CACHE_MB = 1024   # cache uint8 cho validation\n')
    setup=setup.replace("assert len(SPLIT['train_ids']) == 750 and len(SPLIT['val_ids']) == 50\n",'')
    setup=setup.replace("assert not set(SPLIT['train_ids']) & set(SPLIT['val_ids'])\n",'')
    n['cells'][3]['source']=setup.splitlines(keepends=True)
    for index,text in sections.items(): n['cells'][index]['source']=text.splitlines(keepends=True)
    init=''.join(n['cells'][9]['source'])
    init=init.replace('assert sum(p.numel() for p in G.parameters()) == 1517571\n','')
    init=init.replace('assert not any(isinstance(m,nn.modules.batchnorm._BatchNorm) for m in G.modules())\n','')
    init=init.replace('PREFLIGHT_OK = False\nMETRICS_OK = False\n','BEST_FILE_STEP = None\n')
    init=init.replace('def sync_metadata():\n','def sync_metadata():\n    global BEST_FILE_STEP\n')
    init=init.replace("    if STATE['best'] is not None:\n        atomic_torch_save({'kind':'lesson24_G_inference','config':CONFIG,**STATE['best']},RUN/'best.pt')",
                      "    if STATE['best'] is not None and (BEST_FILE_STEP != STATE['best']['step'] or not (RUN/'best.pt').is_file()):\n        atomic_torch_save({'kind':'lesson24_G_inference','config':CONFIG,**STATE['best']},RUN/'best.pt')\n        BEST_FILE_STEP = STATE['best']['step']")
    init=init.replace("json_write(RUN/'split.json',SPLIT);json_write(RUN/'runtime.json',RUNTIME)",
                      "RUNTIME['execution_revision']='2026-11-20-streamlined-no-preflight'\nRUNTIME['train_cache_MB_per_worker']=TRAIN_CACHE_MB;RUNTIME['validation_cache_MB']=VAL_CACHE_MB\njson_write(RUN/'split.json',SPLIT);json_write(RUN/'runtime.json',RUNTIME)\njson_write(RUN/'data_source.json',DATA_SOURCE)")
    n['cells'][9]['source']=init.splitlines(keepends=True)
    # Drop the entire scratch-training preflight, including its definitions and invocation.
    mapping=[i for i in range(21) if i not in (10,11)]
    n['cells']=[n['cells'][i] for i in mapping]
    if path!=paths[0]:
        n['metadata']['handoff']['source_sha256']=hashlib.sha256(paths[0].read_bytes()).hexdigest()
        n['metadata']['handoff']['execution_revision']='2026-11-20-streamlined-no-preflight'
    n['metadata']['lesson24']['execution_revision']='2026-11-20-streamlined-no-preflight'
    for old_index,cell in zip(mapping,n['cells']):
        if cell['cell_type']=='code':
            assert cell.get('outputs')==original['cells'][old_index].get('outputs')
            assert cell.get('execution_count')==original['cells'][old_index].get('execution_count')
            compile(''.join(cell['source']),f'{path.name}:{old_index}','exec')
    assert n['cells'][7]==original['cells'][7], 'Reference model/scheduler must remain byte-for-byte in the cell.'
    before_config=next(x for x in ast.parse(''.join(original['cells'][3]['source'])).body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CONFIG' for t in x.targets))
    after_config=next(x for x in ast.parse(setup).body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CONFIG' for t in x.targets))
    assert ast.dump(before_config,include_attributes=False)==ast.dump(after_config,include_attributes=False)
    nbformat.validate(nbformat.from_dict(n))
    b=backup/path.name;assert not b.exists();b.write_bytes(before)
    path.write_text(json.dumps(n,ensure_ascii=False,indent=1)+'\n',encoding='utf-8',newline='\n')
    reports.append({'path':str(path.relative_to(root)), 'before_sha256':hashlib.sha256(before).hexdigest(),
                    'after_sha256':hashlib.sha256(path.read_bytes()).hexdigest(), 'cells':len(n['cells']),
                    'removed_original_cells':[10,11],'surviving_user_outputs_preserved':True,
                    'reference_model_scheduler_cell_unchanged':True,'CONFIG_AST_unchanged':True})
replacement=root/'deliverables/kaggle/lesson24_section02_replacement.txt'
replacement.write_text(sections[5],encoding='utf-8',newline='\n')
audit={'revision':'2026-11-20-streamlined-no-preflight','notebooks':reports,
       'notebook_cells_models_training_benchmarks_executed':False,'Kaggle_speed_measured':False,
       'catalog_identity':'trusted package identity declared; full runtime validation intentionally removed',
       'static_checks':['notebook schema','all code compile','CONFIG AST parity','reference model/scheduler cell parity','surviving outputs parity'],
       'data_input_archive_changed':False}
audit_path=root/'outputs/code_audit/lesson24_streamlined_audit.json'
audit_path.write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
print(json.dumps(audit,ensure_ascii=False,indent=2))
