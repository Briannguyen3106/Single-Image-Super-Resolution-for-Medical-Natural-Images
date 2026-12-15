"""Build self-contained Kaggle notebook; parse cells but never execute them."""
import ast
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).parent
ROOT=HERE.parents[1]


def main():
    names=['face_data.py','face_models.py','face_evaluation.py','face_workflow.py',
           'model_arch.py','fan68_arch.py','fan98_arch.py',
           'LICENSE.BasicSR.txt','LICENSE.FAN.txt','LICENSE.FaceXLib.txt']
    sources={name:(HERE/name).read_text('utf-8') for name in names}
    for name,text in sources.items():
        if name.endswith('.py'):ast.parse(text,filename=name)
    config={'kind':'face_sr_frozen_geometry_v1','seed':20261211,'scale':4,'features':64,'blocks':16,
        'lr_sizes':[12,16,24,32],'micro_batch':2,'face_microbatches':6,'natural_microbatches':2,
        'total_updates':20000,'lr':1e-5,'minimum_lr':1e-6,'gradient_clip':1.,
        'perceptual_weight':.01,'geometry_weight':.05,'landmark_peak':.15,
        'evaluation_batch':4,'validate_every':5000,'save_every':250,
        'precision':'AMP16_G_FP32_parameters_FAN_VGG_metrics','train_only':'G',
        'selection':'geometry_and_nose_improve; eyes_mouth_small_sizes_failures_faceLPIPS_naturalLPIPS_preserved',
        'recipe_status':'Project adaptation of frozen heatmap supervision; not an exact Super-FAN reproduction'}
    cells=[]
    def md(text):cells.append({'cell_type':'markdown','metadata':{},'source':text.splitlines(keepends=True)})
    def code(text):
        ast.parse(text)
        cells.append({'cell_type':'code','metadata':{},'source':text.splitlines(keepends=True),'execution_count':None,'outputs':[]})
    md('''# Fine-tune mặt ×4 từ SRGAN145k trên Kaggle T4

Mục tiêu: giảm biến dạng mắt–mũi–miệng của mặt nhỏ. Giữ G16block/64feature/×4 và bắt đầu từ checkpoint145k đã train.
Học G bằng pixel + VGG mức thấp/trung + heatmap ngũ quan từ FAN68 đóng băng; chấm cấu trúc bằng model WFLW98 khác weights.
Khi inference vẫn chỉ cần G. Đây là adaptation dựa trên [Super-FAN §4.3](https://www.adrianbulat.com/downloads/SuperFAN/face_super_resolution_and_landmarks.pdf),
không tái lập bản đầy đủ học chung G/D/FAN, không bảo đảm khôi phục đúng mọi mặt.

## 1. Gắn đúng ba Input

1. [FFHQ Face Data Set](https://www.kaggle.com/datasets/greatgamedota/ffhq-face-data-set):70.000PNG128×128, version2.
2. DIV2K train HR + LR Bicubic×4 đang dùng cho Lesson25; giữ đủ800cặp để lấy đúng split750/50.
3. `face_sr_inputs.zip` mới: G145k, FAN68/FAN98, VGG/LPIPS, split/hashes và100cặp DIV2K official validation. Khoảng796MB.

Chọn **GPU T4**. Code dùng `cuda:0`, một GPU; T4×2 vẫn chạy được. Không cần Internet, pip install hoặc đổi Torch/CUDA.
Notebook có sẵn source; không cần upload các file `.py` riêng.
''')
    code('''from pathlib import Path
import json
assert Path('/kaggle/working').is_dir(), 'Notebook dành cho Kaggle; không chạy training local.'
ACTION = 'train'  # Run All sẽ thực sự bắt đầu fine-tune sau kiểm input/gradient/baseline.
RESUME_FROM = None  # Phiên đầu. Phiên tiếp theo: gắn đúng Output mới nhất, đặt 'auto'.
SESSION_HOURS = 9.0  # Ngân sách cả chuẩn bị, validation, train và xuất; không phải thời gian đã đo.
INPUT_PATHS = {}  # Bình thường để nguyên. Chỉ khi auto-discovery lỗi: {'ffhq':'...', 'div2k':'...', 'assets':'...'}
''')
    md('''## 2. Một cấu hình cố định, giữ G145k làm ứng viên bước0

- Mỗi update có12mặt +4patch ảnh tự nhiên, chia8microbatch×2 để giảm VRAM.
- Mặt LR12/16/24/32 tương ứng HR48/64/96/128. Một recipe có nhiều kích thước, không mở nhiều lượt tuning.
- Face objective: `L1 +0.01×VGG_multiscale +0.05×heatmap_relative_energy`. VGG lấy feature trước ReLU tại1_2/2_2/3_4.
- FAN68 native RGB[0,1], resize256; target HR không gradient, nhánh SR giữ gradient về G. Không dùng API NumPy/argmax để tính loss.
- Heatmap chia theo energy target; hệ số0.05 là lựa chọn của project, không sao chép hệ số khác reduction từ paper.
- Model G0 cố định cung cấp target cho4patchDIV2K, giúp hạn chế mất texture. Lượt này chỉ cập nhật G, không cập nhật D.
- Adam1e-5→1e-6, tối đa20kupdate; AMP choG, FAN/VGG/lossFP32. Tốc độ và sốupdate/phiên phải theo số đo thật.
- Lưu atomic `last.pt` mỗi250update và trước/sau validation; resume có G/Adam/GradScaler/RNG/cursor.

Giữ nguyên CONFIG khi nối phiên. Gói trước chỉ được dùng làm nguồn G145k gốc; không nạp bất kỳ bản chữ20k nào.
''')
    code('CONFIG = '+repr(config)+'\n'+'''CONTROLS = {'action':ACTION,'resume_from':RESUME_FROM,'session_hours':SESSION_HOURS,'input_paths':INPUT_PATHS}
assert ACTION in ('train','prepare','evaluate_final')
assert 0.25 <= SESSION_HOURS <= 10
print(json.dumps({'action':ACTION,'resume_from':RESUME_FROM,'session_hours':SESSION_HOURS,
                  'effective_batch':16,'G_initialization':'SRGAN145k','training_started':False},ensure_ascii=False))
''')
    md('''## 3. Code đóng kèm và kiểm tra trước khi học

Gói input được kiểm SHA256; FFHQ được kiểm đủID/kích thước/pixelhash và ảnh trùng xuyên split.
DIV2K đối chiếu hash với dữ liệu gốc đang dùng. Lần chuẩn bị đầu cần đọc hết dữ liệu.
FAN68 cung cấp loss; WFLW98 chỉ cung cấp metric. Cả hai chạy eval và đóng băng trọng số.
Kiểm gradient trên Kaggle phải xác nhận loss ngũ quan truyền về G, không cập nhật FAN, chưa có optimizer step.
Sau đó đánh giá đầy đủ G145k; baselineDIV2K50 phải khớp số đã có trước khi bắt đầu fine-tune.
''')
    code('''import sys
import importlib.util
for name in ('torch','torchvision','numpy','PIL','skimage','scipy','tqdm'):
    assert importlib.util.find_spec(name), f'Thiếu {name}; kiểm môi trường Kaggle trước khi đổi thư viện.'
TOOLS = Path('/kaggle/working/face_sr_tools')
TOOLS.mkdir(parents=True,exist_ok=True)
SOURCES = '''+repr(sources)+'\n'+'''for name,text in SOURCES.items():
    (TOOLS/name).write_text(text,encoding='utf-8')
if str(TOOLS) not in sys.path:sys.path.insert(0,str(TOOLS))
for name in ('face_data','face_models','face_evaluation','face_workflow','model_arch','fan68_arch','fan98_arch'):
    sys.modules.pop(name,None)
''')
    md('''## 4. Validation và điều kiện nhận model

| Tập | Số trường hợp mỗi checkpoint | Vai trò |
|---|---:|---|
| FFHQ60000..64999 |5000ID, mỗiID một size cố định;1250/size | Chọn checkpoint |
| DIV2K internal validation |50ảnh đầy đủ kích thước | Giữ chất lượng ảnh chung khi chọn |
| FFHQ65000..69999 |5000ID khác | Đánh giá cuối |
| DIV2K official validation0801..0900 |100ảnh đầy đủ kích thước | Đánh giá cuối, không chọn checkpoint |

Chấm PSNR/SSIM/LPIPS và sai số landmark theo mắt/mũi/miệng bằng WFLW98. Đây là proxy tự động từ HR,
không phải ground truth landmark vẽ tay hay bảo đảm danh tính. Tách ID ảnh, chưa khẳng định tách người.
SR không đạt confidence vẫn bị phạt; không lọc ảnh SR xấu khỏi mẫu số. Crop/resize HR và SR dùng cùng tọa độ.
Best mới cần giảm NME chung và lỗi mũi; mắt/miệng, các size mặt, tỷ lệ thất bại, LPIPS mặt và LPIPS tự nhiên không tệ hơn baseline.
Nếu không checkpoint nào qua guard, **best vẫn bước0**. Không mặc định last20k là tốt hơn hoặc tự thay web.

Validation tại0/5k/10k/15k/20k. Toàn bộ case cóCSV;80preview cố định tronggalleryHTML, không chỉ chấm80ảnh.
Chunk đã chấm có signature theo weights/code/input; thiếu thời gian sẽ lưu để nối phiên, không xếp hạng validation chưa đầy đủ.
''')
    code('''from face_workflow import execute
RESULT = execute(CONFIG,CONTROLS,SOURCES)
print(json.dumps(RESULT,ensure_ascii=False,indent=2))
''')
    md('''## 5. Kết quả cần tải

Khi cell cuối kết thúc, tải **`face_sr_<run_id>_uXXXXXXX.zip`** và `final_summary.json` trong `/kaggle/working/face_sr/`.
ZIP chứa best/last, config/source, per-caseCSV, gallery, các điều kiện chọn và checkpoint resume.

- `status=paused`: lưu Output, gắn Output ấy cùng baInput cho phiên sau, đặt `RESUME_FROM='auto'`, giữ ACTION=`train`.
- `status=complete`: đã đánh giá cuối best trên5000mặt test +100ảnhDIV2K. Kiểm `best_step`;0nghĩa là chưa có bản nâng cấp đạt guard.
- `status=error`: gửi ZIP và `error.txt`; không coi lỗi hoặc validation dở là thành công.
- `status=setup_error`: xem/gửi `setup_error.txt` và `session.log` trong Output; chưa bắt đầu training.

Muốn xem tiến độ khi cell đang chạy, mở `progress.json`: có stage và completed/total. Logchi tiết vào file; notebook chỉ in tổng kết cuối.
Nếu ngắt giữa Adam update, giữ atomiclast gần nhất; có thể mất tối đa250update, không xuất trạng thái cập nhật dở.
Rerun trong cùng session tự dùng last của cùngrun; chỉ gắn một Output mới nhất khi nối session khác.
''')
    for i,cell in enumerate(cells):cell['id']=f'face-sr-{i:02d}'
    nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python3','language':'python'},
        'language_info':{'name':'python'},'kaggle':{'accelerator':'gpu','isInternetEnabled':False}},'cells':cells}
    path=HERE/'srgan_face_finetune_kaggle.ipynb'
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (HERE/'config.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    report={'notebook':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'source_hashes':{n:hashlib.sha256(t.encode()).hexdigest() for n,t in sources.items()},
        'code_cells_parsed':sum(c['cell_type']=='code' for c in cells),
        'notebook_executed':False,'pretrained_forward_executed':False,'training_executed':False}
    (HERE/'delivery.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'notebook':report['notebook'],'code_cells':report['code_cells_parsed'],'training_executed':False}))


if __name__=='__main__':main()
