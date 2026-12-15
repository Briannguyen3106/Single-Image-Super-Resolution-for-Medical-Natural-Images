"""Build continuation delivery; parse notebook cells without executing them."""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]


def main():
    names = ['face_data.py', 'face_models.py', 'face_evaluation.py', 'face_workflow.py',
             'model_arch.py', 'fan68_arch.py', 'fan98_arch.py',
             'LICENSE.BasicSR.txt', 'LICENSE.FAN.txt', 'LICENSE.FaceXLib.txt']
    sources = {n: (BASE / n).read_text('utf-8') for n in names}
    sources.update({n: (HERE / n).read_text('utf-8') for n in ['continuation.py', 'policy.py']})
    for n, s in sources.items():
        if n.endswith('.py'): ast.parse(s, filename=n)
    config = json.loads((BASE / 'config.json').read_text('utf-8'))
    config.update(phase='continue_face20k_to50k_v1', total_updates=50000, schedule_start=20000,
                  lr=1e-6, minimum_lr=5e-7, selection='normalized_weighted_70_20_10_v1',
                  selection_weights={'face_nme': .7, 'face_LPIPS': .2, 'natural_LPIPS': .1},
                  parent_run_id='fb0a02ab3aa6650fac5fd67c',
                  parent_checkpoint_sha256='dbff79d8613381ecc0db0f667f8c0581594ebc044203893366a91638d2c61657')
    cells = []

    def md(s): cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.splitlines(keepends=True)})
    def code(s):
        ast.parse(s)
        cells.append({'cell_type': 'code', 'metadata': {}, 'source': s.splitlines(keepends=True),
                      'execution_count': None, 'outputs': []})

    md('''# Học tiếp mặt từ20k lên50k — Kaggle T4

Học thêm tối đa30.000update từ **last20k**, giữ G/Adam/GradScaler/RNG/cursor. Không khởi tạo lại từ G145k.
Giữ loss, dữ liệu và kiến trúc; LR cosine mới1e-6→5e-7 cho riêng giai đoạn20k→50k.

## 1. Giữ ba Input cũ và gắn Output20k

1. FFHQ128 `greatgamedota/ffhq-face-data-set`, đủ70.000ảnh.
2. DIV2K train HR/LR Bicubic×4, đủ800cặp như lượt trước.
3. Dataset chứa **face_sr_inputs.zip** cũ (~796MB); không cần tải lại asset.
4. Output lượt đã chạy chứa **face_sr_fb0a02ab3aa6650fac5fd67c_u0020000.zip** hoặc run folder có last.pt tương ứng.

Chọn **GPU T4**; dùng một GPU cuda:0 kể cả T4×2. Không cần pip install/Internet. Source đã đóng trong notebook.
Lần đầu giữ RESUME_FROM=None. Nếu Output20k chưa có trên Kaggle, upload ZIP20k thành dataset riêng rồi Add Input.
''')
    code('''from pathlib import Path
import json
assert Path('/kaggle/working').is_dir(), 'Chỉ chạy notebook này trên Kaggle.'
ACTION = 'train'
PARENT_FROM = 'auto'  # Chỉ dùng để khởi tạo giai đoạn mới từ đúng last20k.
RESUME_FROM = None   # Phiên đầu. Phiên sau gắn Output50k đang dở, đổi thành 'auto'.
SESSION_HOURS = 9.0
INPUT_PATHS = {}     # Giữ nguyên nếu tự tìm thấy FFHQ/DIV2K/assets.
''')
    md('''## 2. Cấu hình cố định

- Thêm30kupdate:20k→50k, không phải20k→30k. Không thay CONFIG khi nối phiên.
- Loss giữ nguyên: L1 +0.01VGG +0.05heatmap;12mặt và4patch tự nhiên/update; microbatch2, AMP cho G.
- Giữ G145k cố định làm teacher cho patch tự nhiên; FAN68 làm loss, FAN98 độc lập chấm cấu trúc.
- Dữ liệu/cursor được nối đúng; không lặp lại từ attempt0.
- Tối đa9giờ/phiên gồm chuẩn bị, chấm và xuất.30k thêm có thể cần nhiều phiên T4.
- Lưu last đầy đủ mỗi250update; sau mỗi validation lưu cả inference checkpoint để không mất các mốc tốt.
''')
    code('CONFIG = ' + repr(config) + '\n' + '''CONTROLS = {'action':ACTION,'parent_from':PARENT_FROM,'resume_from':RESUME_FROM,
            'session_hours':SESSION_HOURS,'input_paths':INPUT_PATHS}
assert ACTION in ('train','prepare','evaluate_final')
assert .25 <= SESSION_HOURS <= 10
print(json.dumps({'from_step':20000,'target_step':50000,'additional_updates':30000,
                  'resume_from':RESUME_FROM,'training_started':False},ensure_ascii=False))
''')
    md('''## 3. Kiểm input và nạp code

Kiểm SHA256 đúng last20k; phục hồi Adam/AMP/RNG, đối chiếu identity toàn bộ dữ liệu với lượt trước.
Tính lại G145k và G20k trên validation để khởi tạo best của giai đoạn này. Không dùng test để chọn hệ số.
Giữ checkpoint20k làm phương án quay lại. Bản20k trên web không bị thay tự động.
''')
    code('''import sys
import importlib.util
for name in ('torch','torchvision','numpy','PIL','skimage','scipy','tqdm'):
    assert importlib.util.find_spec(name), f'Thiếu {name}; kiểm môi trường Kaggle.'
TOOLS = Path('/kaggle/working/face_sr_continue_tools')
TOOLS.mkdir(parents=True,exist_ok=True)
SOURCES = ''' + repr(sources) + '\n' + '''for name,text in SOURCES.items():
    (TOOLS/name).write_text(text,encoding='utf-8')
if str(TOOLS) in sys.path:sys.path.remove(str(TOOLS))
sys.path.insert(0,str(TOOLS))
for name in ('face_data','face_models','face_evaluation','face_workflow','model_arch','fan68_arch','fan98_arch','policy','continuation'):
    sys.modules.pop(name,None)
''')
    md('''## 4. Chọn best và đánh giá

Validation:5.000mặt +50ảnh DIV2K đầy đủ, tại20k/25k/30k/35k/40k/45k/50k.
Điểm thấp hơn tốt hơn:

`0.70 × NME/NME_G145k +0.20 × LPIPS_mặt/LPIPS_mặt_G145k +0.10 × LPIPS_tự_nhiên/LPIPS_tự_nhiên_G145k`.

Đây là tiêu chí ưu tiên của project, không phải công thức chuẩn của paper và không phải hệ số loss training.
Vẫn kiểm mắt/mũi/miệng, từng sizeLR và tỷ lệ thất bại không tệ hơn G145k. LPIPS không còn là điều kiện phủ quyết tuyệt đối.
G20k được xét trước khi học; nếu không có bản sau tốt hơn, best có thể giữ20k. Mốc0 nghĩa là G145k.

Chỉ khi đủ50k mới báo cáo cuối trên5.000mặt test +100DIV2K, so G145k/G20k/best mới.
Landmark HR là điểm tự động; không tuyên bố bảo đảm danh tính hoặc giữ mọi biểu cảm.
''')
    code('''from continuation import execute
RESULT = execute(CONFIG,CONTROLS,SOURCES)
print(json.dumps(RESULT,ensure_ascii=False,indent=2))
''')
    md('''## 5. Tải kết quả và nối phiên

Output ở `/kaggle/working/face_sr_continue/`. Tải **face_sr_<run_id_mới>_uXXXXXXX.zip** và **final_summary.json**.

- `paused`: Save Version giữ Output, gắn đúng Output mới nhất vào phiên sau cùng ba Input dữ liệu/asset, đổi RESUME_FROM='auto'. Không cần giữ Output20k riêng nếu đã có checkpoint giai đoạn mới.
- `complete`: đạt50k và đánh giá cuối xong. Gửi ZIP mới để kiểm kết quả; không mặc định last50k tốt nhất.
- `error/setup_error`: gửi error.txt/setup_error.txt và summary. Không bỏ kiểm hash/config để chạy tiếp.

Khi cell đang chạy, tiến độ ở progress.json và log trong session.log; cell chỉ in tổng kết cuối.
Các checkpoint inference từng mốc ở checkpoints/, best.pt là mốc được chọn; last.pt dùng nối train.
''')
    for i,c in enumerate(cells): c['id'] = f'face-continue-{i:02d}'
    nb = {'nbformat':4,'nbformat_minor':5,'metadata':{
        'kernelspec':{'name':'python3','display_name':'Python3','language':'python'},
        'language_info':{'name':'python'},'kaggle':{'accelerator':'gpu','isInternetEnabled':False}},'cells':cells}
    path = HERE / 'srgan_face_continue_20k_to50k_kaggle.ipynb'
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n','utf-8')
    (HERE/'config.json').write_text(json.dumps(config,indent=2)+'\n','utf-8')
    report = {'notebook':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
              'source_hashes':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
              'code_cells_parsed':sum(c['cell_type']=='code' for c in cells),
              'notebook_executed':False,'pretrained_forward_executed':False,'training_executed':False}
    (HERE/'delivery.json').write_text(json.dumps(report,indent=2)+'\n','utf-8')
    print(json.dumps(report | {'source_hashes':'saved in delivery.json'}))


if __name__ == '__main__': main()
