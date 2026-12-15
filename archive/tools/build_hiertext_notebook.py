"""Build a self-contained CPU Kaggle data-preparation notebook, without executing cells."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    config = json.loads((ROOT / "training/text_sr/dataset_config.json").read_text("utf-8"))
    sources = {name: (ROOT / "tools" / name).read_text("utf-8")
               for name in ("download_hiertext.py", "prepare_hiertext.py")}
    license_path = ROOT / "data/text_sr/hiertext_x4_v1/metadata/LICENSE"
    license_text = license_path.read_text("utf-8") if license_path.exists() else "CC-BY-SA-4.0: https://creativecommons.org/licenses/by-sa/4.0/\n"
    cells = []
    def md(text):
        cells.append({"cell_type":"markdown", "metadata":{}, "source":text.strip().splitlines(keepends=True)})
    def code(text):
        ast.parse(text)
        cells.append({"cell_type":"code", "metadata":{}, "execution_count":None, "outputs":[], "source":text.strip().splitlines(keepends=True)})
    md("""# Chuẩn bị HierText Latin ×4 trên Kaggle

Chỉ tải/lọc/crop và tạo cặp dữ liệu. **Không train model, không cần GPU.**

Chọn **Accelerator: None/CPU**, bật **Internet**, rồi **Save Version → Save & Run All**.
Nếu đã gắn một Input chứa đủ3archive gốc và3annotation, notebook sẽ dùng Input đó.
Nếu chưa có, notebook tự tải từ nguồn chính thức vào scratch `/tmp`, không tải về máy cá nhân.
Hiện chưa xác minh được một bản mirrorKaggle đầy đủ để mặc định tin dùng.

Đầu ra: `/kaggle/working/hiertext_sr_x4/`, gồmHR128×128, LR32×32 ở hai biến thể,
manifest theo split, preview và JSONtổng kết. Crop giữ raster gốc, không phóng ảnh nhỏ làmHR.
Split theoảnhnguồn được giữ nguyên; nhãnLatin/chữin/đọcđược kết hợp lọc kíchthước/độ nét heuristic.
Các ngưỡng là recipe thử ban đầu, chưa có bằng chứng giúp model tốt hơn.
""")
    code("""from pathlib import Path
import json

assert Path('/kaggle/working').is_dir(), 'Notebook dành cho Kaggle; không tự tải/train local.'
INPUT_SOURCE = None  # None: tự tìm bộ archive+annotation ở /kaggle/input; không có thì tải chính thức.
ONLY_ATTACHED_INPUT = False  # True: không tải qua Internet, yêu cầu Input đã đủ file.
OUTPUT = Path('/kaggle/working/hiertext_sr_x4')
SCRATCH = Path('/tmp/hiertext_sr_sources')  # Rawimages/archive không nằm trong notebook Output.
RUN_PREPARATION = True  # Đây là chuẩn bịdata, không phải training.
CONFIG = """ + repr(config) + "\n")
    md("""## Code nguồn được đóng kèm

Notebook tự chứa downloader và processor; không cần upload thêm script hoặc cài repoOCR cũ.
Chỉ cần NumPy/Pillow có sẵn trong môi trường Kaggle. Không cài/đổi Torch hoặcCUDA.
Nguồnannotation được pincommit; SHA256 cả nguồn và mã xử lý ghi trong Output.
""")
    code("""import sys
import importlib.util

for module in ('numpy', 'PIL'):
    assert importlib.util.find_spec(module), f'Thiếu {module}; kiểm môi trường Kaggle.'
TOOLS = Path('/kaggle/working/hiertext_sr_tools')
TOOLS.mkdir(parents=True, exist_ok=True)
SOURCES = """ + repr(sources) + "\n" + """for filename, contents in SOURCES.items():
    (TOOLS / filename).write_text(contents, encoding='utf-8')
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
for module in ('prepare_hiertext', 'download_hiertext'):
    sys.modules.pop(module, None)  # Rerun setup with the embedded source version, not an older import.
OUTPUT.mkdir(parents=True, exist_ok=True)
(OUTPUT / 'metadata').mkdir(exist_ok=True)
(OUTPUT / 'metadata/LICENSE.HierText.txt').write_text(""" + repr(license_text) + """, encoding='utf-8')
(OUTPUT / 'metadata/source_code_sha256.json').write_text(json.dumps({
    name: __import__('hashlib').sha256(text.encode()).hexdigest() for name,text in SOURCES.items()
}, indent=2), encoding='utf-8')
""")
    md("""## Chạy tự động — chỉ in tổng kết cuối

Log chi tiết nằm trong `preparation.log`, trạng thái ở `metadata/status.json`.
Mỗiảnh cóstate vàhash file; chạy lại trong cùng phiên sẽ tái dùng các crop hợp lệ.
Nếu đổirecipe/code/nguồn, dùng thư mụcOUTPUT mới để không trộn hai cấu hình.
Nếu đổi phiênKaggle, cần gắnOutput cũ làmInput hoặc chạychuẩnbị lại; `/tmp` không bền vững.
""")
    code("""from contextlib import redirect_stdout, redirect_stderr
from time import perf_counter
import traceback
from prepare_hiertext import prepare

SUMMARY = None
if RUN_PREPARATION:
    started = perf_counter()
    failure = None
    with (OUTPUT / 'preparation.log').open('a', encoding='utf-8') as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                source = Path(INPUT_SOURCE) if INPUT_SOURCE else Path('/kaggle/input')
                SUMMARY = prepare(CONFIG, OUTPUT, SCRATCH, source, ONLY_ATTACHED_INPUT)
            except Exception as error:
                traceback.print_exc()
                failure = str(error)
    if failure:
        print(json.dumps({'status':'failed', 'error':failure, 'log':str(OUTPUT/'preparation.log')}, ensure_ascii=False))
        raise RuntimeError('Chuẩn bị dữ liệu chưa hoàn tất; xem preparation.log, giữ Output để resume.')
    print(json.dumps({'status':SUMMARY['status'],
        'pairs':{split:record['pairs'] for split,record in SUMMARY['splits'].items()},
        'total_pairs':SUMMARY['total_pairs'], 'elapsed_minutes':round((perf_counter()-started)/60,2),
        'output':str(OUTPUT), 'full_source_splits':SUMMARY['full_official_source_split'],
        'training_started':False}, ensure_ascii=False))
""")
    md("""## Dùng Output để fine-tune sau này

1. Xác nhận tổng kết `complete`; xem `preview/contact_sheet.png` và `metadata/preparation_summary.json`.
2. Giữ phiênbản notebook đã chạy thành công bằng **Save & Run All**.
3. Trong notebookfine-tune, **Add Input → Notebook Output**, chọn Output phiênnày.
4. Readerfine-tune dùng `manifests/train.jsonl`; chọn best bằngvalidation, đểtest đánhgiácuối.

Manifest cófocus_text vàbbox của **một từ mục tiêu**, không phải transcripttoàncrop cóngữcảnh.
Chọn tỷlệLRBicubic/LRdegraded và tỷlệ trộnDIV2K trong recipefine-tune riêng; chưa chốt trong notebooknày.
Notebooknày không tạoG/D, không cập nhậtbest145k và không tự chạytraining.

Nguồn: https://github.com/google-research-datasets/hiertext
Giữattribution vàCC-BY-SA-4.0 theo nguồn chính thức; licenseđi kèmOutput.
""")
    notebook = {"cells":cells, "metadata":{"kernelspec":{"display_name":"Python 3", "language":"python", "name":"python3"},
                "language_info":{"name":"python"}}, "nbformat":4, "nbformat_minor":5}
    for index, cell in enumerate(cells):
        cell['id'] = f'hiertext-{index:02d}'
    path = ROOT / "training/text_sr/prepare_hiertext_kaggle.ipynb"
    path.write_bytes((json.dumps(notebook, ensure_ascii=False, indent=1)+'\n').encode('utf-8'))
    manifest = {"notebook":path.relative_to(ROOT).as_posix(), "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_sha256":{name:hashlib.sha256(text.encode()).hexdigest() for name,text in sources.items()},
        "code_cells":sum(c['cell_type']=='code' for c in cells), "cell_execution_performed":False,
        "scope":"KaggleCPU data preparation only; no local bulk image download or model training"}
    (path.parent / "notebook_manifest.json").write_bytes((json.dumps(manifest,indent=2)+'\n').encode('utf-8'))
    print(json.dumps(manifest))


if __name__ == '__main__':
    main()
