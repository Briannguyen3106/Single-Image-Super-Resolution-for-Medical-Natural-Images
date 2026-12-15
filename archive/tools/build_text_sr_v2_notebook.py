"""Build a complete, offline, source-backed full-validation/GAN+OCR notebook. Never execute its cells."""
import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "training/text_sr_v2"


def encode(value):
    return (json.dumps(value,ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode()


def main():
    manifest=json.loads((OUT/"asset_manifest.json").read_text("utf-8"))
    cfg={"kind":"srgan_frozen_ocr_v2","seed":20261211,"scale":4,"features":64,"blocks":16,
         "precision":"AMP_FP16_FP32_losses","batch_size":16,"text_per_batch":12,"total_updates":20000,
         "lr_g":1e-5,"lr_d":1e-5,"min_lr":1e-6,"pixel_weight":.01,"perceptual_weight":1.,"gan_weight":.005,
         "ocr_weight":.01,"save_every":250,"validate_every":5000,"validation_batch_size":16,
         "G_initialization":"SRGAN145k","D_initialization":"D400k weights only; new optimizers",
         "validation":"all5429HierTextx2LR +50DIV2Kfull, fixed source split, no final test selection",
         "best":"lowerOCR_CER with no mean LPIPS degradation on natural images or either text variant",
         "ocr_coefficient_status":"Engineering adaptation of TextSR-style frozen recognition guidance; not an author-released recipe for this backbone."}
    accepted=json.loads((ROOT/"training/text_sr/accepted_input.json").read_text("utf-8"))
    accepted["g_sha256"]=manifest["source_checkpoint_sha256"]
    with ZipFile(ROOT/"deliverables/kaggle/lesson24_div2k_bicubic_x4_fresh_input.zip") as z:
        inventory=json.loads(z.read("input_manifest.json"))["inventory"]
    assets={"accepted":accepted,"exclusions":json.loads((ROOT/"training/text_sr/training_exclusions.json").read_text("utf-8")),
            "split_bytes":(ROOT/"data/splits/div2k_750_50_seed42.json").read_bytes(),"div_inventory":inventory,
            "div_catalog":"09c150946576608221c5f6fc970edbb576bec298e15abb3d8641cb05430aa12e",
            "asset_files":manifest["files"],"asset_identity":hashlib.sha256(encode(manifest["files"])).hexdigest(),
            "baseline_reference":manifest["G145k_validation_reference"],
            "ocr_training_characters":manifest["ocr_teacher"]["characters"],"ocr_evaluation_characters":manifest["ocr"]["characters"]}
    sources={"text_sr_data.py":(ROOT/"training/text_sr/finetune_runtime.py").read_text("utf-8"),
             "text_sr_model.py":(ROOT/"local_sr/model_arch.py").read_text("utf-8"),
             "text_sr_components.py":(OUT/"components.py").read_text("utf-8"),
             "text_sr_full_validation.py":(OUT/"full_validation.py").read_text("utf-8"),
             "text_sr_workflow.py":(OUT/"workflow.py").read_text("utf-8"),
             "discriminator_arch.py":(OUT/"discriminator_arch.py").read_text("utf-8"),
             "easyocr_recognizer.py":(OUT/"easyocr_recognizer.py").read_text("utf-8"),
             "LICENSE.BasicSR.txt":(ROOT/"local_sr/LICENSE.BasicSR.txt").read_text("utf-8"),
             "LICENSE.EasyOCR.txt":(OUT/"LICENSE.EasyOCR.txt").read_text("utf-8")}
    for name,source in sources.items():
        if name.endswith(".py"):ast.parse(source,filename=name)
    cells=[]

    def md(text):cells.append({"cell_type":"markdown","metadata":{},"source":text.splitlines(keepends=True)})
    def code(text):
        ast.parse(text)
        cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":text.splitlines(keepends=True)})

    md("""# SRGAN + frozen OCR: giữ texture, giám sát nội dung chữ, validation đầy đủ

Notebook thay cho cách chọn model chỉ dựa vào L1/PSNR trên crop ở lượt trước.
**Mặc định chỉ đánh giá đầy đủ SRGAN best145k**, không bắt đầu một lượt train khác.
Bản fine-tune20k đã được loại khỏi phương án sử dụng theo quyết định của người dùng; gói mới không chứa bản đó.

- `validate_existing`: đánh giá G145k trên toàn validation bằng PSNR/SSIM/LPIPS và OCR để có mốc so sánh.
- `finetune`: một lượt G+D mới, khởi tạo G145k/D400k, giữ VGG/GAN, thêm frozen-CTC trên đúng vùng chữ.

Nguồn kỹ thuật: [BasicSR MSRGAN](https://github.com/XPixelGroup/BasicSR/blob/master/options/train/SRResNet_SRGAN/train_MSRGAN_x4.yml),
[TextSR §3–4](https://arxiv.org/pdf/1909.07113),
[EasyOCR Latin-g2](https://github.com/JaidedAI/EasyOCR/blob/master/easyocr/config.py).
Đây là adaptation cho backbone/data của project, không nhận là tái lập nguyên paper TextSR hoặc đảm bảo sẽ tăng chất lượng.
""")
    md("""## 1. Input và chế độ chạy

Gắn **ba Input**: Output HierText đã chuẩn bị; DIV2K đang dùng; **gói mới `text_sr_v2_inputs.zip`**.
Gói mới thay InputG145k6,1MB trong notebook này; chứa đủ checkpoint/weights offline, không có ảnh nguồn.
Giữ GPU T4; không cài lại Torch/CUDA hoặc tải thêm model qua Internet.

Lần đầu giữ `ACTION='validate_existing'`. Đây là đánh giá checkpoint đã có, không cập nhật weights.
Chỉ đặt `ACTION='finetune'` khi quyết định chạy lượt sửa theo objective GAN+OCR.
Nếu nối lượt v2, gắn đúng Outputv2, đặt `RESUME=True`; không dùng last của lượt fidelity20k làm resumev2.
""")
    code("""from pathlib import Path
import json
assert Path('/kaggle/working').is_dir(), 'Notebook dành choKaggle; không chạy SR/training local.'
ACTION = 'validate_existing'  # 'finetune' mới cập nhật G/D. Mặc định chỉ đánh giá baseline G145k.
RESUME = False
RESUME_SOURCE = None
INPUT_PATHS = {}
CONFIG = """+repr(cfg)+"\n"+"""CONTROLS = {'action':ACTION,'resume':RESUME,'resume_source':RESUME_SOURCE,'input_paths':INPUT_PATHS,
            'output_root':'/kaggle/working/text_sr_v2','session_hours':3.0}
""")
    md("""## 2. Code và nguồn trọng số được đóng kèm

G145k giữ nguyên checkpoint gốc; bản fine-tune20k đã bị loại khỏi gói này. D khởi tạo từ weights400k của project,
**không giả định D400k là D145k hoặc resume GAN cùng mốc**; hai Adam bắt đầu mới khi fine-tune.
VGG19 conv5_4 lấy trước ReLU, RGB[0,1] và ImageNet mean/std giống baseline MSRGAN.

Loss OCR dùng English-g2, đánh giá dùng Latin-g2 khác weights và có alphabet rộng hơn. Cả hai là weights chính thức đã kiểm MD5/SHA256.
OCR ởeval và đóng băng weights; nhánh SR vẫn giữ gradient. NativeLSTM dùng cho backward ởeval;
không gọi `Reader.readtext`/PIL trong training vì các API đó tách gradient.
Chỉ crop đúng `focus_bbox_hr_xyxy`, resize giữ tỷ lệ +pad, dùng đúng `focus_text` của từ đó.
Chiều cao OCR là64 theo config EasyOCR, không lấy nhầm mặc định32 của AlignCollate.
Nhãn ngoài alphabet không bị sửa/xóa dấu âm thầm: loại khỏi loss/chỉ số OCR và báo coverage, vẫn chấm PSNR/SSIM/LPIPS.
LPIPS dùng code/calibration0.1.4 chính thức và AlexNet trunk gốc; không tải classifier244MB không dùng.
""")
    code("""import sys
from importlib.util import find_spec
for package in ('torch','torchvision','numpy','PIL','skimage','scipy','tqdm'):
    assert find_spec(package), f'Thiếu {package}; giữ môi trườngKaggle stock, không tự đổiTorch/CUDA.'
TOOLS = Path('/kaggle/working/text_sr_v2_tools')
TOOLS.mkdir(parents=True,exist_ok=True)
SOURCES = """+repr(sources)+"\n"+"""for name,content in SOURCES.items():
    (TOOLS/name).write_text(content,encoding='utf-8')
if str(TOOLS) not in sys.path:
    sys.path.insert(0,str(TOOLS))
for module in list(sys.modules):
    if module in ('text_sr_data','text_sr_model','text_sr_components','text_sr_full_validation','text_sr_workflow','discriminator_arch','easyocr_recognizer'):
        del sys.modules[module]
ASSETS = """+repr(assets)+"\n")
    md("""## 3. Validation thực sự chấm những gì?

| Phần | Số lượng mỗi checkpoint | Kiểu đánh giá |
| --- | ---: | --- |
| HierText Bicubic |5.429 |Toàn bộ crop128×128, không lấy subset512 |
| HierText degraded |5.429 |Cùng5.429crop, LRvariant khác |
| DIV2K internal validation |50 |Ảnh nguyên kích thước, không chỉ centerpatch128 |
| Tổng trường hợp |10.908 |Đủ mới được xếp hạng checkpoint |

PSNR/SSIM dùng RGBfloat clamp[0,1], không lượng tử8bit; SSIMGaussian giống protocol project.
LPIPS-Alex0.1 chấm đủ vùng ảnh; nếu thiếuVRAM thì metric chuyểnCPU, không resizeảnh để đổi bài toán.
Full-imageG chạy tile192/halo48, ghép toàn ảnhCPU. Không dùng resize thay cho inference.
OCR greedy trên focusword: CERcase-sensitive, casefoldCER, wordaccuracy và HR-recognizerCER làm mốc chất lượng OCR.
Coverage OCR được báo riêng; recognizer đánh giá khác weights với recognizer cung cấp loss, cùng họ CRNN; không khẳng định độc lập về dữ liệu pretrain hoặc rằng font luôn đúng.
Trước khi học, baselineG145k phải tái hiện sốđo PSNR/SSIM/LPIPS50ảnhfull đã có của project; sai protocol/data thì dừng.

Mỗi trường hợp có dòngCSV và preview trong galleryHTML phân trang. PreviewJPEG phục vụ xem,
**không dùng JPEG để tính metric**. Lưu chunk và sốđãchấm/tổngsố vào `progress.json` để chạy tiếp khi ngắt.
TestHierText và100ảnhofficialDIV2K không dùng để chọn checkpoint trong notebook này.
""")
    md("""## 4. Nếu fine-tune: objective và điều kiện chấp nhận

Giữ `.01L1 +1VGG +.005GAN` của MSRGAN, bổ sung `.01CTC` trên các crop chữ hợp lệ.
Hệ số CTC là lựa chọn adaptation của project; TextSR không cung cấp recipe đã kiểm chứng cho backbone/HierText của ta.
Không tăng L1 lên1 hoặc loại VGG/GAN như lượt fidelity trước.
AdamG/D1e-5→1e-6, batch16(12text/4natural), AMP choG/D, loss/VGG/OCRFP32; tối đa20kupdate.
G vàD đều phải qua kiểm gradient mới step; nếu overflow bỏ cảcặp, giữ cursor/GradScaler và phục hồiBN củaD.
Validationđầyđủ tại0/5k/10k/15k/20k; lưulast mỗi250update và trước/sauvalidation.

Chỉ nhận bản nâng cấp khi **CER chữ thấp hơn**, meanLPIPS của50ảnh tự nhiên **không tăng**,
LPIPS ở cảhai nhóm chữ không tăng và coverage giữ nguyên. Không còn guardL1+5% khiến bảnmờ được nhận.
Nếu không có bản đủ điều kiện, best vẫn0; không tự thay web hoặc gọi train xong là chất lượng tốt hơn.
""")
    code("""from text_sr_workflow import execute
RESULT = execute(CONFIG,CONTROLS,ASSETS)
print(json.dumps(RESULT,ensure_ascii=False))
""")
    md("""## 5. Output và bàn giao

Tải ZIP `text_sr_v2_<run_id>_uXXXXXXX.zip` và gửi lại để đọc số liệu/coverage/gallery.
Mặc định `validate_existing` không training, sốu trong tên là0; xem `final_summary.json` để phân biệt action.
Trong thưmục từng model có `summary.json`, `per_case.csv`, `complete.json`, `gallery_index.html` và tất cảpreview.
Chỉ số từ validation một phần không được dùng để xếp hạng.
Nếu ngắt giữa chừng, lưu và gắnOutput đầy đủ cho phiênsau; giữ nguyêncode/config/weights đểreusedchunk.
Phiên mới vẫn cần baInput đã nêu. Không tải lại dữ liệu nguồn.

Lượt fine-tunev2 có`last.pt` chứaG/D/AdamG/AdamD/GradScaler/RNG/cursor/pending; `best.pt` chỉ làG đểinference.
Không dùngbestthaylast. Không sửa hoặc xoá checkpointG145k/fidelity20k đã có.
""")
    for index,cell in enumerate(cells):cell["id"]=f"text-v2-{index:02d}"
    nb={"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python3","language":"python","name":"python3"},"language_info":{"name":"python"}},"cells":cells}
    target=OUT/"srgan_text_v2_kaggle.ipynb"
    target.write_bytes(encode(nb));(OUT/"config.json").write_bytes(encode(cfg))
    report={"notebook":target.relative_to(ROOT).as_posix(),"sha256":hashlib.sha256(target.read_bytes()).hexdigest(),
            "sources":{name:hashlib.sha256(source.encode()).hexdigest() for name,source in sources.items()},
            "asset_identity":assets["asset_identity"],"default_action":"validate_existing","code_cells_parsed":sum(c["cell_type"]=="code" for c in cells),
            "notebook_cells_executed":False,"SR_inference_executed":False,"training_executed":False}
    (OUT/"delivery.json").write_bytes(encode(report))
    print(json.dumps({"notebook":report["notebook"],"sha256":report["sha256"],"code_cells_parsed":report["code_cells_parsed"],
                      "default_action":report["default_action"],"training_executed":False}))


if __name__=="__main__":main()
