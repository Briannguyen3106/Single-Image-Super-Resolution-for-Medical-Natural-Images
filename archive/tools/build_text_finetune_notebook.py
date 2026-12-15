"""Build the fixed-recipe Kaggle notebook and package existing G145k. No model run."""
import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training/text_sr"
G_PATH = ROOT / "outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261123T030650Z_u0169957/payload/best.pt"
G_SHA = "3f3902404cb7a3667b046097901f7de8de1d371f877a7cc67f5151e971229d33"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def main():
    cfg = {
        "kind": "text_sr_fidelity_finetune_v1", "scale": 4, "features": 64, "blocks": 16,
        "reference_commit": "b638e0e09efa150293423adab6f47a335fb8cd1a",
        "pretrain_sha256": G_SHA, "seed": 20261211, "precision": "AMP_FP16_FP32_loss", "ema": False,
        "total_updates": 20000, "batch_size": 32, "text_per_batch": 24,
        "hr_patch": 128, "lr_patch": 32, "text_bicubic_probability": 0.5,
        "learning_rate": 1e-5, "minimum_lr": 1e-6, "edge_weight": 0.1,
        "gradient_clip": 1.0, "save_every": 250, "validate_every": 1000,
        "validation_text_pairs": 512, "natural_guard_ratio": 1.05,
        "objective": "mean RGB L1 +0.1*mean(horizontal_signed_gradient_L1,vertical_signed_gradient_L1)",
        "best_metric": "min_validation_text_objective_with_natural_patch_guard",
        "discriminator": False, "vgg_loss": False,
    }
    sources = {
        "text_sr_runtime.py": (TRAINING / "finetune_runtime.py").read_text(encoding="utf-8"),
        "text_sr_model.py": (ROOT / "local_sr/model_arch.py").read_text(encoding="utf-8"),
        "LICENSE.BasicSR.txt": (ROOT / "local_sr/LICENSE.BasicSR.txt").read_text(encoding="utf-8"),
    }
    for name, source in sources.items():
        if name.endswith(".py"):
            ast.parse(source, filename=name)
    accepted = json.loads((TRAINING / "accepted_input.json").read_text(encoding="utf-8"))
    accepted["g_sha256"] = G_SHA
    exclusions = json.loads((TRAINING / "training_exclusions.json").read_text(encoding="utf-8"))
    split_bytes = (ROOT / "data/splits/div2k_750_50_seed42.json").read_bytes()
    assert sha(split_bytes) == "6b143c06fd5d383aa2c2288753a68fb06c7569ad3a40474ab6c36ee87c908b48"
    with ZipFile(ROOT / "deliverables/kaggle/lesson24_div2k_bicubic_x4_fresh_input.zip") as z:
        div_inventory = json.loads(z.read("input_manifest.json"))["inventory"]
    assert len(div_inventory) == 1600
    assets = {"accepted": accepted, "exclusions": exclusions, "split_bytes": split_bytes,
              "div_inventory": div_inventory,
              "div_catalog": "09c150946576608221c5f6fc970edbb576bec298e15abb3d8641cb05430aa12e"}
    cells = []

    def md(source):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)})

    def code(source):
        ast.parse(source)
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": source.splitlines(keepends=True)})

    md("""# Fine-tune chữ ×4 từ SRGAN145k — một cấu hình cố định

Tiếp tục học **G145k hiện có** bằng L1 + gradient loss; giữ kiến trúc và đầu ra×4.
Không dùng D/VGG trong lượt thích nghi này. Có thể giảm texture sắc gắt để ưu tiên bámHR.
Không train lạiSRResNet và không tự thay model web.

Gắn baInput: OutputHierText đã chạy; bộDIV2K Input24; gói `text_sr_srgan145k_input.zip` mới.
Chọn **GPU T4**; code dùng `cuda:0`, không đòi hỏiGPUthứhai. Không cần tải model quaInternet hoặc càiTorch mới.
Chỉ số validation trong notebook là **crop cố định**, không thay thế PSNR/SSIM/LPIPS full-image của báo cáo project.
""")
    md("""## 1. Cấu hình phiên

Phiên đầu giữ `RESUME_FROM=None`. `RUN_FINETUNE=True` có nghĩa khi chạy cellcuối sẽ bắt đầu fine-tune.
Nếu hết giờ trước20k, lưuOutput và gắnOutput đó vào phiên tiếp theo, đổi `RESUME_FROM='auto'`.
Không đổiCONFIG khi nối phiên. Giới hạn3giờ/phiên chừa thời gian lưu/xuất; đây là ngân sách, không phải tốc độ đã đo.
""")
    code("""from pathlib import Path
import json

assert Path('/kaggle/working').is_dir(), 'Import notebook vàoKaggle; không chạy training local.'
RESUME_FROM = None  # Phiên tiếp theo: 'auto'. Gắn đúng một Outputfine-tune mới nhất.
RUN_FINETUNE = True
INPUT_PATHS = {}  # Chỉ cần đặt khi có nhiều nguồn: {'hiertext':'/kaggle/input/.../_output_.zip'}
CONTROLS = {'output_root':'/kaggle/working/text_sr_finetune', 'session_hours':3.0, 'workers':2}
CONFIG = """ + repr(cfg) + "\n")
    md("""## 2. Code tự chứa và dữ liệu đã xác minh

Notebook tự tìm marker của HierText/G145k, hỗ trợ thư mục đã giải nén hoặcZIP còn nguyên.
DIV2K cũng nhận trực tiếp dataset `div2k-bicubic-x4-training`, kể cả HR/HR và LR_X4/LR/X4 lồngnhiềucấp.
Danhmục hash1600ảnh và split750/50 được đóngkèm; mỗiảnh được kiểmhash khi đọc lầnđầu, không cần manifest riêng trongInput.
Đọc trực tiếp ảnhtext trongZIP; tự bỏ3sampletrain/2samplevalidation trùngHR với tậpgiữlại.
DIV2K giữsplit750/50. Cacheuint8 tạm ở `/tmp`, không đóng kèm Output.
Mỗi batch24text/8natural; textchọnngẫunhiên50/50Bicubic/degraded, không lậtgương/xoaychữ.
Không đọc tập test trongtraining/validation và không tải lạiHierText.

Nguồn kiến trúc: BasicSR commitb638e0e, Apache-2.0 (license đóngkèm).
Lossbiên lấy nguyên lý đối chiếu gradientSR–HR từTSRN/ECCV2020; các hệsố/lịch/tỷlệ ở đây là lựa chọnengineering của project.
""")
    code("""import sys
from importlib.util import find_spec

for package in ('torch','numpy','PIL'):
    assert find_spec(package), f'Thiếu {package}; kiểm môi trườngKaggle, không tự thayTorch/CUDA.'
TOOLS = Path('/kaggle/working/text_sr_tools')
TOOLS.mkdir(parents=True, exist_ok=True)
SOURCES = """ + repr(sources) + "\n" + """for name, contents in SOURCES.items():
    (TOOLS/name).write_text(contents, encoding='utf-8')
if str(TOOLS) not in sys.path:
    sys.path.insert(0,str(TOOLS))
for module in ('text_sr_runtime','text_sr_model'):
    sys.modules.pop(module,None)
ASSETS = """ + repr(assets) + "\n")
    md("""## 3. Chạy — chỉ in tổng kết cuối

Tối đa20.000update; Adam1e-5→1e-6cosine, AMPFP16, batch32, L1 +0,1gradient.
Weights/optimizer/loss giữFP32; chỉ forwardG dùngautocastFP16 để tận dụngTensorCoresT4.
Gradient đượcunscale trướcclip; batchoverflow bịbỏqua không đếm làupdate, cursor/GradScaler được lưu đểresume.
Validation vẫnFP32. cuDNNbenchmark bật cho kíchthướccốđịnh; không hứa bit-exact giữa hai phiên/thiếtbị.
Validation tại0 và mỗi1.000update:512cặptext cố định (mỗiảnhnguồn tốiđa1crop), chạy cả haiLRvariant,
và50centerpatchDIV2K128×128. Readertrain lấy cropngẫunhiên; valcrop luôn cố định.

Chọnbest theo trungbình objective của haiLRtext, chỉ chấp nhận khi objectivepatchDIV2K không tăng quá5% so vớiG145k.
Mốc0 là ứngviên; nếu không có bản cải thiện đủ điều kiện thìbest vẫn0. Đây là guard địnhtrước, không bảođảm mọi ảnh tự nhiên giữ nguyên.
Previewmỗi hàng là **LR phóng nearest | SR | HR**.

Lưu `last.pt` mỗi250update và trước/sauvalidation; lastcóoptimizer/cursor/RNG/pending.
Nếu ngắt trongupdate, ZIPxuất last đãcommit, không ghiRAMdở đèlast. Phiênnối làm xongvalidationpending trước khi học tiếp.
Chi tiếtlog trong `training.log`, summary ở `final_summary.json`.
Không tự chạyablation/OCR/benchmark hoặc đánhgiátest.
""")
    code("""from text_sr_runtime import run

if RUN_FINETUNE:
    CONTROLS['resume_from'] = RESUME_FROM
    RESULT = run(CONFIG, CONTROLS, ASSETS, INPUT_PATHS)
    print(json.dumps(RESULT, ensure_ascii=False))
else:
    print('Chưa chạy fine-tune. Đặt RUN_FINETUNE=True khi sẵn sàng.')
""")
    md("""## 4. Giữ Output và bàn giao

Sau khi hoàn tất hoặc dừng theo3giờ, tải `text_sr_<run_id>_uXXXXXXX.zip` trongthưmục `text_sr_finetune/`.
Gửi ZIP hoặc đườngdẫn choassistant để kiểmcheckpoint/history/preview. Chưa tự thay model web.
`best.pt` làG phục vụinference; **`last.pt` mới dùng đểresume**.
Nếu tổngkết `failed_last_commit_preserved`, giữOutput và gửi lỗi; không tự giảm batch/đổi loss hoặc khởi tạo lượt khác.
NếuKaggle dừngcứng trước khi xuấtZIP, dùng thưmụcOutput đãlưu có`bundle_manifest.json` từ lầnxuất trước;
nếu chưa cómanifest thì cần giữ`last.pt` cùng toànbộ thưmục đểassistant hướng dẫn phục hồi, không dùngbestthaylast.

Tài liệu: [GradientProfileLoss, TSRN mục4.4](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123550647.pdf).
Hiệu quả chữ chỉ được xác nhận sau khi cóOutput thực tế. Không coi cấu hình notebook là kết quả đã đạt.
""")
    for index, cell in enumerate(cells):
        cell["id"] = f"text-ft-{index:02d}"
    notebook = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                             "language_info": {"name": "python"}}}
    target = TRAINING / "finetune_srgan_text_kaggle.ipynb"
    target.write_bytes(encoded(notebook))
    (TRAINING / "finetune_config.json").write_bytes(encoded(cfg))
    checkpoint = G_PATH.read_bytes()
    if sha(checkpoint) != G_SHA:
        raise ValueError("SourceG145k hash mismatch")
    files = {"srgan145k.pt": checkpoint,
             "split.json": split_bytes,
             "training_exclusions.json": encoded(exclusions),
             "README_INPUT.txt": "Existing SRGAN145k G-only checkpoint, unchanged. Not a resume state. Use with the self-contained text fine-tune notebook, existing HierText Output and DIV2K Input24.\n".encode()}
    pretrain_manifest = {"kind": "text_sr_pretrain_input_v1", "source_step": 145000,
                         "source_checkpoint_sha256": G_SHA, "source_path": G_PATH.relative_to(ROOT).as_posix(),
                         "source_run_id": "d9b48f45ab3d4f64a938b5694b42e2f6",
                         "files": {n: {"bytes": len(b), "sha256": sha(b)} for n, b in files.items()},
                         "checkpoint_bytes_unmodified": True, "model_or_training_executed": False}
    files["text_sr_pretrain_manifest.json"] = encoded(pretrain_manifest)
    archive = ROOT / "deliverables/kaggle/text_sr_srgan145k_input.zip"
    with ZipFile(archive, "w", ZIP_STORED) as z:
        for name, data in sorted(files.items()):
            z.writestr(name, data)
    with ZipFile(archive) as z:
        assert z.testzip() is None
        assert all(z.read(name) == data for name, data in files.items())
    verification = {"notebook": target.relative_to(ROOT).as_posix(), "notebook_sha256": sha(target.read_bytes()),
                    "source_sha256": {n: sha(s.encode()) for n, s in sources.items()},
                    "code_cells_parsed": sum(c["cell_type"] == "code" for c in cells),
                    "checkpoint_package": archive.relative_to(ROOT).as_posix(),
                    "checkpoint_package_sha256": sha(archive.read_bytes()), "checkpoint_package_bytes": archive.stat().st_size,
                    "checkpoint_original_bytes_verified": True, "package_crc_check": "passed",
                    "notebook_cells_executed": False, "model_inference_executed": False, "training_executed": False}
    (TRAINING / "finetune_delivery.json").write_bytes(encoded(verification))
    print(json.dumps(verification, ensure_ascii=False))


if __name__ == "__main__":
    main()
