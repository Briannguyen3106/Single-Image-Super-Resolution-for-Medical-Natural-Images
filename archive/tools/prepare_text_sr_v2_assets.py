"""Prepare pinned offline OCR/GAN/perceptual assets. No SR inference or training."""
import ast
import hashlib
from io import BytesIO
import importlib.metadata
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED, ZipInfo

import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "training/text_sr_v2"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def tensor_bytes(state):
    buffer = BytesIO()
    torch.save(state, buffer)
    return buffer.getvalue()


def extract_classes(source, names):
    tree = ast.parse(source)
    selected = [ast.get_source_segment(source, n) for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names]
    assert len(selected) == len(names)
    return "\n\n".join(selected) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / "outputs/research/text_sr_20261211/JaidedAI__EasyOCR"
    ocr_text = "# EasyOCR, Apache-2.0; commit2f77e2e8125d666af859a57d49014731ecbf40c6. Class bodies unchanged; imports trimmed.\nimport torch\nfrom torch import nn\n\n"
    ocr_text += extract_classes((source / "easyocr/model/modules.py").read_text("utf-8"), {"BidirectionalLSTM", "VGG_FeatureExtractor"})
    ocr_text += extract_classes((source / "easyocr/model/vgg_model.py").read_text("utf-8"), {"Model"})
    (OUT / "easyocr_recognizer.py").write_bytes(ocr_text.encode())
    (OUT / "LICENSE.EasyOCR.txt").write_bytes((source / "LICENSE").read_bytes())
    old_gan = ROOT / "outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261125T171208Z_u0400000/payload"
    d_text = "# BasicSR, Apache-2.0. Copied unchanged from the verified Lesson25 snapshot.\nfrom torch import nn\n\n"
    d_text += extract_classes((old_gan / "source_models.py").read_text("utf-8"), {"VGGStyleDiscriminator"})
    (OUT / "discriminator_arch.py").write_bytes(d_text.encode())
    full = torch.load(old_gan / "last.pt", map_location="cpu", weights_only=True)
    discriminator = full["discriminator"]
    d_metadata = {"origin": str((old_gan / "last.pt").relative_to(ROOT)),
                  "origin_sha256": sha((old_gan / "last.pt").read_bytes()),
                  "state": {key: value for key, value in full["state"].items() if isinstance(value, (str,int,float,bool,type(None)))},
                  "tensor_count": len(discriminator),
                  "use": "D400k weights-only initialization with G145k for a new fine-tune phase; not an exact145k GAN resume."}
    discriminator_bytes = tensor_bytes(discriminator)
    del full
    g_path = ROOT / "outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261123T030650Z_u0169957/payload/best.pt"
    g_bytes = g_path.read_bytes()
    assert sha(g_bytes) == "3f3902404cb7a3667b046097901f7de8de1d371f877a7cc67f5151e971229d33"
    baseline_reference=torch.load(BytesIO(g_bytes),map_location="cpu",weights_only=True)["metrics"]
    with ZipFile(ROOT / "deliverables/kaggle/lesson25_best995k_pretrain_input.zip") as z:
        vgg_bytes = z.read("vgg19_conv5_4.pt")
    alex_path = Path.home() / ".cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth"
    alex_raw = alex_path.read_bytes()
    assert sha(alex_raw).startswith("7be5be79")
    alex = torch.load(BytesIO(alex_raw), map_location="cpu", weights_only=True)
    trunk = {key.removeprefix("features."): value for key, value in alex.items() if key.startswith("features.")}
    assert len(trunk) == 10
    alex_bytes = tensor_bytes(trunk)
    restored = torch.load(BytesIO(alex_bytes), map_location="cpu", weights_only=True)
    assert all(torch.equal(value, restored[key]) for key, value in trunk.items())
    lpips_root = Path(importlib.util.find_spec("lpips").origin).parent
    lpips_files = {}
    for name in ("__init__.py", "lpips.py", "pretrained_networks.py", "trainer.py"):
        path = lpips_root / name
        if path.exists():
            lpips_files["vendor/lpips/" + name] = path.read_bytes()
    # Copy the official calibration and license with the version-pinned Python package.
    calibration = (lpips_root / "weights/v0.1/alex.pth").read_bytes()
    dist = importlib.metadata.distribution("lpips")
    licenses = [p for p in dist.files if "LICENSE" in str(p).upper()]
    assert licenses, "LPIPS license must accompany the vendored package"
    lpips_files["vendor/LICENSE.LPIPS.txt"] = dist.locate_file(licenses[0]).read_bytes()
    ocr_meta = json.loads((ROOT / "outputs/pretrained/easyocr-latin-g2/manifest.json").read_text("utf-8"))
    ocr_bytes = (ROOT / "outputs/pretrained/easyocr-latin-g2/latin_g2.pth").read_bytes()
    assert sha(ocr_bytes) == ocr_meta["sha256"] and hashlib.md5(ocr_bytes).hexdigest() == ocr_meta["md5sum"]
    teacher_meta=json.loads((ROOT/"outputs/pretrained/easyocr-english-g2/manifest.json").read_text("utf-8"))
    teacher_bytes=(ROOT/"outputs/pretrained/easyocr-english-g2/english_g2.pth").read_bytes()
    assert sha(teacher_bytes)==teacher_meta["sha256"] and hashlib.md5(teacher_bytes).hexdigest()==teacher_meta["md5sum"]
    files = {"srgan145k.pt": g_bytes, "discriminator400k.pt": discriminator_bytes,
             "vgg19_conv5_4.pt": vgg_bytes, "ocr_evaluator_g2.pth": ocr_bytes,"ocr_teacher_g2.pth":teacher_bytes,
             "alexnet_features.pt": alex_bytes, "lpips_alex_v01.pth": calibration, **lpips_files}
    manifest = {"kind": "text_sr_pretrain_input_v1", "version": "perceptual_ocr_v2",
                "source_checkpoint_sha256": sha(g_bytes),
                "G145k_validation_reference":baseline_reference,
                "files": {key: {"sha256": sha(value), "bytes": len(value)} for key, value in files.items()},
                "ocr": ocr_meta,"ocr_teacher":teacher_meta, "discriminator": d_metadata,
                "lpips": {"version": importlib.metadata.version("lpips"), "original_alexnet_sha256": sha(alex_raw),
                          "source": "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
                          "conversion": "Keep10AlexNet convolution tensors; no value changes. Official LPIPS code/calibration retained."},
                "model_inference_executed": False, "training_executed": False}
    files["text_sr_pretrain_manifest.json"] = encode(manifest)
    target = ROOT / "deliverables/kaggle/text_sr_v2_inputs.zip"
    with ZipFile(target, "w", ZIP_STORED) as z:
        for name, value in sorted(files.items()):
            info = ZipInfo(name, date_time=(2026,12,11,0,0,0))
            info.external_attr = 0o100644 << 16
            z.writestr(info, value)
    with ZipFile(target) as z:
        assert z.testzip() is None
        assert all(sha(z.read(name)) == sha(value) for name, value in files.items())
    manifest["archive"] = {"path": target.relative_to(ROOT).as_posix(), "sha256": sha(target.read_bytes()), "bytes": target.stat().st_size}
    (OUT / "asset_manifest.json").write_bytes(encode(manifest))
    print(json.dumps({"archive": manifest["archive"], "ocr_official_md5_verified": True,
                      "d_state": d_metadata["state"], "training_executed": False}))


if __name__ == "__main__":
    main()
