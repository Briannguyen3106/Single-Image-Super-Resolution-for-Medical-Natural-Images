"""CPU data/loss/resume checks only. No SR model, inference or optimizer updates."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest
import torch

from training.text_sr import finetune_runtime as ft


class MemoryPixels:
    def __init__(self, images):
        self.images = images

    def get(self, path, *_):
        return self.images[path]


def test_loss_separates_brightness_and_signed_edges():
    target = torch.zeros((2, 3, 8, 8))
    objective, pixel, edge = ft.losses(target + 0.25, target, 0.1)
    assert torch.allclose(pixel, torch.full((2,), 0.25))
    assert torch.equal(edge, torch.zeros(2))
    assert torch.equal(objective, pixel)
    ramp = torch.arange(8, dtype=torch.float32).view(1, 1, 1, 8).expand(1, 3, 8, 8)
    _, _, wrong_direction = ft.losses(-ramp, ramp, 0.1)
    assert wrong_direction.item() == pytest.approx(1.0)


def test_loss_reductions_stay_float32_under_half_inputs():
    prediction = torch.full((1, 3, 8, 8), 0.3, dtype=torch.float16, requires_grad=True)
    target = torch.zeros_like(prediction)
    objective, pixel, edge = ft.losses(prediction, target, 0.1)
    assert objective.dtype == pixel.dtype == edge.dtype == torch.float32
    derivative, = torch.autograd.grad(objective.sum(), prediction)
    assert torch.isfinite(derivative).all() and derivative.abs().sum() > 0


def synthetic_stores():
    lr = np.arange(32 * 32 * 3, dtype=np.uint16).reshape(32, 32, 3).astype(np.uint8)
    hr = np.repeat(np.repeat(lr, 4, axis=0), 4, axis=1)
    files = {kind: {"path": kind, "sha256": "unused", "bytes": 1} for kind in ("HR", "LR_bicubic", "LR_degraded")}
    text = MemoryPixels({"HR": hr, "LR_bicubic": lr, "LR_degraded": lr})
    natural = MemoryPixels({"DIV2K_train_HR/0001.png": hr,
                            "DIV2K_train_LR_bicubic/X4/0001x4.png": lr})
    inventory = {name: {"sha256": "unused", "bytes": 1} for name in natural.images}
    return text, natural, {"files": files}, inventory


def test_stateless_sampler_preserves_pairs_and_resume_indices():
    text, natural, row, inventory = synthetic_stores()
    cfg = {"seed": 7, "total_updates": 2, "batch_size": 4, "text_per_batch": 3}
    dataset = ft.MixedTrain(cfg, text, natural, [row], ["0001"], inventory)
    fresh_copy = ft.MixedTrain(cfg, text, natural, [row], ["0001"], inventory)
    for index in (0, 1, 2, 3, 14, 25):  # Supports cursor > nominal length after skipped AMP batches.
        low, high = dataset[index]
        low_again, high_again = fresh_copy[index]
        assert torch.equal(low, low_again) and torch.equal(high, high_again)
        assert low.shape == (3, 32, 32) and high.shape == (3, 128, 128)
        assert torch.equal(high, low.repeat_interleave(4, 1).repeat_interleave(4, 2))
    assert torch.equal(dataset[0][0], ft.as_tensor(text.images["LR_bicubic"]))


def test_natural_random_crop_keeps_xy_alignment():
    lr = np.random.default_rng(1).integers(0, 256, (41, 43, 3), dtype=np.uint8)
    hr = np.repeat(np.repeat(lr, 4, 0), 4, 1)
    store = MemoryPixels({"DIV2K_train_HR/0001.png": hr, "DIV2K_train_LR_bicubic/X4/0001x4.png": lr})
    inventory = {name: {"sha256": "x", "bytes": 0} for name in store.images}
    low, high = ft.natural_pair(store, "0001", inventory, np.random.default_rng(9))
    assert np.array_equal(high, low.repeat(4, 0).repeat(4, 1))


def test_validation_subset_is_stable_and_one_per_source():
    rows = [{"sample_id": str(i), "source_image_id": str(i // 3)} for i in range(30)]
    first = ft.val_rows(rows, 7, 42)
    assert first == ft.val_rows(list(reversed(rows)), 7, 42)
    assert len({row["source_image_id"] for row in first}) == 7


def test_pixel_reader_checks_hash_and_recovers_broken_cache(tmp_path):
    image = np.full((32, 32, 3), 42, dtype=np.uint8)
    Image.fromarray(image).save(tmp_path / "image.png")
    data = (tmp_path / "image.png").read_bytes()
    store = ft.Pixels(ft.Bundle(tmp_path), tmp_path / "cache")
    with pytest.raises(ValueError, match="manifest"):
        store.get("image.png", "f" * 64, len(data))
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / (ft.digest(data) + ".npy")).write_bytes(b"incomplete cache")
    assert np.array_equal(store.get("image.png", ft.digest(data), len(data)), image)
    assert np.array_equal(store.get("image.png", ft.digest(data), len(data)), image)
    with pytest.raises(ValueError, match="Unsafe"):
        ft.Bundle(tmp_path).read("../image.png")


def test_resume_archive_roundtrip_and_hash_rejection(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    # Synthetic checkpoint for packaging only, no model/optimizer constructed.
    ft.save_pt(run / "last.pt", {"run_id": "fixture", "step": 250, "pending_validation": True})
    ft.atomic(run / "history.json", b"[]")
    archive, saved = ft.export_bundle(run, tmp_path)
    assert saved["step"] == 250 and saved["pending_validation"]
    restored = tmp_path / "restored"
    ft.restore_files(ft.Bundle(archive), restored)
    assert (restored / "last.pt").read_bytes() == (run / "last.pt").read_bytes()
    with ZipFile(archive) as z:
        manifest = json.loads(z.read("bundle_manifest.json"))
    broken = tmp_path / "broken"
    broken.mkdir()
    manifest["files"]["history.json"]["sha256"] = "0" * 64
    ft.atomic(broken / "bundle_manifest.json", ft.json_bytes(manifest))
    for name in manifest["files"]:
        ft.atomic(broken / name, (run / name).read_bytes())
    with pytest.raises(ValueError, match="hash mismatch"):
        ft.restore_files(ft.Bundle(broken), tmp_path / "refused")


def test_kaggle_input_discovery_handles_zipped_and_extracted(tmp_path):
    with ZipFile(tmp_path / "text.zip", "w") as z:
        z.writestr("hiertext_sr_x4/metadata/preparation_summary.json", json.dumps({"signature": "x"}))
    natural = tmp_path / "div"
    natural.mkdir()
    (natural / "input_manifest.json").write_text(json.dumps({"kind": "lesson24_div2k_data_only_v1"}))
    with ZipFile(tmp_path / "model.zip", "w") as z:
        z.writestr("text_sr_pretrain_manifest.json", json.dumps({"kind": "text_sr_pretrain_input_v1"}))
    duplicate = tmp_path / "model_unpacked"
    duplicate.mkdir()
    (duplicate / "text_sr_pretrain_manifest.json").write_text(json.dumps({"kind": "text_sr_pretrain_input_v1"}))
    found = ft.discover(tmp_path)
    assert found["hiertext"].prefix == "hiertext_sr_x4/"
    assert Path(found["div2k"].path) == natural
    assert Path(found["pretrain"].path) == duplicate  # Prefer unpacked copy with the identical marker.


def test_plain_kaggle_div2k_nested_folders_use_pinned_pixels_and_split(tmp_path):
    """Reproduce the user's HR/HR and LR_X4/LR/X4 layout without an Input24 manifest."""
    root = tmp_path / "div2k-bicubic-x4-training"
    hr_path = root / "DIV2K_train_HR/DIV2K_train_HR/0001.png"
    lr_path = root / "DIV2K_train_LR_bicubic_X4/DIV2K_train_LR_bicubic/X4/0001x4.png"
    hr_path.parent.mkdir(parents=True)
    lr_path.parent.mkdir(parents=True)
    low = np.full((32, 32, 3), 123, dtype=np.uint8)
    high = low.repeat(4, 0).repeat(4, 1)
    Image.fromarray(low).save(lr_path)
    Image.fromarray(high).save(hr_path)
    inventory = [
        {"path": "DIV2K_train_HR/0001.png", "bytes": hr_path.stat().st_size,
         "sha256": ft.digest(hr_path.read_bytes())},
        {"path": "DIV2K_train_LR_bicubic/X4/0001x4.png", "bytes": lr_path.stat().st_size,
         "sha256": ft.digest(lr_path.read_bytes())}]
    for directory, marker, data in [
        ("text/metadata", "preparation_summary.json", {"signature": "fixture"}),
        ("pretrain", "text_sr_pretrain_manifest.json", {"kind": "text_sr_pretrain_input_v1"})]:
        folder = tmp_path / directory
        folder.mkdir(parents=True)
        (folder / marker).write_text(json.dumps(data))
    reference = {"inventory": inventory, "catalog_sha256": "fixture", "split_bytes": b'{"train_ids":["0001"]}'}
    result = ft.discover(tmp_path, div_reference=reference)["div2k"]
    assert result.path == str(root)
    assert result.read("DIV2K_train_HR/0001.png") == hr_path.read_bytes()
    assert result.read("data/splits/div2k_750_50_seed42.json") == reference["split_bytes"]
    assert result.info()["metadata_origin"] == "notebook_pinned_reference"
    store = ft.Pixels(result)
    record = inventory[1]
    assert np.array_equal(store.get(record["path"], record["sha256"], record["bytes"]), low)
    Image.fromarray(np.zeros_like(high)).save(hr_path)
    with pytest.raises(ValueError, match="manifest"):
        store.get(inventory[0]["path"], inventory[0]["sha256"], inventory[0]["bytes"])


def test_plain_kaggle_div2k_incomplete_pair_not_selected(tmp_path):
    hr_path = tmp_path / "div2k/DIV2K_train_HR/0001.png"
    hr_path.parent.mkdir(parents=True)
    hr_path.write_bytes(b"header not needed for discovery")
    for directory, marker, data in [
        ("text/metadata", "preparation_summary.json", {"signature": "fixture"}),
        ("pretrain", "text_sr_pretrain_manifest.json", {"kind": "text_sr_pretrain_input_v1"})]:
        folder = tmp_path / directory
        folder.mkdir(parents=True)
        (folder / marker).write_text(json.dumps(data))
    reference = {"inventory": [{"path": "DIV2K_train_HR/0001.png"},
                                {"path": "DIV2K_train_LR_bicubic/X4/0001x4.png"}],
                 "catalog_sha256": "fixture", "split_bytes": b"{}"}
    with pytest.raises(ValueError, match="div2k"):
        ft.discover(tmp_path, div_reference=reference)
