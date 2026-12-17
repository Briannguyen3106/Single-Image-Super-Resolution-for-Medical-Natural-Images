"""Contract and end-to-end synthetic NIfTI tests for Super/training/mri_sr."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import h5py
import nibabel as nib
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.mri_sr.checkpoint import atomic_torch_save, capture_rng_state, load_safe_checkpoint, restore_rng_state
from training.mri_sr.config import MRIPrepareConfig, MRISrResNetConfig
from training.mri_sr.dataset import MRIEvalDataset, MRITrainDataset, UpdateBatchSampler
from training.mri_sr.metrics import MRIComputeMetrics, evaluate_predictor_on_dataset, infer_float_batch
from training.mri_sr.models import (
    MSRResNetMRI,
    ModelEMA,
    charbonnier_fft_ssim_loss,
    count_parameters,
)
from training.mri_sr.prepare_ixi import prepare_dataset, stratified_patient_split


def _make_synthetic_psr_nifti(path: Path, seed: int) -> None:
    """Create a synthetic (128, 128, 12) PSR-oriented MRI volume with brain-like ellipsoid."""
    rng = np.random.default_rng(seed)
    h, w, s = 128, 128, 12
    yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    vol = np.zeros((h, w, s), dtype=np.float32)
    for k in range(2, s - 2):
        r = 0.65 - 0.04 * abs(k - s // 2)
        mask = (xx ** 2 + yy ** 2) < (r ** 2)
        pattern = 200.0 + 180.0 * np.sin(6.0 * xx) * np.cos(6.0 * yy) + rng.normal(0, 12, (h, w))
        vol[:, :, k] = np.where(mask, np.clip(pattern, 20.0, 700.0), 0.0)

    # PSR-like affine: axis 0 -> P (-Y), axis 1 -> S (+Z), axis 2 -> R (+X) with thickest spacing 1.2mm
    affine = np.array(
        [
            [0.0, 0.0, 1.2, 0.0],
            [-0.9375, 0.0, 0.0, 0.0],
            [0.0, 0.9375, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    img = nib.Nifti1Image(vol, affine)
    nib.save(img, str(path))


def test_models_and_shapes():
    g = MSRResNetMRI(num_in_ch=1, num_out_ch=1, num_feat=64, num_block=16, upscale=4)
    p = count_parameters(g)
    assert p == 1_515_265
    with pytest.raises(ValueError):
        MSRResNetMRI(num_in_ch=3)
    x = torch.rand(2, 1, 32, 32)
    sr = g(x)
    assert sr.shape == (2, 1, 128, 128)
    loss, parts = charbonnier_fft_ssim_loss(sr, torch.rand(2, 1, 128, 128))
    assert torch.isfinite(loss)
    assert "charb" in parts and "fft" in parts and "ssim_loss" in parts


def test_end_to_end_prepare_train_resume_eval(tmp_path: Path):
    raw_dir = tmp_path / "raw_nifti"
    prep_dir = tmp_path / "prepared"
    raw_dir.mkdir(parents=True)

    # 9 subjects across 3 sites -> guarantees train/val/test all non-empty
    sites = ["Guys", "Guys", "Guys", "HH", "HH", "HH", "IOP", "IOP", "IOP"]
    for i, site in enumerate(sites):
        sid = f"IXI{100 + i:03d}"
        _make_synthetic_psr_nifti(raw_dir / f"{sid}-{site}-{1000 + i}-T1.nii.gz", seed=i)

    cfg = MRIPrepareConfig()
    audit = prepare_dataset(raw_dir=raw_dir, prepared_dir=prep_dir, cfg=cfg)
    assert audit["valid_subjects"] == 9
    assert audit["quarantined_count"] == 0
    assert audit["split_subject_counts"]["train"] >= 3
    assert audit["split_subject_counts"]["val"] >= 1
    assert audit["split_subject_counts"]["test"] >= 1

    split_data = json.loads((prep_dir / "split.json").read_text())
    tr_s = set(split_data["subjects"]["train"])
    va_s = set(split_data["subjects"]["val"])
    te_s = set(split_data["subjects"]["test"])
    assert tr_s.isdisjoint(va_s) and tr_s.isdisjoint(te_s) and va_s.isdisjoint(te_s)

    h5_path = prep_dir / "ixi_t1_x4.h5"
    with h5py.File(h5_path, "r") as hf:
        # Verify canonical RAS + dynamic slice_axis detection worked (inplane is 128x128, not 128x12!)
        for sid, grp in hf["subjects"].items():
            assert tuple(grp.attrs["inplane_hw"]) == (128, 128)
            assert grp["hr"].dtype == np.uint16
            assert grp["lr_kspace"].shape[1:] == (32, 32)
            assert grp["lr_bicubic"].shape[1:] == (32, 32)

    # Dataset + deterministic sampler
    train_ds = MRITrainDataset(h5_path, degradation="kspace", lr_patch=32, scale=4, seed=0)
    batch_indices = list(UpdateBatchSampler(0, 2, batch_size=2))
    assert batch_indices == [[0, 1], [2, 3]]
    item0 = train_ds[0]
    item0_repeat = train_ds[0]
    assert item0["lr"].shape == (1, 32, 32)
    assert item0["hr"].shape == (1, 128, 128)
    assert torch.allclose(item0["lr"], item0_repeat["lr"])
    assert torch.allclose(item0["hr"], item0_repeat["hr"])

    # Save / Resume equivalence check (4 uninterrupted steps vs 2 + save + load + 2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    m_full = MSRResNetMRI(1, 1, 16, 2, 4).to(device)
    opt_full = torch.optim.Adam(m_full.parameters(), lr=2e-4)
    for step in range(4):
        b = [train_ds[step * 2 + j] for j in range(2)]
        lr = torch.stack([x["lr"] for x in b]).to(device)
        hr = torch.stack([x["hr"] for x in b]).to(device)
        opt_full.zero_grad()
        loss, _ = charbonnier_fft_ssim_loss(m_full(lr), hr)
        loss.backward()
        opt_full.step()

    torch.manual_seed(0)
    m_split = MSRResNetMRI(1, 1, 16, 2, 4).to(device)
    opt_split = torch.optim.Adam(m_split.parameters(), lr=2e-4)
    for step in range(2):
        b = [train_ds[step * 2 + j] for j in range(2)]
        lr = torch.stack([x["lr"] for x in b]).to(device)
        hr = torch.stack([x["hr"] for x in b]).to(device)
        opt_split.zero_grad()
        loss, _ = charbonnier_fft_ssim_loss(m_split(lr), hr)
        loss.backward()
        opt_split.step()

    ckpt_path = tmp_path / "last.pt"
    atomic_torch_save(
        {
            "kind": "test_last",
            "config_digest": "abc",
            "model": {k: v.cpu() for k, v in m_split.state_dict().items()},
            "opt": opt_split.state_dict(),
            "rng": capture_rng_state(),
        },
        ckpt_path,
    )
    loaded = load_safe_checkpoint(ckpt_path, expected_kind="test_last", expected_config_digest="abc")
    m_res = MSRResNetMRI(1, 1, 16, 2, 4).to(device)
    m_res.load_state_dict(loaded["model"])
    opt_res = torch.optim.Adam(m_res.parameters(), lr=2e-4)
    opt_res.load_state_dict(loaded["opt"])
    restore_rng_state(loaded["rng"])

    for step in range(2, 4):
        b = [train_ds[step * 2 + j] for j in range(2)]
        lr = torch.stack([x["lr"] for x in b]).to(device)
        hr = torch.stack([x["hr"] for x in b]).to(device)
        opt_res.zero_grad()
        loss, _ = charbonnier_fft_ssim_loss(m_res(lr), hr)
        loss.backward()
        opt_res.step()

    for k in m_full.state_dict():
        assert torch.allclose(m_full.state_dict()[k], m_res.state_dict()[k], atol=1e-6)

    # Incompatible checkpoint rejection
    with pytest.raises(ValueError):
        load_safe_checkpoint(ckpt_path, expected_kind="div2k_srresnet_x4_inference")

    # Metrics + Evaluation pass
    val_ds = MRIEvalDataset(h5_path, split="val", degradation="kspace")
    assert val_ds[0]["lr"].shape == (1, 32, 32)
    engine = MRIComputeMetrics(device, include_lpips=True, include_fsim=True)
    res = evaluate_predictor_on_dataset(
        val_ds,
        lambda lr_b: infer_float_batch(m_res, lr_b, scale=4, use_bf16=False),
        engine,
        batch_size=4,
    )
    assert res["n_subjects"] == audit["split_subject_counts"]["val"]
    assert np.isfinite(res["subject_macro"]["PSNR_roi"])
    assert np.isfinite(res["subject_macro"]["DISTS"])
    assert np.isfinite(res["subject_macro"]["HFEN_full"])
    assert np.isfinite(res["subject_macro"]["FSIM"])
    assert np.isfinite(res["subject_macro"]["LPIPS"])


def test_charbonnier_fft_ssim_loss_is_autocast_safe():
    """Calling charbonnier_fft_ssim_loss inside a BF16 autocast block must stay exact FP32."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(7)
    sr_ref = torch.rand(2, 1, 64, 64, device=device, requires_grad=True)
    hr = torch.rand(2, 1, 64, 64, device=device)
    loss_fp32, _ = charbonnier_fft_ssim_loss(sr_ref, hr, fft_weight=0.1, ssim_weight=0.1)
    loss_fp32.backward()
    grad_fp32 = sr_ref.grad.detach().clone()

    sr_amp = sr_ref.detach().clone().requires_grad_(True)
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        loss_amp, _ = charbonnier_fft_ssim_loss(sr_amp, hr, fft_weight=0.1, ssim_weight=0.1)
    loss_amp.backward()
    assert abs(float(loss_amp.detach()) - float(loss_fp32.detach())) < 1e-6
    assert torch.allclose(sr_amp.grad, grad_fp32, atol=1e-5)


def test_packaged_mri_matches_recipe():
    cfg = MRISrResNetConfig()
    checkpoint = load_safe_checkpoint(ROOT / "models/srresnet_mri_2d.pt", cfg.kind + "_inference", cfg.digest())
    assert checkpoint["config"] == cfg.to_dict()
    assert checkpoint["step"] == cfg.total_updates
    assert checkpoint["model"]["conv_first.weight"].shape == (64, 1, 3, 3)
    assert checkpoint["model"]["conv_last.weight"].shape == (1, 64, 3, 3)


def test_ixi_reference_split_matches_preparation():
    folder = ROOT / "data/splits"
    reference = json.loads((folder / "ixi_t1_subject_split_seed42.json").read_text())
    catalog = json.loads((folder / "ixi_t1_subject_catalog.json").read_text())
    cfg = MRIPrepareConfig()
    splits = stratified_patient_split(catalog["subjects"], cfg.split_seed, cfg.train_frac, cfg.val_frac)
    assert {key: [row["subject_id"] for row in rows] for key, rows in splits.items()} == reference["subjects"]
    assert len({row["subject_id"] for row in catalog["subjects"]}) == 581
