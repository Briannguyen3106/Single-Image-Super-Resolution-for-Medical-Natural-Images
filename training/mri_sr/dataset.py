"""PyTorch datasets for 2.5D IXI T1 MRI Super-Resolution (train patch + full-slice eval)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


def _u16_to_f32(arr: np.ndarray) -> np.ndarray:
    return arr.astype(np.float32) * (1.0 / 65535.0)


class MRITrainDataset(Dataset):
    """Patient-balanced, foreground-aware 2.5D patch sampler backed by uint16 HDF5.

    Returns dict with:
      lr: float32 [3, lr_patch, lr_patch] (slices [z-1, z, z+1] clamped at boundaries)
      hr: float32 [1, hr_patch, hr_patch] (center slice z)
    """

    def __init__(
        self,
        h5_path: str | Path,
        degradation: str = "kspace",
        lr_patch: int = 32,
        scale: int = 4,
        fg_crop_prob: float = 0.80,
        fg_min_ratio: float = 0.40,
        fg_threshold: float = 0.05,
        seed: int = 0,
    ) -> None:
        self.h5_path = str(h5_path)
        self.lr_key = f"lr_{degradation}"
        self.lr_patch = lr_patch
        self.scale = scale
        self.hr_patch = lr_patch * scale
        self.fg_crop_prob = fg_crop_prob
        self.fg_min_ratio = fg_min_ratio
        self.fg_threshold = fg_threshold
        self.seed = seed
        self._hf: h5py.File | None = None

        with h5py.File(self.h5_path, "r") as hf:
            subjects = sorted(
                sid for sid, grp in hf["subjects"].items() if grp.attrs["split"] == "train"
            )
            if not subjects:
                raise RuntimeError(f"No train subjects found in {self.h5_path}")
            self.subjects = subjects
            self.slice_counts = {sid: int(hf["subjects"][sid]["hr"].shape[0]) for sid in subjects}

    def _file(self) -> h5py.File:
        if self._hf is None:
            self._hf = h5py.File(self.h5_path, "r")
        return self._hf

    def __len__(self) -> int:
        # Length is nominal; UpdateBatchSampler yields deterministic sample indices [0..N)
        return 10_000_000

    def _rng_for_index(self, idx: int) -> np.random.Generator:
        digest = hashlib.sha256(f"mri25d_v1:{self.seed}:{idx}".encode("utf-8")).digest()
        seed_u64 = int.from_bytes(digest[:8], "little")
        return np.random.default_rng(seed_u64)

    def __getitem__(self, sample_idx: int) -> dict[str, torch.Tensor]:
        rng = self._rng_for_index(int(sample_idx))
        sid = self.subjects[int(rng.integers(0, len(self.subjects)))]
        n_slices = self.slice_counts[sid]
        z = int(rng.integers(0, n_slices))
        z_prev = max(0, z - 1)
        z_next = min(n_slices - 1, z + 1)

        grp = self._file()["subjects"][sid]
        hr_u16 = grp["hr"][z]
        lr_ds = grp[self.lr_key]
        # Avoid fancy duplicate indexing error in h5py by reading individual indices
        lr_stack_u16 = np.stack([lr_ds[z_prev], lr_ds[z], lr_ds[z_next]], axis=0)

        hr = _u16_to_f32(hr_u16)
        lr = _u16_to_f32(lr_stack_u16)

        _, lh, lw = lr.shape
        max_y = lh - self.lr_patch
        max_x = lw - self.lr_patch
        if max_y < 0 or max_x < 0:
            raise RuntimeError(f"Slice {sid}[{z}] LR shape {(lh, lw)} smaller than lr_patch {self.lr_patch}")

        use_fg = float(rng.random()) < self.fg_crop_prob
        y_lr, x_lr = int(rng.integers(0, max_y + 1)), int(rng.integers(0, max_x + 1))
        if use_fg:
            best_score = -1.0
            for _ in range(12):
                cy = int(rng.integers(0, max_y + 1))
                cx = int(rng.integers(0, max_x + 1))
                hy, hx = cy * self.scale, cx * self.scale
                patch_hr = hr[hy : hy + self.hr_patch, hx : hx + self.hr_patch]
                fg_ratio = float((patch_hr > self.fg_threshold).mean())
                if fg_ratio >= self.fg_min_ratio:
                    y_lr, x_lr = cy, cx
                    break
                if fg_ratio > best_score:
                    best_score = fg_ratio
                    y_lr, x_lr = cy, cx

        hy, hx = y_lr * self.scale, x_lr * self.scale
        lr_crop = lr[:, y_lr : y_lr + self.lr_patch, x_lr : x_lr + self.lr_patch]
        hr_crop = hr[hy : hy + self.hr_patch, hx : hx + self.hr_patch][None, :, :]

        # Paired geometric augmentation (hflip, vflip, 90-deg transpose)
        if bool(rng.integers(0, 2)):
            lr_crop = lr_crop[:, :, ::-1]
            hr_crop = hr_crop[:, :, ::-1]
        if bool(rng.integers(0, 2)):
            lr_crop = lr_crop[:, ::-1, :]
            hr_crop = hr_crop[:, ::-1, :]
        if bool(rng.integers(0, 2)):
            lr_crop = np.swapaxes(lr_crop, 1, 2)
            hr_crop = np.swapaxes(hr_crop, 1, 2)

        return {
            "lr": torch.from_numpy(np.ascontiguousarray(lr_crop)),
            "hr": torch.from_numpy(np.ascontiguousarray(hr_crop)),
        }


class UpdateBatchSampler(Sampler[list[int]]):
    """Resumable deterministic batch sampler keyed by global sample index = step * batch_size."""

    def __init__(self, start_step: int, total_steps: int, batch_size: int) -> None:
        self.start_step = start_step
        self.total_steps = total_steps
        self.batch_size = batch_size

    def __iter__(self):
        for step in range(self.start_step, self.total_steps):
            base = step * self.batch_size
            yield list(range(base, base + self.batch_size))

    def __len__(self) -> int:
        return max(0, self.total_steps - self.start_step)


class MRIEvalDataset(Dataset):
    """Full-resolution slice dataset for validation and test evaluation."""

    def __init__(self, h5_path: str | Path, split: str = "val", degradation: str = "kspace") -> None:
        self.h5_path = str(h5_path)
        self.split = split
        self.lr_key = f"lr_{degradation}"
        self._hf: h5py.File | None = None
        self.items: list[tuple[str, str, int, int, tuple[int, int]]] = []

        with h5py.File(self.h5_path, "r") as hf:
            subjects = sorted(
                sid for sid, grp in hf["subjects"].items() if grp.attrs["split"] == split
            )
            for sid in subjects:
                grp = hf["subjects"][sid]
                site = str(grp.attrs["site"])
                hw = tuple(int(v) for v in grp.attrs["inplane_hw"])
                n_slices = int(grp["hr"].shape[0])
                for z in range(n_slices):
                    self.items.append((sid, site, z, n_slices, hw))

        if not self.items:
            raise RuntimeError(f"No slices found for split={split!r} in {self.h5_path}")

    def _file(self) -> h5py.File:
        if self._hf is None:
            self._hf = h5py.File(self.h5_path, "r")
        return self._hf

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        sid, site, z, n_slices, _ = self.items[idx]
        grp = self._file()["subjects"][sid]
        z_prev = max(0, z - 1)
        z_next = min(n_slices - 1, z + 1)
        lr_ds = grp[self.lr_key]
        lr_stack = np.stack([lr_ds[z_prev], lr_ds[z], lr_ds[z_next]], axis=0)
        hr = _u16_to_f32(grp["hr"][z])[None, :, :]
        roi = grp["roi_boxes"][z].astype(np.int32)
        orig_idx = int(grp["orig_indices"][z])
        return {
            "subject_id": sid,
            "site": site,
            "slice_idx": z,
            "orig_idx": orig_idx,
            "lr": torch.from_numpy(np.ascontiguousarray(_u16_to_f32(lr_stack))),
            "hr": torch.from_numpy(np.ascontiguousarray(hr)),
            "roi": torch.from_numpy(roi),
        }
