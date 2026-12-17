from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_split(split_json: Path) -> dict:
    d = json.loads(split_json.read_text(encoding="utf-8"))
    if "train_ids" not in d or "val_ids" not in d:
        raise ValueError(f"Split JSON must contain train_ids/val_ids: {split_json}")
    return d


def pair_paths(data_root: Path, image_id: str, split: str) -> tuple[Path, Path]:
    # split is 'train' or 'valid' for DIV2K folder naming
    lr = data_root / f"DIV2K_{split}_LR_bicubic" / "X4" / f"{image_id}x4.png"
    hr = data_root / f"DIV2K_{split}_HR" / f"{image_id}.png"
    return lr, hr


class DIV2KTrainDataset(Dataset):
    def __init__(self, data_root: Path, image_ids: list[str], lr_patch: int = 32, scale: int = 4, seed: int = 0):
        self.data_root = Path(data_root)
        self.ids = list(image_ids)
        self.lr_patch = lr_patch
        self.scale = scale
        self.hr_patch = lr_patch * scale
        self.seed = seed
        self.items: list[tuple[Path, Path, str]] = []
        for image_id in self.ids:
            split = "train"  # official DIV2K train folder contains IDs 0001-0800
            lr, hr = pair_paths(self.data_root, image_id, split)
            if not lr.is_file() or not hr.is_file():
                raise FileNotFoundError(f"Missing DIV2K pair for {image_id}: {lr} / {hr}")
            self.items.append((lr, hr, image_id))

    def __len__(self) -> int:
        # Nominal length; training uses a fixed number of updates.
        return 1000000

    def _rng(self, idx: int) -> random.Random:
        # This namespace and generator reproduce the recorded training samples.
        digest = hashlib.sha256(f"lesson24:{self.seed}:{idx}".encode()).digest()
        return random.Random(int.from_bytes(digest[:16], "little"))

    def __getitem__(self, idx: int):
        rng = self._rng(int(idx))
        lr_path, hr_path, image_id = self.items[rng.randrange(len(self.items))]
        with Image.open(lr_path) as im:
            lr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        with Image.open(hr_path) as im:
            hr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = lr.shape[:2]
        max_y = h - self.lr_patch
        max_x = w - self.lr_patch
        if max_y < 0 or max_x < 0:
            raise ValueError(f"Image {image_id} too small for patch: LR {lr.shape}")
        x = rng.randrange(max_x + 1)
        y = rng.randrange(max_y + 1)
        hy, hx = y * self.scale, x * self.scale
        lr_patch = lr[y:y + self.lr_patch, x:x + self.lr_patch]
        hr_patch = hr[hy:hy + self.hr_patch, hx:hx + self.hr_patch]
        if rng.random() < 0.5:
            lr_patch = lr_patch[:, ::-1]
            hr_patch = hr_patch[:, ::-1]
        if rng.random() < 0.5:
            lr_patch = lr_patch[::-1, :]
            hr_patch = hr_patch[::-1, :]
        if rng.random() < 0.5:
            lr_patch = np.transpose(lr_patch, (1, 0, 2))
            hr_patch = np.transpose(hr_patch, (1, 0, 2))
        lr_t = torch.from_numpy(np.ascontiguousarray(lr_patch)).permute(2, 0, 1).float() / 255.0
        hr_t = torch.from_numpy(np.ascontiguousarray(hr_patch)).permute(2, 0, 1).float() / 255.0
        return {"lr": lr_t, "hr": hr_t, "id": image_id}


class DIV2KValDataset(Dataset):
    def __init__(self, data_root: Path, image_ids: list[str], scale: int = 4):
        self.data_root = Path(data_root)
        self.ids = list(image_ids)
        self.scale = scale
        self.items = []
        for image_id in self.ids:
            lr, hr = pair_paths(self.data_root, image_id, "train")
            if not lr.is_file() or not hr.is_file():
                raise FileNotFoundError(f"Missing DIV2K pair for {image_id}: {lr} / {hr}")
            self.items.append((lr, hr, image_id))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        lr_path, hr_path, image_id = self.items[idx]
        with Image.open(lr_path) as im:
            lr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        with Image.open(hr_path) as im:
            hr = np.asarray(im.convert("RGB"))
        h, w = lr.shape[:2]
        hr = hr[:h * self.scale, :w * self.scale]
        hr = np.asarray(hr, dtype=np.float32) / 255.0
        lr_t = torch.from_numpy(np.ascontiguousarray(lr)).permute(2, 0, 1)
        hr_t = torch.from_numpy(np.ascontiguousarray(hr)).permute(2, 0, 1)
        return {"lr": lr_t, "hr": hr_t, "id": image_id}


def psnr(sr: torch.Tensor, hr: torch.Tensor) -> float:
    mse = torch.mean((sr.float() - hr.float()) ** 2).item()
    if mse <= 0:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def ssim_simple(sr: torch.Tensor, hr: torch.Tensor) -> float:
    # Lightweight SSIM for validation logging; official eval uses skimage in tools/evaluate_project.py.
    # Use full-image global SSIM approximation via local means/vars with 11x11 avg pool.
    C1 = (0.01) ** 2
    C2 = (0.03) ** 2
    sr = sr.unsqueeze(0).float()
    hr = hr.unsqueeze(0).float()
    mu_x = torch.nn.functional.avg_pool2d(sr, 11, 1, 5)
    mu_y = torch.nn.functional.avg_pool2d(hr, 11, 1, 5)
    sigma_x = torch.nn.functional.avg_pool2d(sr * sr, 11, 1, 5) - mu_x * mu_x
    sigma_y = torch.nn.functional.avg_pool2d(hr * hr, 11, 1, 5) - mu_y * mu_y
    sigma_xy = torch.nn.functional.avg_pool2d(sr * hr, 11, 1, 5) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / ((mu_x * mu_x + mu_y * mu_y + C1) * (sigma_x + sigma_y + C2))
    return float(ssim_map.mean().item())


def evaluate_generator(model: nn.Module, dataset: DIV2KValDataset, device: torch.device, max_images: int | None = None) -> dict:
    model.eval()
    rows = []
    n = len(dataset) if max_images is None else min(len(dataset), max_images)
    with torch.inference_mode():
        for i in range(n):
            sample = dataset[i]
            lr = sample["lr"].unsqueeze(0).to(device)
            hr = sample["hr"].unsqueeze(0).to(device)
            sr = model(lr).clamp(0.0, 1.0)
            row = {
                "image_id": sample["id"],
                "psnr": psnr(sr[0].cpu(), sample["hr"]),
                "ssim": ssim_simple(sr[0].cpu(), sample["hr"]),
            }
            rows.append(row)
    mean_psnr = sum(r["psnr"] for r in rows) / len(rows)
    mean_ssim = sum(r["ssim"] for r in rows) / len(rows)
    return {"mean_psnr": mean_psnr, "mean_ssim": mean_ssim, "n": len(rows), "rows": rows}


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
