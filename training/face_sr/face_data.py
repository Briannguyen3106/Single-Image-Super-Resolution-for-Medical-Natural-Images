"""FFHQ/DIV2K data helpers for face SR training/evaluation (local, pure Python)."""

import json
from hashlib import blake2b
from pathlib import Path
from zipfile import ZipFile
import re

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset, Sampler


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text("utf-8"))


def image(path):
    with Image.open(path) as im:
        im.load()
        return im.convert("RGB")


def discover_ffhq(root):
    root = Path(root)
    faces = {}
    for p in root.rglob("*.png"):
        if re.fullmatch(r"\d{5}", p.stem):
            if int(p.stem) in faces:
                raise ValueError(f"Duplicate FFHQ ID: {p.stem}")
            faces[int(p.stem)] = p
    expected = set(range(70000))
    missing = expected.symmetric_difference(faces)
    if missing:
        raise FileNotFoundError(
            f"Found {len(missing)} missing or unexpected FFHQ IDs under {root} (expected 00000-69999)"
        )
    seen = {}
    for i, path in faces.items():
        im = image(path)
        if im.size != (128, 128):
            raise ValueError(f"Expected 128x128 FFHQ image: {path}")
        key = blake2b(im.tobytes(), digest_size=16).digest()
        split = int(i >= 60000) + int(i >= 65000)
        if seen.setdefault(key, split) != split:
            raise ValueError(f"Duplicate FFHQ pixels across splits: {path}")
    return faces


def prepare_natural_lr_patches(
    div2k_root, split_json, cache_path, patches_per_image=16, patch=32, seed=42
):
    cache_path = Path(cache_path)
    split = read(split_json)
    lr_dir = Path(div2k_root) / "DIV2K_train_LR_bicubic" / "X4"
    rng = np.random.default_rng(seed)
    patches = []
    for image_id in split["train_ids"]:
        path = lr_dir / f"{image_id}x4.png"
        if not path.is_file():
            raise FileNotFoundError(f"Missing DIV2K LR for natural retention: {path}")
        im = np.asarray(image(path), dtype=np.uint8)
        h, w = im.shape[:2]
        if h < patch or w < patch:
            raise ValueError(f"Undersized retention image: {path}")
        for _ in range(patches_per_image):
            y = int(rng.integers(0, h - patch + 1))
            x = int(rng.integers(0, w - patch + 1))
            patches.append(im[y : y + patch, x : x + patch].copy())
    if not patches:
        raise RuntimeError(
            "No natural LR patches were created; check DIV2K path/split."
        )
    arr = np.stack(patches)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, arr)
    return np.load(cache_path, mmap_mode="r")


def tensor(im):
    return (
        torch.from_numpy(np.array(im, dtype=np.uint8).transpose(2, 0, 1).copy()).float()
        / 255
    )


def safe_extract(archive, destination):
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        for entry in z.infolist():
            target = (root / entry.filename).resolve()
            if (
                not target.is_relative_to(root)
                or (entry.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError("Unsafe ZIP member: " + entry.filename)
        z.extractall(root)


def face_pair(path, size, flip=False):
    source = image(path)
    if flip:
        source = ImageOps.mirror(source)
    hr = source.resize((size * 4, size * 4), Image.Resampling.BICUBIC)
    lr = hr.resize((size, size), Image.Resampling.BICUBIC)
    return tensor(lr), tensor(hr)


class FaceTraining(Dataset):
    def __init__(self, paths, seed):
        self.paths = paths
        self.seed = seed

    def __len__(self):
        return 60000

    def __getitem__(self, key):
        attempt, micro, index, size = key
        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, attempt, micro, index])
        )
        identifier = int(rng.integers(60000))
        return face_pair(self.paths[identifier], size, flip=bool(rng.integers(2)))


class FaceBatches(Sampler):
    def __init__(self, start, stop, microbatches, batch, sizes):
        self.start, self.stop, self.microbatches, self.batch, self.sizes = (
            start,
            stop,
            microbatches,
            batch,
            sizes,
        )

    def __iter__(self):
        for attempt in range(self.start, self.stop):
            for micro in range(self.microbatches):
                size = self.sizes[
                    (attempt * self.microbatches + micro) % len(self.sizes)
                ]
                yield [(attempt, micro, i, size) for i in range(self.batch)]

    def __len__(self):
        return (self.stop - self.start) * self.microbatches


def validation_cases(start, stop, sizes):
    # All5000 IDs, exactly1250 cases per size. Variants of one ID never cross splits.
    return sorted(
        [
            {"id": i, "size": sizes[(i - start) % len(sizes)]}
            for i in range(start, stop)
        ],
        key=lambda r: (r["size"], r["id"]),
    )
