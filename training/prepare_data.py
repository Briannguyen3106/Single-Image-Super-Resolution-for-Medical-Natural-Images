"""Download and validate the RGB datasets from the repository root."""

import argparse
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile, is_zipfile

import requests
from PIL import Image

DIV2K_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/"
FFHQ_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/greatgamedota/ffhq-face-data-set"
)


def install_images(url, root, expected):
    """Only write expected image names. Never use ZIP paths as destinations."""
    missing = {name: path for name, path in expected.items() if not path.is_file()}
    if not missing:
        return
    root.mkdir(parents=True, exist_ok=True)
    archive = Path("data/downloads") / (
        url.rsplit("/", 1)[1].removesuffix(".zip") + ".zip"
    )
    with TemporaryDirectory(dir=root) as tmp:
        if not archive.is_file():
            print(f"Downloading {url}", flush=True)
            target = Path(tmp) / "download.zip"
            with requests.get(url, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                with target.open("wb") as out:
                    for chunk in response.iter_content(1024 * 1024):
                        out.write(chunk)
            if not is_zipfile(target):
                raise ValueError(
                    f"Expected a ZIP from {url}. Place the downloaded archive at {archive}."
                )
            archive = target
        with ZipFile(archive) as source:
            members = {}
            for entry in source.infolist():
                name = Path(entry.filename).name
                if name in missing and not entry.is_dir():
                    if name in members:
                        raise ValueError(f"Ambiguous image {name} in {archive}")
                    members[name] = entry
            absent = missing.keys() - members.keys()
            if absent:
                raise ValueError(
                    f"{archive} lacks {len(absent)} images, including {min(absent)}"
                )
            for name, path in missing.items():
                staged = Path(tmp) / name
                with source.open(members[name]) as src, staged.open("wb") as out:
                    copyfileobj(src, out)
                png_size(staged)
                path.parent.mkdir(parents=True, exist_ok=True)
                staged.replace(path)


def png_size(path):
    with Image.open(path, formats=["PNG"]) as image:
        size = image.size
        image.verify()
    return size


def prepare_div2k():
    root = Path("data/DIV2K")
    for split, ids in (("train", range(1, 801)), ("valid", range(801, 901))):
        prefix = f"DIV2K_{split}"
        hr = root / f"{prefix}_HR"
        lr = root / f"{prefix}_LR_bicubic/X4"
        install_images(
            f"{DIV2K_URL}{prefix}_HR.zip",
            root,
            {f"{i:04}.png": hr / f"{i:04}.png" for i in ids},
        )
        install_images(
            f"{DIV2K_URL}{prefix}_LR_bicubic_X4.zip",
            root,
            {f"{i:04}x4.png": lr / f"{i:04}x4.png" for i in ids},
        )
        for i in ids:
            high = png_size(hr / f"{i:04}.png")
            low = png_size(lr / f"{i:04}x4.png")
            if tuple(side // 4 for side in high) != low:
                raise ValueError(
                    f"Incorrect DIV2K x4 alignment for {i:04}: {high}, {low}"
                )
        print(f"Verified {len(ids)} DIV2K {split} pairs.")


def prepare_ffhq():
    from training.face_sr.face_data import discover_ffhq

    root = Path("data/FFHQ128")
    existing = {p.name for p in root.rglob("*.png")}
    install_images(
        FFHQ_URL,
        root,
        {
            f"{i:05}.png": root / f"{i:05}.png"
            for i in range(70000)
            if f"{i:05}.png" not in existing
        },
    )
    faces = discover_ffhq(root)
    print(
        f"Verified {len(faces)} FFHQ128 images and checked for duplicates across splits."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["div2k", "ffhq"])
    args = parser.parse_args()
    try:
        if args.dataset == "div2k":
            prepare_div2k()
        else:
            prepare_ffhq()
    except requests.RequestException as error:
        parser.exit(
            1,
            f"Download failed ({type(error).__name__}). See README section 4 for offline ZIP setup.\n",
        )
