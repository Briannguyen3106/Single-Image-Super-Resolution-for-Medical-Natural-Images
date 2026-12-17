from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
import pytest

from training import prepare_data


def png(size):
    stream = BytesIO()
    Image.new("RGB", size, "blue").save(stream, "PNG")
    return stream.getvalue()


def test_div2k_archive_layout_and_repeat_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    downloads = Path("data/downloads")
    downloads.mkdir(parents=True)
    for split, ids in (("train", range(1, 801)), ("valid", range(801, 901))):
        for suffix, name, size in (
            ("HR", "{:04}.png", (29, 23)),
            ("LR_bicubic_X4", "{:04}x4.png", (7, 5)),
        ):
            archive = downloads / f"DIV2K_{split}_{suffix}.zip"
            pixels = png(size)
            with ZipFile(archive, "w") as z:
                for i in ids:
                    z.writestr("nested/" + name.format(i), pixels)
                z.writestr("../../unrelated.txt", "ignored")
    monkeypatch.setattr(
        prepare_data.requests,
        "get",
        lambda *a, **kw: pytest.fail("unexpected download"),
    )
    prepare_data.prepare_div2k()
    assert Path("data/DIV2K/DIV2K_valid_LR_bicubic/X4/0900x4.png").is_file()
    assert not list(tmp_path.rglob("unrelated.txt"))
    for archive in downloads.glob("*.zip"):
        archive.unlink()
    prepare_data.prepare_div2k()
    Image.new("RGB", (4, 5)).save("data/DIV2K/DIV2K_train_LR_bicubic/X4/0001x4.png")
    with pytest.raises(ValueError, match="alignment"):
        prepare_data.prepare_div2k()


def test_download_only_installs_requested_images(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stream = BytesIO()
    with ZipFile(stream, "w") as z:
        z.writestr("thumbnails128x128/00000.png", png((128, 128)))
        z.writestr("thumbnails128x128/00001.png", png((128, 128)))
    response = prepare_data.requests.Response()
    response.status_code = 200
    response.raw = BytesIO(stream.getvalue())
    monkeypatch.setattr(prepare_data.requests, "get", lambda *a, **kw: response)
    root = Path("data/FFHQ128")
    files = {f"{i:05}.png": root / f"{i:05}.png" for i in range(2)}
    root.mkdir(parents=True)
    files["00000.png"].write_bytes(png((3, 4)))
    prepare_data.install_images(prepare_data.FFHQ_URL, root, files)
    assert prepare_data.png_size(files["00000.png"]) == (3, 4)
    assert prepare_data.png_size(files["00001.png"]) == (128, 128)
