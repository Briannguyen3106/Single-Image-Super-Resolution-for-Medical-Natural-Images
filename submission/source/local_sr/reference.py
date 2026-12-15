from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ReferenceMatch:
    image: Image.Image
    image_id: str
    dataset: str
    lr_source: str
    hr_source: str
    crop_box: tuple[int, int, int, int] | None

    def metadata(self, url: str):
        return {"url": url, "width": self.image.width, "height": self.image.height,
                "image_id": self.image_id, "dataset": self.dataset,
                "lr_source": self.lr_source, "hr_source": self.hr_source,
                "crop_box": self.crop_box}


class DatasetReferences:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()

    def resolve(self, image: Image.Image, filename: str) -> ReferenceMatch | None:
        match = re.fullmatch(r"([0-9]{4})x4\.png", filename, flags=re.IGNORECASE)
        if match is None:
            return None
        image_id = match.group(1)
        found = []
        for dataset in ("train", "valid"):
            lr_path = self.root / f"DIV2K_{dataset}_LR_bicubic/X4/{image_id}x4.png"
            hr_path = self.root / f"DIV2K_{dataset}_HR/{image_id}.png"
            if not lr_path.is_file() or not hr_path.is_file():
                continue
            if not all(path.resolve().is_relative_to(self.root) for path in (lr_path, hr_path)):
                continue
            try:
                with Image.open(lr_path) as lr:
                    if lr.size != image.size or not np.array_equal(np.asarray(lr.convert("RGB")), np.asarray(image)):
                        continue
                width, height = image.width * 4, image.height * 4
                with Image.open(hr_path) as hr:
                    if not (0 <= hr.width - width < 4 and 0 <= hr.height - height < 4):
                        continue
                    crop_box = None if hr.size == (width, height) else (0, 0, width, height)
                    aligned = hr.convert("RGB")
                    if crop_box is not None:
                        aligned = aligned.crop(crop_box)
                found.append(ReferenceMatch(aligned, image_id, dataset,
                                            lr_path.relative_to(self.root).as_posix(),
                                            hr_path.relative_to(self.root).as_posix(), crop_box))
            except (OSError, ValueError):
                continue
        return found[0] if len(found) == 1 else None
