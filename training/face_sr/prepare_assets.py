"""Prepare the frozen feature and landmark models used in face adaptation."""

from pathlib import Path
import shutil

import lpips
import torch
from torchvision.models import AlexNet_Weights, VGG19_Weights, alexnet, vgg19

from .face_models import Guidance, IndependentLandmarks, VGGFeatures, load_lpips


def main():
    root = Path("outputs/pretrained/face_sr")
    root.mkdir(parents=True, exist_ok=True)
    sources = {
        "fan68.pth": "https://www.adrianbulat.com/downloads/python-fan/2DFAN4-11f355bf06.pth.tar",
        "fan98.pth": "https://github.com/xinntao/facexlib/releases/download/v0.1.0/alignment_WFLW_4HG.pth",
    }
    for name, url in sources.items():
        if not (root / name).exists():
            torch.hub.download_url_to_file(url, str(root / name))
    Guidance(root / "fan68.pth")
    IndependentLandmarks(root / "fan98.pth")
    torch.save(
        vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:17].state_dict(),
        root / "vgg19_block3.pth",
    )
    torch.save(
        alexnet(weights=AlexNet_Weights.IMAGENET1K_V1).features.state_dict(),
        root / "alexnet_features.pt",
    )
    shutil.copyfile(
        Path(lpips.__file__).parent / "weights/v0.1/alex.pth",
        root / "lpips_alex_v01.pth",
    )
    VGGFeatures(root / "vgg19_block3.pth")
    load_lpips(root)


if __name__ == "__main__":
    main()
