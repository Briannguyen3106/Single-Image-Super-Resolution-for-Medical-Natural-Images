"""Verified-source GAN/text components. No download, model execution or training on import."""
import math
import unicodedata
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def frozen(module):
    return module.eval().requires_grad_(False)


class PerceptualVGG(nn.Module):
    """Same RGB/ImageNet normalization and conv5_4 BEFORE ReLU as project MSRGAN."""
    def __init__(self, weights):
        super().__init__()
        from torchvision.models.vgg import make_layers, cfgs
        self.features = make_layers(cfgs["E"])[:35]
        self.features.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        frozen(self.features)
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, image):
        return self.features((image.float() - self.mean) / self.std)


def load_lpips(backbone, calibration):
    """Official LPIPS0.1.4; load the ORIGINAL AlexNet trunk without downloading its unused classifier."""
    import lpips
    metric = lpips.LPIPS(net="alex", version="0.1", pnet_rand=True, pretrained=True,
                         model_path=str(calibration), verbose=False)
    features = torch.load(backbone, map_location="cpu", weights_only=True)
    trunk = {key: features[key.split(".", 1)[1]] for key in metric.net.state_dict()}
    metric.net.load_state_dict(trunk, strict=True)
    for key, value in metric.net.state_dict().items():
        if not torch.equal(value, trunk[key]):
            raise ValueError("LPIPS AlexNet trunk loading failed")
    return frozen(metric)


def label_text(text):
    return unicodedata.normalize("NFC", str(text)).strip()


def word_rois(images, records, width=384):
    """Differentiable focus-word crop. Never label the entire context patch as one word."""
    rois, indices = [], []
    for index, record in enumerate(records):
        if record is None:
            continue
        box = record["focus_bbox_hr_xyxy"]
        left, top = max(0, math.floor(box[0]) - 1), max(0, math.floor(box[1]) - 1)
        right = min(images.shape[-1], math.ceil(box[2]) + 1)
        bottom = min(images.shape[-2], math.ceil(box[3]) + 1)
        if not (0 <= left < right <= images.shape[-1] and 0 <= top < bottom <= images.shape[-2]):
            raise ValueError("Invalid focus-word ROI")
        patch = images[index:index+1, :, top:bottom, left:right].float().clamp(0, 1)
        gray = .299 * patch[:, 0:1] + .587 * patch[:, 1:2] + .114 * patch[:, 2:3]
        # EasyOCR's public config uses imgH=64 (AlignCollate's default32 is NOT the Reader setting).
        resized_width = min(width, max(4, math.ceil(64 * (right - left) / (bottom - top))))
        gray = F.interpolate(gray, size=(64, resized_width), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        if resized_width < width:
            gray = F.pad(gray, (0, width - resized_width, 0, 0), mode="replicate")
        rois.append((gray - .5) / .5)
        indices.append(index)
    if not rois:
        return images.new_empty((0, 1, 64, width), dtype=torch.float32), indices
    return torch.cat(rois), indices


class FrozenRecognizer(nn.Module):
    """EasyOCR generation2 original weights. FP32 native LSTM keeps the frozen OCR differentiable."""
    def __init__(self, weights, characters):
        super().__init__()
        from easyocr_recognizer import Model
        self.characters = characters
        self.indices = {char: index + 1 for index, char in enumerate(characters)}
        self.network = Model(input_channel=1, output_channel=256, hidden_size=256, num_class=len(characters) + 1)
        original = torch.load(weights, map_location="cpu", weights_only=True)
        state = {key.removeprefix("module."): value for key, value in original.items()}
        self.network.load_state_dict(state, strict=True)
        frozen(self.network)

    def forward(self, rois):
        # Do not use EasyOCR Reader/readtext: those APIs detach/PIL-convert and disable autograd.
        network = self.network
        visual = network.FeatureExtraction(rois.float())
        visual = network.AdaptiveAvgPool(visual.permute(0, 3, 1, 2)).squeeze(3)
        # cuDNN RNN backward is unavailable in eval mode. Keep BatchNorm fixed, use native RNN only here.
        if torch.is_grad_enabled() and visual.requires_grad:
            with torch.backends.cudnn.flags(enabled=False):
                sequence = network.SequenceModeling(visual)
        else:
            sequence = network.SequenceModeling(visual)
        return network.Prediction(sequence.contiguous()).float()

    def supports(self, text):
        text = label_text(text)
        return bool(text) and all(char in self.indices for char in text)

    def content_loss(self, sr, records):
        usable = [record if record is not None and self.supports(record["focus_text"]) else None for record in records]
        rois, indices = word_rois(sr, usable)
        if not indices:
            return sr.float().sum() * 0, {"eligible": 0, "unsupported": sum(r is not None for r in records)}
        logits = self(rois)
        texts = [label_text(records[index]["focus_text"]) for index in indices]
        feasible = [i for i, text in enumerate(texts) if len(text) + sum(a == b for a, b in zip(text, text[1:])) <= logits.shape[1]]
        if not feasible:
            return sr.float().sum() * 0, {"eligible": 0, "unsupported": 0, "ctc_too_long": len(indices)}
        lengths = torch.tensor([len(texts[i]) for i in feasible], dtype=torch.long)
        targets = torch.tensor([self.indices[char] for i in feasible for char in texts[i]], dtype=torch.long, device=sr.device)
        log_probs = logits[feasible].log_softmax(2).permute(1, 0, 2).contiguous()
        with torch.backends.cudnn.flags(enabled=False):
            loss = F.ctc_loss(log_probs, targets, torch.full_like(lengths, logits.shape[1]), lengths,
                              blank=0, reduction="mean", zero_infinity=False)
        return loss, {"eligible": len(feasible), "unsupported": sum(r is not None and not self.supports(r["focus_text"]) for r in records),
                      "ctc_too_long": len(indices) - len(feasible)}

    @torch.inference_mode()
    def recognize(self, images, records):
        usable = [r if r is not None and self.supports(r["focus_text"]) else None for r in records]
        rois, indices = word_rois(images, usable)
        results = [None] * len(records)
        if indices:
            codes = self(rois).argmax(2).cpu().tolist()
            for index, sequence in zip(indices, codes):
                previous, text = None, []
                for code in sequence:
                    if code and code != previous:
                        text.append(self.characters[code - 1])
                    previous = code
                results[index] = "".join(text)
        return results


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j-1] + (ca != cb)))
        previous = current
    return previous[-1]


def ocr_errors(expected, actual):
    expected, actual = label_text(expected), label_text(actual)
    return {"edit_errors": edit_distance(expected, actual), "characters": len(expected),
            "word_error": int(expected != actual), "casefold_edit_errors": edit_distance(expected.casefold(), actual.casefold()),
            "prediction": actual, "target": expected}


def pixel_metrics(hr, sr):
    """Same PRIMARY full-image float protocol used in the project's existing evaluation."""
    from skimage.metrics import structural_similarity
    mse = float(np.mean((hr.astype(np.float64) - sr.astype(np.float64)) ** 2))
    _, mapping = structural_similarity(hr, sr, data_range=1., channel_axis=-1,
        gaussian_weights=True, sigma=1.5, win_size=11, use_sample_covariance=False,
        K1=.01, K2=.03, full=True)
    return {"PSNR_dB": float("inf") if mse == 0 else -10 * math.log10(mse),
            "SSIM": float(np.mean(mapping, dtype=np.float64))}


@torch.inference_mode()
def tiled_prediction(model, low, device, core=192, halo=48):
    height, width = low.shape[:2]
    output = np.empty((height * 4, width * 4, 3), dtype=np.float32)
    for top in range(0, height, core):
        for left in range(0, width, core):
            bottom, right = min(top + core, height), min(left + core, width)
            y0, x0, y1, x1 = max(0, top-halo), max(0, left-halo), min(height, bottom+halo), min(width, right+halo)
            tensor = torch.from_numpy(np.ascontiguousarray(low[y0:y1, x0:x1].transpose(2, 0, 1))).unsqueeze(0).to(device)
            predicted = model(tensor.float())[0, :, (top-y0)*4:(bottom-y0)*4, (left-x0)*4:(right-x0)*4]
            output[top*4:bottom*4, left*4:right*4] = predicted.float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return output


def preservation_eligible(baseline, candidate):
    """Do not replace a texture model using only a higher PSNR; require OCR AND perceptual retention."""
    checks = {
        "complete_validation": candidate["coverage"] == baseline["coverage"],
        "natural_lpips_preserved": candidate["DIV2K_full"]["LPIPS"] <= baseline["DIV2K_full"]["LPIPS"] + 1e-6,
        "text_lpips_preserved": all(candidate[g]["LPIPS"] <= baseline[g]["LPIPS"] + 1e-6 for g in ("LR_bicubic", "LR_degraded")),
        "text_CER_improved": candidate["text_CER"] < baseline["text_CER"],
        "OCR_coverage_same": candidate["ocr_coverage"] == baseline["ocr_coverage"],
    }
    return all(checks.values()), checks


def check_baseline_reference(reference, measured):
    """Use the existing G145k full-image results to catch changed data/color/metric pipelines before training."""
    tolerances={"PSNR_dB":.01,"SSIM":1e-4,"LPIPS":1e-4}
    delta={key:measured["DIV2K_full"][key]-reference[key] for key in tolerances}
    if any(abs(delta[key])>limit for key,limit in tolerances.items()):
        raise ValueError("G145k baseline not reproduced under the existing full-image protocol: "+str(delta))
    return {"passed":True,"deltas":delta,"tolerances":tolerances}
