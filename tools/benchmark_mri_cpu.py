"""Measure the packaged single-image runner without HTTP or PNG coding."""
from pathlib import Path
import hashlib
import argparse
import json
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from local_sr.inference import SRRunner
from tools.benchmark_rigorous import count_macs_flops


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--method", choices=("srresnet_mri_2d","srgan_mri_2d"), default="srresnet_mri_2d")
    args=parser.parse_args()
    torch.set_num_threads(1)
    sample = ROOT / "local_sr/static/assets/ixi_t1_sample_lr.png"
    image = Image.open(sample).convert("RGB")
    runner = SRRunner("cpu", method=args.method)
    model = runner.load()
    sizes = [64, 128]
    costs = [dict(input_size=n, **count_macs_flops(model, (1, 1, n, n))) for n in sizes]
    samples = []
    for i in range(35):
        start = time.perf_counter()
        output = runner.run(image, lambda *_: None)
        elapsed = (time.perf_counter() - start) * 1000
        assert output.size == (256, 256)
        if i >= 5:
            samples.append(elapsed)
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    print(json.dumps(dict(scope=__doc__, cpu=cpu, torch=torch.__version__, threads=1,
                          checkpoint_sha256=hashlib.sha256(runner.spec["checkpoint"].read_bytes()).hexdigest(),
                          input=str(sample.relative_to(ROOT)), input_size=image.size, output_size=output.size,
                          method=args.method, warmups=5, samples_ms=samples, median_ms=float(np.median(samples)),
                          p95_ms=float(np.percentile(samples, 95)), complexity=costs), indent=2))


if __name__ == "__main__":
    main()
