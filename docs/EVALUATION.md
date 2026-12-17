# Evaluation Summary & Protocols

Full quantitative results, 95% confidence intervals, visual comparisons, and benchmarks are published in [report.pdf](../submission/report/report.pdf).

## 1. Natural Images (DIV2K Official Validation, n = 100)

| Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| Bicubic ×4 | 26.6952 | 0.7527 | 0.4089 |
| SRResNet (`best995k`) | **29.0144** | **0.8206** | 0.2705 |
| SRGAN (`best145k`) | 26.7370 | 0.7492 | **0.1254** |
| SRGAN-Face (`50k`) | 27.2634 | 0.7666 | 0.1364 |

- Artifacts: [quality_summary.json](../submission/results/evaluation/quality_summary.json), [quality_per_image.csv](../submission/results/evaluation/quality_per_image.csv), [quality_config.json](../submission/results/evaluation/quality_config.json), [recorded_validation.csv](../submission/results/evaluation/recorded_validation.csv).
- Evaluation script: [tools/evaluate_project.py](../tools/evaluate_project.py).

## 2. Facial Structure Adaptation & Controlled Ablation (FFHQ128 Test, n = 5,000)

| Method | Face NME ↓ | LR 12 | LR 16 | LR 24 | LR 32 | Face PSNR ↑ | Face SSIM ↑ | Face LPIPS ↓ | DIV2K LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SRGAN (`145k`, base) | 0.03062 | 0.05960 | 0.03286 | 0.01784 | 0.01221 | 23.67 | 0.7190 | **0.06971** | **0.1254** |
| SRResNet (`995k`, DIV2K L1) | 0.02288 | 0.03982 | 0.02516 | 0.01541 | 0.01113 | **25.66** | **0.8015** | 0.14865 | 0.2705 |
| SRGAN-Face (20k, no landmark loss) | 0.01921 | 0.03060 | 0.02177 | **0.01417** | **0.01028** | 25.58 | 0.7986 | 0.10345 | 0.1335 |
| **SRGAN-Face (`λ_hm = 0.05`, 50k)** | **0.01833** | **0.02767** | **0.02077** | 0.01446 | 0.01044 | 25.37 | 0.7909 | 0.10811 | 0.1364 |

- Artifacts: [final_report.json](../submission/results/face50k/final_report.json), [face_ablation/summary.json](../submission/results/face_ablation/summary.json).
- Ablation script: [tools/run_face_ablation.py](../tools/run_face_ablation.py).

## 3. Brain MRI 2.5D Track (IXI T1 Held-Out Test, 60 Patients / 7,059 Slices)

| Method | PSNR_roi (dB) ↑ | PSNR_full ↑ | SSIM_roi ↑ | DISTS ↓ | HFEN ↓ | FSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bicubic ×4 | 23.10 | 24.37 | 0.7158 | 0.2269 | 0.7021 | 0.8130 | 0.3266 |
| k-Space Zero-Fill (1/4) | 23.84 | 24.97 | 0.6867 | 0.2244 | 0.6283 | 0.8227 | 0.2972 |
| SRResNet-DIV2K (0-shot) | 25.43 | 26.70 | 0.8120 | 0.1910 | 0.4746 | 0.8639 | 0.1817 |
| SRGAN-DIV2K (0-shot) | 23.18 | 24.45 | 0.7285 | 0.1589 | 0.5875 | 0.8536 | 0.1127 |
| **SRResNet-MRI (2.5D, 60k)** | **26.56** | **27.83** | **0.8553** | 0.1681 | **0.4034** | **0.9017** | 0.1511 |
| **SRGAN-MRI (2.5D, 20k)** | 25.39 | 26.66 | 0.8142 | **0.0911** | 0.4447 | 0.9010 | **0.0582** |

- Artifacts: [summary.json](../submission/results/mri/summary.json), [site_summary.csv](../submission/results/mri/site_summary.csv), [srresnet_history.json](../submission/results/mri/srresnet_history.json), [srgan_history.json](../submission/results/mri/srgan_history.json).
- Pipeline code: [training/mri_sr/evaluate_mri.py](../training/mri_sr/evaluate_mri.py).

## 4. Latency, Tiling Equivalence & Memory Benchmarks

- Laptop RTX 2050 (5 repeats, all 4 natural methods): [benchmark_summary.csv](../submission/results/evaluation/face50k_benchmark/benchmark_summary.csv), [benchmark_samples.csv](../submission/results/evaluation/face50k_benchmark/benchmark_samples.csv).
- Desktop RTX 4090 (30 repeats + tiled core 192 / halo 48 + exact `max|Δ| = 0.0` verification + GFLOPs/MACs + 2.5D MRI slice timing): [rigorous_benchmark_rtx4090.json](../submission/results/evaluation/rigorous_benchmark_rtx4090.json) via [tools/benchmark_rigorous.py](../tools/benchmark_rigorous.py).
