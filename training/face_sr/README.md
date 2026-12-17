# SRGAN-Face training

The packaged run `45341c03c2e84c50ca440e91` continued from `fb0a02ab3aa6650fac5fd67c`. Git revision `4d187ba` contains the original `training/face_sr/face_workflow.py`, `continue_50k/continuation.py`, `continue_50k/policy.py`, and both run records under `docs/runs/`. Their recorded training source fingerprints match the packaged checkpoint after normalizing line endings.

The [root instructions](../../README.md#53-face-adaptation-ffhq128--div2k-natural-retention) run both phases in one Python process. The original Kaggle sessions used a Tesla T4. This port uses local datasets and torchvision feature weights. Numerical equivalence has not been verified.

Each Adam update accumulates six face and two natural microbatches of two. The face loss combines pixel L1, 0.01 × VGG and 0.05 × FAN68 heatmap error. Natural retention uses L1 against frozen SRGAN. The generator uses FP16 autocast and FP32 parameters. The first cosine schedule falls from 1e-5 to 1e-6 over 20k updates. The next falls to 5e-7 over 30k more. Training carries Adam, gradient scaling and the sampling cursor across the boundary. The recorded run took 50,016 attempts for 50,000 updates.

Every 5k updates the trainer evaluates 5,000 validation faces and 50 internal DIV2K images. Starting at 20k, selection minimizes normalized face NME, face LPIPS and natural LPIPS with weights 0.70, 0.20 and 0.10 subject to structural guards. The recorded best score was 0.836499 at 50k.

Under `outputs/runs/face_sr/srgan_face50k/`, `last.pt` holds resume state, `parent20k.pt` holds the boundary generator and `best.pt` holds the selected generator. Keep the datasets and weights fixed when resuming. After selection, `final_report.json` compares the baseline, parent and selected model on 5,000 held-out faces and 100 official DIV2K validation images. Per-case CSVs and previews are under `evaluation/`.
