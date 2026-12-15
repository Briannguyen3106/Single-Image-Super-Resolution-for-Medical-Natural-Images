# Face-Structure Fine-Tuning (`training/face_sr/`)

Reference implementation for the 50k `SRGAN-Face` (`srgan_face50k`) fine-tune from `SRGAN best145k`, using frozen 68-point FAN landmark heatmap guidance (`fan68_arch.py`), multi-level VGG19 features, L1 pixel loss, and frozen `G0` natural-image retention, evaluated with an independent 98-point WFLW landmark model (`fan98_arch.py`).

## Key Modules
- `face_data.py`: Deterministic FFHQ128 (60k train / 5k val / 5k test across `LR 12/16/24/32`) and DIV2K natural retention sampling.
- `face_models.py`: Frozen FAN68/WFLW98 landmark extractors, perceptual loss, and tiled inference helpers.
- `face_workflow.py` & `face_evaluation.py`: Microbatch training loop and 5,000-face + 100-DIV2K evaluation logic.
- `test_face_recipe.py`: Unit tests for the face-adaptation recipe.
- Controlled ablation (`SRResNet 995k` + `λ_hm = 0` control): see [tools/run_face_ablation.py](../../tools/run_face_ablation.py).
- Packaged inference checkpoint & SHA256: [models/manifest.json](../../models/manifest.json).
