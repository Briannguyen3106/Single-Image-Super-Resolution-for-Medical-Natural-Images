# SRGAN-Face: geometry-guided domain adaptation

Fine-tune the DIV2K SRGAN 145k generator using paired FFHQ128 images, frozen FAN68 landmark heatmap guidance, VGG19 features, L1 pixel loss and frozen natural-image retention. An independent frozen WFLW98 landmark detector measures NME.

## Train from 0 to 50k

Use **[lesson_26_srgan_face_0_to_50k_kaggle.ipynb](../../lesson_26_srgan_face_0_to_50k_kaggle.ipynb)**. Follow [the dataset setup](../../data/README.md#2-ffhq128-and-face-adaptation) to obtain and verify FFHQ128, DIV2K and the exact training assets. Attach the input folders to Kaggle and enable GPU. The notebook starts with the selected DIV2K SRGAN and switches from the first 20k recipe to the 30k continuation automatically. It supports resuming an interrupted Kaggle session without a separate notebook.

The original code is preserved in face_workflow.py, continuation.py, policy.py, face_data.py, face_models.py and face_evaluation.py. The original configurations and exact historical 20k parent resume state are in repro/. The included 20k parent is optional; the notebook defaults to training a new parent from zero face updates, then binds continuation to the newly completed parent.

The original runs used GPU T4 and the environment versions recorded in repro/run_config_20k.json and repro/run_config_50k.json. Different hardware/software may alter numerical results; a resumed session must retain its matching source, inputs and runtime identity.

## Controlled comparison

SRGAN-Face (20k, no landmark loss) is a fine-tune with the heatmap loss weight set to zero. Reproduce the comparison using [tools/run_face_ablation.py](../../tools/run_face_ablation.py). The original comparison uses different forward precision for the no-landmark-loss and guided runs, so it cannot isolate the causal effect of landmark loss alone.
