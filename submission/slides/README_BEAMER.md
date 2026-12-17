# Building the 16:9 Beamer presentation

From this directory, run `latexmk -pdf -halt-on-error -no-shell-escape project28_beamer.tex` with a full TeX Live or MiKTeX installation. On Windows, `build_beamer.ps1` runs the same build. The checked-in assets are sufficient for compilation.

The 18 main slides cover the problem, datasets, natural models, face adaptation, single-image MRI, the live demo and conclusions. Backups B1–B4 cover IXI sites, face ablation, natural-image retention and runtime.

Use the built-in IXI019 sample for the demo. The offline table uses normalized inputs, while the separate deployment simulation rounds input and output to eight bits. CPU runner timings exclude HTTP. The local API timings include upload and download.

To refresh MRI figures, run `python tools/render_mri_figures.py` from the repository root after preparing IXI. The figure script uses the packaged checkpoint, paired HDF5 images, built-in sample and saved validation history.

Use [presenter mode](README.md) for the bilingual speaker notes. The 2.37 s screenshot comes from a separate interactive run. The controlled RTX 4090 (Linux) service benchmark includes HTTP upload, polling and PNG download for the natural models and the single-slice MRI model.
