# Project 28 presentation

Use the [audience PDF](project28_beamer.pdf) or [PowerPoint](project28_slides.pptx). The [speaker script](PRESENTATION_SCRIPT.md) covers 18 main slides and four Q&A slides. The [Beamer source](project28_beamer.tex) is editable.

For presenter view, use [English notes](Project28_Presenter.pdf) or [Vietnamese notes](Project28_Presenter_VI.pdf) in Pympress with `--notes=bottom`. The audience sees the upper half. The lower half contains the private script. From this directory, run `python build_presenter.py` and `python build_presenter.py --vi` after changing the audience slides or scripts.

The audience PDF uses the feature branch's compiled opening frames and face ablation slide, with the face NME percentage corrected using unrounded scores. The other frames were rendered from their LaTeX content using a standalone layout. The offline TeX cache lacks the Beamer class. A full Beamer build can differ slightly in typography. See [build instructions](README_BEAMER.md).

PowerPoint uses one high-resolution image per slide with speaker notes. Edit the LaTeX source and rebuild the PDF before exporting. Install Poppler and Node.js, then run these commands in this directory.

~~~sh
npm install --no-save --package-lock=false pptxgenjs@4.0.1
node make_slides.mjs
~~~
