# Project 28 presentation

Use the [audience PDF](project28_beamer.pdf) or [PowerPoint](project28_slides.pptx). The [speaker script](PRESENTATION_SCRIPT.md) covers 18 main slides and four Q&A slides. The [Beamer source](project28_beamer.tex) is editable.

The local PDF preserves the first 12 previously compiled frames and renders the updated frames from their LaTeX content using a standalone layout. The offline TeX cache lacks the Beamer class. A full Beamer build can differ slightly in typography. See [build instructions](README_BEAMER.md).

PowerPoint uses one high-resolution image per slide with speaker notes. Edit the LaTeX source and rebuild the PDF before exporting. Install Poppler and Node.js, then run these commands in this directory.

~~~sh
npm install --no-save --package-lock=false pptxgenjs@4.0.1
node make_slides.mjs
~~~
