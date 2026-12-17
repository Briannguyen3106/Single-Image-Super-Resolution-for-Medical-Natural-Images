# Project 28 — LaTeX Beamer presentation

The English 16:9 presentation follows the supplied 17-slide outline, with
7 backup frames (B1–B7). It uses the current report and recorded results in
the repository. The previous PowerPoint deck is left unchanged.

## Files

- `project28_beamer.tex`: editable source, including native LaTeX equations,
  tables, TikZ diagrams, source references, and private speaker notes
- `beamer_assets/`: cropped report figures and a PSNR curve derived from the
  recorded SRResNet validation history
- `prepare_beamer_assets.py`: regenerate those derived figures, if needed
- `build_beamer.ps1`: compile the Beamer presentation
- `project28_beamer.pdf`: generated slide deck (after a successful build)

## Compile

From the repository root, in PowerShell or Git Bash:

```powershell
powershell -ExecutionPolicy Bypass -File "./submission/slides/build_beamer.ps1"
```

Alternatively, open the repository root or `submission/slides` in VS Code,
then open `project28_beamer.tex`. Press `Ctrl+Alt+B` to build and `Ctrl+Alt+V`
to preview `project28_beamer.pdf`. Saving the source also triggers a build.
The repository-root configuration supports both the report and the Beamer deck.

The required dependencies are MiKTeX (Beamer, AMS math, graphicx,
booktabs, tabularx, TikZ/PGF, PSNFSS Helvetica), Perl and latexmk. The
already-generated assets are included. Only regenerating the assets requires
Python, Pillow and Matplotlib.

## Present

- Main talk: frames 1–17, about 19 minutes, including a 3-minute demo.
- Q&A: backup B1–B7 after the conclusion.
- Speaker notes are in `\note{...}` blocks and are hidden in the audience PDF.
- Before the demo, launch the local web app and warm up the models. The slide
  contains the report's real screenshots as a visual fallback; a backup video
  should be recorded separately if desired.
- MRI offline scores use real adjacent-slice context; the web interface
  repeats one uploaded slice in the three input channels.
