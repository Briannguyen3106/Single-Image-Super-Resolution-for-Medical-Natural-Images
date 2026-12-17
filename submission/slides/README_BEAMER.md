# Project 28 — LaTeX Beamer presentation

The English 16:9 presentation follows the supplied outline, splitting face
adaptation into two slides for a total of 18 main frames and 7 backup frames
(B1-B7). It uses the current report and recorded results in
the repository. The final submission uses only this Beamer presentation.

## Files

- `project28_beamer.tex`: editable source, including native LaTeX equations,
  tables, TikZ diagrams, and speaker notes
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
Use a local LaTeX Workshop configuration if rebuilding in VS Code.

The required dependencies are MiKTeX (Beamer, AMS math, graphicx,
booktabs, tabularx, TikZ/PGF, PSNFSS Helvetica), Perl and latexmk. The
already-generated assets are included. Only regenerating the assets requires
Python, Pillow and Matplotlib.

## Present

- Main talk: frames 1-18, about 19 minutes, including a 3-minute demo.
- Q&A: backup B1–B7 after the conclusion.
- Speaker notes (where present) are in `\note{...}` blocks and are hidden in the audience PDF.
- Before the demo, launch the local web app and warm up the models. The slide
  contains the report's real screenshots as a visual fallback; a backup video
  should be recorded separately if desired.
- The 2.37 s in the web screenshot is one separate interactive run. B7 reports
  a warm HTTP upload-to-PNG median of 236.1 ms over 10 local API requests, including HTTP transport and PNG download.
  Do not compare these timings as the same measurement.
- MRI offline scores use real adjacent-slice context; the web interface
  repeats one uploaded slice in the three input channels.
