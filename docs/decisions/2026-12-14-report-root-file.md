# LaTeX root selection while editing references

The user's latest `submission/report/report.log` identifies the compiler input as
`references.tex`, followed by `Environment thebibliography undefined` at line 1.
The included bibliography was being compiled as a standalone document, without
the class and packages declared by `main.tex`.

Added `% !TEX root = main.tex` to references and `% !TEX root = ../main.tex` to
each of the ten files under `sections/`. The installed LaTeX Workshop 10.20.1
root finder checks this directive before active-document and workspace search.
Its exact root-comment regex resolves all eleven included files to the report's
existing `main.tex`. The bibliography entries and report text are preserved.

README now explains building from an included file and rebuilding to clear an
old diagnostic. The standalone failure log is preserved under `build/root_fix/`.
Verification compiles the actual main source from an isolated working directory,
using the clean auxiliary data from the last successful report build. The final
audit is recorded in `submission/report/validation.json`.

No training, inference, notebook, or benchmark is involved.
