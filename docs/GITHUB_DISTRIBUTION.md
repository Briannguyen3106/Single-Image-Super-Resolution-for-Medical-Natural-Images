# GitHub distribution

Target: https://github.com/Briannguyen3106/Single-Image-Super-Resolution-for-Medical-Natural-Images .

The current root application and three small audited inference checkpoints are the runnable public entry point. The checkpoint files in `models/` are byte-identical to the selected local generators; their manifest preserves hashes, selected steps and run IDs. Historical local `outputs/` paths are provenance, not additional downloads needed for web inference.

The repository includes current source/notebooks, historical source under `archive/`, report PDF/LaTeX/figures, selected evaluation CSV/JSON and documentation. It excludes raw/prepared datasets, complete session archives, training/resume weights, environments/caches and repeated generated web outputs. Only the three explicit `models/*.pt` exceptions are tracked. No source dataset is relicensed as this project's property.

Large local audit payloads are not available from Git paths even when a historical MD links to them. The selected result tables/figures are under `submission/results` and the latest face results are summarized in the run documentation/report. Full training reproduction also requires the Inputs listed in the corresponding training README. The MRI handoff is a plan, not a trained result.

`submission/source` and its package manifest are historical. Their excluded data/output files remain on the author's computer. Run the current app from the repository root. The report's build intermediates and downloaded source-paper PDFs are omitted; required report figure assets and references are retained. Rebuilding with the supplied LaTeX source does not require rerunning training.

`.gitattributes` preserves bytes instead of applying platform line-ending conversions, so checkpoint and source provenance checks remain meaningful. A changed source or model file requires a new verified digest; never edit a manifest merely to hide a mismatch.

Publishing procedure: verify the destination branch before pushing; stage source plus explicit selected assets; check sizes, model hashes, probable credentials and functional tests; commit; push without force; compare remote and committed HEAD. Preserve all local datasets and historical results. Never commit personal access tokens or Kaggle credentials.

Commit identity for this publication: `Brian Nguyen <176006835+Briannguyen3106@users.noreply.github.com>`. Commits are created with the Git CLI under that author/committer, without an automated co-author trailer. The existing21commits retain their original Brian Nguyen attribution; historical author identities are not rewritten. The original project `.git` is read-only in the agent environment, so an isolated checkout imports the original history through a local Git bundle. No force push or original-history rewrite is used.

## Manual publication ready

From the original project folder, double-click `publish_github.cmd`, or run `python tools/publish_github.py` in a normal terminal. The script checks candidates and model hashes, verifies the target repository, sets only repository-local Git identity, then runs `git add`, `git commit` and `git push`. Complete the normal GitHub sign-in if prompted. The verified noreply identity is Brian Nguyen's, and no Codex co-author is inserted. A non-fast-forward push is allowed to fail; the script does not overwrite remote history. `--check` performs only read-only preflight.

The prepared isolated commit `ccaa067fdccfe84a9f6124a12684ddb4be2deb25` has not been pushed: Git CLI authentication is unavailable in the agent environment. The user-run script instead commits the latest prepared source in the original repository, including the publication scripts themselves. The isolated commit and21original commits are also preserved in a local ignored publication bundle; there is no need to use that temporary checkout for the manual workflow.
