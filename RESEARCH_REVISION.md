# Research revision 2 — implementation fixes

Use `painted_by_the_song_colab.ipynb` (or the separately provided identical notebook) with this archive. Upload `painted-by-the-song-code-research-v2.zip` into the top level of My Drive. Back up an existing project before setting `ALLOW_CODE_REFRESH=True` if the installed version differs. Existing output runs are not overwritten. Restart the runtime if replacing imported modules.

## Changes
- `components.py`: preserve smoothing length for even windows, skip impossible K-means/silhouette fits, reject nonfinite and irregular trajectories rather than silently assuming uniform time.
- `weighting.py`: duration fallback for fully neutral signals, valid short peak/end windows, explicit validation of normalizations.
- `mapping.py`, `mapping_v1.py`: exclude zero-weight components and reject invalid weights. The historical mapping is otherwise retained.
- `regions.py`: zero-weight moods no longer receive regions; reserve a dominant region and, where possible, one for each positive component. Insufficient region capacity is reported rather than crashing. Correct compositing normalization and rounding; report achieved areas, missing components and region count. Foreground priority remains a heuristic; its allocation is not a constrained global optimum.
- `predictor.py`: fit standardization within grouped cross-validation folds; final scaler is fitted on all training songs only. Disable MLP's random window-level early stopping (fixed iteration limit). No predictor checkpoint is included; retrain for revised scores.
- Notebook: genuine colour-only matched rendering, explicit seed and width, save region allocation diagnostics, audit all 26 supplied trajectories, retain prior experiment and optional extensions. The tone method blends parameters while region method blends rendered pixels; method comparisons do not isolate only spatial placement.

## Verification
`python -m unittest discover -s tests -v` passes ten CPU tests (see `test_results.txt`). Notebook format and Python syntax validated. All 112 images in Experiment B (108 conditions + 4 neutral controls) and 64 region allocation records were generated using actual project code at 128px width. The 512px CPU run completed one source image and timed out partway through the second; use 128px for smoke testing and 512px for the intended experiment, reporting resolution explicitly. All 4 synthetic and 22 selected DEAM trajectories passed the audit. CLIP, SAM, Depth Anything, diffusion, CLAP audio extraction and training on full DEAM, and the full Colab notebook have not been executed here. The bundled DEAM excerpt annotations are not audio. No perceptual validation or performance claim is established by these tests.
