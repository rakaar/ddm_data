# MV93 / LED7 / Setup 3

The result-book entry is in `docs/results/2026-12-21.md`. This folder contains a read-only analysis of the behavioral logs and camera recordings. Run from the ddm_data repository root. Files in `outputs/` are generated. The ZIP in the result book includes these tables and the source directory. Extract the source directory under `fitting_aborts/` to recreate the repository layout.

## Which rows and which clock?

Use `outputs/s7_trial_video_map.csv` for lookups. The key is animal, session type, session and trial. For this subset `trial` alone is unique. The full map uses the clock fit from all usable entry events. Frame indices start at zero. First and last frames are inside the behavioral interval, inclusive. CNP and scheduled sound are nearest frames. Sound and RT are populated only on choice trials. `camera_*_s` is physical elapsed time since the recording's first frame. `start_rel_s` and `end_rel_s` are seconds since the first trial start in the session. `CNP_edge_error_ms` is logged entry minus aligned camera change for an accepted match. Empty cells indicate missing or inapplicable values. `candidate_only` marks the MV90-labeled file. `counter_gap_in_trial` flags a frame counter jump. Frame indices assume camera row i corresponds to image i. Small AVI count discrepancies make some endpoints approximate.

Use `outputs/s7_check_100.csv` to reproduce the image comparison. For this table all 100 behavioral entry times were excluded from the per-file clock fit. Look up `validation_clocks.csv` by filename. The scheduled sound frame differs by one frame between the two clock fits for trial 28567. The fixed extraction windows extend −0.18 to +3.20 camera seconds around scheduled sound and may continue beyond trial end. They never use trial end or a response to set the window. RT errors are signed video minus behavior in milliseconds. The raw `timed_RT` field is in seconds and is included for comparison. The reference RT uses `1000*(timed_fix-intended_fix)`. Right vote fraction is the fraction of trees predicting right, not a calibrated probability. The control file averages alternative pairings within each draw. Draws without another trial in the same file have no control row.

## Files and validation

- `inputs/Ganon_MV93_Setup3_inventory.csv` lists the named recordings and available SLEAP outputs. `inputs/camera.jsonl` stores camera events and gaps. `inputs/extra.jsonl` keeps the alternative recording separate.
- `audit.py` matches CNP intervals and counts S7–S9 coverage. `map_s7.py` and `read_indices.py` locate the S7 frames. `sample.py` selects trials and refits the clocks without the validation entries.
- `fetch_clips.py`, `read_clips.py` and `decode.py` obtain and decode the image windows. `video_features.py`, `port_features.py`, `predict.py`, `score.py` and `check_edges.py` implement the image check and timing diagnostics. The choice check does not evaluate anatomical landmark accuracy.
- `review.py`, `figures.py` and `package.py` build the contact sheets, summary figures, selected CSVs and MV93 download under `docs/assets/results/2026-12-21/mv93_video_alignment/`. The result page, date index and MkDocs navigation link these materials.
- [ASD0018 HARP comparison](asd_harp/README.md) documents the separate prediction, scoring and figure scripts and their second download. It tests trial identity and frame errors on one ASD session. Its reference frame numbers start at one. Use the zero-based MV93 map for LED7.

## Reproduction

The raw MAT table and the standard LED7_s7, s8 and s9 CSVs must be available under `raw_data/`. `inputs/` contains the Ganon inventory, pre-extracted changes and counter gaps for MV93, and the August 22 alternative metadata. `read_camera.py` documents the remote timestamp extraction. The full frame index lookup and clips require authorized SSH access to Ganon and its original files. The remote commands use the ddm_data virtual environment on Ganon and ffmpeg / ffprobe on its PATH. No account credentials are stored. Set MV93_SOCKET only to reuse an existing SSH control connection. If needed, set MV93_FFMPEG to the local ffmpeg executable. Use a fresh cache when changing requests.

```bash
D=fitting_aborts/mv93_video_alignment
export MV93_CACHE="$(mktemp -d)"
export OPENBLAS_NUM_THREADS=1
.venv/bin/python "$D/map_s7.py"
.venv/bin/python "$D/sample.py"
.venv/bin/python "$D/fetch_clips.py"
.venv/bin/python "$D/decode.py"
.venv/bin/python "$D/video_features.py"
.venv/bin/python "$D/port_features.py"
.venv/bin/python "$D/predict.py"
.venv/bin/python "$D/score.py"
.venv/bin/python "$D/check_edges.py"
.venv/bin/python "$D/review.py"
.venv/bin/python "$D/figures.py"
.venv/bin/python "$D/package.py"
```

Both map_s7.py and sample.py run audit.py. Its S7–S9 summary uses the full set of anchors. sample.py then refits the S7 clocks for validation. Predictions use only the request identifiers, decoded images, relative frame times, and the separate calibration table. The other 100 responses are opened at scoring. The random sample and predictions were rerun with the same cached frames and compared byte for byte. The original run used scikit-learn 1.5.2. The 448 cached clips, grayscale arrays and features take about 4.1 GB. They are outside the result book. Remote files are read without modification.
