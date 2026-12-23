# MV93 · S7 · Final tracking pass

22 December 2026 · LED7 · Setup 3 · animal 93 · LED off

## Which data to use

Of the 275 unresolved trials from the previous pass, 130 gained continuous displacement estimates near the center, 134 have only an outer fitting, eight have a separately checked close-up feature, and three remain partial. No extra absolute centers were certified. All earlier measurements are unchanged.

Use **center_paths.csv.gz** for absolute headpiece position. Use **movement_paths.csv.gz** for the larger displacement analysis, and repeat without audit flags and on the center subset alone. Use each outer-fitting file separately for a sensitivity analysis across sessions. A rotation can move an outer fitting even when the center barely moves. Pooling different landmarks in one displacement or speed curve can create a spurious difference. The eight zoom tracks are exploratory.

| RT in ms | Mapped | Center | Center-region movement including centers | Extra outer only | Extra zoom only | At least one continuous feature | Partial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–200 | 4,720 | 4,573 | 4,651 | 64 | 4 | 4,719 | 1 |
| >200–350 | 2,418 | 2,249 | 2,371 | 44 | 3 | 2,418 | 0 |
| >350–600 | 1,286 | 1,179 | 1,257 | 26 | 1 | 1,284 | 2 |
| All | 8,424 | 8,001 | 8,279 | 134 | 8 | 8,421 | 3 |

The >200–350 ms band is a descriptive window near the second RT bump. It does not identify a latent trial type. In that band, 2,360 have unflagged center-region movement. Across all RTs there are 8,247 such trials. These are counts of coverage, with no ground-truth accuracy estimate for MV93.

## Trial and coordinate definitions

The original 8,424 video-mapped S7 trials from 27 sessions were retained. They include valid left and right choices, correct and incorrect, LED_trial zero or missing, training level 16, repeat code 0, 2 or missing, and 0 ≤ RT ≤ 600 ms. RT is 1,000 × (timed_fix − intended_fix) in ms. The interval starts at the last frame at or before scheduled sound and ends at the last frame at or before behavioral center-port withdrawal. The 600 ms limit selects trials. Playback includes extra context. Sound timing comes from the fitted behavioral and camera clocks. No microphone measurement confirms sound delivery.

Each measured frame has a zero-based camera frame number. Native 700 × 500 image coordinates increase rightward and downward in pixels. Displacement is relative to the reference frame for that trial and landmark. Each partial segment has its own origin. No interpolation, time smoothing, joining across counter gaps, or choice-based selection was used.

## Data under $MV93_RUN/recovery/extension/final_pass

| File | Intended use |
| --- | --- |
| review.html | Open locally in Chrome with the original ../../../all/images directory intact. Inspect all 275, select a landmark or its interrupted segments, step through frames, play, or filter by session, RT, coverage or flags. The green ring follows the selected feature. Orange marks the raw DLC center even when a different feature is selected. |
| trial_index.csv, decisions_275.csv | All mapped trials and the 275 reviewed here. The coverage column is mutually exclusive. The tier and has_motion columns refer to the center-region dataset. An outer-only trial retains an unresolved center tier. |
| center_paths.csv.gz | 215,357 rows, 8,001 trials. Bit-for-bit copy of the previous release. |
| movement_paths.csv.gz | 225,207 rows, 8,279 trials. All earlier rows are unchanged. Only displacement is exported here. |
| left_fitting_paths.csv.gz, right_fitting_paths.csv.gz | The same two separate hardware features measured across the cohort, in the model's hp-l and hp-r convention. Respectively 6,688 and 7,165 continuous trials, with 5,448 in common. These counts overlap the center data. |
| zoom_paths.csv, targeted_audit.csv | Eight visually selected features and parameter checks. The feature column distinguishes individual caps, fitting edges and the spring. |
| partial_paths.csv.gz | Shorter measured pieces for failed landmarks on the 275 targets. Group by trial, feature and segment_start_frame0. Only use sound_anchored rows for displacement from sound. A trial can have partial data for one feature and a complete path for another. |
| remaining.csv, camera_gaps.csv | Three trials without any accepted continuous feature and the verified camera interruptions. |
| flagged.csv, new_flags.jpg, selected_checks.csv | 32 flags in the center-region data including seven new ones, plus the measurements used for review. The contact sheet shows sound, maximum raw discrepancy and exit. |
| control_trials.csv, side_comparison.csv, by_*.csv | Agreement checks and trial-weighted counts by RT band, outcome, choice and session. |

### Why three trials remain partial

- **18851** has one missing counter between +265.45 and +282.20 ms. The two 33-frame segments have independent origins.
- **19768** has six missing counters between +55.18 and +113.43 ms, spanning withdrawal at +98.09 ms. Eight frames remain through +55.18 ms.
- **27929** has 43 recorded frames. The tether alternately obscures the fittings. The right fitting covers frames 0–13 and the left covers 7–42 relative to sound. The overlap cannot establish one common displacement through the turn.

The first two interruptions were checked against the original camera CSVs on Ganon. The jumps occur in the camera counters themselves.

## Estimation and checks

The original detector weights and disjoint split were frozen. A pilot that tried to follow the same material points throughout a turn often drifted when the cable moved. Its estimates are excluded. The main procedure uses forward normalized image correlation and reverse optical flow around each feature, then tries a contrast-based comparison when necessary. Each link has two measurements. A mixed estimate uses a different observed link only where the first comparison fails. Measured displacements accumulate without resetting to a detector position. Other checks use rotation-aware patch registration or local optical flow. Each uses a 4 px maximum accumulated forward/reverse discrepancy, a 40 px step limit and direct two- or three-frame comparisons to check drift. The longer checks permit up to 2.5 px difference and require at least 80% coverage when available. Two-frame segments have separate checks on the single step.

The center-region additions comprise 78 multiscale, three contrast, three rotation-aware and 46 withdrawal-anchored tracks. For the last group, at least three consistent matches from preceding late frames locate the endpoint. The inverse flow trajectory is checked against the forward image matches, a second patch measurement at every step and longer links. These tracks carry no absolute center claim. The movement paths stay within 20 px of the detector mean. A stable pre-sound location, detector geometry or the measured endpoint supplies additional location evidence. Seven flags denote six large raw DLC discrepancies over 40 px and one disagreement over 4 px between passing approaches. The 25 prior flags remain. Repeated methods share pixels and can share errors.

Each outer fitting must have support from its detector within 10 px at both ends and on at least 90% of frames, with a 20 px limit throughout. The two fittings are evaluated separately. For the last nine intact cases, the review used magnified images and local registration in both directions. Seven retained the representative measured trajectory from multiple settings. Trial 30675 had conflicting outer-edge tracks. The separate inner-cap silhouette passed six threshold/radius comparisons within 1.32 px and agreed with four cap registrations within 3.40 px. The manually chosen search areas in coil.py are AI visual estimates. These targeted choices are exploratory and have no independent human labels.

**Agreement with existing measurements.** Of 662 held-out primary trials, 659 passed the center-region reconstruction. The median of each trial's maximum displacement discrepancy was 0.36 px and its 95th percentile was 0.92 px. Of 148 earlier movement-only trials, 143 passed, with median 0.90 px and 95th percentile 2.17 px. This measures consistency on previous automated tracks. The 275 failures pose harder problems. The fitting detector also uses DLC pseudo-labels. On the new targets with raw DLC side score at least 0.5 on every frame, the median maximum displacement differences were 4.67 px on the left (103 trials) and 4.19 px on the right (224). Low-score DLC can jump much farther. Treat small movements cautiously.

## Reproduction on Lavos

The source is in fitting_aborts/mv93_s7_tracking/recovery/extension/final_pass. The scripts use the previous stage's clips, saved weights and frozen tables. The temporary full-frame cache takes about 18 GB to recreate. From the repository root, run the following commands.use a fresh copy of the run if preserving the current outputs.

```bash
export MV93_RUN=/home/rlab/.codex/visualizations/2026/12/18/01a28962-0910-7eb2-98f3-c20a086be052/MV93_s7_tracking
T="$PWD/fitting_aborts/mv93_s7_tracking"
F="$T/recovery/extension/final_pass"
export PYTHONPATH="$T:$T/recovery:$T/recovery/extension"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset MV93_OUTER_ONLY
mkdir -p "$MV93_RUN/recovery/extension/final_pass"
cp "$F/previous.sha256" "$MV93_RUN/recovery/extension/final_pass/"
for stage in start links detail score rotating withdrawal local_motion outer_cache outer_inference
do
    .venv/bin/python "$F/$stage.py" || exit 1
done
bash "$F/outer_run.sh"
for stage in closeups coil marker cap marker_audit export_final side_check flag_review viewer verify_final check_viewer
do
    .venv/bin/python "$F/$stage.py" || exit 1
done
```

The previous.sha256 manifest in the output directory was created before this pass. Keep it with the outputs for verify_final.py. material.py is the optional rejected pilot. The HTML review uses original preview packets only for display. All motion estimates use the verified grayscale camera crops.

### Source map

- `cohort.py` fixes trial membership and timing. `start.py` anchors the initial positions. `links.py`, `detail.py`, `measurements.py` and `score.py` estimate and compare image displacements.
- `rotating.py`, `withdrawal.py` and `local_motion.py` test alternative registrations and end anchors. `outer_cache.py`, `outer_setup.py`, `outer_inference.py` and `outer_run.sh` extend the checks to the outer fittings.
- `closeups.py`, `coil.py`, `marker.py`, `cap.py` and `marker_audit.py` handle the remaining visible features. `material.py` records an unsuccessful pilot.
- `export_final.py` writes separate outputs by measurement type. `side_check.py` checks correspondence with DLC landmarks. `flag_review.py`, `viewer.py` and `check_viewer.py` support visual inspection. `verify_final.py` checks coverage, timing, continuity and preservation of the prior exports using `previous.sha256`.
