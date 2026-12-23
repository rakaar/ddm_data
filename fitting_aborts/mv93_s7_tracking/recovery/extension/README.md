# MV93 S7 recovery extension

22 December 2026 · LED7 · Setup 3 · animal 93 · LED off · camera pixels

## Result and recommended use

Of the 1,688 trials still excluded in the [first recovery](../README.md), **1,265 yielded center trajectories, 148 yielded displacement only and 275 remain unresolved**. The first 6,119 primary tracks and 617 earlier recoveries are unchanged. The movement dataset includes 8,149 of 8,424 mapped trials (96.74%). Of these, 8,001 (94.98% of mapped trials) have a retained headpiece center.

Use the center dataset for headpiece position and displacement. For conclusions about movement, repeat with the movement-only group added and compare with the 6,119 original tracks alone. Keep session, RT and recovery method in sensitivity analyses. Tether movement, visibility changes and rapid head turns can affect which trials pass. Coverage declines with RT. MV93 lacks an independent human-labeled trajectory benchmark. Agreement can mask common errors.

| RT in ms | All mapped | Previous total | Added centers | Center total | Extra movement only | Any movement | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–200 | 4,720 | 3,843 | 730 | 4,573 | 43 | 4,616 | 104 |
| >200–350 | 2,418 | 1,891 | 358 | 2,249 | 66 | 2,315 | 103 |
| >350–600 | 1,286 | 1,002 | 177 | 1,179 | 39 | 1,218 | 68 |
| All | 8,424 | 6,736 | 1,265 | 8,001 | 148 | 8,149 | 275 |

The >200–350 ms band is a descriptive proxy for the second RT bump. It does not identify a latent trial type. Movement coverage in that band is 95.74%. Across sessions, movement coverage ranges from 92.53% to 99.71%. Left and right choices retain 96.18% and 97.16%. The unresolved group has median RT 247.7 ms compared with 175.9 ms in the original group.

**Shortlist.** All 108 shortlisted trials have candidate center tracks. Reverse tracking starting from five similar exits corroborated 106. Of these, 93 also passed the forward and reverse detector check. Trials 22103 and 22459 failed the template backcheck and passed the separate detector check. Trial 32601 retains a prior Sol disagreement flag. The shortlist is included once in the 1,265 additions.

## Data

The run is under `$MV93_RUN/recovery/extension`. The selection remains video-mapped, valid left/right choices, including errors, LED trial 0 or missing, S7, animal 93, training level 16, repeat code 0, 2 or missing, RT in [0,600] ms. The two event markers select the last measured frames at or before scheduled sound and behavioral center-port withdrawal. RT selects trials and determines the endpoint. No microphone measurement confirms sound delivery. No choice or success value enters estimation or selection. No smoothing or interpolation was used. Trials 18851 and 19768 have a timing gap in the relevant interval or at the boundary and remain excluded.

| File | Contents |
| --- | --- |
| `review.html` | Open locally in Chrome. Starts with the 108 and provides RT, session, recovery and flag filters across all 8,424 trials. Requires the original `../../all/images` directory. The green circle marks a center, yellow marks a motion-only feature, orange shows raw DLC and the optional pink dot shows the detector mean on the new targets. |
| `center_paths.csv.gz` | 215,357 rows from 8,001 trials. Columns x and y are in the native 700 × 500 image, increasing right and down. Includes displacement from sound. |
| `movement_paths.csv.gz` | 220,488 rows from 8,149 trials. Use dx_from_reference and dy_from_reference in pixels. Absolute locations are omitted throughout this file. |
| `trial_index.csv` | All mapped trials with first-pass and new decisions, method, tier, recording, camera, audit flags and frame boundaries. Rows with a training or control role retain their original trajectories. |
| `new_decisions.csv`, `shortlist_decisions.csv`, `unresolved.csv` | The 1,688 targets, 108 shortlist cases and 275 exclusions. |
| `flagged.csv`, `new_flags.jpg` | All 25 flags, plus a contact sheet of the 22 flags from this run's target group. The three earlier flags outside that group remain visible in the viewer. |
| `coverage.png`, `by_*.csv` | Trial-weighted counts and rates by RT band, 25 ms RT bins, session, choice and outcome. |
| `review_coordinates.csv.gz` | Internal viewer coordinates. The yellow feature is included purely to inspect the movement estimate. Use the analysis files above for quantitative work. |

An audit flag denotes a prior concern (five trials), a maximum departure over 40 px from raw DLC in a new track (17), or a displacement disagreement over 4 px between two passing methods (three). Raw DLC can itself jump onto the tether. Unflagged trials may have received fewer comparisons. As a sensitivity check, removing all flagged trials leaves 7,978 centers and 8,124 movement trials. Trial 26974's old Sol flag refers to the earlier candidate even though a different estimator supplied its current track.

## Recovery methods and selection order

The frozen primary group was split by trial. Sessions 31 and 43 were held out entirely from model fitting. Another 240 randomly sampled trials were held out, giving 662 controls. The other 5,457 were split into groups of 2,729 and 2,728. Two compact detectors trained on grayscale crops and the primary tracks' high-score center estimates, with up to seven frames per trial and 18,144 and 18,152 training images respectively. The inputs were contrast-normalized camera crops, augmented by translation, small rotation, brightness scaling, noise and horizontal flips. The targets were spatial heatmaps. Training used 20 fixed epochs. Both estimates share the original labeling convention and potential errors. All new trial frames and comparison frames were withheld from training. No additional Sol or Claude labels were used.

Each method measures every consecutive frame between the event markers. Image matching uses the original decoded grayscale data, verified against the earlier frame checksums. The first passing method supplies the path. Method counts below are incremental. The methods are correlated and reviewed on the same dataset. Trying multiple methods increases the chance that some incorrect trajectories pass.

1. **reverse_template, 106.** Reuse the earlier continuous candidate only when a separate track from its exit template agrees within 8 px throughout, including agreement on displacement within 4 px. The reverse track uses many neighboring optical flow features checked in both directions, a robust rotation and scale fit, and image correlation.
2. **feature, 886.** Start from a previously supported reference or the two-detector mean. Follow the local feature group forward and independently track backward from the final detector estimate. For previously continuous review tracks, keep the prior forward measurements. Require agreement within 10 px in location and 4 px in displacement, plus center support at both ends and on at least 90% of frames. Support requires agreement between detectors and their reflected views within 10 px, localized probability mass ≥0.70, and position within 10 px of the detector mean. Even unsupported frames must stay within 20 px of the mean and detector disagreement is capped at 20 px.
3. **pair, 220.** On each frame pair, combine bidirectional image correlation around the first detector with reverse Lucas–Kanade flow around the second detector, using a small group of points. Require correlation ≥0.80, return error ≤1.5 px for the patch, ≤1 px for the flow and agreement within 1.5 px. Integrate the measured image shifts, without resetting to a detector position. Apply the whole-path and appearance tests as in the preceding method.
4. **window, 40.** Project independent detections from up to eight earlier frames to sound and from up to six preceding frames to exit. Require at least three consistent matches at each end. Veto drift using direct comparisons up to five frames apart. Retain the 10 px forward/reverse position, 4 px displacement and 90% detector-support checks, with each projected endpoint within 10 px of its detector mean.
5. **fittings, 13.** Train a third detector for the outer fittings on geometrically consistent high-score examples from the fitting pool. Measure both attachments' motions separately. Under a local similarity transform, the starting point has fixed coordinates relative to the pair. Compare the resulting movement to the measured center trajectory within 4 px. Require center agreement with the outer-marker geometry on at least 90% of frames and at both ends, with a 20 px maximum. The geometric comparison uses a training-only median by session or the pooled training median for held-out sessions.
6. **Displacement only, 148.** All these trajectories have continuous paired measurements with cumulative disagreement ≤4 px. Separate evidence corroborated movement in the absence of strong absolute center evidence. Direct checks at intervals with a stable onset added 83. The outer fittings corroborated another three. A fixed onset template matched at every later frame added nine. Rotation-aware image registration independently confirmed another 53, requiring ≤3 px disagreement throughout. Locations for these visual features are excluded from the center data. The screen does not imply that a specific anatomical point was identified.

## Validation and limits

- Of the 662 earlier accepted controls, 649 passed the center reconstruction and 658 passed the movement reconstruction. The median of each trial's maximum center discrepancy was 2.16 px among the 649. Median maximum displacement discrepancy was 0.57 px among the 658, 95th percentile 1.75 px and maximum 3.77 px. These checks cover easier original trials and use the original automated tracks as references. See `control_trials.csv`.
- On 24 earlier human-labeled images of **other animals** (MV96, MV97 and MV101), the mean detector estimate fell within 20 px of the human mark on 19. Among 18 meeting detector confidence and agreement checks, 17 were within 20 px. One confident estimate was off by 34 px. This is a limited transfer check, with no direct human benchmark on MV93. See `external_controls.csv`.
- A controlled perturbation test used the frame of greatest disagreement between the two networks in each target trial. Frames received a known shift of 0–16 px and a change in brightness. The local pair estimator returned a measurement on 1,576/1,688. Among returned measurements, median error was 0.032 px and 95th percentile 0.096 px. This validates rigid translation measurement, leaving uncertainty about feature identity, occlusion and real rotation. See `translation_test.csv`.
- Checksum comparison, frame-level count and continuity, timestamps, trial/sample separation, equality of all earlier path values, and agreement of shared displacement rows passed. The local browser test covered frame decoding, playback, event selection, trial search, filters and display toggles. All reported percentages describe coverage unless identified as comparison results.

## Reproduction on Lavos

The source lives in `fitting_aborts/mv93_s7_tracking/recovery/extension`. Set the following from the repository root. The saved model weights, outputs and raw-image caches already exist. Rebuilding the models uses the GPU and can introduce numerical variation. Use a separate run copy for refitting to preserve the saved estimates.

```bash
export MV93_RUN=/home/rlab/.codex/visualizations/2026/12/18/01a28962-0910-7eb2-98f3-c20a086be052/MV93_s7_tracking
export PYTHONPATH="$PWD/fitting_aborts/mv93_s7_tracking"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
D="$PYTHONPATH/recovery/extension"
umask 077
.venv/bin/python "$D/verify.py"
.venv/bin/python "$D/check_viewer.py"
```

For a complete rebuild with the [primary](../../README.md) and [first recovery](../README.md) files available, use the same interpreter for each script in this order.

1. Record hashes of the previous exports in `frozen.sha256`. Run `cache.py`, `shortlist.py`, `landmarks.py`, `inspect_models.py` and `consistency.py`.
2. Run `register.py`, `pre.py`, `probe.py`, `anchors.py`, `fittings.py`, `geometry.py`, `rigid.py`, `direct_match.py` and `rotation.py`.
3. Run `export.py`, `verify.py`, `perturb.py`, `coverage.py`, `flag_sheet.py`, `viewer.py` and `check_viewer.py`. Counts in the tests describe the saved run. Inspect any change before updating expectations.

## Supporting modules

`locator_net.py` defines the landmark detector, training and prediction routines used by `landmarks.py` and the later checks. `features.py` measures optical flow and fits local motion. `patch_link.py` cross-checks displacement from paired image patches. `gallery.py` is an optional visual comparison of raw and estimated centers in a fixed crop. Continue to the [final pass](final_pass/README.md) for the later recovery of displacement and outer fittings.
