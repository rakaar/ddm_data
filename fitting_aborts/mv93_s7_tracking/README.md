# MV93 headpiece tracking in LED7 session type 7

22 December 2026 · Setup 3 · Scheduled sound onset · Native camera pixels

The primary measurement is motion of the center of the headpiece, `hp-c`. Use the continuous path up to center-port exit for exploratory movement analysis. Absolute anatomical accuracy, head angle, very small movements and the onset of a decision remain unvalidated. There are no independent human labels on MV93 in this evaluation.

## Where to start

For the completed analysis, use the [final tracking release](recovery/extension/final_pass/README.md). Of 8,424 mapped trials, 8,001 have a retained headpiece center. A further 278 support displacement near the center, bringing movement coverage to 8,279 trials. Another 134 have only an outer fitting, eight have a close-up feature only and three have partial paths. These counts describe coverage. Accuracy against independent labels remains unknown.

The initial pass below produced 6,119 of those center tracks. The [first recovery](recovery/README.md), [extension](recovery/extension/README.md) and final pass preserve the earlier paths. The [review guide](peak_review/README.md) distinguishes the 224-trial local viewer, the private 200-clip backup and the hosted 200-trial viewer with video through choice.

## Initial S7 results · 22 December 2026

All 8,424 mapped trials and 423,490 frames were processed. **6,119 trials (72.6%)** have a continuous headpiece track from the reference immediately before or at scheduled sound through the last pre-exit frame. These paths span 163,502 frames. The stricter entire-clip check retained 3,458 trials (41.0%). It includes the 100 ms margins on both sides.

| Reaction time | Mapped | Through exit | Retained |
| --- | ---: | ---: | ---: |
| 0–200 ms | 4,720 | 3,522 | 74.6% |
| >200–350 ms | 2,418 | 1,718 | 71.1% |
| >350–600 ms | 1,286 | 879 | 68.4% |

The local rise around 250–270 ms remains visible in the retained RT histogram. The reporting bands do not identify which process generated any individual trial. Because slow trials must stay connected for longer, and retention ranges from 49.8% in session 29 to 88.7% in session 42, compare movement within sessions and report retention alongside any pooled result.

- Retention through exit was 72.1% for left and 73.0% for right choices. The entire-clip filter kept 49.5% for left and 34.6% for right. Using the latter for a pre-exit question would select trials by later movement.
- Of 2,305 interrupted tracks, 1,421 lacked a stable sound reference. Among 3,520 paths connected from the reference through the final post-exit frame, 3,285 (93.3%) had the same horizontal direction as the recorded choice. This selected subset includes 62 trials with interruptions before the reference. Direction alone cannot verify the landmark or individual small movements.
- Camera indices, physical timestamps, path continuity and the exact pilot replay passed validation. A missing camera link was never bridged. All 163 pilot trials contributed once. The browser test checked image decoding, selection by session and RT, frame stepping and playback on the full local review.

## Which trials and frames

The exploratory LED-OFF RT histogram includes aborts. Here the eligible cohort consists of correct and incorrect choices with response port 2 or 3, animal 93, S7, training level 16, repeat code 0, 2 or missing, and LED_trial 0 or missing. RT is 1,000 × (timed_fix − intended_fix) in ms. The interval **0 ≤ RT ≤ 600 ms** selects trials. Each clip starts 100 ms before scheduled sound and ends 100 ms after that trial's center-port exit. For example, RT 280 ms gives a clip from −100 to +380 ms. No individual trial is classified by which bump generated it.

- 8,508 choices qualify. 8,424 have a full mapped trial in a named MV93 video across 27 sessions. The 84 possible MV90 filename matches are listed separately in `excluded.csv`.
- [The CNP alignment](../mv93_video_alignment/README.md) supplies scheduled sound and clock scale. The pipeline reads physical frame times from Ganon and checks each nearest sound frame against the original map. The AVI playback rate is only used for seeking. No microphone signal verifies delivery.
- The manifest contains 423,490 frames. Three clips have an internal counter or timing gap. The camera CSV and AVI counts differ by one or two rows in four recordings. Frame i is paired with camera row i over their common span. `camera_extra_rows` records that uncertainty. Start is zero-based, end exclusive.
- The pilot uses 63 eligible members of the earlier random 100 and a separate random 100 from the remaining 8,361, uniformly without replacement, seed 20261223. Test coverage is trial-weighted. The test sample covers 25 sessions. The full run includes these 163 and the remaining 8,261 trials once each.

## Estimator and screening

1. Recover grayscale frames at 700 × 500 losslessly after decoding the original AVI. Apply the 1st to 99.5th percentile contrast stretch per frame for the frozen MV DLC model. Preserve raw center, two attachments and neck predictions. Only the center feeds the checked trajectory.
2. On native grayscale images, follow the patch at the preceding DLC center by normalized cross-correlation with subpixel peak refinement. Use 25 × 25 and 41 × 41 patches within ±45 px, in both directions. Require peak ≥0.80, return within 2 px, and shift estimates within 2 px. Reject flat patches and boundary peaks.
3. Use the last frame at or before sound as reference. Transport up to five pre-sound DLC estimates to that frame by image motion. Require at least three scores ≥0.50 with transported positions within 10 px of the median, and agreement with the reference-frame DLC point within 10 px. The median of the consistent transported positions anchors the path.
4. Integrate image shifts forward and backward from that reference. Stop on a missing counter, interval >13 ms, weak DLC score (<0.35), >40 px step, failed patch, step disagreement >10 px, or distance >20 px from DLC. When a direct six-frame comparison works, stop if accumulated motion differs by >3 px. Keep disconnected coordinates missing. No interpolation, trajectory smoothing or recentering after failure. The thresholds are exploratory screens.
5. The tracking function receives pixels, DLC center, timestamps and counter. Response side and outcome never select a path. RT controls only the clip endpoint and evaluation windows. Positive x points right and positive y down. Pixels are not calibrated distances.

The frame table keeps both raw and checked values. `pair_reason` evaluates the local link, `path_reason` indicates connectivity to the sound reference, and `dx_from_reference` and `dy_from_reference` give displacement. `through_exit` requires connectivity from the reference through the final frame at or before withdrawal with no gap at exit. `whole_clip` also requires the entire pre-sound and post-exit margins. A later failure does not invalidate a prior time point. Report retention by RT, choice and session when comparing movements. Harder movements may be disproportionately missing.

## Pilot results

| Group | Trials | Stable reference | Through exit | Entire clip |
|---|---:|---:|---:|---:|
| Earlier sample | 63 | 53 | 46 | 26 |
| New sample | 100 | 87 | 74 | 36 |
| New, RT 0–200 ms | 66 | 55 | 49 | 23 |
| New, RT >200–350 ms | 23 | 22 | 17 | 9 |
| New, RT >350–600 ms | 11 | 10 | 8 | 4 |

Of 26 new trials interrupted by exit, 13 lacked a stable reference, eight had excessive step disagreement, four had weak DLC detections, and one failed the six-frame comparison. Left choices retained 29/41 and right choices 45/59. Never equate coverage with accuracy.

- **Choice check.** Of 38 new trials with a checked final frame, 35 horizontal displacement signs matched choice. Two failed a patch comparison earlier than the reference and therefore failed the entire-clip check. All three mismatches had absolute horizontal displacement below 2 px. In the reviewed images the markers moved mainly upward. This check is weak for nearly vertical withdrawal and says little about subtle movements before exit.
- **Earlier blind Sol readings.** Among 91 previously annotated frames from 13 eligible random trials, 65 had a checked position. All 65 were within 20 px of the mean of two Sol readings. The median difference was 6.7 px and the 90th percentile 11.5 px. These labels cover ±100 ms around sound. Shared errors and selective coverage remain possible.
- **Implementation checks.** All 3,085 frames overlapping previous extractions matched their saved grayscale checksums. Of 400 known rigid translations and brightness changes on real images, 396 returned a shift, with median error 0.016 px and 95th percentile 0.134 px. This is a test of the motion estimator on controlled images. It cannot verify the identity of the tracked feature. Separate tests check frozen images, noisy DLC positions, missing counters, artificial jumps and blank frames.

## Run on Lavos

The local run directory is outside Git. The existing weights are staged in its `weights/` directory. They come from Ganon under `/mnt/disk1/Rat_Videos/rat_tracking-gokce-2024-11-12/dlc-models-pytorch/iteration-5/rat_trackingNov12-trainset95shuffle2/train/`. Both `snapshot-best-230.pt` and `pytorch_config.yaml` are checked against their SHA-256 values before inference. The project interpreter imports DLC 3.0.0, PyTorch 2.12 and OpenCV 4.11 from the Lavos DEEPLABCUT package directory. The raw videos and lab code are read-only.

```bash
export MV93_ARCHIVE=/home/rlab/.codex/visualizations/2026/12/18/01a28962-0910-7eb2-98f3-c20a086be052
export MV93_RUN="$MV93_ARCHIVE/MV93_s7_tracking"
D=fitting_aborts/mv93_s7_tracking
"$D/run.bash" pilot
.venv/bin/python "$D/check_review.py"
```

The cached pilot replays locally. `MV93_ARCHIVE` enables the optional check against previous extractions and Sol marks. For uncached input, use an authorized SSH control connection to rlab@ganon via `MV93_SOCKET` or existing key authentication. `"$D/run.bash" all` requests all mapped clips, reuses cached clips and raw predictions, and writes analysis under `all/`. It requires tens of GB of local disk and sustained GPU time. Use a fresh run directory if changing the input data, clock map, time windows, or inference settings.

Open `pilot/review.html` beside its `images/` directory. The browser uses contrast-stretched JPEG copies for inspection only. The green circle shows the checked position and the orange cross shows raw DLC. Trial 19864 has a continuous path, trial 26185 stops on disagreement and trial 19717 lacks a stable reference. `pilot/trials.csv` and `pilot/frames.csv.gz` contain the numerical results. The viewer can open a trial directly with a URL fragment such as `#19864`.

## Full run files

The local output folder is `$MV93_RUN/all/`. Open `review.html` in Chrome with its `images/` directory present. Select a session, filter by RT or tracking status, or enter a trial number. Each VP8 preview has one image per recorded frame and the viewer checks the decoded frame count and order. The preview copies never enter the estimator. Sound and exit buttons show the closest camera frame. The numerical export uses the final frame at or before each event to avoid crossing it.

| File | Contents |
| --- | --- |
| `trial_index.csv` | One row per mapped trial with the original filename, RT, choice, clock and frame information, tracking status and interruption reason |
| `retained_trials.csv` and `interrupted_trials.csv` | Mutually exclusive subsets of the index split by continuous coverage from sound through exit |
| `retained_paths.csv.gz` | Screened positions and displacements from the sound reference through the final pre-exit frame, including both endpoints |
| `frames.csv.gz` | Every frame in each extended clip, including raw DLC marks, image match diagnostics, checked positions and missing points |
| `coverage.png` | RT counts with a common denominator for the trial selection, followed by retention by RT and session |
| `coverage_*.csv` | Retention counts, signed displacement checks and percentages by session, choice, outcome, RT and interruption reason |

`validate_all.py` verifies every frame index against its timing record, checks the gap and continuity rules, and compares the 163 original trials to the pilot exactly. `coverage.py` pools trials and keeps the original RT values. The 25 ms plot uses half-open bins starting at 0 ms and includes 600 ms in the final bin. The 0–200, >200–350 and >350–600 ms reporting bands include their right edges. These bands do not infer a latent class. The direction check uses the sign of dx at the final available camera frame in the requested clip and only counts trials with a connected path to that frame. A tiny horizontal displacement can have an unreliable sign.

For a replay, use `"$D/run.bash" all` and `.venv/bin/python "$D/check_review.py" all`. Add `--packets` to the Bash command for an optional low-bandwidth fetch. It copies encoded MPEG-4 packets from a preceding key frame and requires the decoded grayscale clip to match the SHA-256 digest of the ordinary Ganon decode before and after local lossless storage. Missing clips can resume via standard transfer. The full run used 424 standard cached clips, including 163 from the pilot, and 8,000 verified packet transfers. It ran the frozen model in three disjoint groups using `infer.py all --wait --shard N/3` for N = 0, 1, 2 with unchanged per-trial batches. The replay script can run the same batches sequentially. `analyze.py all --workers 3` processes trials concurrently and writes them in manifest order.

## Source map

- `run.bash` runs the pilot or full cohort. `prepare.py` joins the LED7 trials to the video alignment. `camera.py` runs on Ganon to recover physical timestamps and detect gaps.
- `fetch.py` requests only missing clips. `extract.py` seeks and decodes on Ganon. `packet_cache.py` verifies the optional packet transfer against the reference grayscale decode.
- `video.py` provides paths, decoding and contrast scaling. `infer.py` produces the frozen DLC estimates, `motion.py` measures image motion and `analyze.py` screens the resulting tracks.
- `verify.py` checks the pilot. `validate_all.py` checks the full export and pilot replay. `coverage.py` summarizes retention.
- `review_media.py` prepares display copies. `review.py` builds the preview using `review.html`. `check_review.py` exercises that preview in a browser.
