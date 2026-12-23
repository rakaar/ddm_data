# MV93 tracking review

22 December 2026 · LED7 · Setup 3 · animal 93 · session type 7 · LED off

## Synchronized velocity and position · 23 December 2026

The hosted **Motion** layout in version 9 (Site commit `bc88092cd6e3e304a0b9cee33662f148e97186f2`) uses the same 200 trials and 30 landmarks as the earlier comparison. DeepLabCut is above SLEAP. Each row has a tracked video, signed X and Y velocity, and X and Y position over time. **Videos** restores the 2 × 2 layout. **Original review** retains its processed coordinates, ratings and original camera indices. Click or drag on a plot to seek. **Peak** jumps to that model’s largest speed for the chosen landmark and processing option. The two rows share scales within each plot column.

The lab viewer in `/mnt/disk2/dlc_rats_tracking/cluster_job` uses `build_trial_viewer_data.py` and `trial_viewer_template.html`. It plots port-aligned X and Y against time and assigns the backward difference to the later frame at a fixed 100 Hz. The upstream `segment_RT.m` smooths the nose with a weighted cubic Savitzky–Golay filter, then aligns it to the ports. `extract_rt_trajectory_window.m` stores these aligned positions relative to the center port and keeps raw crop coordinates separately for overlays.

MV93 uses the selected landmark in the full 700 × 500 frame, with X increasing right and Y increasing down. There is no verified physical calibration for these coordinates. For each axis, velocity in px/s is 1,000 times the change in pixels divided by the recorded interval in milliseconds. Timestamps are referenced to scheduled sound. These intervals are typically 8.25–8.38 ms. The nominal AVI playback rate, thresholds for nose motion, and the timing correction for the lab’s saved onset estimates do not enter these plots. The first velocity is missing. Both traces break at missing coordinates and camera gaps. Trial 19964 retains the 24.875 ms camera gap.

**Raw** preserves the jumps. **9-frame fit** applies the lab’s center coefficients `[-27, 8, 63, 108, 125, 108, 63, 8, -27] / 429` before differentiation, only where all nine consecutive samples exist. No padding or interpolation is used. Video markers and separation stay raw. At MV93’s camera rate the centered fit uses about 33 ms of future movement. It can obscure errors or shift apparent movement timing.

The default landmark for MV93 is the headpiece center (`hp-c`). Across the full clips, 22,864 camera intervals had valid raw and fitted velocities for both models. On these same intervals, the median of the 200 per-trial peak speeds fell from 4,177 to 1,458 px/s for DLC and from 2,824 to 1,345 px/s for SLEAP. This measures the effect of smoothing. Similar peak speeds do not establish tracking accuracy.

### Stability of the raw headpiece center

I adapted the jitter measure from `compare_crop_retrack.py`. For each trial, average the length of the change between consecutive two-dimensional steps over valid matched triples. Then take the median across trials, weighting each trial once. Jitter requires a window of at least five frames, so three short sound-to-exit intervals drop out of that column. The jump screen separately counts trials with at least one matched step of 40 px or more. Both models must have positions on every frame of the compared step or triple. Intervals spanning the camera gap are excluded. The viewer’s Peak control uses all available intervals for the chosen model, so it can include a frame missing in the other model.

| Camera interval | Trials for jitter | Median jitter DLC / SLEAP (px/frame²) | Trials with ≥40 px step DLC / SLEAP (of 200) |
| --- | ---: | ---: | ---: |
| Sound to center exit | 197 | 2.08 / 2.57 | 0 / 1 |
| Center exit to choice entry | 200 | 5.25 / 5.30 | 92 / 77 |
| Full comparison window | 200 | 4.77 / 4.81 | 92 / 78 |

Event windows include both endpoint frames as defined below. The full window also includes six earlier frames. A large step can reflect real movement, and stable tracking can follow a wrong feature. The sample comes from the earlier retained paths, with 100 trials per reaction-time group. These figures describe the selected clips. They cannot establish population error rates.

Run `.venv/bin/python "$app/compare_velocity.py"` after the comparison stages below, using the same `MV93_COMPARE_ROOT`. The output directory `velocity/` contains `headpiece_frames.csv` (raw and fitted components at each camera index) and `headpiece_trials.csv` (three windows per trial). The website computes curves on demand from the original prediction packs. Its comparison clock restores the sound-to-exit timestamps to 0.001 ms precision using `lib/compareClock.json`. All 25,293 headpiece frames agreed with the Python calculation, including unavailable points.

## Raw DeepLabCut and SLEAP comparison · 23 December 2026

The default hosted view in version 8 compares both networks on identical camera frames. The Site source commit is `2affad4e99b5519bc7b05f4268e82e97f1d3b5ae`. **Original review** retains the earlier processed tracks, frame numbering and ratings. The comparison uses the same fixed random draws described under Sampling and timing below. Both groups span all 27 S7 sessions. These 200 clips come from 29 distinct recordings. No full recording was published.

I checked the embedded source video names and frame indices in SLEAP files under Ganon's Rat_Videos tree and the local SLEAP and tracking folders on Lavos. An archive counted as complete only with a sequential row and an instance for every video frame and 30 predicted point records per frame in total. Of 104 MV93 Setup 3 recordings, 18 met this test. By session type assigned from recording date, that is 17/17 S1, 1/29 S7 (July 24), 0/30 S8 and 0/28 S9. Only seven sampled clips come from the already tracked S7 recording. Frame records can contain missing coordinates.

Each comparison starts with the last frame at or before −50 ms from scheduled sound (−58.086 to −50.065 ms) and ends with the first frame at or after side-port **entry**. Both models cover the six added frames per trial, the original 4,865 frames through center exit and the 19,228 frames after exit. The camera gap on trial 19964 is still present. No frames were generated to fill it.

DLC uses the frozen MV snapshot-best-230 and SLEAP uses 241213_141055.single_instance.n=1123. Both receive the same per-frame 1st to 99.5th percentile contrast stretch. SHA-256 digests matched for the original camera pixels and again for the normalized input of each clip. The four original DLC landmarks had zero coordinate difference on the overlap. SLEAP uses a 0.20 peak threshold. DLC retains all returned positions. Both show raw scores, which differ in scale. No smoothing, imputation or tracking corrections enter this comparison.

| Headpiece center (hp-c) | Frames | DLC present | SLEAP present | Median distance on paired frames |
| --- | ---: | ---: | ---: | ---: |
| First peak | 10,670 | 10,670 | 10,575 | 9.17 px |
| Second bump | 14,623 | 14,623 | 14,557 | 8.64 px |
| Both groups | 25,293 | 25,293 | 25,132 | 8.86 px |
| Sound frame | 200 | 200 | 200 | 9.73 px |
| Center exit frame | 200 | 200 | 199 | 9.29 px |
| Choice entry frame | 200 | 200 | 200 | 9.15 px |

Medians pool camera frames with both coordinates. Longer trials contribute more frames. The last three rows are event subsets. SLEAP returned a center on every available frame for 155 trials and missed 161 positions across 45 trials. At sound, 19/200 paired centers differed by more than 20 native pixels. This is a descriptive distance, with no independent ground truth. On trial 21417, **Largest difference** shows a 397.1 px separation at −5.7 ms. SLEAP marks the tether above the animal. The orange bars flag missing pairs. The crop uses recorded choice side after exit for viewing only.

## Original hosted review through choice · 23 December 2026

The hosted Site uses the two fixed random samples of 100 trials each. It excludes the 24 flagged extras. Version 6 is stored in the separate MV93 review Site repository at commit `69becbef0ec9d423b07ffe08351fd308aa8da041`. The no-login viewer uses its own per-browser reviews. The local service below has a separate, shared review database. The private Drive export is a third copy with a shorter time window.

The upper row shows the full 700 × 500 camera frame. Through exit, the lower row shows a fixed headpiece crop. The right side overlays the same point in both views. The 194 center tracks are green and six movement-only tracks are yellow. After exit, the overlay disappears and the lower row widens toward the recorded choice side. That crop uses the known outcome, so use it only for inspection. No post-exit position is estimated.

Click an event on the scrub bar or press its key. The labels report behavioral times relative to scheduled sound. The time in the corner is the timestamp of the displayed camera frame.

| Key | Event | Time in ms | Camera frame |
| --- | --- | --- | --- |
| S | Scheduled sound | 0 | Last at or before sound |
| E | Center-port exit | 1,000 × (timed_fix − intended_fix) | Last at or before exit |
| C | Side-port entry | Exit time + 1,000 × timed_MT | First at or after entry |

For trial 28787, exit is at +58.0 ms and the right choice is at +752.3 ms. Response codes 2 and 3 indicate left and right respectively. All 200 clips reach choice, with a maximum camera lag of 8.354 ms relative to the fitted event time. This measures frame selection, not independent clock accuracy. Trial 19964 has a 24.875 ms camera interval from +236.265 to +261.140 ms, after exit. The player flags the gap and preserves the elapsed time.

## Local review on Lavos

[Open on Lavos](http://127.0.0.1:8743/) or [open over Tailscale](http://100.88.161.67:8743/) on a device owned by the same Tailscale user. Lavos must be awake with the user service running. The site has one shared set of ratings. It serves the sampled clips, catalog and reviewer interface without uploading video or exposing the source directories.

With remote port forwarding, open the localhost URL assigned by your client. The forwarded port can change between connections. The server accepts these addresses on its loopback listener and verifies that edits come from the same browser origin. For a manual tunnel, run `ssh -NT -L 127.0.0.1:8743:127.0.0.1:8743 rlab@lavos` on your own computer and open [the local viewer](http://127.0.0.1:8743/).

## How to review

1. Select **First peak** or **Second bump**. Use **Random trial** to prioritize unreviewed examples or pick a trial from the list. The order and membership of the two samples stay fixed.
2. Watch from **Sound** through **Exit** at quarter speed. Toggle **Play tracked only** to omit the surrounding context. Press Space to play, arrows to step one camera frame, S for sound or E for exit. Click the camera view to zoom, then drag to pan. The separate detail view stays in the same place throughout the clip.
3. Check that the green marker stays at the center of the headpiece, including when the tether crosses it. Yellow markers represent an approximate feature for displacement only. Check that they follow the same feature. A yellow line shows the path so far. Hide the marker and trail to check the underlying image. Optional blue squares show outer fittings and orange crosses show raw DLC.
4. Rate **Looks good** (1), **Unsure** (2) or **Tracking error** (3). Use Unsure if occlusion or the short interval prevents judgment. Use **Mark frame** and a note to identify slips, jumps, a frozen marker or tracking of the tether. Inspect diagnostics after rating to reduce bias. Press A or D to move between trials and R to shuffle.
5. Check **Quality checks** for counts per band. **Export CSV** includes all 224 rows. Use only `sample=random` for the two 100-trial samples. Keep unsure and unreviewed separate. The 24 flagged extras are a targeted stress test. Avoid pooling the two samples to estimate an overall error rate since the draw gives equal weight to unequal RT groups and omits RTs above 350 ms.

Ratings save on Lavos in `$MV93_RUN/peak_review/reviews.sqlite3`. Each edit appends a row. The latest revision per trial drives the display. Use a single review tab at a time. If a revision conflict occurs, copy the note before reloading. The saved mark exports as a zero-based camera frame and milliseconds from scheduled sound. The player counter is one-based within the clip. Review decisions leave the tracking files unchanged.

## Sampling and timing

The prior release mapped 8,424 S7 trials from 27 sessions. It used LED_trial zero or missing, training level 16, repeat code 0, 2 or missing, valid choices including correct and incorrect, and 0 ≤ RT ≤ 600 ms. RT is 1,000 × (timed_fix − intended_fix) in ms. The two bands below approximate the peaks in the RT distribution. They cannot establish the mechanism of an individual trial.

| RT in ms | Mapped | Continuous center-region movement | Random draw | Center / movement only in draw | Flagged extras |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–200 | 4,720 | 4,651 | 100 | 100 / 0 | 13 |
| >200–350 | 2,418 | 2,371 | 100 | 94 / 6 | 11 |
| >350–600 | 1,286 | 1,257 | 0 | — | 0 |

Sampled uniformly over eligible trials in each band without replacement using NumPy default_rng seed 20261222. Both draws cover all 27 sessions. No selection by confidence, success, choice or audit flag. Neither draw happened to contain a flag. The filter **Flagged extras** opens all other flagged cases in those two bands. Only the 8,279 continuous center-region paths qualify for the population summarized here, including 8,001 centers and 278 movement-only estimates. The remaining 134 outer-only, eight zoom-only and three partial trials have different coverage and are outside the review population.

The measured interval starts at the last camera frame at or before scheduled sound and ends at the last frame at or before behavioral center-port withdrawal. Event times use the fitted camera and behavioral clocks. There was no microphone verification. The RT limit selects trials. Each local clip includes approximately 100 ms of context on each side. The viewer displays the original grayscale samples in native 700 × 500 coordinates, positive right and down. Contrast stretches a fixed range across a clip for display only. Playback uses the camera times. No smoothing or interpolation was added.

## Automated checks and limits

The analysis reused Hagar’s `select_viewer_trials.clean` and `audit_dlc_confidence.analyze_bodypart` from `/mnt/disk2/dlc_rats_tracking/cluster_job`. The selection rule scores raw DLC across the window. It permits at most 10% of frames below 0.6 likelihood, requires each step to be under 40 px and requires a 20 px image margin. The scorer’s rounding is retained. The separate confidence audit uses 0.5 and a three-frame window. The movement comparison implements the jitter and direction reversal definitions from `compare_crop_retrack.py`. Proximity under 15 px was adapted to hardware landmarks and reciprocal jumps were checked separately.

The original example selection uses nose base in a 500 × 500 crop around center to lateral port entry, with two frames of padding. Its jitter comparison uses IR to lateral port entry. Here the reference is the headpiece in a 700 × 500 frame from scheduled sound through center exit. The tests give diagnostics for MV93. They cannot establish accuracy equivalence with the ASD data or an independent error rate.

| RT in ms | Raw example screen passes / retained | Paired trials with ≥5 frames | Median jitter raw → final, px/frame² |
| --- | ---: | ---: | ---: |
| 0–200 | 2,201 / 4,651 | 4,594 | 2.222 → 0.361 |
| >200–350 | 1,055 / 2,371 | 2,371 | 2.075 → 0.300 |
| All 0–600 | 3,838 / 8,279 | 8,222 | 2.143 → 0.336 |

Across the broader mapped set, 3,843 of the 8,422 trials without camera interruptions passed raw selection. Two trials had gaps. In the retained set, 4,429 exceeded the low-confidence limit. Jitter is the per-trial mean Euclidean norm of consecutive second differences, summarized by the median across paired trials. A stable path can follow the wrong object. Recovered coordinates have no matching DLC confidence score. Selection already limited large final steps, so observing zero steps ≥40 px is partly by design.

## Reproduce on Lavos

Run from the ddm_data repository with the local video cache and frozen release present. The running site requires only the prepared public directory and app source. The review database is separate.

```bash
export MV93_RUN=/home/rlab/.codex/visualizations/2026/12/18/01a28962-0910-7eb2-98f3-c20a086be052/MV93_s7_tracking
export PYTHONPATH="$PWD/fitting_aborts/mv93_s7_tracking"
app="$PYTHONPATH/peak_review"
umask 077
.venv/bin/python "$app/quality.py"
.venv/bin/python "$app/prepare.py"
.venv/bin/python "$app/check_site.py"
"$app/start.bash"
```

The service is `mv93-peak-review.service`. Use `systemctl --user status mv93-peak-review.service` to check it, or `systemctl --user disable --now mv93-peak-review.service` to stop it and disable automatic startup. Loopback and the specified private Tailscale IP are the only listeners.

The reports directory under `$MV93_RUN/peak_review` contains `sample.csv`, `quality_summary.csv`, `trial_quality.csv` and `lab_scripts.sha256`. Prepared clips total 834,668,690 compressed bytes. The browser requests one trial at a time. Preparation compares the original frame checksums with the tracking cache. The browser test uses an isolated server, profile and database to check UI navigation, playback, review persistence, CSV export and every decoded clip against its SHA-256 digest. It also checks event boundaries, coverage and marker visibility in the detail crop for all 10,650 frames. These tests verify data display and handling. Human review of physical tracking accuracy is still required.

## Review sources and media exports

`quality.py` creates the diagnostic reports. `prepare.py` selects trials and packs the local grayscale frames. `serve.py` serves `index.html`, `style.css` and `review.js` and stores ratings. `start.bash` installs the user service. `check_site.py` tests the local viewer in an isolated profile.

`export_review_clips.py` creates the 200 unmarked and marked crop comparisons and their manifest in `$MV93_RUN/peak_review/drive_review_20261222/`. The private MP4s end at exit. `verify_drive_review.py` checks the Drive upload against the manifest and saved remote listings. It needs the original upload records and access to the institutional rclone remote. See the [backup ledger](../../../FIT_BACKUP_LEDGER.md) for the recorded verification.

To rebuild the hosted review assets on Lavos, use the prepared local catalog, the Drive export manifest and the original camera files. Start in the repository root with `MV93_RUN` and `app` set as above. If the manifest is missing, first run `.venv/bin/python "$app/export_review_clips.py"`.

```bash
umask 077
export MV93_SITE_EXPORT="$MV93_RUN/peak_review/hosted"
.venv/bin/python "$app/hosted_frames.py"
.venv/bin/python "$app/hosted_choices.py"
```

- `hosted_frames.py` verifies the frozen sample and crop bounds, writes the 4,865 sound-through-exit frames under `frames-v1/` and records the baseline numbering in `base.json`.
- `hosted_choices.py` reads `raw_data/LED7_s7.csv`, checks each matched trial and adds 19,228 frames under `choice-v1/`. It reuses cached intervals. Missing intervals require read access to Ganon through an existing SSH key or `MV93_SOCKET`. Its helper `choice_camera.py` uses each file's physical timestamps, decodes through choice and verifies the overlap against the original pixels.
- The combined export has 24,093 frames. The Site consumes `lib/clips.json`, `lib/coordinates.json`, `worker/frameHashes.json` and `worker/choiceHashes.json`. Both segments store an initial grayscale image followed by byte differences modulo 256 under gzip. Only the two sets of numbered binary objects belong in the media store. The scripts do not upload, publish or modify reviews. Keep the local export, raw data, ratings and credentials outside Git.


### Reproduce the comparison

Use the same environment variables, repository interpreter and hosted export as above. The original raw DLC cache in `$MV93_RUN/dlc` is used for the overlap check. Ganon requires an existing SSH key or `MV93_SOCKET`. Its native SLEAP environment runs the helper over SSH and returns predictions without changing the source videos. Choose a fresh comparison directory when changing the models or input sample.

```bash
export MV93_COMPARE_ROOT="$MV93_RUN/peak_review/comparison"
.venv/bin/python "$app/compare_models.py" prepare
.venv/bin/python "$app/compare_models.py" dlc
.venv/bin/python "$app/compare_models.py" sleap
.venv/bin/python "$app/compare_models.py" pack
.venv/bin/python "$app/compare_velocity.py"
```

The `sleap` stage of `compare_models.py` sends `compare_sleap.py` and the shared contrast function to Ganon. The helper decodes the original frames there, runs the frozen single-instance network, and returns points, scores and checksums. Neither model receives coordinates from the earlier recovery pipeline or manual corrections.

The two inference stages may run concurrently after preparation. Finish both before packing. `trials.csv` and `frames.csv` report the headpiece center, with band 0 for the first peak and 1 for the second bump. The first six frames belong to the added context. The sound and exit flags identify the last sample at or before each event and the choice flag identifies the first sample at or after entry. `frame0` is the camera index in the original AVI. Each `packs/{trial}.bin` has the six lossless pre-sound frames followed by little-endian float32 predictions for all 30 landmarks across the entire clip. Axes are frame, model (DLC then SLEAP), landmark and component (x, y, score). The Site reads `comparePre.json`, `compareHashes.json` and `parts.json` together with the original two media segments. Neither script publishes data.
