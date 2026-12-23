# MV93 tracking review

22 December 2026 · LED7 · Setup 3 · animal 93 · session type 7 · LED off

## Hosted review through choice · 23 December 2026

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
