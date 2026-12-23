# Recovering MV93 S7 headpiece trajectories

**22 December 2026.** This is a separate sensitivity analysis of all 2,305 original exclusions. Keep the 6,119 primary tracks intact. The outputs sit under `$MV93_RUN/recovery`. The [primary analysis](../README.md) defines the cameras, clipping, inclusion criteria and original motion checks.

## Scope and evidence

The denominator remains the 8,424 video-mapped S7 LED-OFF choices from 27 sessions for animal 93 with RT in [0, 600] ms. LED-OFF includes zero and missing LED trial codes. Each trajectory goes from the last frame at or before **scheduled** sound to the last frame at or before that trial's center-port exit. There is no 600 ms fixed tracking window. RT above 200 through 350 ms is a descriptive band. It cannot identify the latent second bump per trial. Counts are trial-weighted.

| RT in ms | Mapped | Original | Added | Combined | Review only | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–200 | 4,720 | 3,522 | 321 | 3,843 | 395 | 482 |
| >200–350 | 2,418 | 1,718 | 173 | 1,891 | 191 | 336 |
| >350–600 | 1,286 | 879 | 123 | 1,002 | 84 | 200 |
| All | 8,424 | 6,119 | 617 | 6,736 | 670 | 1,018 |

Run movement analyses first on the primary paths and repeat with the 617 additions. Compare results within session and RT band. Expanded coverage was 79.8% for left and 80.1% for right responses but ranged from 57.5% to 93.7% across sessions. A difference in recovered behavior could reflect motion-dependent selection or estimator differences. Neither confidence nor agreement establishes anatomical accuracy on MV93.

## How a trial qualifies

1. Reproduce the original decisions on all trials from the saved patch shifts, DLC readings and camera times. Check all original passing positions within 0.001 px.
2. **190 wide-window additions.** Only for an absent initial anchor, use all contiguous reliable pre-sound frames in the 100 ms margin instead of five. Keep at least three mutually consistent high-score readings and the original movement and exit checks. No alternative seed replaces an accepted original trajectory.
3. **427 optical additions.** Follow the moving headpiece with the original forward and backward patch checks at two sizes, now centered on the preceding estimated position. Independently estimate the same link with pyramidal Lucas–Kanade at that point. Require return error ≤1 px, agreement within 1.5 px per step, accumulated difference ≤4 px and the original six-frame drift veto when measurable. This replaces the original per-link DLC confidence and step agreement gates. It still requires a stable reference, a gap-free image measurement for every link, steps ≤40 px, distance to raw DLC ≤20 px throughout, and at least three of the final five positions within 10 px of a DLC score ≥0.50. The optical checks use the same video and can share errors. No smoothing, interpolation, post-exit rescue, or choice-based selection is used.
4. For these optical additions the reference came from the original five-frame estimate (242), the extended estimate (26), pre-sound image-motion projection across detector failures (69), or five same-session templates (90). Projection needs at least three scores ≥0.50 within 10 px of transported center and 6 px of their median. Templates come from disjoint original tracks, excluding 120 held-out trials. Search around raw DLC by normalized cross-correlation. Require the top five matches each to reach 0.80, all estimates within 6 px of their median, and the median within 10 px of raw DLC. This checks against the lab tracker convention and inherits its possible bias. A provisional single detection never qualifies.
5. The 670 review-only paths met the reference, continuous motion and distance rules but had fewer than three supporting detections near exit. The other 1,018 include 561 without a verified start, 241 diverging from DLC, 172 failed patch matches, 33 with drift, nine optical disagreements and two camera gap exclusions. These are mutually exclusive decision categories. Some trials failed multiple checks.

## Checks and Sol audit

- On 120 random previously accepted trials the new motion method returned all 120 paths. Across trials, the largest within-trial difference from the primary path had median 0.22 px, 95th percentile 1.19 px and maximum 4.39 px. The start template check found matches for 97 of those 120. Their median difference from the primary reference was 1.85 px, maximum 7.24 px. These are agreement checks on easier trials.
- Two blinded GPT-6.2 Sol high-effort readings per target used shifted zoom grids and adjacent frames, with no tracking predictions, RT or response provided. The pilot sampled 50 of the 305 clean-forward trials without a passing start, plus 24 lab-labeled images of MV96, MV97 and MV101. The latter are older controls, reused from a previous evaluation. Only 11/50 MV93 starts received two confident readings within 10 px. Seven also met the distance checks. **None was accepted on Sol evidence.** The 18/24 controls meeting the two-view rule included two errors of 53.5 and 63.9 px versus the human center. Across all 24, 21 estimates were within 20 px. Two views of one model can make the same mistake.
- Separately, sample 25 paths with strong endpoint support and 25 with weaker support among the 787 initial optical candidates before the template and clean-forward extensions. Compare at the frame of greatest distance from raw DLC. The mean Sol point was within 20 px of the new path for 23/25 in each group. Only 9/25 and 8/25 had paired confident readings within 10 px. Trials 21524, 26974, 29641 and 32601 exceeded 20 px and are flagged for review. These are stress checks on selected frames. The 46/50 agreement is not an accuracy estimate.
- In total, 26 completed calls produced 248 readings on 124 images, using 669,140 reported input tokens and 68,565 output tokens. Raw replies and blinded mappings are in `pilot/` and `audit/`. The budget check used the signed-in weekly meter, which is rounded and account-wide. No reliance on Sol is required for reconstruction.

## Files

- `review.html` opens locally in Chrome with the sibling `../all/images/` directory present. It covers all 2,305 original exclusions. Select the RT band, recovery method or Sol discrepancy filter. The Sol frame button shows the paired mean on the audited frame. The orange cross is raw DLC, the green circle is the candidate and the pink square is the Sol mean.
- `expanded_paths.csv.gz` contains 181,443 unique trial/frame records. Filter `tier` to `original` for the primary analysis. The `recovered` subset includes 17,941 rows. `recovered_paths.csv.gz` and `review_only_paths.csv.gz` contain the additional diagnostics for their respective tiers. X increases right and Y down in original 700 × 500 camera pixels.
- `coverage_index.csv` covers all 8,424 trials. `through_exit` is the original decision and `with_recovery` includes the 617 additions. `trial_decisions.csv` covers all 2,305 exclusions. The `coverage_by_*.csv` tables report session, RT, choice and outcome.
- `contacts_1.jpg` through `contacts_3.jpg` show 18 example trials. The crops follow the estimated point, so inspect the full viewer for displacement. `flagged.jpg` shows the four large Sol disagreements, with only the middle panel marked by Sol. `audit_locations.csv`, `sol_calls.csv` and the per-round `consensus.csv` files preserve the comparisons.

## Separate endpoint check

The same-session comparison also ran on the last pre-exit frame. The source bank used primary tracks with exit DLC score ≥0.50 and within 10 px of their tracked center, excluding the 120 held-out tracks. Each target excluded its own five source trials used in the onset comparison. The five-match agreement rules were the same as for the start. In 85/120 held-out original paths the template check produced a location, with median difference 2.94 px from the original endpoint and 82/85 within 10 px.

Of the 670 review-only paths, 108 had an endpoint within 6 px of the five-match estimate and a final DLC score ≥0.35. This includes 30 in the >200–350 ms band. They appear in `review_shortlist.csv` and remain outside the 617 additions. Trial 32601 has similar exits but a large Sol discrepancy on an earlier frame.

Trial 19567 had an endpoint template estimate 25.3 px from the path. Its final DLC score was 0.27. The patch measurements remain consistent as the detector moves toward a different point. This does not resolve which point is anatomically correct. See `endpoint_19567.jpg` in the output directory. Reading left to right, then top to bottom, the panels show onset, midpoint, fourth-to-last and final pre-exit samples. Cyan is the trajectory, orange is raw DLC and pink is the final template estimate.

`review_flags.csv` lists the four Sol discrepancies over 20 px and the one qualifying template discrepancy over 20 px. Three fall in the 617 recovered trials and two in the review-only group. Use `audit_flag` in the expanded file for an optional sensitivity check excluding trials 19567, 21524 and 29641. That leaves 6,733 trials. An unflagged row can also mean the trial had no audit. Only a subset had Sol readings.

## Replay on Lavos

The following uses the original run and the existing blinded responses. It makes no new model requests. Run from the repository root with the project virtual environment. The two sets of matching crops are cached locally. Rebuild the caches if changing the source videos or frame mapping.

```bash
export MV93_RUN=/home/rlab/.codex/visualizations/2026/12/18/01a28962-0910-7eb2-98f3-c20a086be052/MV93_s7_tracking
export PYTHONPATH="$PWD/fitting_aborts/mv93_s7_tracking"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D="$PYTHONPATH/recovery"
umask 077
.venv/bin/python "$D/screen.py"
.venv/bin/python "$D/score.py" pilot
.venv/bin/python "$D/anchor_paths.py" pilot
.venv/bin/python "$D/retrack.py"
.venv/bin/python "$D/retrack.py" precheck
.venv/bin/python "$D/appearance.py"
.venv/bin/python "$D/template_seeds.py"
.venv/bin/python "$D/retrack.py" template
.venv/bin/python "$D/assemble.py"
.venv/bin/python "$D/audit_sample.py"
.venv/bin/python "$D/score.py" audit
.venv/bin/python "$D/sol_summary.py"
.venv/bin/python "$D/appearance.py" exit
.venv/bin/python "$D/verify_exports.py"
.venv/bin/python "$D/inspect_recovery.py"
.venv/bin/python "$D/flagged.py"
.venv/bin/python "$D/viewer.py"
.venv/bin/python "$D/check_viewer.py"
```

For the local tracking estimates alone, omit both calls to `score.py`, use `anchor_paths.py` without a round name, and stop at `assemble.py`. The two independent Sol presentations used `pack.py` and the saved `task.txt` with the earlier demonstrations and controls in the sibling MV93 context and Sol evaluation directories. `batch.py` and `sol.py` are the archived submission scripts. Their usage guard was tied to this run's weekly window. Scoring and replay read the saved responses without launching any new requests.
