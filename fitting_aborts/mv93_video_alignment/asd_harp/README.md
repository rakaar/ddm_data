# ASD0018 camera alignment versus HARP

Run from the root of ddm_data on Lavos with the original ASD files mounted under `/mnt/disk2/ASD_rats_sleap_training/sleap_run/cntnap2/`. If using the download, put this directory under `fitting_aborts/mv93_video_alignment/`. The comparison with prior MV93 fits uses that parent directory's `inputs/camera.jsonl`, `outputs/validation_clocks.csv`, `outputs/s7_trial_video_map.csv` and `outputs/s7_check_100.csv`. These are also available in the separate MV93 result-book ZIP.

```bash
H=fitting_aborts/mv93_video_alignment/asd_harp
.venv/bin/python "$H/predict_frames.py"
.venv/bin/python "$H/score_harp.py"
.venv/bin/python "$H/figure.py"
```

The first script reads behavioral event times and camera files without using HARP frame labels or the pulse log. It stores one prediction per trial per available event. The reference clock and physical frame indexing are checked separately in the second script. The camera has 718,532 consecutive frame IDs and the MP4 video track contains 718,532 samples. The raw binary contains 718,535 DI3 falling edges. The local acquisition software uses the last corresponding center-port change to set the starting offset, which is zero for this session. We restrict scoring to the 718,532 camera rows. See `CDC.SoundLateralizationTask/python/src/shutdown/video_preprocessing.py` in the same CNTNAP2 folder and the session's `events/123006/behavior/device.yml`.

- `random_100.csv` contains the first random holdout. `all_793.csv` includes those same rows followed by seven additional groups of 99. Each entry is scored once using a fit that excluded its entire group. The eight trials without a CNP are excluded. Frame numbers are **one-based** throughout.
- `*_pred` is the frame nearest the predicted camera time. `*_frame` is the saved reference. `*_error_frames` subtracts reference from prediction. `*_error_ms` is the interval between their HARP frame pulses. `*_vs_event_ms` is predicted frame pulse minus the behavioral event, which can occur between pulses. `*_forward` rounds the fitted time up instead of taking the nearest frame and is a diagnostic only.
- `entry_edge_frame` is the observed GPIO change nearest the predicted time, a separate diagnostic. It never replaces the clock prediction. `inside_trial` tests the trial's own HARP start and end. `closest_harp_trial` searches all 793 CNP frames. Both must agree for `trial_match`. `end_exclusive` denotes the first frame after the logged trial end.
- `fits.csv` preserves both unsuccessful rules and all eight accepted fits. `camera_controls.csv` checks the same 693 training times against five distinct recordings without consulting the test frame labels. `mv93_clock_check.csv` compares original and guarded fits for the 29 named S7 recordings, with the original MV93 holdout removed. Small differences from serialized clocks reflect precision in the saved map.
- This is a timing comparison against the lab's synchronization pipeline, which also uses a shared center-port signal for alignment. It is not an independent optical measurement or a test of animal identity. All 793 trials come from one recording.
