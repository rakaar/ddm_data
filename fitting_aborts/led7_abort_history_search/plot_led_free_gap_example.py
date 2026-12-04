# %%
"""Illustrate the intertrial LED-free gap for one level-16 trial pair per session type."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# %% Example and output paths
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/assets/results/2026-12-04"
RAT = 92
# One pair per protocol: current LED reached, exit before LED, and current LED OFF.
EXAMPLES = [(7, 63, 42389), (8, 81, 55090), (9, 110, 71336)]
KEY = ["animal", "session", "trial"]
FIELDS = ["training_level", "session_type", "LED_trial", "trial_start", "trial_end",
          "time_to_CNP", "timed_fix", "intended_fix", "LED_duration"]

# %% Calculate and draw the three trial pairs
OUT.mkdir(parents=True, exist_ok=True)
for st, session, previous in EXAMPLES:
    raw = pd.read_csv(ROOT / f"raw_data/LED7_s{st}.csv", usecols=KEY + FIELDS + ["LED_onset_time"],
                      float_precision="round_trip")
    onsets = pd.read_csv(ROOT / f"juan_LED7_csvs_sess_type/outLED7_sess_type_{st}.csv",
                         usecols=KEY + ["LED_onset"], float_precision="round_trip")
    pair = raw.loc[raw.animal.eq(RAT) & raw.session.eq(session) & raw.trial.isin([previous, previous + 1])]
    pair = pair.merge(onsets.rename(columns={"LED_onset": "LED_onset_wrt_fix"}),
                      on=KEY, how="left", validate="one_to_one").set_index("trial")
    prev, curr = pair.loc[previous], pair.loc[previous + 1]
    assert pair.training_level.eq(16).all() and pair.session_type.eq(st).all()
    assert prev.LED_trial == 1 and prev.timed_fix > prev.LED_onset_wrt_fix
    onset_note = "LED_onset_wrt_fix is Juan’s LED_onset, in seconds from fixation onset."
    if st in (7, 8):
        np.testing.assert_allclose(pair.LED_onset_time, pair.LED_onset_wrt_fix, atol=1e-9, rtol=0)
        onset_note += " It equals LED_onset_time in this session-type CSV."

    if st == 7:
        previous_end_from_fix = prev.timed_fix
        subtract_offset = "− timed_fix[t−1]"
        protocol = "The previous LED pulse ended when the rat exited the center port."
    elif st == 8:
        previous_end_from_fix = prev.LED_onset_wrt_fix + 1.
        subtract_offset = "− LED_onset_wrt_fix[t−1] − 1.0"
        protocol = "The previous LED pulse was scheduled to end 1 second after LED onset."
    else:
        previous_end_from_fix = prev.LED_onset_wrt_fix + prev.LED_duration
        np.testing.assert_allclose(previous_end_from_fix, prev.intended_fix + 1, atol=1e-9, rtol=0)
        subtract_offset = "− LED_onset_wrt_fix[t−1] − LED_duration[t−1]"
        protocol = "The previous LED pulse was scheduled to end 1 second after scheduled sound onset."

    previous_pulse_s = previous_end_from_fix - prev.LED_onset_wrt_fix
    offset_from_start = prev.time_to_CNP + previous_end_from_fix
    prev_end = (prev.trial_end - prev.trial_start) * 86400 - offset_from_start
    iti = (curr.trial_start - prev.trial_end) * 86400
    endpoint_label = "center exit"
    endpoint_expr = "timed_fix[t]"
    assert curr.LED_trial in (0, 1) and np.isfinite(curr.timed_fix)
    if curr.LED_trial == 1:
        assert np.isfinite(curr.LED_onset_wrt_fix)
        endpoint_expr = "min(timed_fix[t], LED_onset_wrt_fix[t])"
        wait = min(curr.timed_fix, curr.LED_onset_wrt_fix)
        if curr.LED_onset_wrt_fix < curr.timed_fix:
            endpoint_label = "LED onset"
        current_note = (f"Current LED ON   ·   min({curr.timed_fix:.4f}, {curr.LED_onset_wrt_fix:.4f})"
                        f" = {wait:.4f} s   ·   The gap ends at {endpoint_label}.")
    else:
        wait = curr.timed_fix
        current_note = "Current LED OFF   ·   Use timed_fix[t]. On LED-ON trials, use min(timed_fix[t], LED_onset_wrt_fix[t])."

    boundaries = np.cumsum([0., prev_end, iti, curr.time_to_CNP, wait])
    _, prev_end, curr_start, entry, endpoint = boundaries
    gap_direct = (curr.trial_start - prev.trial_start) * 86400 + curr.time_to_CNP + wait - offset_from_start
    np.testing.assert_allclose(endpoint, gap_direct, rtol=0, atol=1e-9)
    intervals = ["LED off to previous trial end", "Intertrial interval", "Trial start to center entry",
                 "Center entry to " + endpoint_label.removeprefix("center ")]
    expressions = [
        "86400 × (trial_end[t−1] − trial_start[t−1])\n− time_to_CNP[t−1] " + subtract_offset,
        "86400 × (trial_start[t] − trial_end[t−1])",
        "time_to_CNP[t]",
        endpoint_expr,
    ]
    table = pd.DataFrame({"interval": intervals, "start_s_from_led_off": boundaries[:-1],
                          "end_s_from_led_off": boundaries[1:], "duration_s": np.diff(boundaries),
                          "calculation": [expr.replace("\n", " ") for expr in expressions]})
    # The existing type-9 figure and CSV have links in the result book and meeting notes.
    suffix = "" if st == 9 else f"_s{st}"
    table.to_csv(OUT / f"led7_led_free_gap_example{suffix}.csv", index=False)

    # Draw the events to scale and label the four contributions below.
    ink, muted, red = "#182d40", "#415769", "#ad392e"
    blue, teal, amber = "#365a87", "#136f72", "#bc6309"
    fig = plt.figure(figsize=(14, 7.875), facecolor="white", layout=None)
    fig.text(.055, .926, f"Type {st} · Time without LED between trials", color=ink, size=31, weight="bold")
    fig.text(.055, .874, protocol,
             color=ink, size=15)
    fig.text(.055, .81, f"Rat {RAT}   ·   Session {session}   ·   Level 16   ·   Trials {previous} → {previous + 1}",
             color=muted, size=13)

    ax = fig.add_axes([.055, .51, .89, .276])
    ax.set(xlim=(-offset_from_start-.2, endpoint+.85), ylim=(-.12, 1.18))
    ax.axis("off")
    y = .51
    for left, right, color in [(-offset_from_start, prev_end, blue), (prev_end, curr_start, "#b2bec6"),
                               (curr_start, endpoint, teal)]:
        ax.plot([left, right], [y, y], lw=7, color=color, solid_capstyle="butt")
    for x in [prev_end, curr_start, entry]:
        ax.plot([x, x], [y-.045, y+.045], color=ink, lw=1.5)
    ax.plot([-previous_pulse_s, 0], [y+.12]*2, color=amber, lw=8, solid_capstyle="butt")
    ax.annotate("Previous LED on", xy=(0, y+.18), xytext=(-4, 0), textcoords="offset points",
                ha="right", color=amber, size=13, weight="bold")
    for x in [0, endpoint]:
        ax.plot([x, x], [y-.04, .98], color=red, lw=1.3)
    ax.annotate("", xy=(endpoint, .94), xytext=(0, .94),
                arrowprops=dict(arrowstyle="<->", lw=2.2, color=red, mutation_scale=17, shrinkA=0, shrinkB=0))
    ax.text(endpoint/2, 1.01, f"{endpoint:.3f} s without LED", color=red, ha="center", size=19, weight="bold")
    for x, label, align, height in [
        (0, "Previous LED off", "right", .29), (prev_end, "Previous trial ends", "left", .04),
        (curr_start, "Current trial starts", "right", .29), (entry, "Center entry", "center", .04),
        (endpoint, "LED onset" if endpoint_label == "LED onset" else "Center exit", "left", .29),
    ]:
        ax.plot([x, x], [y-.05, height+.065], lw=1, color=muted)
        ax.text(x, height, label, color=ink, size=13, va="top", ha=align)

    fig.text(.055, .45, "Interval", color=ink, size=16, weight="bold")
    fig.text(.403, .45, "Calculation", color=ink, size=16, weight="bold")
    fig.text(.55, .45, "t−1 = previous trial     t = current trial", color=muted, size=13)
    fig.text(.944, .45, "Seconds", color=ink, size=16, weight="bold", ha="right")
    for y, label, expression, seconds in zip([.407, .298, .231, .164], intervals, expressions, table.duration_s):
        fig.text(.055, y, label, size=14, color=ink, va="top")
        fig.text(.403, y, expression, size=12, family="DejaVu Sans Mono", color=ink, va="top", linespacing=1.3)
        fig.text(.944, y, f"{seconds:.4f}", size=14, weight="bold", color=ink, va="top", ha="right")
    fig.text(.055, .080, onset_note, size=12.8, color=muted)
    fig.text(.055, .035, current_note, size=12.8, color=ink)
    fig.savefig(OUT / f"led7_led_free_gap_timeline{suffix}.png", dpi=180, facecolor="white")
    plt.close(fig)
