# Run with bash from the repository root, after outer_inference.py and the initial 1,085 trials.
set -eu
F="$PWD/fitting_aborts/mv93_s7_tracking/recovery/extension/final_pass"
export MV93_OUTER_ONLY=1
z="$MV93_RUN/recovery/extension/final_pass"
.venv/bin/python "$F/links.py" > "$z/more_links.log" 2>&1 &
first=$!
.venv/bin/python "$F/detail.py" > "$z/more_detail.log" 2>&1 &
second=$!
wait "$first"
wait "$second"
.venv/bin/python "$F/score.py" > "$z/more_score.log" 2>&1
.venv/bin/python "$F/rotating.py" > "$z/more_rotation.log" 2>&1
.venv/bin/python "$F/local_motion.py" > "$z/more_local.log" 2>&1
