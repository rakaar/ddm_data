#!/usr/bin/env bash
# Run from this checkout. Only prepare and fetch use read-only SSH.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=fitting_aborts/mv93_s7_tracking
: "${MV93_RUN:?Set MV93_RUN to the absolute working directory containing weights/}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
umask 077
split=${1:-pilot}
case "$split" in
  pilot|all) ;;
  *) echo "Use pilot or all" >&2; exit 2 ;;
esac
.venv/bin/python "$d/prepare.py"
if [[ "${2:-}" == --packets ]]; then
    .venv/bin/python "$d/fetch.py" "$split" --packets || .venv/bin/python "$d/fetch.py" "$split"
else
    .venv/bin/python "$d/fetch.py" "$split"
fi
.venv/bin/python "$d/infer.py" "$split"
.venv/bin/python "$d/analyze.py" "$split" --workers 3
if [[ "$split" == pilot ]]; then
    .venv/bin/python "$d/verify.py"
    .venv/bin/python "$d/review.py"
else
    .venv/bin/python "$d/validate_all.py"
    .venv/bin/python "$d/coverage.py"
    .venv/bin/python "$d/review_media.py"
    .venv/bin/python "$d/review.py" all
fi
