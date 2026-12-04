#!/usr/bin/env bash
# Fill the non-converged points of all sweeps from their neighbours (src/fill.py).
# Points with |nu| > 3.35 are skipped where the top of the cascade was redone after the atomic fix (runs/atsat).
set -u
cd "$(dirname "$0")/.."
export IPT_NPROC=12
L=runs/fill.log
# wait for the running queue (scripts/top_UT_2026-12-04.sh) to write its second "queue finished" line
while [ "$(grep -c 'queue finished' runs/atsat/queue.log)" -lt 2 ]; do sleep 30; done
f() { echo "=== $(date '+%F %T') $1" | tee -a $L; uv run python src/fill.py "$@" 2>&1 | grep -v -e Warning -e '^  return' -e '^  s = ' | tee -a $L; }
f runs/terms/full_sweep --max-abs 3.35
f runs/night/full_neg --max-abs 3.35
for d in full_U50_T11.6 full_U54_T11.6 full_U62_T11.6 full_U66_T11.6 full_U57.95_T20 full_U57.95_T5; do
  f runs/night/$d --max-abs 3.35
done
f runs/night/full_pos_d005 --max-abs 3.35
f runs/night/msz_full_pos --max-abs 3.35
f runs/terms/u2_sweep --max-abs 3.35
f runs/terms/base_sweep
f runs/night/msz_base_pos
f runs/atsat/full_noU2_pos
echo "=== $(date '+%F %T') fill finished" | tee -a $L
