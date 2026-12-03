#!/usr/bin/env bash
# Overnight queue, 2026-12-04/05. Sequential; each job is a filling sweep (Delta nu 0.1, maxit 200, retries).
# Order = priority: open questions vs Fig. 4 first, then the theory-set scan for the hackathon.
set -u
cd "$(dirname "$0")/.."
export IPT_NPROC=12
FULL=vpp,u2,jt,k,vf
N=runs/night
run() {  # name terms U T start stop step [seed]
  local name=$1 terms=$2 U=$3 T=$4 a=$5 b=$6 st=$7 seed=${8:-}
  echo "=== $(date '+%F %T') start $name (terms=$terms U=$U T=$T nu $a..$b step $st)" | tee -a $N/queue.log
  IPT_TERMS=$terms IPT_U=$U uv run python src/sweep.py --start $a --stop $b --step $st --T $T \
      --dir $N/$name --maxit 200 ${seed:+--seed $seed} > $N/$name.log 2>&1
  echo "=== $(date '+%F %T') done  $name: $(grep -c '^nu .*: conv' $N/$name.log) conv, $(grep -c 'NOT conv' $N/$name.log) not" | tee -a $N/queue.log
}
# 1. mirror check of the full paper model (nu < 0)
run full_neg      $FULL     57.95 11.6  0   -3.8 -0.1
# 2. the model exactly as printed in (S1.3): M sigma_z, full and base
run msz_full_pos  $FULL,msz 57.95 11.6  0    3.8  0.1
run msz_base_pos  msz       57.95 11.6  0    3.8  0.1
# 3. endpoints nu = +-3.9, +-4.0 (needed for the gate calibration of pseudo-experiments)
run base_end_pos  ""        57.95 11.6  3.9  4.0  0.1 runs/terms/base_sweep/nu_+3.80.npz
run full_end_pos  $FULL     57.95 11.6  3.9  4.0  0.1 runs/terms/full_sweep/nu_+3.80.npz
run full_end_neg  $FULL     57.95 11.6 -3.9 -4.0 -0.1 $N/full_neg/nu_-3.80.npz
# 4. finer filling grid for the full model, to locate the resets vs Fig. 4 to 0.05
run full_pos_d005 $FULL     57.95 11.6  0    3.8  0.05
# 5. exploratory theory-set scan, full model, nu >= 0: U1 spread at 11.6 K, then T spread at the paper's U1
for U in 50 54 62 66; do run full_U${U}_T11.6 $FULL $U 11.6 0 3.8 0.1; done
for T in 5 20;        do run full_U57.95_T${T} $FULL 57.95 $T 0 3.8 0.1; done
echo "=== $(date '+%F %T') queue finished" | tee -a $N/queue.log
uv run python checks/night_report.py > $N/REPORT.md 2>&1
echo "=== report written to $N/REPORT.md" | tee -a $N/queue.log
