#!/usr/bin/env bash
# After the atomic-saturation fix (b889e44): complete the U and T scan of the full model up to nu = 4,
# then the full model without U2 (does U2 remove the last reset at nu ~ 3.77 of Fig. 4?).
# Each top-of-cascade job is seeded from nu = 3.3 of the overnight run, which the fix does not touch.
set -u
cd "$(dirname "$0")/.."
export IPT_NPROC=12
FULL=vpp,u2,jt,k,vf
N=runs/atsat
mkdir -p $N
run() {  # name terms U T start stop step [seed]
  local name=$1 terms=$2 U=$3 T=$4 a=$5 b=$6 st=$7 seed=${8:-}
  echo "=== $(date '+%F %T') start $name (terms=$terms U=$U T=$T nu $a..$b step $st)" | tee -a $N/queue.log
  IPT_TERMS=$terms IPT_U=$U uv run python src/sweep.py --start $a --stop $b --step $st --T $T \
      --dir $N/$name --maxit 200 ${seed:+--seed $seed} > $N/$name.log 2>&1
  echo "=== $(date '+%F %T') done  $name: $(grep -c '^nu .*: conv' $N/$name.log) conv, $(grep -c 'NOT conv' $N/$name.log) not" | tee -a $N/queue.log
}
for U in 50 54 62 66; do
  run full_U${U}_T11.6 $FULL $U 11.6 3.4 4.0 0.1 runs/night/full_U${U}_T11.6/nu_+3.30.npz
done
run full_U57.95_T20 $FULL 57.95 20 3.4 4.0 0.1 runs/night/full_U57.95_T20/nu_+3.30.npz
run full_T5_end     $FULL 57.95 5  3.9 4.0 0.1 runs/atsat/full_T5/nu_+3.80.npz
# full model without U2, whole cascade
run full_noU2_pos vpp,jt,k,vf 57.95 11.6 0 4.0 0.1
echo "=== $(date '+%F %T') queue finished" | tee -a $N/queue.log
