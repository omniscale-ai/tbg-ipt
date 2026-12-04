#!/usr/bin/env bash
# 2026-12-05. (2) Hysteresis: full model swept DOWN from nu = 4.0 (seed: the converged nu = 4.0 point of the
# upward sweep after the atomic fix). (3) Full model with U2 = 2.329 meV (Song & Bernevig 2111.05865) instead of
# 2.239 (2509.18256, S1.21). Then holes are reseeded from neighbours (src/fill.py).
set -u
cd "$(dirname "$0")/.."
export IPT_NPROC=12
FULL=vpp,u2,jt,k,vf
N=runs/hyst
mkdir -p $N
run() {  # name terms U2 start stop step [seed]
  local name=$1 terms=$2 u2=$3 a=$4 b=$5 st=$6 seed=${7:-}
  echo "=== $(date '+%F %T') start $name (terms=$terms U2=$u2 nu $a..$b step $st)" | tee -a $N/queue.log
  IPT_TERMS=$terms IPT_U2=$u2 uv run python src/sweep.py --start $a --stop $b --step $st --T 11.6 \
      --dir $N/$name --maxit 200 ${seed:+--seed $seed} > $N/$name.log 2>&1
  echo "=== $(date '+%F %T') done  $name: $(grep -c '^nu .*: conv' $N/$name.log) conv, $(grep -c 'NOT conv' $N/$name.log) not" | tee -a $N/queue.log
}
run full_down  $FULL 2.239 4.0 0 -0.1 runs/atsat/full_pos/nu_+4.00.npz
run full_U2b   $FULL 2.329 0 4.0 0.1
for d in full_down full_U2b; do
  echo "=== $(date '+%F %T') fill $d" | tee -a $N/queue.log
  uv run python src/fill.py $N/$d 2>&1 | grep -v -e Warning -e '^  return' -e '^  s = ' | tee -a $N/queue.log
done
echo "=== $(date '+%F %T') queue finished" | tee -a $N/queue.log
