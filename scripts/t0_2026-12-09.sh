#!/usr/bin/env bash
# TBG-8: effect of the NN f-f hopping t0 (2303.03429) on the cascade at theta = 1.00 deg, w0/w1 = 0.8, xi = 10 nm, eps = 6
# (largest t0 on the hackathon grid near the window, t0 = 0.434 meV), lmf mean field, T = 11.6 K. t0 = 0 vs 0.434.
set -u
cd "$(dirname "$0")/.."
export IPT_NPROC=12 IPT_TERMS=lmf IPT_PARAMS=${IPT_PARAMS:?set IPT_PARAMS to the parameter JSON for theta=1.00, w0/w1=0.8, xi=10 nm, eps=6 (tbg-hackathon thf_params/grid)}
N=runs/t0; mkdir -p $N
for t in 0 0.434; do
  echo "=== $(date '+%F %T') start t0=$t" | tee -a $N/queue.log
  IPT_T0=$t uv run python src/sweep.py --start 0 --stop 4.0 --step 0.1 --T 11.6 --dir $N/t0_$t --maxit 200 > $N/t0_$t.log 2>&1
  echo "=== $(date '+%F %T') done t0=$t: $(grep -c '^nu .*: conv' $N/t0_$t.log) conv, $(grep -c 'NOT conv' $N/t0_$t.log) not" | tee -a $N/queue.log
done
echo "=== $(date '+%F %T') queue finished" | tee -a $N/queue.log
