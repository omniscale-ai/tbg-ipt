#!/usr/bin/env bash
# 2026-12-05. (1) k mesh: full model near the resets on denser meshes. The paper (2509.18256) uses 48x48 = 2304 k;
# we use sample_len 6 = 127 k. Two windows, each a short upward sweep seeded from the 127-k solution at its start
# (a point outside the pinned windows, where up and down sweeps agree): nu = 2.2..2.9 and 3.2..4.0.
# First sample_len 12 (469 k), then 28 (2437 k).
set -u
cd "$(dirname "$0")/.."
export IPT_NPROC=12 IPT_TERMS=vpp,u2,jt,k,vf
N=runs/kmesh
mkdir -p $N
run() {  # name sample_len start stop seed
  local name=$1 sl=$2 a=$3 b=$4 seed=$5
  echo "=== $(date '+%F %T') start $name (sample_len $sl, nu $a..$b)" | tee -a $N/queue.log
  uv run python src/sweep.py --start $a --stop $b --step 0.1 --T 11.6 --sample_len $sl \
      --dir $N/$name --maxit 200 --seed $seed > $N/$name.log 2>&1
  echo "=== $(date '+%F %T') done  $name: $(grep -c '^nu .*: conv' $N/$name.log) conv, $(grep -c 'NOT conv' $N/$name.log) not" | tee -a $N/queue.log
}
for sl in 12 28; do
  run s${sl}_a $sl 2.2 2.9 runs/terms/full_sweep/nu_+2.20.npz
  run s${sl}_b $sl 3.2 4.0 runs/terms/full_sweep/nu_+3.20.npz
done
echo "=== $(date '+%F %T') queue finished" | tee -a $N/queue.log
