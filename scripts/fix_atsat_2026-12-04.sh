#!/usr/bin/env bash
# Rerun of the top of the cascade after the atomic-saturation fix in ipt.a_over_sigma_atomic (check6).
# Old code: b(w) lost precision once the atomic shell at the lattice mu was full to < 1e-6 (nu >= 3.5 in the
# full model) and crashed at nu = 3.9/4.0. Each job is seeded from the last point of the old sweep that the fix
# does not touch, so old and new points can be compared one to one.
set -u
cd "$(dirname "$0")/.."
export IPT_NPROC=12
FULL=vpp,u2,jt,k,vf
N=runs/atsat
mkdir -p $N
run() {  # name terms U T start stop step seed
  local name=$1 terms=$2 U=$3 T=$4 a=$5 b=$6 st=$7 seed=$8
  echo "=== $(date '+%F %T') start $name (terms=$terms U=$U T=$T nu $a..$b step $st)" | tee -a $N/queue.log
  IPT_TERMS=$terms IPT_U=$U uv run python src/sweep.py --start $a --stop $b --step $st --T $T \
      --dir $N/$name --maxit 200 --seed $seed > $N/$name.log 2>&1
  echo "=== $(date '+%F %T') done  $name: $(grep -c '^nu .*: conv' $N/$name.log) conv, $(grep -c 'NOT conv' $N/$name.log) not" | tee -a $N/queue.log
}
run full_pos   $FULL 57.95 11.6  3.4  4.0  0.1 runs/terms/full_sweep/nu_+3.30.npz
run full_neg   $FULL 57.95 11.6 -3.4 -4.0 -0.1 runs/night/full_neg/nu_-3.30.npz
run base_pos   ""    57.95 11.6  3.8  4.0  0.1 runs/terms/base_sweep/nu_+3.70.npz
run u2_pos     u2    57.95 11.6  3.4  4.0  0.1 runs/terms/u2_sweep/nu_+3.30.npz
run full_T5    $FULL 57.95 5     3.3  3.8  0.1 runs/night/full_U57.95_T5/nu_+3.20.npz
echo "=== $(date '+%F %T') queue finished" | tee -a $N/queue.log
