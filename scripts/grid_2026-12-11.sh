#!/usr/bin/env bash
# Hackathon grid agreed on the call of 2026-12-10: theta = 1.00..1.10 (table nodes), xi = 10 nm, eps = 4, 6, 8, 10,
# w0/w1 = 0.8; Lorenzo's mean field (lmf, no U2), t0 = 0, T = 11.6 K, nu = 0..4 step 0.1, window +-300 meV.
# Parameters from the tables of Calugaru et al. 2303.03429 (runs/grid/params/*.json, made by tbg-hackathon/thf_params/params.py).
# Non-converged points are reseeded once by src/fill.py and otherwise dropped.
set -u
cd "$(dirname "$0")/.."
export IPT_NPROC=12 IPT_TERMS=lmf
N=runs/grid
for e in 6 4 8 10; do for th in 1.06 1.04 1.08 1.02 1.10 1.00; do
  name=th${th}_xi10_eps${e}
  [ -d $N/$name ] && [ "$(ls $N/$name/nu_*.npz 2>/dev/null | wc -l)" -ge 41 ] && continue
  start=0; seed=""
  last=$(ls $N/$name/nu_*.npz 2>/dev/null | sort | tail -1)
  if [ -n "$last" ]; then   # resume an interrupted sweep from the point after the last saved one
    lv=$(basename $last .npz); lv=${lv#nu_+}; start=$(python3 -c "print(round($lv+0.1,2))"); seed="--seed $last"
  fi
  echo "=== $(date '+%F %T') start $name (from nu=$start)" | tee -a $N/queue.log
  IPT_PARAMS=$N/params/$name.json uv run python src/sweep.py --start $start --stop 4.0 --step 0.1 --T 11.6 \
      --dir $N/$name --maxit 200 $seed >> $N/$name.log 2>&1
  echo "=== $(date '+%F %T') done  $name: $(grep -c '^nu .*: conv' $N/$name.log) conv, $(grep -c 'NOT conv' $N/$name.log) not" | tee -a $N/queue.log
  uv run python src/fill.py $N/$name 2>&1 | grep -E "^nu|still|filled" | tee -a $N/queue.log
done; done
echo "=== $(date '+%F %T') queue finished" | tee -a $N/queue.log
