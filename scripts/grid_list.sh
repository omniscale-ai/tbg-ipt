#!/usr/bin/env bash
# Run the hackathon grid points named in LISTFILE (one name per line; parameters in runs/grid/params/<name>.json).
# Same settings as scripts/grid_2026-12-11.sh: lmf, T = 11.6 K, nu = 0..4 step 0.1, window +-300 meV, then src/fill.py.
# Skips finished points (41 files) and resumes interrupted ones. Usage: scripts/grid_list.sh LISTFILE [NPROC] [TAG]
set -u
cd "$(dirname "$0")/.."
LIST=$1; export IPT_NPROC=${2:-12} IPT_TERMS=lmf; TAG=${3:-q}
N=runs/grid; UV=$(command -v uv || echo ~/.local/bin/uv)
while read -r name; do
  [ -z "$name" ] && continue
  [ -d $N/$name ] && [ "$(ls $N/$name/nu_*.npz 2>/dev/null | wc -l)" -ge 41 ] && continue
  start=0; seed=""
  last=$(ls $N/$name/nu_*.npz 2>/dev/null | sort | tail -1)
  if [ -n "$last" ]; then lv=$(basename $last .npz); lv=${lv#nu_+}; start=$(python3 -c "print(round($lv+0.1,2))"); seed="--seed $last"; fi
  echo "=== $(date '+%F %T') [$TAG] start $name (from nu=$start, $IPT_NPROC threads)" | tee -a $N/queue_$TAG.log
  IPT_PARAMS=$N/params/$name.json $UV run python src/sweep.py --start $start --stop 4.0 --step 0.1 --T 11.6 \
      --dir $N/$name --maxit 200 $seed >> $N/$name.log 2>&1
  echo "=== $(date '+%F %T') [$TAG] done  $name: $(grep -c '^nu .*: conv' $N/$name.log) conv, $(grep -c 'NOT conv' $N/$name.log) not" | tee -a $N/queue_$TAG.log
  $UV run python src/fill.py $N/$name 2>&1 | grep -E "^nu|still|filled" | tee -a $N/queue_$TAG.log
done < "$LIST"
echo "=== $(date '+%F %T') [$TAG] queue finished" | tee -a $N/queue_$TAG.log
