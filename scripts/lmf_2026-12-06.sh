#!/usr/bin/env bash
# 2026-12-06. Our IPT with Lorenzo Crippa's CT-QMC mean field (term lmf: Hartree only, averaged W, V; no Fock, J, U2),
# T = 11.6 K, nu = 0..4: separates "IPT vs CT-QMC" from "mean field vs mean field" against his cascade #2.
set -u
cd "$(dirname "$0")/.."
export IPT_NPROC=12 IPT_TERMS=lmf
N=runs/lmf; mkdir -p $N
echo "=== $(date '+%F %T') start lmf_pos" | tee -a $N/queue.log
uv run python src/sweep.py --start 0 --stop 4.0 --step 0.1 --T 11.6 --dir $N/lmf_pos --maxit 200 > $N/lmf_pos.log 2>&1
echo "=== $(date '+%F %T') done lmf_pos: $(grep -c '^nu .*: conv' $N/lmf_pos.log) conv, $(grep -c 'NOT conv' $N/lmf_pos.log) not" | tee -a $N/queue.log
uv run python src/fill.py $N/lmf_pos 2>&1 | grep -v -e Warning -e '^  return' -e '^  s = ' | tee -a $N/queue.log
echo "=== $(date '+%F %T') queue finished" | tee -a $N/queue.log
