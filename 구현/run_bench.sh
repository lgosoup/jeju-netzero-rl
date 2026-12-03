#!/usr/bin/env bash
# RL-2 benchmark: 4 methods x 2 seeds, 2 waves of 4 parallel runs (3 workers each), Sonnet signals
export SIGNALS=_sonnet VAL_EVERY=800
cd "$(dirname "$0")"
for seed in 0 1; do
  for m in cma oes rs ppo; do
    .venv/Scripts/python -u u5c_bench.py run $m $seed 3 4000 > runs/bench_sonnet/log_${m}_s${seed}.txt 2>&1 &
  done
  wait
done
echo ALL_DONE
