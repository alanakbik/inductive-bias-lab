#!/usr/bin/env bash
# Full comparison: for every task, train a causal and a bidirectional LM, then evaluate both.
set -e

TASKS="recall copy parity modsum"
COMMON="--context_length 128 --batch_size 32 --target_params 1000000 --n_layers 4 --n_heads 4 --steps 5000"

python tasks.py --task all

for task in $TASKS; do
  for mode in causal bidirectional; do
    python train.py --data data/$task/train.txt --mode $mode --out_dir runs/${task}_${mode} $COMMON
  done
  python evaluate.py --data_dir data/$task --runs runs/${task}_causal runs/${task}_bidirectional
done
