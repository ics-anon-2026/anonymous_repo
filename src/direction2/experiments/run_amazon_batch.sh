#!/bin/bash
# 批量跑 Amazon BinaryGAT 关键方法，5 个 seed
# 使用方法：bash src/direction2/experiments/run_amazon_batch.sh

set -e

# Portable: run from anywhere; resolve the repo root from this script's location
cd "$(dirname "$0")/../.."
PY="${PYTHON:-python3}"
BASE="$PY src/direction2/experiments/run_ccs.py --dataset Amazon --model BinaryGAT --epochs 100 --device cpu --use_val_threshold --lr 0.001 --dropout 0.1 --balanced_batch --pos_weight 1.0"

for seed in 0 1 2 3 4; do
    echo "=== Amazon random seed=$seed ==="
    $BASE --method random --topk 20 --seed $seed

done

for seed in 0 1 2 3 4; do
    echo "=== Amazon RIS(noSim) seed=$seed ==="
    $BASE --method ris --topk 20 --seed $seed --importance_mode relation_sim --lambda_stab 1.0 --alpha 1.0 --no_sim
done

for seed in 0 1 2 3 4; do
    echo "=== Amazon CCS seed=$seed ==="
    $BASE --method ccs --topk 20 --seed $seed --n_envs 3 --collab_bonus 0.1
done

echo "=== Amazon batch done ==="
