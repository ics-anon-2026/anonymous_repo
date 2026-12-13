# -*- coding: utf-8 -*-
"""E1: train-only 环境聚类泄漏控制消融（Major revision R1.1/R2.4）。
YelpChi + Amazon × 5 seeds × 完整 ICS 配置（与主表完全一致）。
产物：results/direction2/{ds}_BinaryGAT_ccs_k20_s{seed}_trainOnly.csv
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN_CCS = Path(__file__).resolve().parent / "run_ccs.py"
PYTHON = r"D:\Miniconda3\python.exe"

COMMON = [
    "--model", "BinaryGAT",
    "--method", "ccs",
    "--topk", "20",
    "--n_envs", "3",
    "--balanced_batch",
    "--use_val_threshold",
    "--epochs", "100",
    "--lr", "0.001",
    "--dropout", "0.1",
    "--cluster_train_only",
]

for dataset in ["YelpChi", "Amazon"]:
    for seed in range(5):
        cmd = [PYTHON, str(RUN_CCS), "--dataset", dataset, "--seed", str(seed)] + COMMON
        print(f"\n>>> {dataset} seed={seed} trainOnly", flush=True)
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        for line in result.stdout.splitlines():
            if "Test  acc=" in line or "Env distribution" in line:
                print("   ", line.strip(), flush=True)
        if result.returncode != 0:
            print("ERROR:", result.stderr[-300:], file=sys.stderr, flush=True)

print("\nE1 TRAIN-ONLY BATCH DONE", flush=True)
