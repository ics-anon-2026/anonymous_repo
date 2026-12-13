# -*- coding: utf-8 -*-
"""E5: 补基线缺格（Major revision R4.W2）。

1) Elliptic 主表（Table 1）补 kces / graphconsis / pcgnn × seeds 0-2（k=10）
2) OOD 主表（Table 3, M=5, seed 2026, 3 seeds）补 kces / graphconsis / pcgnn
   × YelpChi / Amazon
超参与主实验完全一致。
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN_CCS = Path(__file__).resolve().parent / "run_ccs.py"
PYTHON = r"D:\Miniconda3\python.exe"

COMMON = ["--model", "BinaryGAT", "--balanced_batch", "--use_val_threshold",
          "--epochs", "100", "--lr", "0.001", "--dropout", "0.1"]


def run(dataset, method, seed, extra):
    cmd = [PYTHON, str(RUN_CCS), "--dataset", dataset, "--method", method,
           "--seed", str(seed)] + COMMON + extra
    print(f"\n>>> {dataset} {method} s{seed} {' '.join(extra)}", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    for line in r.stdout.splitlines():
        if "Test  acc=" in line:
            print("   ", line.strip(), flush=True)
            break
    if r.returncode != 0:
        print("ERROR:", r.stderr[-300:], file=sys.stderr, flush=True)


# 1) Elliptic 主表补格
for method in ["kces", "graphconsis", "pcgnn"]:
    for seed in range(3):
        run("Elliptic", method, seed, ["--topk", "10", "--n_envs", "3"])

# 2) OOD 补格（M=5, seed 2026，与 run_ood_v2 一致）
for dataset in ["YelpChi", "Amazon"]:
    for method in ["kces", "graphconsis", "pcgnn"]:
        for seed in range(3):
            run(dataset, method, seed,
                ["--topk", "20", "--n_envs", "3", "--ood_split",
                 "--ood_domains", "5", "--ood_seed", "2026"])

print("\nE5 MISSING-BASELINES DONE", flush=True)
