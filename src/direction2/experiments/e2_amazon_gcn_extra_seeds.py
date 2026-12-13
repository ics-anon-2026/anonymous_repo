# -*- coding: utf-8 -*-
"""E2 补丁：Amazon GCN clean 不稳定格扩到 seeds 5-9（n=10），随后跑 E3b。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2_multiarch as m

for method in ["random", "ics"]:
    for seed in range(5, 10):
        print(f">>> Amazon GCN {method} clean s{seed} (extra)", flush=True)
        m.run_cell("Amazon", "GCN", method, None, seed)

print("E2 PATCH DONE", flush=True)
