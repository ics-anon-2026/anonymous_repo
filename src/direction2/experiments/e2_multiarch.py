# -*- coding: utf-8 -*-
"""E2: 多架构验证（Major revision R3.4 / R4.W2 / R5.D5）。

GCN、GAT（多分类监督）× {random, ICS}：
- clean：YelpChi/Amazon 5 seeds，Elliptic 3 seeds（k=10）
- 攻击：YelpChi/Amazon × {dice, prbcd} × seeds 0-2（攻击图复用 results/attack_cache/，
  须先跑完 analyze_attack_retention.py 生成缓存）

超参与 BinaryGAT 主实验一致：hidden 64, dropout 0.1, lr 1e-3, epochs 100,
patience 20, balanced batch, val 阈值。
产物：results/direction2/{ds}_{GCN|GAT}_{method}[...]_s{seed}.csv
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "utils"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ccs import CausalCollaborativeSparsification
from fraud_dataset import FraudDataset
from elliptic_dataset import EllipticDataset
from gnn import GCN, GAT
from train_eval import evaluate_with_val_threshold
from run_ccs import train, random_sparsify

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "results" / "attack_cache"


def load_data(dataset, use_hetero):
    if dataset == "Elliptic":
        ds = EllipticDataset(root=ROOT / "data" / "elliptic", use_hetero=use_hetero)
    else:
        ds = FraudDataset(root=ROOT / "data" / "raw" / "Fraud", name=dataset, use_hetero=use_hetero)
    return ds[0]


def build_model(name, in_ch, out_ch):
    if name == "GCN":
        return GCN(in_ch, 64, out_ch, num_layers=2, dropout=0.1)
    if name == "GAT":
        return GAT(in_ch, 64, out_ch, heads=8, dropout=0.1)
    raise ValueError(name)


def run_cell(dataset, model_name, method, attack, seed):
    topk = 10 if dataset == "Elliptic" else 20
    use_hetero = method == "ics"
    data = load_data(dataset, use_hetero)
    N = data.num_nodes

    if attack:
        cache = CACHE / f"{dataset}_{attack}_s{seed}.pt"
        if not cache.exists():
            print(f"    SKIP {dataset}/{attack}/s{seed}: no attack cache", flush=True)
            return None
        data.edge_index = torch.load(cache, weights_only=True)
        data.edge_index = data.edge_index.contiguous()

    if method == "random":
        data.edge_index = random_sparsify(data.edge_index, N, topk, seed=42).contiguous()
    elif method == "ics":
        ccs = CausalCollaborativeSparsification(
            n_envs=3, topk=topk, env_stability_weight=1.0, device="cpu",
            collab_bonus=0.1, use_stab=True, use_collab=True,
            seed=seed, env_mode="kmeans")
        eid = data.edge_index_dict if hasattr(data, "edge_index_dict") else None
        data, _ = ccs.fit_transform(data, edge_index_dict=eid)
        data = data.to("cpu")

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(model_name, data.num_features, int(data.y.max()) + 1)
    t0 = time.time()
    model = train(model, data, epochs=100, lr=0.001, device="cpu",
                  pos_weight=None, balanced_batch=True, metric="auc")
    train_time = time.time() - t0
    (acc, f1, auc), thr = evaluate_with_val_threshold(model, data, data.test_mask, "cpu")

    tag = f"_attack-{attack}" if attack else ""
    out = ROOT / "results" / "direction2" / f"{dataset}_{model_name}_{method}{tag}_k{topk}_s{seed}.csv"
    with open(out, "w") as f:
        f.write("dataset,model,method,attack,topk,seed,test_acc,test_f1,test_auc,train_time\n")
        f.write(f"{dataset},{model_name},{method},{attack or 'clean'},{topk},{seed},"
                f"{acc:.4f},{f1:.4f},{auc:.4f},{train_time:.2f}\n")
    print(f"    {dataset} {model_name} {method} {attack or 'clean'} s{seed}: "
          f"AUC={auc:.4f} ({train_time:.0f}s)", flush=True)
    return auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attacks-only", action="store_true")
    ap.add_argument("--clean-only", action="store_true")
    args = ap.parse_args()

    if not args.attacks_only:
        # clean：YelpChi/Amazon 5 seeds，Elliptic 3 seeds
        for dataset, seeds in [("YelpChi", range(5)), ("Amazon", range(5)),
                               ("Elliptic", range(3))]:
            for model_name in ["GCN", "GAT"]:
                for method in ["random", "ics"]:
                    for seed in seeds:
                        print(f">>> {dataset} {model_name} {method} clean s{seed}", flush=True)
                        run_cell(dataset, model_name, method, None, seed)

    if not args.clean_only:
        # 攻击：YelpChi/Amazon × dice/prbcd × seeds 0-2
        for dataset in ["YelpChi", "Amazon"]:
            for attack in ["dice", "prbcd"]:
                for model_name in ["GCN", "GAT"]:
                    for method in ["random", "ics"]:
                        for seed in range(3):
                            print(f">>> {dataset} {model_name} {method} {attack} s{seed}", flush=True)
                            run_cell(dataset, model_name, method, attack, seed)

    print("\nE2 MULTI-ARCH DONE", flush=True)


if __name__ == "__main__":
    main()
