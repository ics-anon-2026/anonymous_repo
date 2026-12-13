# -*- coding: utf-8 -*-
"""E3b: 自适应攻击（Major revision R1.4 / R2.5 / R3.3 / R5.D7）。

白盒攻击者知晓 ICS 打分机制，为欺诈节点注入"能活下来"的欺诈-良性边：
- sim-adaptive：候选良性邻居中挑与欺诈节点特征 cos 相似度最高者；
- full-adaptive：再叠加关系协同 bonus（用与防御端相同的 edge_index_dict 计数），
  同时瞄准 sim/stab/collab 三个打分项。

威胁模型：纯边注入（budget = E*5%，全部用于加边，不动特征、不删边），
攻击后分别经 ICS / random top-k 稀疏化 → 训练 BinaryGAT → 评估。
对照：clean（各自防御）+ 非自适应 DICE（已有 CSV）。

产物：results/direction2/adaptive_summary.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(10)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "utils"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ccs import CausalCollaborativeSparsification
from fraud_dataset import FraudDataset
from gnn import BinaryGAT
from train_eval import evaluate_with_val_threshold
from run_ccs import train, random_sparsify
from analyze_attack_retention import enc_undirected

ROOT = Path(__file__).resolve().parents[3]


def relation_count_map(edge_index_dict, num_nodes):
    """(u,v)->关系数（双向计数），与 ccs.py 的 bonus 逻辑一致。"""
    enc_list = []
    for ei in edge_index_dict.values():
        enc_list.append(ei[0].long() * num_nodes + ei[1].long())
        enc_list.append(ei[1].long() * num_nodes + ei[0].long())
    enc = torch.cat(enc_list)
    uniq, counts = torch.unique(enc, return_counts=True)
    return uniq, counts


def adaptive_inject(data, edge_index_dict, budget=0.05, seed=0,
                    mode="full", n_cand=2000):
    """白盒自适应边注入。返回攻击后的 edge_index。

    mode: "sim" 只瞄准特征相似度；"full" 再叠加关系协同 bonus。
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    N = data.num_nodes
    E = data.edge_index.size(1)
    n_add = int(E * budget / 2)  # 与其余攻击同一总预算（5%，全部用于注入）
    y = data.y
    x = F.normalize(data.x, dim=1)

    if mode == "full" and edge_index_dict:
        rel_uniq, rel_counts = relation_count_map(edge_index_dict, N)
    else:
        rel_uniq = rel_counts = None

    existing = set(enc_undirected(data.edge_index, N).tolist())

    fraud_nodes = (y == 1).nonzero(as_tuple=True)[0]
    benign_nodes = (y == 0).nonzero(as_tuple=True)[0]

    pairs = []
    max_fraud = min(len(fraud_nodes), max(1, n_add // 5))
    per_node = max(1, n_add // max_fraud)  # 每个欺诈节点平均注入的无向边数
    f_perm = fraud_nodes[torch.randperm(len(fraud_nodes), generator=g)[:max_fraud]]
    for u in f_perm.tolist():
        if len(pairs) >= n_add * 2:
            break
        # 采样候选良性节点，算 u 的 ICS 视角分数
        idx = benign_nodes[torch.randperm(len(benign_nodes), generator=g)[:n_cand]]
        cos = (x[u].unsqueeze(0) * x[idx]).sum(dim=1)
        score = cos.clone()
        if rel_uniq is not None:
            enc_u = torch.full_like(idx, u) * N + idx
            pos = torch.searchsorted(rel_uniq, enc_u)
            found = (pos < rel_uniq.numel()) & (rel_uniq[pos] == enc_u)
            bonus = torch.zeros(len(idx))
            bonus[found] = rel_counts[pos[found]].float()
            score = score + 0.1 * bonus
        order = torch.argsort(score, descending=True)
        picked = 0
        for j in order.tolist():
            if picked >= per_node or len(pairs) >= n_add * 2:
                break
            v = int(idx[j])
            if u == v:
                continue
            e = (u * N + v) if u < v else (v * N + u)
            if e in existing:
                continue
            existing.add(e)
            pairs.append((u, v))
            pairs.append((v, u))
            picked += 1

    pairs = pairs[: n_add * 2]
    if pairs:
        add_t = torch.tensor(pairs, dtype=torch.long).t()
        return torch.cat([data.edge_index, add_t], dim=1).contiguous()
    return data.edge_index.contiguous()


def retention_of_injected(ei_orig, ei_att, ei_kept, num_nodes):
    o = set(enc_undirected(ei_orig, num_nodes).tolist())
    a = set(enc_undirected(ei_att, num_nodes).tolist())
    k = set(enc_undirected(ei_kept, num_nodes).tolist())
    injected = a - o
    return len(injected & k) / max(len(injected), 1)


def run_cell(dataset, mode, defense, seed, budget=0.05):
    topk = 20
    data = FraudDataset(root=ROOT / "data" / "raw" / "Fraud", name=dataset,
                        use_hetero=True)[0]
    ei_orig = data.edge_index.clone()
    N = data.num_nodes

    ei_att = adaptive_inject(data, data.edge_index_dict if hasattr(data, "edge_index_dict") else None,
                             budget=budget, seed=seed, mode=mode)
    data.edge_index = ei_att  # 防御在攻击后的图上进行

    if defense == "random":
        ei_kept = random_sparsify(ei_att, N, topk, seed=42).contiguous()
    else:
        ccs = CausalCollaborativeSparsification(
            n_envs=3, topk=topk, env_stability_weight=1.0, device="cpu",
            collab_bonus=0.1, use_stab=True, use_collab=True,
            seed=seed, env_mode="kmeans")
        d2, _ = ccs.fit_transform(data.clone(), edge_index_dict=data.edge_index_dict
                                  if hasattr(data, "edge_index_dict") else None)
        ei_kept = d2.edge_index

    ret = retention_of_injected(ei_orig, ei_att, ei_kept, N)

    data.edge_index = ei_kept
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = BinaryGAT(data.num_features, 64, heads=8, dropout=0.1)
    model = train(model, data, epochs=100, lr=0.001, device="cpu",
                  pos_weight=None, balanced_batch=True, metric="auc")
    (acc, f1, auc), thr = evaluate_with_val_threshold(model, data, data.test_mask, "cpu")
    return {"dataset": dataset, "mode": mode, "defense": defense, "seed": seed,
            "budget": budget, "n_add": int(ei_att.size(1) - ei_orig.size(1)),
            "injected_retention": round(ret, 4),
            "test_acc": round(acc, 4), "test_f1": round(f1, 4), "test_auc": round(auc, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--datasets", nargs="+", default=["YelpChi", "Amazon"])
    args = ap.parse_args()

    out = ROOT / "results" / "direction2" / "adaptive_summary.csv"
    rows = []
    for dataset in args.datasets:
        for mode in ["sim", "full"]:
            for defense in ["ics", "random"]:
                for seed in args.seeds:
                    print(f">>> {dataset} adaptive-{mode} defense={defense} s{seed}", flush=True)
                    t0 = time.time()
                    r = run_cell(dataset, mode, defense, seed)
                    r["wall_s"] = int(time.time() - t0)
                    rows.append(r)
                    print("   ", r, flush=True)
                    with open(out, "w", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                        w.writeheader()
                        w.writerows(rows)
    print("\nE3B ADAPTIVE DONE", flush=True)


if __name__ == "__main__":
    main()
