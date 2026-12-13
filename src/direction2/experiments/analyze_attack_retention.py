# -*- coding: utf-8 -*-
"""E4/E3a: 结构攻击边构成 + 对抗边留存率审计（Major revision）。

回答两个审稿问题：
1) Amazon 上 random 在 PRBCD/Nettack 下 AUC 为何反升？——统计攻击删/加边的
   端点标签构成（ff/fb/bb），验证"删边在去噪"假说。
2) ICS 到底过滤掉了多少对抗边？——注入边被 ICS top-k 保留的比例 vs random top-k，
   并拆出 sim-only 变体看各组件贡献。

攻击是确定性的（seed 固定），直接重放 run_attack.py / connect.py 的同一函数。
攻击图缓存到 results/attack_cache/ 供 E3b 自适应攻击复用。

产物：results/direction2/attack_retention_summary.csv
用法：python analyze_attack_retention.py [--seeds 0 1 2]
"""
import argparse
import sys
import time
from pathlib import Path

import torch

torch.set_num_threads(6)  # 与并行任务共享机器，遵守 70% 上限

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src" / "common" / "attacks"))

from ccs import CausalCollaborativeSparsification
from fraud_dataset import FraudDataset
from run_attack import dice_attack, nettack_attack, random_sparsify
from connect import attack_to_edge_index

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "results" / "attack_cache"
CACHE.mkdir(parents=True, exist_ok=True)

ATTACKS = ["dice", "nettack", "camo", "prbcd", "binarized"]


def enc_undirected(edge_index, num_nodes):
    a, b = edge_index[0].long(), edge_index[1].long()
    lo, hi = torch.minimum(a, b), torch.maximum(a, b)
    return lo * num_nodes + hi


def label_comp(edge_index, y, num_nodes):
    """无向边端点标签构成，返回 (ff, fb, bb) 计数。"""
    enc = enc_undirected(edge_index, num_nodes)
    uniq = torch.unique(enc)
    lo = uniq // num_nodes
    hi = uniq % num_nodes
    yl, yr = y[lo], y[hi]
    ff = int(((yl == 1) & (yr == 1)).sum())
    bb = int(((yl == 0) & (yr == 0)).sum())
    fb = int(uniq.numel()) - ff - bb
    return ff, fb, bb


def build_attacked(data, dataset, attack, seed, budget=0.05):
    cache = CACHE / f"{dataset}_{attack}_s{seed}.pt"
    if cache.exists():
        ei = torch.load(cache, weights_only=True)
        return ei
    t0 = time.time()
    if attack == "dice":
        ei = dice_attack(data, budget=budget, seed=seed)
    elif attack == "nettack":
        ei = nettack_attack(data, budget=budget, seed=seed, device="cpu")
    else:
        ei, _ = attack_to_edge_index(data, attack, budget=budget, seed=seed, device="cpu")
    print(f"    attack={attack} seed={seed} rebuilt in {time.time()-t0:.0f}s", flush=True)
    torch.save(ei, cache)
    return ei


def ics_keep_mask(data_attacked, edge_index_dict, seed, topk, no_stab=False, no_collab=False):
    """对攻击后图跑 ICS，返回保留边的无向编码集合。"""
    ccs = CausalCollaborativeSparsification(
        n_envs=3, topk=topk, env_stability_weight=1.0, device="cpu",
        collab_bonus=0.1, use_stab=not no_stab, use_collab=not no_collab,
        seed=seed, env_mode="kmeans")
    new_data, _ = ccs.fit_transform(data_attacked, edge_index_dict=edge_index_dict)
    return set(enc_undirected(new_data.edge_index, data_attacked.num_nodes).tolist())


def analyze(dataset, attack, seed):
    use_hetero = True  # 与 run_attack.py 中 defense=ics 的加载方式一致
    ds = FraudDataset(root=ROOT / "data" / "raw" / "Fraud", name=dataset, use_hetero=use_hetero)
    data = ds[0]
    N = data.num_nodes
    y = data.y
    topk = 20

    ei_orig = data.edge_index
    ei_att = build_attacked(data, dataset, attack, seed)

    orig_set = set(enc_undirected(ei_orig, N).tolist())
    att_set = set(enc_undirected(ei_att, N).tolist())
    del_edges = orig_set - att_set
    add_edges = att_set - orig_set

    # 删/加边标签构成
    if del_edges:
        de = torch.tensor(sorted(del_edges))
        d_lo, d_hi = de // N, de % N
        yl, yr = y[d_lo], y[d_hi]
        d_ff = int(((yl == 1) & (yr == 1)).sum())
        d_bb = int(((yl == 0) & (yr == 0)).sum())
        d_fb = len(del_edges) - d_ff - d_bb
    else:
        d_ff = d_fb = d_bb = 0
    if add_edges:
        ae = torch.tensor(sorted(add_edges))
        a_lo, a_hi = ae // N, ae % N
        yl, yr = y[a_lo], y[a_hi]
        a_ff = int(((yl == 1) & (yr == 1)).sum())
        a_bb = int(((yl == 0) & (yr == 0)).sum())
        a_fb = len(add_edges) - a_ff - a_bb
    else:
        a_ff = a_fb = a_bb = 0

    # 在攻击后图上做防御选择
    data_att = data.clone()
    data_att.edge_index = ei_att
    eid = data.edge_index_dict if hasattr(data, "edge_index_dict") else None

    keep_ics = ics_keep_mask(data_att, eid, seed, topk)
    keep_sim = ics_keep_mask(data_att, eid, seed, topk, no_stab=True, no_collab=True)
    ei_rand = random_sparsify(ei_att, N, topk, seed=42)
    keep_rand = set(enc_undirected(ei_rand, N).tolist())

    def ret(keep):
        return len(add_edges & keep) / max(len(add_edges), 1)

    row = {
        "dataset": dataset, "attack": attack, "seed": seed,
        "n_del": len(del_edges), "n_add": len(add_edges),
        "del_ff": d_ff, "del_fb": d_fb, "del_bb": d_bb,
        "add_ff": a_ff, "add_fb": a_fb, "add_bb": a_bb,
        "ret_ics": round(ret(keep_ics), 4),
        "ret_sim_only": round(ret(keep_sim), 4),
        "ret_random": round(ret(keep_rand), 4),
        "final_inject_frac_ics": round(len(add_edges & keep_ics) / max(len(keep_ics), 1), 4),
    }
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    rows = []
    # binarized 只在 YelpChi 上跑过（Amazon 表无此攻击行）
    matrix = {"Amazon": ["dice", "nettack", "camo", "prbcd"],
              "YelpChi": ATTACKS}
    for dataset, attacks in matrix.items():
        for attack in attacks:
            for seed in args.seeds:
                print(f">>> {dataset} | {attack} | seed={seed}", flush=True)
                try:
                    rows.append(analyze(dataset, attack, seed))
                except Exception as e:
                    print(f"    ERROR: {e}", flush=True)
                # 逐行落盘，中断不丢
                out = ROOT / "results" / "direction2" / "attack_retention_summary.csv"
                with open(out, "w") as f:
                    keys = list(rows[0].keys())
                    f.write(",".join(keys) + "\n")
                    for r in rows:
                        f.write(",".join(str(r[k]) for k in keys) + "\n")

    print("\n=== SUMMARY ===")
    for r in rows:
        print(r, flush=True)
    print(f"\nSaved {len(rows)} rows to results/direction2/attack_retention_summary.csv")


if __name__ == "__main__":
    main()
