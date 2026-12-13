# ICS — Training-Free Graph Sparsification as a Robust Defense against Structural Attacks on Fraud-Detection Graphs

Code and evaluation protocol for the systematic benchmark described in the manuscript
submitted to *Discover Artificial Intelligence* (Springer). It accompanies the paper
"Training-Free Graph Sparsification as a Robust Defense against Structural Attacks on
Fraud Detection Graphs: A Systematic Benchmark".

## Method

**ICS (Invariant Collaborative Sparsification)** is a training-free, label-free edge-selection
method for fraud-detection graphs. Every edge is scored by (i) feature consistency,
(ii) cross-environment stability, and (iii) an optional multi-relation collaborative bonus;
the top-`k` edges are kept *before* any downstream model is trained. Because it consumes only
features and structure, it can be composed with any graph model (here: BinaryGAT).

## Repository layout

- `src/direction2/` — ICS implementation, baselines (random top-`k`, KCES, GraphConsis,
  a PC-GNN-style sampler), datasets (YelpChi, Amazon, Elliptic), training/eval, and the
  attack benchmark entry points:
  - `experiments/run_attack.py` — run one (dataset, attack, defense, seed) combination.
  - `experiments/phase2_launcher.py` — run the full 198-combination matrix; spawns one
    isolated subprocess per combination, honors a wall-clock budget (`--max-hours`), and
    resumes from already-produced CSVs.
  - `experiments/aggregate_attack_results.py` — aggregate all produced CSVs into the
    summary table (AUC mean ± std over seeds).
  - `experiments/run_ccs.py` — run one (dataset, model, sparsification method, seed)
    combination for clean/OOD/ablation experiments; supports `full`, `random`, `ccs`,
    `dropedge`, `ris`, `pcgnn`, `kces`, `graphconsis`, plus `--cluster_train_only`
    (inductive deployment variant) and `--no_stab` / `--no_collab` ablation flags.
  - `experiments/run_multi_seed.sh` — reproduce the main clean-graph table.
  - `experiments/e1_train_only_batch.py` — inductive (training-only clustering) variant
    of the main table (Section 4.1.1 of the revised manuscript).
  - `experiments/e2_multiarch.py` — multi-architecture validation on GCN and GAT backbones,
    clean and under DICE/PRBCD attacks (new Section 5.7, Tables 7–8).
  - `experiments/e2_amazon_gcn_extra_seeds.py` — extra seeds (5–9) for the two Amazon+GCN
    clean cells to stabilize means under occasional training collapse.
  - `experiments/e3b_adaptive_attack.py` — adaptive (defense-aware) attack evaluation:
    feature-cloned injected edges, with an optional forged multi-relation variant.
  - `experiments/analyze_attack_retention.py` — audit of each defense's retention rate of
    injected adversarial edges and of the deleted/added edge label composition per attack
    (replays deterministic attacks; caches perturbed graphs under `results/attack_cache/`).
  - `experiments/e5_missing_baselines.py` — completes the missing baseline cells
    (KCES / GraphConsis / PC-GNN on Elliptic and on the OOD split).
- `src/common/attacks/` — unified attack dispatcher `connect.py` and the implementations of
  CAMOUFLAGE, PRBCD, Metattack, and a BinarizedAttack-style structural perturbation, plus
  `resource_limiter.py` (CPU/memory guard). `connect.py` imports `deeprobust_wrapper` from
  this same folder.
- `paper/paper_discover.tex` — LaTeX source of the revised manuscript (Springer sn-jnl template; `paper/sn-jnl.cls` is the class file).
- `RESULTS.md` — the aggregated 198-run attack benchmark (AUC mean ± std across seeds).

## Dependencies

- Python 3.12+
- `torch`, `torch_geometric`
- `deeprobust` (provides PRBCD / Metattack / DICE / Nettack)
- `scikit-learn`, `numpy`, `scipy`, `pandas`, `matplotlib`

Verified versions (CPU): torch 2.8.0+cpu, torch_geometric 2.7.0, scikit-learn 1.7.1,
numpy 2.3.2, scipy 1.16.1, pandas 2.3.1, matplotlib 3.10.5. See `requirements.txt`.

The scripts add `src/direction2/{data,models,utils}` and `src/common/attacks` to `sys.path`
automatically, so no manual `PYTHONPATH` setup is required.

## Datasets

All data lives under the repository root in `data/` (git-ignored):

| Dataset | Location | How to obtain |
|---|---|---|
| YelpChi | `data/raw/Fraud/Yelp` | automatic — `download_datasets.py` |
| Amazon | `data/raw/Fraud/Amazon` | automatic — `download_datasets.py` |
| Elliptic | `data/elliptic/raw/` | **manual** — see below |

```bash
# automatic (YelpChi + Amazon, downloaded via PyG's FraudDataset):
cd src/direction2/data && python download_datasets.py
```

**Elliptic (manual, one time):** download
<https://www.kaggle.com/ellipticco/elliptic-data-set> (free Kaggle account) and place

- `elliptic_txs_features.csv`
- `elliptic_txs_edgelist.csv`
- `elliptic_txs_classes.csv`

into `data/elliptic/raw/`. The `.csv.zip` archives are accepted as well; the loader
auto-detects either form and reports exactly which files are missing otherwise.
Re-running `download_datasets.py` validates the Elliptic files too.

## Reproduce

Single combination:

```bash
cd src/direction2/experiments
python run_attack.py --dataset YelpChi --attack camo --defense ics --seed 0
```

Full 198-run matrix (Amazon / YelpChi / Elliptic, 5 structural attacks, 4 sparsifiers,
5 seeds for Amazon and YelpChi and 3 seeds for Elliptic, where runs are the most
expensive; resumes from existing outputs):

```bash
cd src/direction2/experiments
python phase2_launcher.py --max-hours 8
```

Aggregate the produced CSVs:

```bash
cd src/direction2/experiments
python aggregate_attack_results.py
```

## Notes

- Sparsification is deterministic given the data: K-means uses a fixed random state, so
  environments are a fixed property of each dataset; only model initialization varies across seeds.
- All reported numbers are mean ± std (population std) over the seeds above.
- A full CPU re-run of the 198-combination matrix is segmented into wall-clock-bounded
  batches via `--max-hours`; each combination runs in an isolated subprocess so memory is
  reclaimed cleanly between runs.

## License

Released for the reproducibility of the submitted work.
