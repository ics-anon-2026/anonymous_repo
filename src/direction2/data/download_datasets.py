# -*- coding: utf-8 -*-
"""下载方向二所需欺诈检测数据集"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
os.environ["PYG_DATASET_DIR"] = str(RAW_DIR)

from torch_geometric.datasets import FraudDataset


def download_fraud_yelp():
    dataset = FraudDataset(root=RAW_DIR / "Fraud", name="Yelp")
    data = dataset[0]
    print(f"YelpChi: {data.num_nodes} nodes, {data.num_edges} edges, {data.num_features} features")
    return dataset


def download_fraud_amazon():
    dataset = FraudDataset(root=RAW_DIR / "Fraud", name="Amazon")
    data = dataset[0]
    print(f"Amazon: {data.num_nodes} nodes, {data.num_edges} edges, {data.num_features} features")
    return dataset


ELLIPTIC_FILES = ["elliptic_txs_features.csv",
                  "elliptic_txs_edgelist.csv",
                  "elliptic_txs_classes.csv"]


def prepare_elliptic():
    """Validate / normalise the manually downloaded Elliptic Bitcoin dataset.

    Kaggle serves the three plain CSVs; the loader also accepts the .csv.zip
    archives. Either form works, so this only reports what it finds.
    Download page: https://www.kaggle.com/ellipticco/elliptic-data-set
    """
    elliptic_raw = ROOT / "data" / "elliptic" / "raw"
    elliptic_raw.mkdir(parents=True, exist_ok=True)
    missing = []
    for name in ELLIPTIC_FILES:
        csv_path = elliptic_raw / name
        zip_path = elliptic_raw / (name + ".zip")
        if csv_path.exists():
            print(f"Elliptic: found {name} ({csv_path.stat().st_size / 1e6:.1f} MB)")
        elif zip_path.exists():
            print(f"Elliptic: found {name}.zip ({zip_path.stat().st_size / 1e6:.1f} MB)")
        else:
            missing.append(name)
    if missing:
        raise FileNotFoundError(
            "Elliptic Bitcoin dataset incomplete. Missing: "
            + ", ".join(missing)
            + ". Download it from https://www.kaggle.com/ellipticco/elliptic-data-set "
              "(requires a free Kaggle account) and place the files in "
              f"{elliptic_raw}.")


if __name__ == "__main__":
    print("Downloading Direction-2 fraud datasets ...")
    download_fraud_yelp()
    download_fraud_amazon()
    print("YelpChi and Amazon ready (downloaded automatically via PyG).")
    try:
        prepare_elliptic()
        print("All direction-2 datasets ready.")
    except FileNotFoundError as e:
        print(f"[manual step required] {e}")
        print("YelpChi and Amazon are ready; Elliptic must be fetched manually.")
