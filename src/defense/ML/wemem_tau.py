"""
WeMeM — Threshold tau
=====================
Picks tau (`mem_thre` in wemem.yaml) from a mem-score CSV made by wemem_memscore.py:

    tau = max(0.5, 70th percentile)

The paper takes tau >= 0.5 (privacy risk rises above it) and keeps the high-risk samples
(mem-score >= tau) at or below 30% of the training set.

Usage (from ARIA/aria):
    python -m src.defense.ML.wemem_tau -p memscore/CIFAR_10_VGG11.csv
"""

import argparse

import numpy as np
import pandas as pd


def main(csv_path: str) -> None:
    scores = pd.read_csv(csv_path)["mem_score"].to_numpy()
    tau = max(0.5, float(np.percentile(scores, 70)))
    print(f"tau = {tau:.4f}: {np.mean(scores >= tau):.1%} of the {len(scores)} samples are high-risk")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find WeMeM's tau threshold from a mem-score CSV.")
    parser.add_argument("--path", "-p", type=str, required=True, help="Path to the mem-score CSV file.")
    main(parser.parse_args().path)
