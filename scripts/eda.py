#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from autoimmune_biomarker_ml.data import load_dataset, clean_column_names, drop_identifier_columns, extract_target


def main() -> None:
    parser = argparse.ArgumentParser(description="Create simple EDA tables and figures.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--target", default="Diagnosis")
    parser.add_argument("--outdir", default="reports/eda")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = drop_identifier_columns(clean_column_names(load_dataset(args.data)))
    X, y = extract_target(df, target_column=args.target)

    y.value_counts().rename_axis("class").reset_index(name="count").to_csv(outdir / "class_counts.csv", index=False)
    X.describe(include="all").transpose().to_csv(outdir / "feature_summary.csv")

    counts = y.value_counts().sort_values(ascending=True)
    plt.figure(figsize=(8, max(4, 0.35 * len(counts))))
    plt.barh(counts.index.astype(str), counts.values)
    plt.xlabel("Number of samples")
    plt.title("Class distribution")
    plt.tight_layout()
    plt.savefig(outdir / "class_distribution.png", dpi=160)
    print(f"Saved EDA outputs to {outdir}")


if __name__ == "__main__":
    main()
