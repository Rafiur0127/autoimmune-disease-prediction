#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from autoimmune_biomarker_ml.data import load_dataset, clean_column_names, drop_identifier_columns


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean raw autoimmune biomarker CSV without fitting model transformations.")
    parser.add_argument("--input", required=True, help="Path to raw CSV file")
    parser.add_argument("--output", default="data/processed/cleaned_autoimmune.csv", help="Output CSV path")
    args = parser.parse_args()

    df = load_dataset(args.input)
    df = clean_column_names(df)
    df = drop_identifier_columns(df)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"Saved cleaned data to {output} with shape {df.shape}")


if __name__ == "__main__":
    main()
