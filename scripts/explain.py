#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import joblib

from autoimmune_biomarker_ml.data import load_dataset, clean_column_names, drop_identifier_columns, extract_target
from autoimmune_biomarker_ml.explainability import save_permutation_importance


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate model-agnostic permutation importance table.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--target", default="Diagnosis")
    parser.add_argument("--output", default="reports/run_outputs/permutation_importance.csv")
    args = parser.parse_args()

    df = drop_identifier_columns(clean_column_names(load_dataset(args.data)))
    X, y = extract_target(df, target_column=args.target)
    pipeline = joblib.load(args.model_path)
    table = save_permutation_importance(pipeline, X, y, args.output)
    print(table.head(20).to_string(index=False))
    print(f"Saved importance table to {args.output}")


if __name__ == "__main__":
    main()
