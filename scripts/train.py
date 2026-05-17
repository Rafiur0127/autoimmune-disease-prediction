#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import joblib

from autoimmune_biomarker_ml.data import load_dataset, clean_column_names, drop_identifier_columns, extract_target
from autoimmune_biomarker_ml.models import build_pipeline
from autoimmune_biomarker_ml.evaluation import evaluate_holdout, evaluate_repeated_cv, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate autoimmune disease classifier.")
    parser.add_argument("--data", required=True, help="CSV file containing features and target")
    parser.add_argument("--model", default="random_forest", choices=["random_forest", "xgboost", "svm"])
    parser.add_argument("--target", default="Diagnosis")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--outdir", default="reports/run_outputs")
    args = parser.parse_args()

    df = load_dataset(args.data)
    df = clean_column_names(df)
    df = drop_identifier_columns(df)
    X, y = extract_target(df, target_column=args.target)

    pipeline = build_pipeline(X, model_name=args.model, random_state=args.random_state)
    holdout = evaluate_holdout(pipeline, X, y, test_size=args.test_size, random_state=args.random_state)
    fitted = holdout.pop("fitted_pipeline")
    cv = evaluate_repeated_cv(build_pipeline(X, model_name=args.model, random_state=args.random_state), X, y, random_state=args.random_state)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    save_json({"holdout": holdout, "repeated_cv": cv}, outdir / f"{args.model}_metrics.json")
    joblib.dump(fitted, outdir / f"{args.model}_pipeline.joblib")
    print(f"Saved metrics and model to {outdir}")
    print({k: round(v, 4) for k, v in holdout.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
