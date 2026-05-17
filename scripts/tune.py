#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import json
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from autoimmune_biomarker_ml.data import load_dataset, clean_column_names, drop_identifier_columns, extract_target
from autoimmune_biomarker_ml.models import build_pipeline


def params_for(model: str) -> dict:
    if model == "random_forest":
        return {
            "model__n_estimators": [100, 200, 300, 500],
            "model__max_depth": [None, 4, 8, 12, 20],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", "log2", None],
        }
    if model == "svm":
        return {
            "model__C": [0.1, 1, 10, 50],
            "model__gamma": ["scale", "auto", 0.01, 0.1, 1.0],
        }
    if model == "xgboost":
        return {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [2, 3, 4, 6],
            "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
        }
    raise ValueError(model)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run randomized hyperparameter search.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", default="random_forest", choices=["random_forest", "xgboost", "svm"])
    parser.add_argument("--target", default="Diagnosis")
    parser.add_argument("--n-iter", type=int, default=10)
    parser.add_argument("--outdir", default="reports/run_outputs")
    args = parser.parse_args()

    df = drop_identifier_columns(clean_column_names(load_dataset(args.data)))
    X, y = extract_target(df, target_column=args.target)
    pipe = build_pipeline(X, model_name=args.model)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        pipe,
        param_distributions=params_for(args.model),
        n_iter=args.n_iter,
        scoring="f1_weighted",
        cv=cv,
        random_state=42,
        n_jobs=1,
        verbose=1,
    )
    search.fit(X, y)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    result = {"best_score": float(search.best_score_), "best_params": search.best_params_}
    (outdir / f"{args.model}_tuning.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
