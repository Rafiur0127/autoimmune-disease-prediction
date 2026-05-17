from __future__ import annotations

from pathlib import Path
import json
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split


def evaluate_holdout(pipeline, X, y, test_size: float = 0.2, random_state: int = 42) -> dict:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro")),
        "weighted_f1": float(f1_score(y_test, pred, average="weighted")),
        "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "classes": sorted(pd.Series(y).astype(str).unique().tolist()),
        "fitted_pipeline": pipeline,
    }


def evaluate_repeated_cv(pipeline, X, y, n_splits: int = 5, n_repeats: int = 3, random_state: int = 42) -> dict:
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "macro_f1": "f1_macro",
        "weighted_f1": "f1_weighted",
    }
    results = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=1)
    summary = {}
    for key in scoring:
        values = results[f"test_{key}"]
        summary[key] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "scores": [float(v) for v in values],
        }
    return summary


def save_json(data: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {k: v for k, v in data.items() if k != "fitted_pipeline"}
    path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
