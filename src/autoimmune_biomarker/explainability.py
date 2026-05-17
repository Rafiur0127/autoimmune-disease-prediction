from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.inspection import permutation_importance


def permutation_importance_table(pipeline, X, y, n_repeats: int = 10, random_state: int = 42) -> pd.DataFrame:
    result = permutation_importance(
        pipeline, X, y, n_repeats=n_repeats, random_state=random_state, n_jobs=1, scoring="accuracy"
    )
    return pd.DataFrame({
        "feature": list(X.columns),
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False)


def save_permutation_importance(pipeline, X, y, out_csv: str | Path) -> pd.DataFrame:
    table = permutation_importance_table(pipeline, X, y)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    return table
