from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from .data import split_feature_types
from .features import build_preprocessor


def make_estimator(model_name: str, random_state: int = 42):
    name = model_name.lower().replace("_", "-")
    if name in {"random-forest", "rf"}:
        return RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=1,
        )
    if name in {"svm", "svc"}:
        return SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=random_state,
        )
    if name in {"xgboost", "xgb"}:
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("Install xgboost to use model_name='xgboost'.") from exc
        return XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=random_state,
            n_jobs=1,
        )
    raise ValueError("model_name must be one of: random_forest, xgboost, svm")


def build_pipeline(X, model_name: str = "random_forest", random_state: int = 42) -> Pipeline:
    numeric_cols, categorical_cols = split_feature_types(X)
    scale_numeric = model_name.lower() in {"svm", "svc"}
    preprocessor = build_preprocessor(numeric_cols, categorical_cols, scale_numeric=scale_numeric)
    return Pipeline([
        ("preprocess", preprocessor),
        ("model", make_estimator(model_name, random_state=random_state)),
    ])
