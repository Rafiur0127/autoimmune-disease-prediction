from __future__ import annotations

import pandas as pd
from autoimmune_biomarker_ml.data import extract_target, drop_identifier_columns
from autoimmune_biomarker_ml.models import build_pipeline
from autoimmune_biomarker_ml.evaluation import evaluate_holdout


def test_extract_target_single_column():
    df = pd.DataFrame({
        "Patient_ID": [1, 2, 3, 4, 5, 6],
        "Age": [20, 30, 40, 50, 60, 70],
        "Gender": ["F", "M", "F", "M", "F", "M"],
        "CRP": [1, 2, 10, 12, 4, 5],
        "Diagnosis": ["A", "A", "B", "B", "C", "C"],
    })
    df = drop_identifier_columns(df)
    X, y = extract_target(df)
    assert "Diagnosis" not in X.columns
    assert len(y) == 6


def test_random_forest_pipeline_smoke():
    df = pd.DataFrame({
        "Age": [20, 22, 24, 60, 62, 64, 40, 42, 44],
        "Gender": ["F", "M", "F", "M", "F", "M", "F", "M", "F"],
        "CRP": [1, 2, 1.5, 20, 22, 19, 8, 9, 7],
        "ANA": [0, 0, 0, 1, 1, 1, 1, 1, 0],
        "Diagnosis": ["Normal", "Normal", "Normal", "SLE", "SLE", "SLE", "RA", "RA", "RA"],
    })
    X, y = extract_target(df)
    pipe = build_pipeline(X, model_name="random_forest")
    result = evaluate_holdout(pipe, X, y, test_size=0.33, random_state=1)
    assert 0.0 <= result["accuracy"] <= 1.0
