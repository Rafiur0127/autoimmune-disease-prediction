# A Comprehensive Biomarker Approach to Autoimmune Disease Classification Using Machine Learning

This repository contains a cleaned and CV-ready version of a research project on autoimmune disease classification using biomarker and clinical features. The original work was provided as Jupyter notebooks for preprocessing, EDA, Random Forest, XGBoost, and SVM modelling. This packaged version reorganizes the project into a reproducible machine learning repository.

## Project summary

The project investigates multiclass autoimmune disease classification using tabular biomarker data. The historical notebook results reported strong internal performance for Random Forest, XGBoost, and SVM, but the raw dataset was not included in the uploaded files. Therefore, this repository preserves the original notebooks and reported metrics while providing a cleaner workflow for rerunning the study when the dataset is available.

## Main improvements made

- Archived all original notebooks for traceability.
- Created a clean repository structure with `src/`, `scripts/`, `configs/`, `tests/`, , and `reports/`.
- Added modular Python code for data loading, target extraction, preprocessing, modeling, evaluation, and explainability.
- Replaced notebook-state preprocessing with a leakage-safer `Pipeline` and `ColumnTransformer` design.
- Added command-line scripts for preprocessing, EDA, training, tuning, and explainability.
- Added environment files, a Dockerfile, tests, CV blurbs, and data governance notes.
- Added a synthetic demo dataset generator so the code can be tested without exposing health data.

## Repository layout

```text
autoimmune-biomarker-ml/
├── notebooks/                        # Clean presentation notebook copies
├── src/autoimmune_biomarker_ml/      # Reusable Python package
├── scripts/                          # CLI scripts
├── configs/                          # Project configuration
├── tests/                            # Smoke tests
├── docs/                             # Audit, governance, report
├── reports/tables/                   # Historical metrics and audit tables
├── reports/figures/                  # Generated summary charts
├── data/                             # Demo data only; raw data is excluded
└── models/                           # Saved models from local reruns
```

## Historical notebook-reported results

These values were extracted from the uploaded notebooks and should be replaced after rerunning on the original dataset.

| Model | Test accuracy | Balanced accuracy | Macro F1 | Weighted F1 | Mean CV accuracy |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.9913 | 0.9917 | 0.9916 | 0.9913 | 0.9903 |
| XGBoost | 0.9899 | 0.9903 | 0.9902 | 0.9898 | 0.9896 |
| SVM | 0.9891 | Not consistently reported | 0.9895 | 0.9891 | 0.9883 |

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scriptsctivate
pip install -r requirements.txt
pip install -e .

python scripts/make_demo_data.py --output data/demo_autoimmune_sample.csv
python scripts/train.py --data data/demo_autoimmune_sample.csv --model random_forest
```

## Important limitation

The uploaded files did not include the raw dataset. This means the repository can be inspected, tested, and rerun on a compatible CSV, but the historical biomedical metrics cannot be independently reproduced until the original dataset is restored.

## Responsible use note

This project should be presented as a research and portfolio project. It is not a clinically validated diagnostic tool.
