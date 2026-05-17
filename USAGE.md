# Usage Guide

## 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## 2. Run with synthetic demo data

```bash
python scripts/make_demo_data.py --output data/demo_autoimmune_sample.csv
python scripts/eda.py --data data/demo_autoimmune_sample.csv --outdir reports/eda
python scripts/train.py --data data/demo_autoimmune_sample.csv --model random_forest --outdir reports/run_outputs
python scripts/explain.py --data data/demo_autoimmune_sample.csv --model-path reports/run_outputs/random_forest_pipeline.joblib
```

## 3. Run with your real dataset

Place the real CSV outside the public repository if it contains sensitive health-related records. Then run:

```bash
python scripts/preprocess.py --input /path/to/raw_autoimmune.csv --output data/processed/cleaned_autoimmune.csv
python scripts/train.py --data data/processed/cleaned_autoimmune.csv --model random_forest
python scripts/train.py --data data/processed/cleaned_autoimmune.csv --model xgboost
python scripts/train.py --data data/processed/cleaned_autoimmune.csv --model svm
python scripts/tune.py --data data/processed/cleaned_autoimmune.csv --model random_forest --n-iter 20
```

## 4. Expected dataset format

The scripts support either:

1. A single multiclass target column named `Diagnosis`, or
2. One-hot target columns beginning with `Diagnosis_`.

Identifier columns such as `Patient_ID` are automatically removed.

## 5. Before publishing

- Do not publish raw health data unless you have permission and de-identification clearance.
- Replace historical notebook metrics with fresh script-generated results.
- Keep claims limited to research/proof-of-concept unless externally validated.
