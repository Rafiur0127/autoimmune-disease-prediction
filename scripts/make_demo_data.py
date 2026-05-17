#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Create synthetic demo data for testing the repository scripts.")
    parser.add_argument("--output", default="data/demo_autoimmune_sample.csv")
    parser.add_argument("--n", type=int, default=240)
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    classes = np.array(["Normal", "Rheumatoid arthritis", "Systemic lupus erythematosus (SLE)"])
    y = rng.choice(classes, size=args.n, p=[0.34, 0.33, 0.33])
    severity = pd.Series(y).map({"Normal": 0.0, "Rheumatoid arthritis": 1.0, "Systemic lupus erythematosus (SLE)": 1.5}).to_numpy()
    df = pd.DataFrame({
        "Patient_ID": np.arange(1, args.n + 1),
        "Age": rng.integers(18, 80, size=args.n),
        "Gender": rng.choice(["Female", "Male"], size=args.n),
        "ESR": rng.normal(12 + 18 * severity, 5, size=args.n).clip(1),
        "CRP": rng.normal(3 + 10 * severity, 3, size=args.n).clip(0),
        "Hemoglobin": rng.normal(14 - 1.2 * severity, 0.8, size=args.n),
        "WBC_Count": rng.normal(6 + 1.8 * severity, 1.0, size=args.n),
        "ANA": np.where(severity > 0, rng.choice([0, 1], size=args.n, p=[0.25, 0.75]), rng.choice([0, 1], size=args.n, p=[0.85, 0.15])),
        "Anti_dsDNA": np.where(y == "Systemic lupus erythematosus (SLE)", rng.choice([0, 1], size=args.n, p=[0.15, 0.85]), rng.choice([0, 1], size=args.n, p=[0.9, 0.1])),
        "Rheumatoid_factor": np.where(y == "Rheumatoid arthritis", rng.choice([0, 1], size=args.n, p=[0.2, 0.8]), rng.choice([0, 1], size=args.n, p=[0.88, 0.12])),
        "Diagnosis": y,
    })
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved synthetic demo data to {out}")


if __name__ == "__main__":
    main()
