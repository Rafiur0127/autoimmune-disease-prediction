# Data folder

The original raw dataset is not included in this package. Use `scripts/make_demo_data.py` to generate a small synthetic dataset for smoke testing.

Recommended layout for private local reruns:

```text
data/
├── raw/          # private, do not commit
├── processed/    # generated cleaned data, do not commit if sensitive
└── demo_autoimmune_sample.csv
```
