# Contributing

1. Keep raw datasets out of version control.
2. Add tests for any new preprocessing or modeling logic.
3. Do not fit imputers, scalers, or encoders before train/test splitting.
4. Store metrics in `reports/` and saved models in `models/` or `reports/run_outputs/`.
5. Keep public claims aligned with the validation actually performed.
