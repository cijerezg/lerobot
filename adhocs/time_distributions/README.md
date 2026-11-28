# time_distributions

Question: how do the training time distributions of MolmoAct2 and FLUX 3 compare?

Run from the workspace root:

```bash
uv run --no-project --python .venv/bin/python lerobot/adhocs/time_distributions/plot.py
```

Reads the config defaults of both policies and writes `time_distributions.png` next to the script. The x axis is
the noise level (0 = clean, 1 = pure noise); MolmoAct2 has noise at t = 0, so it is drawn against 1 - t.

Findings (2026-11-27, config defaults):

| distribution | 10% | median | 90% |
|---|---|---|---|
| MolmoAct2 actions, Beta(1, 1.5) | 0.215 | 0.630 | 0.932 |
| FLUX 3 actions, logistic width 0.75 + shift 42 | 0.890 | 0.977 | 0.995 |
| FLUX 3 video, logit-normal(1.08, 1) | 0.450 | 0.747 | 0.914 |
