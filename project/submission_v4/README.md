# Baseline submission — Predictive Evaluation Competition

Files in this directory **are** the Codabench submission (zip the directory
contents, not the directory).

| File | Role |
|---|---|
| `model.py` | **Required** entry point: `predict(input, labeled=None) -> float`. |
| `labeling.py` | Optional entry point: `acquisition_function(input) -> float` (uncertainty sampling). |
| `featurelib.py` | Shared, pure-stdlib feature/back-off logic used by both. |
| `baseline_params.json` | Fitted state baked into the ZIP (~210 KB). Produced by `../train_baseline.py`. |
| `requirements.txt` | Intentionally empty — code is pure stdlib, so it runs even when the sandbox disables package installs. |
| `models.txt` | Intentionally empty — no HF model is loaded at runtime. |

## Method (one paragraph)

A Rasch-style **additive-logit** model — the spec's PGE "Stage 1 + simple maps"
recipe. `logit P(pass) = subject_ability + (benchmark_difficulty − global) +
(condition_offset) + (subject×benchmark interaction)`. Every term is an
empirical-Bayes shrunken logit estimated offline from the 16 audited
`measurement-db` benchmarks (5.36M responses). Unknown keys back off to their
parent, so a **cold-start / brand-new benchmark contributes a 0 offset** and the
prediction degrades to the subject's overall ability prior (every test subject
is seen in training — the spec calls this lookup "already a reasonable
baseline"). The optional adaptive-labeling channel fits a **ridge-regularized
global Platt transform** `sigmoid(a·z + b)` anchored at the identity, so a thin
or uncertainty-biased label set cannot regress the score, while a large
informative one corrects genuine miscalibration / distribution shift.

## Constraints honored

- **Network-isolated sandbox**: zero imports beyond the standard library; no
  outbound calls in `predict()` / `acquisition_function()`.
- **Load once at module scope**: `baseline_params.json` is read at import; every
  `predict()` call reuses it. Per-round Platt fit is cached by labeled-set
  signature.
- **Native floats**: every return is `float(...)`, finite, clipped to
  `[epsilon, 1-epsilon]` for log-loss safety.
- **No state across rounds**: only the current round's calibration is cached.

## Reproduce (Gradescope requirement)

```bash
cd ..                       # project root
uv run train_baseline.py    # CPU only, ~minutes, $0 Modal; writes submission/baseline_params.json
uv run smoke_test.py        # honest item-cold-start validation vs the two reference baselines
```

## Build the ZIP

```bash
cd ..
uv run make_zip.py          # portable; or: cd submission && zip -r ../baseline_submission.zip . -x '__pycache__/*'
```
