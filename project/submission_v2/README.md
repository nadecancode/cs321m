# Submission v2 — amortized 2PL IRT (the organizers' intended pipeline)

ZIP these files for Codabench. v2 implements the PGE recipe of
**arXiv:2503.13335** (Truong, Tu, Liang, Li, Koyejo) using the organizers'
own `torch_measure.models.AmortizedIRT` offline.

| File | Role |
|---|---|
| `model.py` | Required: `predict(input, labeled=None) -> float`. |
| `labeling.py` | Optional: Fisher-information acquisition (their default `MaxInfoStrategy`). |
| `featurelib_v2.py` | numpy re-implementation of the item-MLP + IRT link + calibration (no torch_measure at test). |
| `irt_params.npz` | Exported: subject ability table θ (909) + item-net Linear weights. |
| `irt_meta.json` | pl, dims, benchmark→domain map, subject aliases, calibration (T, ε, per-domain offsets). |
| `models.txt` | `sentence-transformers/all-MiniLM-L6-v2` (pre-fetched item encoder). |
| `requirements.txt` | Empty by policy — runtime deps (numpy, sentence-transformers) are in the base image. |

## Method

`logit P(pass) = a · (θ_subject − b)`, where θ is a free per-subject
parameter (looked up — every test subject is seen) and `(b, a)` are predicted
from `MiniLM(item_text)` by a 3-layer MLP. Trained offline by BCE (= the
competition metric's negative) with soft targets for the 4 graded benchmarks.
Then global temperature + shrunk per-domain offset + metric-tuned clip ε; an
optional shrunk per-domain logit offset folds in the adaptive labels.

Item features are **text-only** by design: every scored benchmark is unseen,
so benchmark-identity features only invite shortcut learning that fails to
generalize. benchmark→domain is used solely for calibration.

## Reproduce / build

```bash
cd ..
uv run train_v2.py            # offline; CPU; $0 Modal; writes submission_v2/*
uv run make_zip.py submission_v2
```

`train_v2.py` prints the leave-benchmarks-out validation table (Regime A:
whole-benchmark cold-start; Regime B: unseen items, seen benchmarks ≈ v1's
split) with references and a v1-equivalent for an honest head-to-head.

## Relationship to v1

`../submission/` (v1) is the pure-stdlib Rasch baseline — zero runtime
dependencies, the documented ablation floor, and a robust fallback if the
sandbox cannot run sentence-transformers. v2 is the primary competition entry.
