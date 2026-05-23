# v7 Handoff — Predictive Evaluation Competition (CS321m / Codabench 15934)

## TL;DR

- **`submission_v7.zip` is the current best entry: real score −0.61** (beats the
  baseline −0.79, beats v1 −0.67 by Δ +0.06, beats v3 −0.71 and v4/v5/v6 which
  all gave zero gain).
- v7 is **pure-stdlib** (numpy/torch/sentence-transformers/`models.txt` all
  absent) → identical runtime profile to v1, which is known to run cleanly on
  Codabench (v2 hung; do not revisit `models.txt` + sentence-transformers).
- The decisive lever vs v1: a per-item **easiness** model (hashed-ngram ridge on
  aggregated public per-item pass-rates) blended into v1's structured EB-Rasch
  logit with tuned weights, plus smoothed-target adaptive-label calibration
  and a mild shrink-to-0.5. Trained on CPU, **$0 Modal**.

## What v7 is (own implementation, the reference inspired the technique)

```
logit P = Lg
        + ws  · (L_subject     − Lg)              # shrunk per-subject ability
        + wi  · (item_ease     − Lg)              # NEW: text model output
        + wb  · (L_bench       − Lg)              # shrunk benchmark difficulty
        + wbc · (L_bench,cond  − L_bench)          # condition residual
        + wsb ·  subj×bench interaction
```

Defaults baked into `submission_v7/baseline_params.json` (v1's params + new
fields): `ws=0.85, wi=0.50, wb=0.12, wbc=0.20, wsb=0.30`,
`shrink_half=0.05, eps=0.02, smoothed-target sm=0.22`. Item-easiness model:
ridge on `DIM=1024` hashed n-gram + bigram features of item text (+ benchmark
token); trained offline by `train_v7.py` on aggregated per-item pass-rates
(empirical-Bayes shrunk toward the global pass-rate, K_ITEM=20). Fit
diagnostic: `corr(predicted, true)` ≈ 0.48 on training items.

Adaptive labels: smoothed-target `(y + 0.22)/1.44` → logit residual →
shrunken global + per-benchmark logit shift, count-weighted, capped.

## Critical warning — `eval_faithful.py` is UNRELIABLE for structural changes

It rated **v7 below v1**; reality is the opposite (real Δ +0.06). The harness
was 2-point-calibrated (v1 −0.67, v3 −0.71) and does not generalize to
structurally different models. **Do not tune blend weights or new structural
additions on it** — that is the v3/v4 over-fitting trap. Use it only as a
sanity check (crash-free, no degenerate 0.5 outputs, sensible variation). The
only trustworthy scorer is Codabench (50/day budget, 1000 total).

## Score ledger (real Codabench)

| zip | model | score |
|---|---|---:|
| `submission_v7.zip` | **v7 — structured + item-ease + blend** | **−0.61** ← current best |
| `submission.zip` | v1 — pure shrunk EB-Rasch | −0.67 (proven safe fallback) |
| organizer baseline | — | −0.79 |
| `submission_v3.zip` | v3 — GPU amortized IRT + MiniLM hybrid | −0.71 |
| `submission_v2.zip` | v2 — amortized IRT via `models.txt` | **hung at Preparing** |
| (offline only) v4/v5/v6 | EB+domain, temperature, PPI/DR | ≈0 gain |

## Repository layout (everything is under `cs321m/project/`)

```
project/
├── submission/             v1 (real -0.67)            -> submission.zip
├── submission_v7/          v7 (real -0.61) ★          -> submission_v7.zip
├── submission_v2/ v3/ v4/ v5/ v6/   dead-end variants (kept for the report)
├── train_baseline.py        v1 trainer (CPU)
├── train_v7.py              v7 trainer (CPU, $0 Modal)
├── train_modal.py train_modal_v3.py   GPU NN path (do not revive)
├── calibrate_v5.py v6.py    offline tuners (results superseded by v7)
├── eval_faithful.py         leaderboard-anchored harness — UNRELIABLE for
│                            structural changes; sanity-check only
├── make_zip.py              `uv run make_zip.py submission_v7` → zip
├── HANDOFF_V7.md            this file
├── RESEARCH.md              literature + agent synthesis
└── .cache_v2/               MiniLM embeddings cache (for v3, not needed for v7)
```

Operating contract: the **sibling** dir `cs321m/competition/` is a design plan
(see its `CLAUDE.md`); do **not** put implementation code there.

## Environment quirks (read these first)

- **`uv` is the only Python toolchain available** (no `python`/`pip` on
  PATH). Run scripts with `uv run --quiet train_v7.py` etc. The training
  scripts use PEP-723 inline dependency metadata at their top.
- Modal is authenticated (`~/.modal.toml`, workspace `allenzhg`). v7 does
  **not** need Modal — CPU training is sufficient for this model class. The
  GPU NN path (v3) was a dead end.
- Spec PDF: `~/Downloads/Predictive_Evaluation_Challenge-1.pdf`.

## Reproduce / build / submit

```bash
cd /home/nade/workspaces/external/stanford/cs321m/project

# regenerate the v7 artifact (CPU, ~few minutes; HF dataset cached)
uv run train_v7.py

# build the submission zip
uv run make_zip.py submission_v7        # writes submission_v7.zip (~96 KB)

# upload submission_v7.zip to:
#   https://www.codabench.org/competitions/15934/
# (50 submissions/day, 1000 total; metric = mean log-likelihood, higher better)
```

## Submission contract (Codabench, hard constraints — verified)

- ZIP contains `model.py` (required), optional `labeling.py`, `models.txt`,
  `requirements.txt`. v7 ships `model.py`, `labeling.py`, `featurelib.py`,
  `requirements.txt`, `baseline_params.json` — no `models.txt`.
- Sandbox is **network-isolated**, container fresh per round, **hidden
  logs** (no signal whether a submission crashed). v7's pure-stdlib profile is
  the only one with zero hang risk; v2 stalled because `models.txt` +
  sentence-transformers + unbatched encode either hung at "Preparing" or
  exceeded the per-round time budget.
- Runtime `pip install` is disabled by default; rely **only** on what's
  already in the base image. v7 uses stdlib (`hashlib`, `math`, `json`, `re`)
  — guaranteed available.
- 50 submissions/team/day (UTC), 1000 total. Use them for real-leaderboard
  signal on structural changes — that is the only trustworthy validator.

## Why v7 worked (and why the GPU attempts didn't)

- **v1 had zero item-content signal.** It used only (subject, benchmark,
  condition, subject×benchmark) shrunk effects, so all items in the same
  (subject, benchmark, condition) cell got the *same* prediction. Adding a
  per-item easiness model that predicts difficulty from item text is the
  cold-start-safe lever the structured family needed.
- **The content signal is real, not weak.** v3's amortized-IRT + MiniLM was
  under-fit (early-stop bug, weak features, plateaued val NLL) and lost. The
  *robust* way to extract content signal is a simple **ridge regression on
  aggregated public per-item pass-rates** with hashed n-gram features — fast,
  generalizes, no neural-network knobs to mistune.
- Source of the insight: a public reference repo the user pointed us to
  (`github.com/shuyiyu1/cs321m_predictive_evaluation_challenge`). v7
  implements the *technique* in our own code/training; it does **not** copy
  the reference's source.

## What v7 lacks vs the reference (HIGHEST-EV next steps)

The reference is an **ensemble**; v7 is roughly equivalent to its IRT
variant alone. Missing components, in priority order:

1. **v8 = MLP variant of our own** (analogous to the reference's MLP
   variant, in our own code). Signed-hashed feature space over `subject_text +
   item_text + benchmark + condition + bigrams`; a small MLP head
   (`hidden ≈ 64–128`, `Linear → ReLU → Linear`), trained offline with BCE on
   raw responses. At test, re-implement the small MLP forward in pure Python
   from baked weights (same pattern as `submission_v3/featurelib_v3.py` but
   with hashed features, not MiniLM). Pure-stdlib runtime preserved.
2. **v9 = ensemble** of v7 + v8 in logit space. Tune the blend
   (e.g., `α·logit(v7) + (1−α)·logit(v8)`) on **real submissions** — small
   grid {0.4, 0.5, 0.6, 0.7} costs 4 submissions, well within 50/day. This is
   the single biggest expected gain; reference's ensemble was the entry that
   scored well.
3. **More interaction tables** for v7: `subject×condition`,
   `benchmark×condition` (cheap, add to `train_v7.py`).
4. **Subject-text features** in v8's hashed space (cold benchmarks where
   subject string still encodes useful information).
5. **Re-tune blend weights** (`ws, wi, wb, wbc, wsb, shrink_half`) via 3–5
   real submissions at a few perturbed weight settings. Do **not** tune on
   `eval_faithful.py`.

## Anti-recommendations (proven dead ends)

- **Do not** revisit `models.txt` + `sentence-transformers` (v2 hung).
- **Do not** chase a GPU amortized-IRT path (v3 −0.71); the content signal is
  better extracted by the simple hashed-ridge approach above.
- **Do not** tune anything new exclusively on `eval_faithful.py` — it gave
  the wrong sign on v7. Real submissions only for structural decisions.
- **Do not** add label-driven recalibration without strong shrinkage
  (v4/v6 already showed K=5 labels per category have variance > signal at
  this granularity; v7's smoothed-target shrunk shift is enough).

## Report (50% of grade) — still pending

Skeleton ready in `project/RESEARCH.md` (research synthesis) +
`project/README.md` (results scaffold). The narrative is now strong: correct
implementation of the AIMS PGE family (cold-start imputation + structured
effects + the item-easiness lever), a real leaderboard ladder from −0.79 →
−0.67 → **−0.61**, ablations against v3/v4/v5/v6, and a **methodological
finding**: a 2-point-calibrated offline harness is unreliable under
distribution shift, contradicting reality for v7 — a useful caveat for the
broader predictive-evaluation literature.

## Memory entries (read on session start)

- `competition-layout` — workspace, spec PDF, Modal status.
- `baseline-status` — submission ledger, real scores, current best v7.
- `env-uv-python` — uv-only Python quirks.

## One-paragraph orientation for a fresh context

You are continuing a Stanford CS321m Codabench competition (predict P(LLM
answers benchmark item correctly), metric = mean log-likelihood). The current
best entry is `submission_v7.zip` at real **−0.61** (vs baseline −0.79, v1
−0.67). v7 is pure-stdlib (no `models.txt`, no torch/transformers). The
training script is `project/train_v7.py`, the artifact is
`project/submission_v7/baseline_params.json`. The offline evaluator
`eval_faithful.py` is unreliable for structural changes — use real Codabench
submissions (50/day) to judge new ideas. The highest-EV next step is **v8 =
an MLP variant in pure-stdlib, ensembled with v7** (the reference uses this
ensemble pattern; v7 is just the IRT half). Do not revisit `models.txt` or
GPU NN paths (both lost). Modal is authed but not needed.
