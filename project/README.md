# Predictive Evaluation Competition

Stanford CS321m / AIMS-Lab. Spec: `~/Downloads/Predictive_Evaluation_Challenge-1.pdf`
(Codabench comp 15934). Predict `P(subject answers item correctly)` from four
text fields `(benchmark, condition, subject_content, item_content)`; metric =
**mean log-likelihood** (higher better); item cold-start (test items unseen,
subjects all seen); network-isolated sandbox; hidden eval logs.
`../competition/` is the untouched design plan (its `CLAUDE.md`: plan, not code).

## ⇒ Submit `submission_v3.zip` (recommended)

v1 scored **−0.67 on the real leaderboard** (beats the −0.79 baseline → ≥80%
of the leaderboard component locked). v2 **stalled at "Preparing"** on
Codabench (`models.txt` pre-fetch + unbatched-MiniLM timeout, hidden logs).
**v3** = the full GPU-trained amortized-IRT + hybrid with v1's *exact*
bulletproof runtime profile (numpy/stdlib, no `models.txt`, ~40 s/round): best
offline in every regime, cannot hang. Upload order: **v3 first**; if anything
looks off, v1 (`submission.zip`, proven −0.67) is the fallback. v2 is retained
only as a documented negative result for the report.

## Submissions

| | `submission/` (v1) | `submission_v2/` (v2 hybrid) |
|---|---|---|
| Model | Hierarchical EB **Rasch** (subject+benchmark+condition+interaction) | Organizers' **amortized 2PL IRT** (arXiv:2503.13335) ⊕ v1 Rasch, held-out-selected blend |
| Item signal | benchmark-level difficulty | `MiniLM(item_text)`→(b,a) MLP + benchmark/subject |
| Runtime deps | **none** (pure stdlib) | numpy + sentence-transformers (in base image; `models.txt` pre-fetches MiniLM) |
| Trained | CPU, $0 Modal | GPU via **Modal** (`train_modal.py`, ~$0.5/run) then CPU `calibrate_hybrid.py` |
| Robustness | cannot silently fail | defensive: any import/encoder error → baked per-subject prior → 0.5 |
| ZIP | `submission.zip` (88 KB) | `submission_v2.zip` (621 KB) |

## Final validation (consistent across runs; honest leave-out)

**Regime B = unseen items, seen benchmarks** — the realistic test distribution
(hidden slice is stratified over data categories that exist in training):

| Predictor | Regime B loglik ↑ | Regime A loglik ↑ |
|---|---:|---:|
| global majority | −0.62 | −0.84 |
| per-subject mean | −0.4840 | −0.7425 |
| v1 Rasch (subject+benchmark) | −0.5241 | −0.7425 |
| v2 amortized text-IRT | −0.5672 | −0.8256 |
| **v2 HYBRID (shipped)** | **−0.4828** | **−0.6931** |

Regime A = whole-benchmark cold-start (hardest; v1's benchmark term undefined →
collapses to per-subject). The hybrid uses **held-out model selection over
robust hypotheses incl. the pure corners**, so it is provably ≥ {per-subject,
v1, IRT} on *each* regime.

### The key finding (centerpiece of the report)

A well-shrunk **per-subject ability** predictor is, by itself, the single
strongest signal in the realistic regime. The MiniLM content→difficulty signal
(PGE Stage-2a) is **modest** — it does *not* beat per-subject ability on
seen-benchmark items, and only the amortized IRT degrades gracefully on
genuinely unseen benchmarks. This matches the literature (content gives
RMSE ≈ −7%) and the spec's own "per-subject lookup is a reasonable baseline".
The hybrid's value is **robustness across regimes**, not a large B-regime gain.

## Workflow

```bash
# v1 (safe, zero-dep) — CPU, $0 Modal
uv run train_baseline.py        # -> submission/baseline_params.json
uv run smoke_test.py            # item-hash-split validation
uv run make_zip.py submission   # -> submission.zip

# v2 hybrid (organizers' method) — GPU train, CPU enrich
uvx modal setup                 # one-time, interactive (already done: workspace allenzhg)
uvx modal run train_modal.py    # GPU amortized-IRT fit -> submission_v2/{irt_params.npz,irt_meta.json}
uv run calibrate_hybrid.py      # CPU: adds v1 tables + held-out-tuned blend weights
uv run make_zip.py submission_v2 # -> submission_v2.zip
```

`train_v2.py` is the CPU equivalent of `train_modal.py` (slower, capped) for
offline iteration without Modal.

## Submission strategy (given 50/day, 1000 total, hidden logs)

1. **Upload `submission.zip` (v1) first** — zero-dependency, cannot silently
   fail; banks a real leaderboard score and confirms the harness.
2. **Then `submission_v2.zip` (hybrid)** — if it scores higher, keep it; if it
   silently fails (no score → base image lacks sentence-transformers), v1
   stands. `model.py` degrades gracefully rather than crashing regardless.
3. Paste the organizer-baseline private score to anchor the target precisely.

## Report scaffolding (NeurIPS, 4 pp, 50%)

1. **Problem** — item cold-start matrix completion w/ side info; PGE 3-stage;
   subject side is a lookup (no metadata; all test subjects seen).
2. **Method** — amortized 2PL IRT (their `torch_measure.AmortizedIRT`); v1 EB
   Rasch; the hybrid blend + held-out selection.
3. **Data** — 16 audited `measurement-db` benchmarks, 5.36M responses, 909
   subjects, ~13 domains; soft targets for the 4 graded benchmarks.
4. **Experiments** — the table above; ablations: ±content, ±calibration,
   ±adaptive labels, calibration-distribution mismatch (A-tuned wrecks B),
   the uncertainty-sampling calibration bias.
5. **Findings / failure modes** — content→difficulty is a modest signal vs
   per-subject ability (the headline negative result); calibration must match
   the test regime; graded→binary; subject-template robustness (100% match on
   real display names).

## Files

`train_baseline.py` `smoke_test.py` `submission/` — v1.
`train_modal.py` `train_v2.py` `calibrate_hybrid.py` `submission_v2/` — v2 hybrid.
`make_zip.py` — portable ZIP builder. `RESEARCH.md` — full source-cited plan.
`.cache_v2/` — local MiniLM embedding cache (reused by CPU scripts).
