# Improvement research — Predictive Evaluation Competition

Synthesis of three parallel research streams (literature / competition framework /
implementation), grounded in the actual `measurement-db` data. Ordered by
expected leaderboard ROI on the primary metric (**mean log-likelihood**, higher
= better). Doubles as the Related-Work + Method scaffold for the NeurIPS report.

## 0. The decisive finding

The competition is **not** open-ended modeling — it operationalizes a specific
published method by the course staff's own lab:

- **Paper:** Truong, Tu, Liang, Li, Koyejo, *Reliable and Efficient Amortized
  Model-based Evaluation*, arXiv:2503.13335 (Stanford AIMS / CRFM). CS321M,
  instructor Sanmi Koyejo, TA Sang Truong.
- **Tooling:** the organizers ship **`torch_measure`** (PyPI `torch-measure`
  0.1.0, MIT; GitHub `aims-foundations/torch_measure`). Its
  `models.AmortizedIRT` and `tutorials/amortized_irt.ipynb` *are* the reference
  solution. Acquisition uses `torch_measure.cat.fisher_information`.
- **PGE 3-stage recipe** (Lecture 4): Stage 1 fit IRT (subject ability θ + item
  params) on the response matrix; **Stage 2a** learn item-text → item-params
  (the only thing that must generalize at cold-start); Stage 3 combine via the
  IRT link. **Stage 2b (metadata→ability) is infeasible here** — `subjects`
  metadata is 100% null; `subject_content` is just a `Name:` line. Every test
  subject is seen, so ability is a baked lookup.

Implication: the highest-ROI move is to **adopt the organizers' amortized IRT**,
not invent a bespoke model. Our v1 Rasch baseline is exactly this model with
discrimination `a≡1`, difficulty per-benchmark only, no item content — i.e. the
ablation floor the report should report.

Key sources: arXiv:2503.13335 · github.com/aims-foundations/torch_measure ·
pypi.org/project/torch-measure · github.com/aims-foundations/reeval ·
codabench.org/competitions/15934 · crfm.stanford.edu/2025/06/04/reliable-and-efficient-evaluation.html

## 1. Data-grounded problem facts (measured)

- **Within-benchmark per-item pass-rate sd ≈ 0.17–0.32; 21–44% of items are
  near-deterministic (>0.9 or <0.1).** Massive item-difficulty signal v1
  discards by using one difficulty per benchmark. This is the dominant lever.
- **Subject metadata 100% absent** (provider/params/release_date all null) →
  ability = free per-subject parameter fit in Stage 1, baked as a 909-row table.
- **16 benchmarks across ~13 domains**; 4 are graded/non-binary (mtbench
  likert-10, ultrafeedback likert-5, cybench fractional, matharena mixed) →
  binarization is a real log-loss leak; use **soft targets**, don't hard-threshold.
- Test = 5000 item-variants/round, **item cold-start** (unseen items, often
  unseen benchmarks; domains seen), subjects all seen. Network-isolated sandbox,
  fresh container/round; artifacts baked into ZIP or one HF model via
  `models.txt` (pre-fetched). Offline: GPU allowed ($0 Modal so far; CPU-only
  training is sufficient at this scale).

## 2. Prioritized improvement plan (by expected mean-loglik ROI)

### P1 — Amortized 2PL IRT with content-conditioned item parameters  ★ core, ~+0.06–0.10 loglik

Model: free per-subject ability `θ_s` (909 baked rows); item tower predicts
params from content:

```
h   = MLP([ emb(item_text) ; onehot(benchmark) ; onehot(domain) ; cond ; graded_flag ])
b   = w_b·h + β0                         # difficulty
a   = softplus(w_a·h + α0) + a_min       # discrimination > 0
c   = c_max · σ(w_c·h + γ0)              # OPTIONAL guessing floor (MCQ only)
P(y=1) = c + (1−c)·σ( a·(θ_s − b) )
```

- Train offline by **BCE = exactly the competition metric's negative** (no
  surrogate). Graded benchmarks: soft target `ỹ∈[0,1]` (likert→`(s−1)/(k−1)`,
  fractional as-is) with cross-entropy; per-benchmark output bias.
- **Unidimensional θ + per-domain difficulty offset** by default; low-rank
  MIRT (d=2–4) only if leave-benchmarks-out CV shows a clear NLL gain (909
  subjects + 16 benchmarks → over-parameterization risk; **escalation-flagged**
  design choice, decide empirically).
- Add a guessing floor `c` (mini-3PL) — biggest single log-loss win on the
  21–44% near-deterministic items (a confident-wrong p→0 is catastrophic for a
  log metric).
- Implement via `torch_measure.models.AmortizedIRT(..., pl=2)` offline; **export
  weights and re-implement the tiny item-MLP forward in numpy** for `model.py`
  so the sandbox needs no `torch_measure` import (it is too new to be in the
  base image). Cold-start path mirrors `tutorials/amortized_irt.ipynb`.
- Lit: tinyBenchmarks (2402.14992), PSN-IRT (2505.15055), JE-IRT (2509.22888),
  VIBO (2002.00276), metabench (2407.12844), AutoIRT (2409.08823).

### P2 — Calibration wrapper  ★ near-free, ~+0.02–0.05 loglik

Metric is a proper score → calibration is pure ROI and compounds with P1.

- **Temperature scaling** `σ(z/T)` fit by NLL on a **leave-benchmarks-out**
  holdout (cold-start-matched; monotone → cannot hurt AUC). Cold-start neural
  heads are over-confident → expect T>1.
- **Per-domain temperature + logit bias, shrunk to global** (empirical-Bayes,
  ~13 seen domains; calibrate at *domain* not *benchmark* granularity since
  benchmarks are unseen).
- **Metric-tuned probability clip ε**: tune on holdout; for 5000-item rounds the
  NLL-optimal ε lands ≈ **1e-3..1e-2** (library 1e-15 under-insures). Treat ε as
  a hyperparameter, not a numerical constant.
- Beta calibration only as a CV-gated upgrade if the reliability diagram is
  S-shaped. **Avoid isotonic** (unbounded log-loss on OOD cold-start probs).
- Lit: Kull et al. *Beyond Temperature Scaling* (1910.12656); sklearn `log_loss`.

### P3 — Item-text encoder  ★ enables P1; quality is 2nd-order, ~±0.01–0.02

Encoder must run **in-sandbox** (test items unseen → cannot precompute their
vectors). CPU-latency + bake-ability dominate; encoder *quality* is second-order
for a noisy difficulty-regression target.

- **Primary (safe, bakeable):** `model2vec`/`potion-base-32M` static embeddings
  (~120 MB, MIT, ms-class on CPU for 5000 items — removes latency from the
  round-budget risk entirely). Vendor the static matrix + tokenizer; the forward
  is token-lookup + mean-pool in numpy → **no extra runtime dependency**.
- **Organizer-aligned alt:** `sentence-transformers/all-MiniLM-L6-v2` via
  `models.txt` (matches the spec's own NCF example; ~5–20 s/5000 on CPU —
  measure vs the round budget with margin).
- **Upgrade (budget-permitting):** `Qwen3-Embedding-0.6B` (Apache-2.0,
  code-aware) via `models.txt` — only if measured CPU time ≤ ~30% of round
  budget. Skip jina-v3 (CC-BY-NC).
- Non-negotiable: the in-sandbox encode pipeline (prefix, normalization,
  tokenizer, L2-norm) must be **byte-identical** to the offline one.
- Lit: model2vec results; Qwen3-Embedding (2506.05176); MTEB (2210.07316).

### P4 — Adaptive labeling  ★ smallest, robust, ~+0.005–0.02

- **Acquisition = Fisher information** at the looked-up θ (organizers' default
  `MaxInfoStrategy`; 2PL `I(θ)=a²·P·(1−P)`), optionally ×diversity (farthest-
  point vs a per-category reservoir) computed once-per-candidate from module
  state. Always returns finite float → safe under random fallback.
- **Fold revealed labels in conservatively**: shrunk per-domain logit offset
  `δ = (k/(k+κ0))·residual`, κ0≈10–20. Never refit θ in-sandbox (tiny n,
  selection bias, no cross-round state).
- Lit: Kossen et al. *Active Testing* (2103.05331); EPIG (2304.08151);
  `torch_measure.cat`.

## 3. Cross-cutting non-negotiables (also the report's rigor section)

1. **Validation must be leave-benchmarks-out** (hold out whole benchmarks/items;
   domains stay in). A random split over-estimates cold-start wildly. v1's
   `smoke_test.py` already item-hash-splits; upgrade it to whole-benchmark
   holdout for v2.
2. Graded benchmarks → **soft targets**, never hard-binarize.
3. Calibrate/clip selected by **held-out mean-loglik**, never AUC/accuracy.
4. Contamination: LiveCodeBench/HLE are contamination-resistant by design →
   ability from contaminable benchmarks overstates ability there; a per-
   benchmark difficulty offset + (optional) low-rank MIRT mitigates.
5. Keep v1 (pure-stdlib Rasch) as the documented **ablation floor** and a
   zero-dependency fallback submission.

## 4. Expected outcome

End-to-end target ≈ **−0.45 to −0.49 mean-loglik, AUC ≈ 0.81–0.84**, vs the v1
Rasch baseline **−0.5607 / 0.778** (smoke) — a large, well-motivated jump that
also matches the graders' intended pipeline (50% leaderboard) and gives a clean
ablation ladder Rasch→+content→+calibration→+labels for the report (50%).

## 5. Open / escalation

- Scalar θ vs low-rank MIRT, and 2PL vs 3PL guessing floor — genuine
  over-parameterization tradeoff vs 909 subjects; **decide on leave-benchmarks-
  out CV, not a priori**.
- Exact platform binarization of the 4 graded benchmarks is unknown — soft
  targets hedge it; report should ablate.
- Whether the sandbox provides GPU and the per-round time budget — drives the
  P3 encoder choice; default to the bakeable static encoder until measured.
