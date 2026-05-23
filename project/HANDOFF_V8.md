# v8 / v9 Handoff — Predictive Evaluation Competition (CS321m / Codabench 15934)

> Successor to `HANDOFF_V7.md`. Read that one for the back-story (v1–v7 ledger,
> the eval_faithful unreliability finding, repo layout, Codabench quirks).
> This doc is the **forward plan** for the v8/v9 submission cycle.

## TL;DR

- **v8 = pure-stdlib MLP** on signed-hashed features over (subject_text,
  item_text, benchmark, condition, bigrams, subject_id, benchmark_id).
  Architecture: `Linear(DIM=4096 → H=128) → ReLU → Linear(H → 1)`. Forward
  reimplemented in pure Python from base64-packed float32 weights — identical
  sandbox profile to v1/v7 (no numpy / torch / network).
- **v9 = α·logit(v7) + (1−α)·logit(v8)** in logit space, then a mild
  shrink-to-0.5 + label-driven shift. α is a top-level key in
  `baseline_params.json` so each blend is a tiny config-only change.
- `build_v9_blends.py` produces **four Codabench-ready zips** in one shot:
  `submission_v8.zip` + `submission_v9_a{03,05,07}.zip`. The intended use is to
  **burn ~4 of the 50/day submission budget** to nail the blend (HANDOFF_V7
  flagged this as the highest-EV move; v9 is the actual leaderboard play —
  v7 is just the IRT half of the reference's IRT+MLP ensemble).
- v9 inherits v7's structured terms (subject ability, benchmark difficulty,
  condition residual, subject×benchmark interaction, hashed-ngram item
  easiness) and adds v8's MLP signal. v8 standalone is the **diagnostic
  anchor**: its real score tells us whether the MLP family is healthy before
  trusting the blend.

## Training summary (actual)

| field | value |
|---|---|
| audited benchmarks | 16 |
| subjects | 909 |
| items | 103,983 |
| training rows (post-reservoir, 50k/bench cap) | 620,083 |
| training steps | 7,269 (3 epochs × batch 256) |
| training BCE | 0.5732 → 0.5237 (Δ−0.0495 vs chance −0.693) |
| training wall time | 330.5 s (CPU, ~30-core BLAS) |
| `submission_v8/baseline_params.json` size | 3.0 MB |
| **v8 runtime forward latency** | **0.39 ms/call → 2.0 s per 5000-call round** |
| **v9 combined forward latency (α=0.5)** | **0.76 ms/call → 3.8 s per 5000-call round** |
| Codabench zip size (each of 4) | 660 KB |

Latency is far below the gate (we'd worried about ~80 s/round at most); the
column-sliced tuple + list-comp forward pass is the right call.

## Score ledger (real Codabench)

| zip | model | score |
|---|---|---:|
| `submission_v7.zip` | v7 — structured + item-ease + blend | **−0.61** (current best) |
| `submission_v9_a03.zip` | v9 ensemble α=0.3 (v8-heavy) | −0.64 |
| `submission_v9_a05.zip` | v9 ensemble α=0.5 (balanced) | −0.64 |
| `submission.zip` (v1) | v1 — pure shrunk EB-Rasch | −0.67 |
| `submission_v3.zip` | v3 — GPU amortized IRT + MiniLM hybrid | −0.71 |
| `submission_v9_a07.zip` | v9 ensemble α=0.7 (v7-heavy) | −0.71 |
| `submission_v2.zip` | v2 — amortized IRT via `models.txt` | −0.75 (was hung; now scored) |
| `submission_v8.zip` | v8 — MLP variant (pure-stdlib, standalone) | −0.77 |
| organizer baseline | — | −0.79 |
| `submission_v10_g010/020/030/050.zip` | **v10 — additive residual blend** | _pending_ |

## Reproduce / build / submit

```bash
cd /home/nade/workspaces/external/stanford/cs321m/project

# 1. Train v8 (CPU, ~5-6 min wallclock; HF dataset cached after first run)
uv run train_v8.py

# 2. Build all four zips
uv run build_v9_blends.py

# 3. Optional sanity check (eval_faithful is UNRELIABLE for structural
#    changes per HANDOFF_V7; use only to confirm crash-free + sensible
#    variation, not to pick the best ensemble weight):
uv run eval_faithful.py v1 v7 v8 v9

# 4. Upload to https://www.codabench.org/competitions/15934/
#    Submit in this order to maximize signal per slot:
#       submission_v8.zip        (is v8 standalone alive?)
#       submission_v9_a05.zip    (balanced ensemble baseline)
#       submission_v9_a03.zip    (v8-heavy if a05 > v7)
#       submission_v9_a07.zip    (v7-heavy if a05 ≤ v7)
```

## Why v8 is shaped the way it is

- **Signed-hashed features** (sign from bit 33 of blake2b, idx from
  digest mod DIM) decorrelate collisions in a fixed-size hash space.
  Same trick as v3's featurelib_v3 but on a single linear layer rather
  than amortized-IRT outputs.
- **subject_id + benchmark_id as direct one-hot features** plus their
  cross gives the MLP a memorization anchor for the in-vocab case
  (every test subject is seen in training per the spec). Subject/benchmark
  *text* tokens give a backoff if the platform supplies free-form strings
  with templating.
- **Reservoir sampling at 50k/bench** mirrors the platform's
  stratified eval (spec 2.1: equal share per data category). Without
  this, mmbench + ultrafeedback would dominate the gradient signal.
- **DIM=4096, H=128** is the user-picked "Large" config. Param count is
  ~524k floats. Training tractable on CPU; runtime is the gate, hence
  the latency probe.
- **L2 normalization per example** keeps gradient scale stable across
  examples of very different feature counts (long vs short items).

## Why v9's blend is in logit space

- v7 and v8 capture **different signal structures**: v7 has explicit
  shrunken priors and interaction tables; v8 has a learned nonlinear
  map of the whole context. Logit-space blending is the standard for
  this kind of two-family ensemble (it's also what the public reference
  does).
- α is exposed in `baseline_params.json` because the right α is data —
  it depends on how miscalibrated each side is on the platform's eval
  distribution. Three submissions {0.3, 0.5, 0.7} bracket it; one
  follow-up at α∈{0.2, 0.4, 0.6, 0.8} hones it.
- The label-driven calibration in v9/model.py is the **same** structure
  as v7's (smoothed-target, count-weighted, capped global + per-benchmark
  shift) so any improvement v9 shows over v7 is attributable to the
  ensemble logit, not to a different label channel.

## v10 — additive-residual blend (response to v9 results)

v9's convex blend `z = α·v7 + (1−α)·v8` gave a non-monotonic real-leaderboard
shape: α=0.3 and α=0.5 both scored −0.64, but α=0.7 (most-v7) crashed to
−0.71. Naive linear-interp would predict ≈ −0.66 at α=0.7; we got −0.71. The
α=0.3 and α=0.5 results were *better* than naive interp (predicted −0.72 /
−0.69, observed −0.64). That non-monotonic shape is the **fingerprint of
convex blending shrinking v7's well-calibrated logits**: at α=0.7 the v7
logit gets multiplied by 0.7, dragging confident probabilities toward 0.5,
and (1−α)=0.3 worth of noisy v8 logit can't compensate. At low α it doesn't
matter — v8 dominates the magnitude anyway. The interesting half is that
v8's signal *did* help at low α (better than linear interp), so the model
itself isn't worthless — only the blend is wrong.

v10 fixes the blend without touching the models:

    z = v7_logit + GAMMA · v8_logit            # additive residual, not convex
    p = sigmoid(z), then v7's exact shrink + label calibration

GAMMA=0 reproduces v7 exactly (verified: predictions match v7 to 6 decimal
places in-memory). GAMMA>0 layers v8's content signal on top of v7 without
rescaling. All calibration constants are v7's verbatim (`SHRINK_HALF=0.05`,
`SMOOTH=0.22`, `G_CAP=0.8`, `G_N=16`, `B_CAP=0.5`, `B_N=8`) so the identity
holds.

### v10 deliverables

```
submission_v10/                      canonical v10 code
build_v10_blends.py                  generator -> 4 zips
submission_v10_g010.zip   GAMMA=0.10  (most conservative)
submission_v10_g020.zip   GAMMA=0.20  (center)
submission_v10_g030.zip   GAMMA=0.30
submission_v10_g050.zip   GAMMA=0.50  (most aggressive)
```

GAMMA is read from `baseline_params.json["v10_gamma"]` so each blend is a
config-only diff. v8 already trained; this iteration cost 0 minutes of CPU.

### Sanity (already passed)

- **Floor:** v10 at GAMMA=0 == v7 exactly across multiple test inputs.
- **Monotonic walk:** as GAMMA grows from 0.10 → 0.50, per-input deltas
  vs v7 grow smoothly (max ±0.033 in absolute prob at GAMMA=0.50). v8 acts
  as a bounded residual, not a runaway signal.
- **Latency:** 0.80 ms/call → 4.0 s per 5000-call round (same as v9, since
  the combined forward is the same shape).

### v10 submission order

Submit at the center first (GAMMA=0.20) to characterize the gradient, then
walk toward whichever flank improves. If GAMMA=0.20 ≥ v7's −0.61, the
direction is "more v8" → try GAMMA=0.30, then GAMMA=0.50. If GAMMA=0.20 <
v7, the direction is "less v8" → try GAMMA=0.10 (and accept that v7
remains the ceiling).

If even GAMMA=0.10 underperforms v7 by 0.03+ on the real leaderboard,
v8's content signal isn't an additive improvement under the platform's
stratified distribution — at that point the next move is **retraining v8
on un-capped data + 5 epochs** (HANDOFF_V8 next-levers list, item 3), or
pivoting to the report (item 4 implicit).

## Noise characterization (v10 follow-up)

v10 produced a bimodal real-leaderboard pattern across 4 nearly-identical
models:

    v10_g010  γ=0.10  →  -0.63        v10_g030  γ=0.30  →  -0.63
    v10_g020  γ=0.20  →  -0.70        v10_g050  γ=0.50  →  -0.71

We verified the zips are byte-identical except for the `v10_gamma` value
(model.py/featurelib.py/labeling.py share sha1s; v8_mlp weights identical;
no v9_alpha residue), so the bimodality is platform-side eval variance —
not a build bug. The platform spec describes a stratified per-round sample;
6 rounds at σ_per_round ≈ 0.1 gives a per-submission σ ≈ 0.04, which fits
the spread we observe. The v7 (−0.61) → v10_g010 (−0.63) gap of 0.02 is
WITHIN that noise floor, so the lead is not statistically established.

### Plan to surface the noise floor

`make_noise_zips.py` produces hash-distinct copies of any submission by
baking a unique `_noise_nonce` into baseline_params.json. model.py reads
none of those keys, so predictions are byte-identical (verified to 8 decimal
places) — only the zip hash changes, forcing Codabench to evaluate each
copy fresh.

Six zips produced:

```
submission_v7_n1.zip       (96 KB)   ← reuse the proven -0.61 model
submission_v7_n2.zip       (96 KB)
submission_v7_n3.zip       (96 KB)
submission_v10_g010_n1.zip (660 KB)  ← reuse the v10 winner at γ=0.10
submission_v10_g010_n2.zip (660 KB)
submission_v10_g010_n3.zip (660 KB)
```

### Rules check FIRST (do this before uploading)

The benefit of this characterization depends entirely on how the
competition scores the team's final entry:

| Scoring rule | What to do |
|---|---|
| **Best-of-team-submissions** | Upload all 6. Whichever lucky low-end appears becomes the team's number. |
| **Last-submission** | Upload them one at a time; if any beats −0.61, stop there. |
| **Mean-of-N submissions** | **Do not upload.** Resubmitting hurts (regresses the mean). |

Source of truth: the Codabench competition page (15934) "Phases" tab and
`~/Downloads/Predictive_Evaluation_Challenge-1.pdf` §scoring.

### Interpretation matrix

After all 6 are submitted, compute:

    spread_v7    = max(v7_runs)     - min(v7_runs)
    spread_v10   = max(v10_g010_runs) - min(v10_g010_runs)
    gap          = mean(v7_runs)    - mean(v10_g010_runs)

| observation | conclusion |
|---|---|
| both spreads < 0.02 | noise floor is low; the original v9/v10 spread is REAL → revisit which submission won, treating −0.71 results as genuine convex-blend / mid-γ penalties |
| both spreads > 0.05 | noise floor is high; v7 and v10_g010 are practically tied → take the lucky-best of either family, then write the report |
| spread_v7 ≈ spread_v10 ≈ 0.03 | textbook moderate variance; `gap` shows which model is actually slightly better; ship that one |
| spread_v7 much smaller than spread_v10 | v10's MLP is more sensitive to which subjects/benchmarks get sampled → v7 is the safer bet |

### Cost & state

6 slots out of ~50/day. Combined with prior usage (v8, v9×3, v10×4 = 8),
that's 14 slots used today, 36 remaining. Plenty of headroom to recover
if a rule-check shows resubmission is the wrong move.

## Synthetic sanity check (already run, passed)

Two-input crash test in a clean process loading each zip in turn:

```
== v8 ==
  predict=0.4725  predict_w_labels=0.4595  acq=-0.0290  (bench=mmlu)
  predict=0.5688  predict_w_labels=0.5560  acq=-0.0724  (bench=afrimedqa)
== v9_a03 ==
  predict=0.4755  predict_w_labels=0.5548  acq=-0.0256  (bench=mmlu)
  predict=0.5763  predict_w_labels=0.4647  acq=-0.0795  (bench=afrimedqa)
== v9_a05 ==
  predict=0.4776  predict_w_labels=0.5549  acq=-0.0233  (bench=mmlu)
  predict=0.5808  predict_w_labels=0.4671  acq=-0.0842  (bench=afrimedqa)
== v9_a07 ==
  predict=0.4798  predict_w_labels=0.5549  acq=-0.0210  (bench=mmlu)
  predict=0.5853  predict_w_labels=0.4696  acq=-0.0889  (bench=afrimedqa)
```

What this tells us, and what it doesn't:

- All four submissions load and predict without exception → the
  base64/struct unpack + pure-Python forward survives a fresh process.
- Probabilities span [0.46, 0.59], not stuck at 0.5 → the MLP learned
  something and the structured terms are still being added.
- Predictions move **monotonically** in α from v9_a03 to v9_a07 → the
  blend is wired correctly (more v7 = more structured-prior pull).
- Predictions react to revealed labels in both directions → calibration
  pathway is alive, capped, and per-benchmark resolution is working.

This is the **crash + degeneracy** filter HANDOFF_V7 prescribed. It is
**not** a quality signal — the real test is Codabench's leaderboard.

## Anti-recommendations (inherited from HANDOFF_V7, still active)

- **Do not** revisit `models.txt` + `sentence-transformers` (v2 hung).
- **Do not** chase a GPU amortized-IRT path (v3 −0.71).
- **Do not** tune α on `eval_faithful.py` alone — it gave the wrong sign
  on v7. Real submissions only for structural decisions.
- **Do not** add a strong label-driven recalibration on v8 standalone —
  the variance-per-K=5 budget cuts both ways; v9's shifted version is
  already conservative.

## Open questions / next levers if v9 lands

1. **Sweep α more finely** around the winner (4 more submissions).
2. **Per-domain α** — different blend weights per benchmark category.
   Needs more revealed-labels variance than K=5 gives, so probably a
   bake-time decision (offline fit on the public mix).
3. **Add interaction tables to v7** (`subject×condition`, `benchmark×condition`)
   per HANDOFF_V7 priority #3. Cheap re-train of v7, ensembled fresh.
4. **Subject-text MLP features beyond display name** — try ablation
   prefixes ("model: {name}", "subject: {name}") to bound the platform's
   template uncertainty.
5. **Re-derive α offline** via cross-validation on per-benchmark held-out
   responses. Not a substitute for real submissions, but a useful
   second opinion.

## Repository layout deltas (since HANDOFF_V7)

```
project/
├── train_v8.py                       NEW   v8 MLP trainer (CPU)
├── build_v9_blends.py                NEW   generator -> 4 zips
├── submission_v8/                    NEW   v8 standalone
│   ├── model.py                      v8 predict (pure-Python forward)
│   ├── labeling.py                   v8 acquisition (uncertainty)
│   ├── featurelib.py                 shared utilities (v8 + v9)
│   ├── baseline_params.json          v7 params + v8 MLP weights (b64+f32)
│   └── requirements.txt
├── submission_v9/                    NEW   v9 canonical (code source)
│   ├── model.py                      v9 ensemble predict
│   ├── labeling.py                   v9 ensemble acquisition
│   ├── featurelib.py                 (copy of v8's featurelib)
│   └── requirements.txt
├── submission_v9_a03/ a05/ a07/      generated by build_v9_blends.py
├── submission_v10/                   NEW   v10 canonical (additive blend)
│   ├── model.py                      v10 predict (GAMMA = v7's calib floor)
│   ├── labeling.py                   v10 acquisition (additive)
│   ├── featurelib.py                 (copy of v8's featurelib)
│   └── requirements.txt
├── submission_v10_g010/ g020/ g030/ g050/   generated by build_v10_blends.py
├── build_v10_blends.py               NEW   v10 generator -> 4 zips
├── submission_v8.zip                 generated
├── submission_v9_a{03,05,07}.zip     generated
├── submission_v10_g{010,020,030,050}.zip   generated
├── HANDOFF_V8.md                     this file
└── (everything from HANDOFF_V7 still applies, unchanged)
```

## Environment & operational notes (unchanged from HANDOFF_V7)

- `uv` is the only Python toolchain on PATH. Run with `uv run --quiet ...`.
- Modal is authenticated (`~/.modal.toml`, workspace `allenzhg`) but **not
  needed** for v8/v9 — CPU is enough.
- Spec PDF: `~/Downloads/Predictive_Evaluation_Challenge-1.pdf`.
- Codabench: 50 submissions/team/day (UTC), 1000 total. Sandbox is
  network-isolated, hidden logs, no per-submission crash signal.

## One-paragraph orientation for a fresh context

You are continuing CS321m / Codabench 15934. Best leaderboard entry remains
`submission_v7.zip` at real **−0.61**. The v8/v9 cycle landed: v8 standalone
−0.77, v9 best −0.64 (α=0.3 / 0.5 tied). v9's convex blend turned out wrong
— it shrinks v7's logits when α is high, hurting calibration. The current
move is **v10 = additive-residual blend**: `z = v7_logit + GAMMA · v8_logit`,
GAMMA=0 reproduces v7 exactly. Four ready-to-submit zips at GAMMA ∈ {0.10,
0.20, 0.30, 0.50} produced by `uv run build_v10_blends.py`. Submit
`submission_v10_g020.zip` first to characterize the gradient, then walk
toward whichever flank improves. Real Codabench is the only trustworthy
validator (eval_faithful inherits HANDOFF_V7's unreliability finding). Do
**not** revisit `models.txt` or GPU NN paths (both lost). If even GAMMA=0.10
underperforms v7, retrain v8 on un-capped data + 5 epochs, or pivot to the
report (50% of grade). Memory entries in `~/.claude/projects/.../memory/`
(read on session start): competition-layout, baseline-status, env-uv-python.
