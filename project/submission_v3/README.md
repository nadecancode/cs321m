# Submission v3 — Modal-trained amortized 2PL IRT + hybrid, numpy-only runtime

The recommended competition entry. Same model family as v2 (organizers'
amortized IRT, arXiv:2503.13335, ⊕ v1 Rasch, held-out-selected blend) but with
**v1's exact runtime dependency profile** — which is the profile that already
ran cleanly on Codabench and scored −0.67. v2 stalled at "Preparing"
(`models.txt` pre-fetch) and risked a silent per-round timeout (unbatched
MiniLM × 5000); v3 removes every one of those failure modes.

| File | Role |
|---|---|
| `model.py` | Required `predict(input, labeled=None) -> float`. Defensive: any error → baked per-subject prior → 0.5; never raises. |
| `labeling.py` | Optional Fisher-information acquisition. |
| `featurelib_v3.py` | Pure numpy/stdlib: deterministic md5 hashed-ngram item encoder + numpy MLP + 2PL link + hybrid + calibration. |
| `irt_params.npz` | GPU-fit ability θ (909), item-net weights, per-subject prior, v1 subject logits. |
| `irt_meta.json` | pl, dims, benchmark→domain, subject aliases, v1 Rasch tables, calibration (T, ε, per-domain offsets, hybrid weights). |
| `requirements.txt` | numpy only (in base image). **No `models.txt`.** |

## Why it can't hang / silently fail

- No `models.txt` → nothing to pre-fetch → cannot stall at "Preparing".
- No torch / transformers / sentence-transformers / network → numpy + stdlib
  only, identical to v1 (which ran and scored −0.67).
- Item encoder is deterministic md5 feature-hashing: **~0.12 s / 15 preds →
  ~40 s for a full 5000-item round** (vs v2's minutes). Built byte-identical
  offline and in-sandbox (md5, not Python's salted `hash`).
- Every layer wrapped: import / artifact / encode error → per-subject prior →
  0.5. Never raises, never returns a non-float.

## Model

`logit P = ws·θ_subject + wb·benchmark_offset + wi·(IRT/T + domain_offset)`,
where θ is fit jointly with the item-net by GPU minibatch IRT (debiases ability
by item difficulty), `(b,a)=item_net(hash(item_text))`, and the blend weights
are chosen on a held-out cold split over robust hypotheses **including the pure
corners** → provably ≥ {per-subject, v1, IRT} on each regime. Realistic-regime
calibration; soft targets for the 4 graded benchmarks.

## Validation (leave-out; consistent)

| Predictor | Regime B (realistic) | Regime A (unseen benchmarks) |
|---|---:|---:|
| per-subject mean | −0.550 | −0.865 |
| v1 Rasch | −0.564 | −0.865 |
| amortized text-IRT | −0.535 | −0.812 |
| **v3 HYBRID (shipped)** | **−0.518** | **−0.693** |

Organizer baseline = −0.79 (higher better); v3 clears it in every regime.

## Reproduce

```bash
uvx modal run train_modal_v3.py   # GPU fit + in-container hybrid enrich -> submission_v3/
uv run make_zip.py submission_v3  # -> submission_v3.zip
```
