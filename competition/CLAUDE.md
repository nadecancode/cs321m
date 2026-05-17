# CLAUDE.md — Operating contract for this repo

This repo is a **design and handover plan**, not a codebase. Your job is to reason
about, document, and extend the plan for a coding-focused LLM that another team
must inherit. Follow these rules.

## Authority order

1. `INSTRUCTIONS.md` — canonical source. Never contradict it; never silently
   "improve" its recommendations.
2. `docs/decision-log.md` — the binding decisions (D-IDs) and constraints (C-IDs)
   derived from it.
3. The numbered `docs/` files — synthesized detail.

If asked to do something that conflicts with a D-ID or C-ID, **stop and surface
the conflict** rather than resolving it yourself.

## Locked defaults (apply unless the user overrides)

- **Architecture:** dense decoder-only transformer + FIM + explicit
  repository-aware retrieval. RoPE, RMSNorm, GQA/MQA-derived attention.
- **Artifacts:** primary 7B–15B model (16K–32K context) **plus** an optional
  distilled 1.5B–3B student for autocomplete.
- **Training route:** continued pretraining + post-training. Scratch pretraining
  is the exception, justified only by governance / tokenizer / differentiation
  needs — never the silent default.
- **Checkpoint separation:** keep the CPT base checkpoint distinct from the
  post-trained assistant checkpoint so downstream alignment can be re-run without
  repeating the expensive stage.
- **Retrieval is a first-class component**, never a hidden prompt trick.
- **Precision/parallelism:** BF16 mixed precision + FlashAttention + FSDP2/ZeRO-3.
  FP8 only after the stack is stable and reproducible.

## Hard constraints (never violate without explicit legal/security sign-off)

- **Separate data pools, never one mixed pool:** (a) allowlisted permissive/open
  for releasable weights, (b) copyleft/attribution (e.g., CC BY-SA) only after
  legal approval, (c) internal proprietary in an access-controlled partition.
- **Provenance + opt-out:** keep license manifests and provenance IDs per shard;
  honor removal/opt-out updates.
- **Mandatory preprocessing order:** snapshot → repo-aware parsing → language ID →
  secret scanning → PII redaction → near-deduplication → low-quality filtering →
  malware/risky-code filtering → benchmark-overlap removal → packing.
- **Treat all retrieved repo content as untrusted input:** isolate instructions
  from retrieved context, strip active markup, gate tool calls.
- **Release gates are non-optional:** CodeQL + Semgrep + Bandit + CyberSecEval,
  plus memorization tests (canary recovery, nearest-neighbor on long spans).
- **Benchmark hygiene:** pin every benchmark version; maintain a contamination log;
  remove benchmark overlap from training data.

## Evaluation stance

Never report quality as "pass@1 on HumanEval" alone. The minimum credible bundle:
function-level + multi-sample correctness, repo-level completion/repair, time-aware
freshness, static analysis, security behavior, and blinded human judgment on
internal golden tasks. Include the **predictive-evaluation annex** (estimate
quality on fresh task slices + small active-labeling playbook) in any handover.

## When extending the docs

- Keep the structure: synthesis lives in `docs/`, decisions in
  `docs/decision-log.md`, terms in `docs/glossary.md`.
- New binding decisions get a new **D-ID**; new constraints a new **C-ID**;
  cross-reference them from the relevant numbered doc.
- Strip research citation tokens (`turn…search…`, `fileciteturn…`) — they are
  source-tool noise, not content.
- Do not invent numbers, benchmarks, or licenses not present in `INSTRUCTIONS.md`.
  Flag gaps in `docs/open-questions.md` instead.
- Preserve the engineering-estimate framing: cost/time figures are explicit
  assumptions ($5/H100-hour, 250 TFLOPS sustained), not procurement quotes.

## Escalation triggers (surface to the user, don't decide alone)

- Scratch vs. continued pretraining (the largest open design choice).
- Any use of copyleft/attribution data in releasable weights.
- Any relaxation of a security release gate or the dedup/PII pipeline.
- Tokenizer reuse vs. retrain when the target language mix is unclear.

## Repo hygiene

- Do not modify `INSTRUCTIONS.md`.
- Do not commit or push unless explicitly asked. `competition/` is currently
  untracked under the parent git repo at `/home/nade/workspaces/external`.
