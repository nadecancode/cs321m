# Coding-Focused LLM — Design & Handover Plan

This repository holds the design and handover plan for a **coding-focused LLM** that
must be transferred cleanly to another engineering team. The canonical source is
[`INSTRUCTIONS.md`](./INSTRUCTIONS.md); everything in [`docs/`](./docs) is a
structured, decision-oriented synthesis of it for fast human and LLM navigation.

> **Source of truth:** `INSTRUCTIONS.md` is authoritative. The `docs/` files
> reorganize and de-noise it (citation tokens removed, decisions extracted into
> tables) but do not add new claims. If they ever conflict, `INSTRUCTIONS.md` wins.

## Headline recommendation (one paragraph)

Build a **dense decoder-only transformer** with **fill-in-the-middle (FIM)**
training and **explicit repository-aware retrieval** at inference time, plus a
**separate post-training stack** for instruction-following and safety. Ship two
artifacts: a **primary 7B–15B model** (16K–32K context) for repo-aware chat,
patching, and repair, and an **optional distilled 1.5B–3B student** for
low-latency IDE autocomplete. Reach it via **continued pretraining on a governed
code corpus + instruction tuning**, *not* frontier-scale scratch pretraining,
because that maximizes quality-per-dollar and transferability.

## Document map

| Doc | Read it for | Source section |
|---|---|---|
| [docs/01-overview.md](./docs/01-overview.md) | Assumptions, target operating model, the two guardrails | Executive summary; Assumptions |
| [docs/02-architecture.md](./docs/02-architecture.md) | Architecture family trade-offs, recommended stack, data-flow diagram | Architecture & model strategy |
| [docs/03-data-and-tokenization.md](./docs/03-data-and-tokenization.md) | Dataset portfolio, licensing pools, preprocessing pipeline, tokenizer | Data, licensing, preprocessing, tokenization |
| [docs/04-training-and-compute.md](./docs/04-training-and-compute.md) | 4-stage curriculum, precision/parallelism, compute & cost table | Training recipe, compute, cost |
| [docs/05-evaluation-safety-deployment.md](./docs/05-evaluation-safety-deployment.md) | Eval protocol, safety layers, serving topology, quantization | Evaluation, safety, deployment |
| [docs/06-handover-and-reproducibility.md](./docs/06-handover-and-reproducibility.md) | Reproducibility assets, CI/CD gates, handover package, timeline | Reproducibility, CI/CD, monitoring, handover |
| [docs/decision-log.md](./docs/decision-log.md) | **The locked decisions (D-IDs) and hard constraints (C-IDs)** | Cross-cutting |
| [docs/open-questions.md](./docs/open-questions.md) | What is deliberately unresolved and why | Open questions & limitations |
| [docs/glossary.md](./docs/glossary.md) | Term definitions (FIM, GQA, RoPE, CPT, SFT, RAG, …) | Cross-cutting |

## How to use this repo

- **Need the "what was decided and why" fast?** → [`docs/decision-log.md`](./docs/decision-log.md).
- **Implementing a stage?** → the matching numbered doc, then check the decision log for binding constraints.
- **Unsure of a term?** → [`docs/glossary.md`](./docs/glossary.md).
- **Working as an AI agent in this repo?** → read [`CLAUDE.md`](./CLAUDE.md) first.

## Program shape at a glance

- **Default path:** strong permissive base → continued pretraining (CPT) on governed
  code corpus → instruction tuning (SFT) → safety/preference tuning.
- **Timeline:** ~12–24 calendar weeks; ~50–100 person-weeks across data, modeling,
  infra, evaluation, security, and handover.
- **Budget intuition:** strong CPT path is five-figure to low-six-figure GPU spend;
  frontier scratch pretraining is a much larger program. Multiply training-only
  estimates by **1.5×–3×** for fully-loaded cost.
- **Top risks:** licensing, eval contamination, memorization/IP leakage, insecure
  code generation, prompt injection via retrieval, reproducibility debt.
