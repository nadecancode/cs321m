# 01 — Overview & Target Operating Model

**Source:** `INSTRUCTIONS.md` § Executive summary; § Assumptions and target
operating model. See also [decision-log.md](./decision-log.md).

## 1. The default architecture

For a coding-focused LLM that must be transferred cleanly to another team, the
best default is:

> **A dense decoder-only transformer + fill-in-the-middle (FIM) training +
> repository-aware retrieval at inference + a separate post-training stack for
> instruction-following and safety.**

Rationale: decoder-only models dominate modern code-generation deployments; FIM
materially improves editing/infilling; GQA/MQA improves serving efficiency;
explicit repository retrieval improves performance on private/unseen repos while
preserving provenance. Encoder-decoder models remain attractive for
transformation-heavy tasks but are the **wrong default** when the product
includes interactive completion, patch generation, and chat-style assistance.

## 2. The program path (not frontier scratch pretraining)

When constraints are open-ended, the most handover-friendly program is a **staged
plan**, not a trillion-token greenfield run:

1. Start from a strong, permissively usable base model.
2. Continued pretraining (CPT) on a governed code corpus.
3. Instruction tuning (SFT).
4. Safety / preference tuning.

Ship **two deployable artifacts**:

- **Primary model — 7B–15B class:** repo-aware chat, patching, repair.
- **Optional distilled student — 1.5B–3B class:** low-latency IDE autocomplete.

This is cheaper, faster to validate, and easier to document/transfer than a
greenfield run — while leaving the option of a later scratch model if governance
or differentiation demands it. (StarCoder2, Qwen2.5-Coder illustrate what
"frontier" token budgets look like; they set expectations, not the only rational
target for an internal handover.)

## 3. Assumptions (why these choices)

The request leaves size, latency, budget, and deployment volume open-ended, so the
plan assumes a product spanning: **inline completion, infilling/editing, bug
fixing, repository Q&A, code-review support, and issue-to-patch workflows** across
private repos and mature engineering stacks.

It also assumes **transferability matters almost as much as raw quality**: the
receiving team must be able to retrain, re-evaluate, redeploy, and audit the
system with no institutional memory trapped in the original team. This strongly
favors mainstream transformer components, open evaluation harnesses, and explicit
retrieval over bespoke architectures.

## 4. Target operating model (primary recommendation)

> A **7B–15B decoder-only dense model** with **16K–32K context**, **FIM support**,
> **repository-aware retrieval**, **instruction tuning for coding workflows**,
> **security evaluation gates**, and an **optional 1.5B–3B distilled/quantized
> student** for high-volume autocomplete.

This balances quality, inference cost, operational simplicity, and handover
clarity. It is an engineering synthesis of the code-model literature and official
serving stacks — not a claim of universal optimality.

## 5. The two practical guardrails

1. **Keep the CPT base checkpoint separate from the post-trained assistant
   checkpoint** so the receiving team can re-run downstream alignment without
   repeating the most expensive stage.
2. **Treat retrieval as a first-class system component**, not a hidden prompt
   trick — this makes provenance, debugging, and security review materially
   easier. Benchmark retriever quality independently from generator quality.

## 6. Scope, time, and budget intuition

- **Calendar:** ~12–24 weeks (depends on CPT vs. scratch).
- **Effort:** ~50–100 person-weeks across data engineering, modeling, infra,
  evaluation, security, handover.
- **Budget:** strong CPT path ≈ five-figure to low-six-figure GPU spend; frontier
  scratch quickly becomes much larger. Spend depends more on token budget,
  sustained utilization, and cost-per-GPU-hour than on nominal model size alone.

## 7. Highest-risk areas

Not just model quality — also: **licensing, evaluation contamination,
memorization & IP leakage, insecure code generation, prompt injection in
retrieval pipelines, and reproducibility debt**. These are manageable with
provenance-tracked datasets, opt-out updates, near-deduplication, canary
memorization tests, benchmark hygiene, sandboxed execution, static-analysis
gates, OpenTelemetry observability, and a complete handover package.
