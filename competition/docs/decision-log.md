# Decision Log — Locked Decisions & Hard Constraints

Consolidated, referenceable extraction of the binding choices in
`INSTRUCTIONS.md`. **Decisions (D-IDs)** are the recommended defaults.
**Constraints (C-IDs)** are non-negotiable without explicit legal/security
sign-off. Cross-referenced from `CLAUDE.md` and the numbered docs.

> All decisions are engineering syntheses of the code-model literature and
> official serving stacks, not claims of universal optimality. They are defaults
> a receiving team can rationally adopt and audit.

## Decisions (D-IDs)

| ID | Decision | Rationale | Where |
|---|---|---|---|
| **D-1** | Dense **decoder-only** transformer as the model family | Best ecosystem/serving support, natural for completion/infilling/patching, lowest handover burden | [02](./02-architecture.md) |
| **D-2** | **Fill-in-the-middle (FIM)** mixed into pretraining by default | Improves infilling/editing without harming left-to-right quality | [02](./02-architecture.md), [04](./04-training-and-compute.md) |
| **D-3** | **Explicit repository-aware retrieval** as a first-class component | Provenance, freshness, repo awareness; localizes complexity for handover | [02](./02-architecture.md) |
| **D-4** | **Continued pretraining + post-training**, not frontier scratch | Far higher return on time/budget; easier to validate and transfer | [04](./04-training-and-compute.md) |
| **D-5** | **Two artifacts**: primary 7B–15B (16K–32K ctx) + optional distilled 1.5B–3B student | Balances quality vs. latency/cost; student serves high-volume autocomplete | [01](./01-overview.md), [05](./05-evaluation-safety-deployment.md) |
| **D-6** | Stack: **RoPE + RMSNorm + GQA/MQA-derived attention**; serve via vLLM/TensorRT-LLM/TGI | Modern standard; decode efficiency; conventional enough to inherit | [02](./02-architecture.md) |
| **D-7** | **BF16 + FlashAttention + FSDP2/ZeRO-3**; FP8 only after stability | Reproducibility over peak throughput for handover | [04](./04-training-and-compute.md) |
| **D-8** | **QLoRA/adapters** default for adaptation; **AWQ/GPTQ** for deployment quantization | Cheap iteration the receiving team can own; smaller serving footprint | [04](./04-training-and-compute.md), [05](./05-evaluation-safety-deployment.md) |
| **D-9** | **Separate CPT base checkpoint from post-trained assistant checkpoint** | Re-run alignment without repeating the expensive stage | [01](./01-overview.md) |

## Constraints (C-IDs) — non-negotiable without sign-off

| ID | Constraint | Why | Where |
|---|---|---|---|
| **C-1** | **Three separate data pools**: permissive/open (releasable) · copyleft/attribution (legal-approved only) · internal proprietary (access-controlled). Never one mixed pool. | License contamination is irreversible in released weights | [03](./03-data-and-tokenization.md) |
| **C-2** | Keep **license manifests + provenance IDs per shard**; honor opt-out/removal updates | Auditability, legal compliance, opt-out obligations | [03](./03-data-and-tokenization.md) |
| **C-3** | **Mandatory preprocessing order**: snapshot → repo-aware parse → language ID → secret scan → PII redaction → near-dedup → low-quality filter → malware/risky filter → benchmark-overlap removal → packing | Dedup/PII/secret handling must precede tokenization; benchmark overlap must be removed | [03](./03-data-and-tokenization.md) |
| **C-4** | **Benchmark hygiene**: pin every benchmark version; maintain a contamination log | Prevents inflated, non-reproducible quality claims | [05](./05-evaluation-safety-deployment.md) |
| **C-5** | Treat **all retrieved repo content as untrusted**: isolate instructions from context, strip active markup, gate tool calls | Prompt-injection surface in retrieval pipelines | [05](./05-evaluation-safety-deployment.md) |
| **C-6** | **Security release gates are non-optional**: CodeQL + Semgrep + Bandit + CyberSecEval, plus memorization tests (canary recovery, nearest-neighbor on long spans) | Insecure code, memorization/IP leakage, secret reproduction | [05](./05-evaluation-safety-deployment.md) |
| **C-7** | Ship the **full handover package** (12 artifacts) with passing acceptance checks; include the predictive-evaluation annex | Transfer must not depend on original-team tribal knowledge | [06](./06-handover-and-reproducibility.md) |

## Escalation triggers (do not decide unilaterally)

- **Scratch vs. continued pretraining** — the largest open design choice (see
  [open-questions.md](./open-questions.md)).
- Any **copyleft/attribution data in releasable weights** (C-1).
- Any **relaxation of a security release gate** (C-6) or the **dedup/PII pipeline**
  (C-3).
- **Tokenizer reuse vs. retrain** when the target language mix is unclear.
