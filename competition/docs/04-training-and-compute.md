# 04 — Training Recipe, Compute & Cost

**Source:** `INSTRUCTIONS.md` § Training recipe, compute, and cost.
**Binding decisions:** [D-4, D-5](./decision-log.md).

## 1. The central strategic choice

**Scratch pretraining vs. continued pretraining (CPT) + post-training.**

- **Scratch** is justified only when governance, tokenizer control, target-language
  mix, or differentiation make inherited model priors a liability.
- **CPT on a governed code corpus + instruction tuning** delivers far higher
  return on time/budget in most enterprise settings. Consistent with the
  trajectory of StarCoder → StarCoder2 → Qwen2.5-Coder.

## 2. The four-stage curriculum

| Stage | Focus |
|---|---|
| **1 — Broad code-domain CPT** | High-quality governed corpus, heavy on repositories, tests, configuration, docs |
| **2 — Specialization** | Target languages, frameworks, repo structures; include repo-structure examples, issue-to-patch samples, unit-test-rich examples |
| **3 — Instruction tuning** | Coding workflows: explain, refactor, fix failing test, write test, patch bug, review diff |
| **4 — Safety & preference tuning** | Secure code, refusal for risky requests, prompt-injection resilience in retrieval settings |

**FIM examples are mixed into the pretraining stream by default** — FIM improves
infilling without destroying left-to-right quality.

## 3. Implementation defaults

- **BF16 mixed precision** as the default stability point.
- **FlashAttention**.
- **FSDP2 or ZeRO-3** for dense models up to mid-size.
- Push to **FP8** only once the stack is stable and reproducible on target
  hardware — handover value favors reproducibility over absolute throughput.
- PyTorch FSDP2 and DeepSpeed ZeRO are chosen for mature docs, large user bases,
  and debuggability.

## 4. Practical recipe (7B–15B dense code model)

- Optimizer: **AdamW**
- Schedule: **cosine decay**, **1–2% warmup**
- **Gradient clipping at 1.0**
- Large global token batch
- FIM sampling in a meaningful **minority** of training examples
- Staged context expansion: **8K → 16K → 32K**, only after the base run is stable
- Keep **full-precision optimizer states** unless a proven memory-saving path is
  already standard in your stack

These are recommended defaults inferred from common LLM practice and the cited
code-model/system papers — not exact hyperparameters claimed by any one source.

## 5. Compute & cost estimates

**Method & explicit assumptions:** training FLOPs ≈ **6 × parameters ×
training tokens** (PaLM/Chinchilla approximation); **conservative sustained
250 TFLOPS per H100** (far below the ~1,979 TFLOPS BF16-with-sparsity headline,
to absorb utilization losses); **$5 per H100-hour baseline**. H100 SXM: 80 GB
HBM3, 900 GB/s NVLink. AWS P5 / GCP A3 High/Mega / Azure ND H100 v5 each expose
up to 8 H100s per host/VM. These are **engineering estimates, not procurement
quotes** — scale to actual procurement.

| Scenario | Model | Token budget | Approx FLOPs | Approx GPU-hours | Baseline cost @ $5/H100-hr | Example elapsed time |
|---|---:|---:|---:|---:|---:|---:|
| Focused continued pretraining | 7B | 50B | 2.1e21 | ~2,333 | ~$11.7k | ~4.9 d on 20 H100s, ~1.5 d on 64 |
| Scratch-ish mid-scale run | 7B | 140B | 5.88e21 | ~6,533 | ~$32.7k | ~13.6 d on 20 H100s, ~4.3 d on 64 |
| Strong medium run | 15B | 300B | 2.7e22 | ~30,000 | ~$150k | ~23.4 d on 64 H100s, ~58.6 d on 32 |
| Ambitious medium-large run | 15B | 600B | 5.4e22 | ~60,000 | ~$300k | ~39.1 d on 64 H100s |
| Frontier-style code run | 15B+ | 1T+ | 9.0e22+ | 100,000+ | $500k+ | Multi-week to multi-month |

**These are training-only.** Multiply the fully-loaded budget by **1.5×–3×** for
aborted runs, eval sweeps, checkpoint storage, data processing, validation
clusters, serving pilots, and team labor. The most common budgeting error is
ignoring non-training cost of repeated benchmark runs, repo indexing, red-team
work, and deployment hardening.

## 6. Fine-tuning & adaptation

- **QLoRA / adapter-based paths** are the default for fast iteration, especially
  so the receiving team can own the adaptation loop later (quantized backbone +
  low-rank adapters preserve task performance at far lower memory).
- For deployment-time compression: **AWQ** and **GPTQ** are the best-known
  post-training quantization paths when smaller memory footprint / lower cost is
  needed. See [05-evaluation-safety-deployment.md](./05-evaluation-safety-deployment.md).
