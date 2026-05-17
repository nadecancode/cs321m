# 05 — Evaluation, Safety & Deployment

**Source:** `INSTRUCTIONS.md` § Evaluation, safety, and deployment.
**Binding constraints:** [C-4, C-5, C-6](./decision-log.md).

## 1. Evaluation — more than pass@1 on HumanEval

The minimum credible protocol is a **layered evaluation stack**:

1. Function-level correctness
2. Multi-sample correctness (pass@k — repeated sampling materially raises success)
3. Repo-level completion and repair
4. Time-aware freshness
5. Static analysis
6. Security behavior
7. Human judgment on internal tasks

**Benchmark roles:**

| Benchmark | Role |
|---|---|
| HumanEval | Canonical small benchmark; pass@k (Codex paper) |
| MBPP | Basic Python programs with tests |
| APPS | Harder NL programming tasks |
| DS-1000 | Realistic data-science code |
| MultiPL-E | Broad language coverage |
| LiveCodeBench | Contamination-resistant (newer competition problems) |
| SWE-bench | Issue resolution on real repositories |
| RepoBench | Repository-level retrieval + completion |

## 2. Acceptance protocol

1. Report **pass@1, pass@5, pass@10** on HumanEval-equivalent + compile rate +
   syntax-error rate.
2. Report **repo-level metrics**: issue-to-patch resolution, repository
   completion, retrieval hit rate.
3. Run generated code through **CodeQL, Semgrep**, and language-specific analyzers
   (e.g., **Bandit** for Python).
4. **Blinded human evaluation** on internal tasks, rubric scoring: correctness,
   minimality of change, test quality, security hygiene, readability, and whether
   the model asked for missing context when appropriate.
5. **Pin every benchmark version; keep a strict contamination log.**

## 3. Predictive-evaluation annex (required in handover)

Do not rely only on static retrospective benchmarks. Include a **predictive
evaluation annex** that estimates expected quality on newly arriving task slices,
then uses **active labeling** to close the loop quickly when the model or workload
drifts. The receiving team must inherit not just benchmark scripts but a **small
label-budget playbook** for fresh post-handover tasks.

## 4. Safety — a layered system, not a single fine-tune

Most important risks for a coding LLM:

- Secure-code failures
- Prompt injection through retrieved repo content
- Training-data memorization & IP leakage
- Secret reproduction
- License contamination
- Malicious / risky code suggestions

Framing references: OWASP prompt-injection guidance, NIST GenAI profile, Carlini
et al. (training-data extraction is possible), BigCode/StarCoder2 mitigations,
CyberSecEval (secure-coding + cyber-abuse measurement).

**Practical mitigations (must be explicit in the plan):**

- License manifests + provenance IDs for every training shard.
- Secrets-and-PII scanning pipeline **before** tokenization.
- Memorization tests before shipping: canary-string recovery + nearest-neighbor
  checks for suspicious long spans.
- Treat all retrieved repo content as **untrusted input**: isolate instructions
  from retrieved context, strip active markup, gate tool calls.
- Make **CodeQL / Semgrep / Bandit / CyberSecEval** part of release gates.
- Keep a small, carefully reviewed instruction set teaching the assistant to ask
  for missing context, cite uncertainty, and avoid overconfident patches.

## 5. Deployment — a boring, observable serving path

| Engine | Strength |
|---|---|
| **vLLM** | Throughput + KV-cache efficiency (paged attention, continuous batching) |
| **TensorRT-LLM** | NVIDIA-first stacks; quantization + speculative decoding |
| **TGI** | Hugging Face-centered envs; continuous batching, quantization, sharded serving |

Separate **interactive low-latency routes** from **higher-reasoning routes**:

> Small quantized / distilled student → inline completions.
> Larger primary model + retrieval + tool sandboxing → patch creation, repo Q&A,
> issue resolution.

## 6. Quantization & distillation — first-class workstreams

Not last-minute optimizations:

- **AWQ / GPTQ** — sensible post-training quantization baselines.
- **QLoRA** — low-cost adaptation.
- **Distillation** — cleanest path to a smaller always-on model mirroring a
  stronger teacher; especially attractive for autocomplete where latency and cost
  dominate while the larger model stays the "expert" behind harder workflows.
