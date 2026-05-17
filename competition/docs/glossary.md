# Glossary

Terms used across the plan, in plain language. Definitions are scoped to how the
term is used in `INSTRUCTIONS.md` and the `docs/`.

## Model & architecture

- **Decoder-only transformer** — Autoregressive next-token model; the dominant
  family for code completion/chat. The recommended default (D-1).
- **Encoder-decoder transformer** — Separate encoder + decoder (e.g., T5/CodeT5);
  natural for transformation tasks but a weaker default for interactive coding.
- **FIM (Fill-In-the-Middle)** — Training objective that teaches the model to
  generate a span given both left and right context; key for editing/infilling.
- **RoPE (Rotary Position Embedding)** — Relative positional encoding standard in
  modern LLMs.
- **RMSNorm** — Root-mean-square layer normalization; standard modern choice.
- **GQA (Grouped-Query Attention)** — Attention variant sharing key/value heads
  across query groups; improves decode efficiency vs. full multi-head without
  MQA's quality hit.
- **MQA (Multi-Query Attention)** — One key/value head shared by all queries;
  fastest decode, larger quality risk than GQA.
- **Context length** — Max tokens the model attends to (target: 16K–32K, expanded
  in stages from 8K).

## Training & adaptation

- **Pretraining (scratch)** — Training from random init on a large corpus;
  expensive, justified only by governance/differentiation needs.
- **CPT (Continued Pretraining)** — Further pretraining a strong base model on a
  governed domain corpus; the recommended path (D-4).
- **SFT (Supervised Fine-Tuning) / Instruction tuning** — Training on
  instruction→response pairs for coding workflows (explain, refactor, fix test,
  patch, review).
- **Safety / preference tuning** — Final stage: secure code, refusals,
  prompt-injection resilience.
- **QLoRA** — Quantized backbone + low-rank adapters; low-memory adaptation.
- **LoRA / adapters** — Small trainable modules added to a frozen backbone.
- **BF16 / FP8** — Mixed-precision training formats; BF16 is the default
  stability point, FP8 only after the stack is stable.
- **FSDP2 / ZeRO-3** — Sharded distributed-training strategies (PyTorch /
  DeepSpeed) for dense models.
- **FlashAttention** — Memory-efficient exact attention kernel.

## Retrieval & serving

- **RAG (Retrieval-Augmented Generation)** — Retrieving repo context at inference
  to ground generation; here it is explicit and first-class (D-3).
- **Repository indexer** — Builds AST/symbol/embedding/BM25 indexes for retrieval.
- **Reranker** — Reorders retrieved candidates by relevance before generation.
- **vLLM / TensorRT-LLM / TGI** — Production serving engines (throughput /
  NVIDIA-first / Hugging Face-centered).
- **AWQ / GPTQ** — Post-training quantization methods for smaller serving
  footprint.
- **Distillation** — Training a smaller student to mirror a larger teacher;
  cleanest path to a low-latency autocomplete model.

## Evaluation & safety

- **pass@k** — Probability at least one of k sampled solutions passes tests;
  repeated sampling materially raises success.
- **HumanEval / MBPP / APPS / DS-1000 / MultiPL-E** — Function/program-level code
  benchmarks (Python, multi-language, data-science).
- **LiveCodeBench** — Contamination-resistant benchmark using newer problems.
- **SWE-bench / RepoBench** — Repository-level issue resolution / retrieval +
  completion benchmarks.
- **CodeQL / Semgrep / Bandit** — Static-analysis tools used as release gates.
- **CyberSecEval** — Benchmark for secure-coding and cyber-abuse risk.
- **Memorization test** — Canary-string recovery + nearest-neighbor checks on
  long spans to detect training-data leakage.
- **Contamination log** — Record of benchmark/training overlap and pinned
  benchmark versions.
- **Predictive evaluation** — Estimating quality on newly arriving task slices +
  active labeling to track drift after handover.

## Governance & handover

- **The Stack v2 / Stack Issues** — BigCode governed code / issue-discussion
  datasets with provenance and opt-out.
- **Project CodeNet** — Execution-grounded problem/solution dataset; re-verify
  license before release.
- **Opt-out / removal updates** — Honoring developer requests to exclude code
  from the latest usable dataset version.
- **Provenance ID / license manifest** — Per-shard record of source and license.
- **Model Card / Datasheet** — Compact templates documenting model + dataset
  caveats for the receiving team.
- **MLflow / DVC** — Experiment-lineage and data/model versioning tools.
- **OpenTelemetry (OTel)** — Unified traces/metrics/logs telemetry model.
- **Canary deployment** — Releasing to a small slice before full promotion;
  paired with rollback drills.
