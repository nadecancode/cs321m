# 02 — Architecture & Model Strategy

**Source:** `INSTRUCTIONS.md` § Architecture and model strategy.
**Binding decisions:** [D-1, D-2, D-3](./decision-log.md).

## 1. Architecture family trade-offs

Three viable families. The recommended one is **decoder-only + FIM + explicit
repository retrieval** — not because encoder-decoder is weak, but because the
receiving team is more likely to inherit mature tools, reproducible training
code, quantization paths, and serving backends.

| Option | Strengths for code | Main liabilities | Best fit | Handover burden |
|---|---|---|---|---|
| **Dense decoder-only** | Best ecosystem support for completion/chat; reuses modern serving stacks; strong scaling; natural for next-token, infilling, patching | Weaker bidirectional conditioning without FIM; knowledge stays parametric unless retrieval added | General coding assistant, IDE, code chat, patch generation | **Lowest** |
| **Encoder-decoder** | Natural for transformation tasks (translation, summarization, defect detection) + generation; CodeT5-style multitask is elegant | Less standard for production code-assistant serving; smaller ecosystem; weaker completion UX | Doc-to-code, refactoring, code translation, understanding-heavy systems | Moderate |
| **Retrieval-augmented generation (RAG)** | Adds provenance, updateability, strong repo awareness; can beat pure in-file baselines on repo tasks | Adds retriever/index complexity, prompt-injection surface, observability burden | Private repos, multi-file reasoning, issue-to-patch | Moderate–high |
| **Retrieval-trained code model** | Can learn to use repo context better than pure inference-time retrieval | Harder training pipeline; more moving parts; less modular than explicit RAG | Teams dominated by repo-level tasks | High |

Supporting evidence in the source: StarCoder2 combines decoder-only LM + FIM +
GQA; Code Llama and Qwen2.5-Coder show specialized code CPT stays operationally
familiar; RepoCoder and RepoFusion show repo context matters enough that
retrieval should be part of the default design for real engineering workflows.

## 2. Recommended primary-model stack

A modern dense transformer using:

- **RoPE** positional encoding
- **RMSNorm** normalization
- **GQA** or **MQA-derived attention** for decode efficiency (GQA exists
  precisely to improve inference vs. full multi-head without MQA's quality hit)

Keep the stack conventional enough to serve with **vLLM, TensorRT-LLM, or
Hugging Face TGI**.

## 3. System data flow

```mermaid
flowchart LR
    A[Governed code corpus<br/>repos, tests, docs, issues] --> B[Ingestion and provenance]
    B --> C[License and policy filters]
    C --> D[Deduplication, PII/secrets removal, normalization]
    D --> E[Tokenizer freeze]
    E --> F[Base model or continued pretraining]
    F --> G[Instruction and safety tuning]
    G --> H[Checkpoint registry]

    I[Repository indexer<br/>AST, symbols, embeddings, BM25] --> J[Retriever/reranker]
    H --> K[Serving layer<br/>vLLM or TensorRT-LLM or TGI]
    J --> K

    U[IDE / CLI / API user] --> M[Gateway, auth, policy]
    M --> J
    M --> K
    K --> N[Tool sandbox<br/>tests, linters, build commands]
    K --> O[Telemetry and eval store]
```

## 4. The central architectural trade-off

**Simplicity vs. freshness.** Pure parametric models are simpler to train/ship
but age faster and struggle on unseen private repos. Retrieval-augmented systems
are fresher and more auditable but add security and latency complexity.

For a system that must be handed over, this resolves in favor of **modular
explicit retrieval**, because it localizes complexity and makes provenance review
possible.
