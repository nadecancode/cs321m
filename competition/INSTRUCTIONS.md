# Design and Handover Plan for a Coding-Focused LLM

## Executive summary

For a coding-focused LLM that must be transferred cleanly to another engineering team, the best default architecture is **a dense decoder-only transformer with fill-in-the-middle training, repository-aware retrieval at inference time, and a separate post-training stack for instruction-following and safety**. This path maximizes ecosystem support, code completion quality, serving simplicity, and transferability. Decoder-only models dominate modern code generation deployments; fill-in-the-middle training materially improves editing and infilling; grouped-query or multi-query attention improves serving efficiency; and repository-aware retrieval improves performance on private or unseen repositories while preserving provenance. Encoder-decoder models remain attractive for specialized transformation-heavy tasks, but they are usually the wrong default if the target product includes interactive code completion, patch generation, and chat-style coding assistance. citeturn1search0turn0search1turn0search3turn26search0turn32search0turn32search1turn1search3turn25search11turn19search10

If constraints are open-ended, the most handover-friendly program is **not** frontier-scale scratch pretraining. Instead, use a staged plan: start from a strong permissively usable base model, continue pretraining on a governed code corpus, then run instruction tuning and safety tuning, and ship two deployable artifacts: a **primary model** in the **7B–15B** class for repository-aware chat, patching, and repair, plus an **optional distilled 1.5B–3B student** for low-latency IDE autocomplete. This is materially cheaper, faster to validate, and easier to document and transfer than a trillion-token greenfield run, while still leaving open the option of a later scratch model if governance or differentiation demands it. Frontier code models such as StarCoder2 and Qwen2.5-Coder were trained at much larger token budgets, which is useful context for expectations: they illustrate what “frontier” means, but they are not the only rational target for an internal production handover. citeturn19search6turn33search4turn15search0turn16search2

The highest-risk areas are not only model quality, but also **licensing, evaluation contamination, memorization and IP leakage, secure code generation, prompt injection in retrieval pipelines, and reproducibility debt**. Those risks are manageable if the program is built around provenance-tracked datasets, opt-out updates, near-deduplication, canary-based memorization tests, strong benchmark hygiene, sandboxed execution, static-analysis gates, OpenTelemetry-based observability, and a handover package that includes model cards, dataset datasheets, exact training configs, checkpoint lineage, tokenizer artifacts, CI/CD workflows, and reproducible environments. citeturn9search3turn9search5turn8search3turn8search8turn21search1turn21search6turn21search2turn27search3

A realistic medium-scope program for a transferable production system is **about 12–24 calendar weeks** depending on whether the team chooses continued pretraining or scratch pretraining, and roughly **50–100 person-weeks** of effort across data engineering, modeling, infra, evaluation, security, and handover. Under explicit assumptions, a strong continued-pretraining path is often a five-figure to low-six-figure GPU budget; frontier scratch pretraining quickly becomes a much larger program. The exact spend depends more on token budget, sustained utilization, and cost-per-GPU-hour than on nominal model size alone. citeturn15search0turn15search5turn34view0turn35view0turn35view1turn35view2

## Assumptions and target operating model

Because the request leaves size, latency, budget, and deployment volume open-ended, this report assumes a product that must handle **inline completion, infilling/editing, bug fixing, repository Q&A, code review support, and issue-to-patch workflows** across private repositories and mature engineering stacks. It also assumes that transferability matters almost as much as raw quality: the receiving team should be able to retrain, re-evaluate, redeploy, and audit the system without institutional memory trapped in one original team. That assumption strongly favors mainstream transformer components, open evaluation harnesses, and explicit retrieval over unusual bespoke architectures. citeturn19search10turn17search16turn17search17turn22search0turn21search2

Under those assumptions, the recommended target operating model is:

> **Primary recommendation:** a **7B–15B decoder-only dense model** with **16K–32K context**, **fill-in-the-middle support**, **repository-aware retrieval**, **instruction tuning for coding workflows**, **security evaluation gates**, and an **optional 1.5B–3B distilled/quantized student** for high-volume autocomplete. This gives a good balance of model quality, inference cost, operational simplicity, and handover clarity. The recommendation is an engineering synthesis from the code-model literature and official serving stacks, rather than a claim that this is universally optimal. citeturn19search4turn19search10turn33search4turn17search16turn17search17turn16search2turn16search11

Two practical guardrails follow from that recommendation. First, keep **the base continued-pretraining checkpoint** separate from **the post-trained assistant checkpoint** so the receiving team can re-run downstream alignment without repeating the most expensive stage. Second, treat **retrieval as a first-class system component**, not as a hidden prompt trick, because that makes provenance, debugging, and security review materially easier. Retriever quality should be benchmarked independently from generator quality. citeturn0search6turn1search3turn25search0turn25search11

## Architecture and model strategy

Modern code models and relevant primary papers support three viable architecture families here: decoder-only dense transformers, encoder-decoder transformers, and retrieval-augmented systems. The table below synthesizes GPT-3, T5 and CodeT5, classical RAG, repository-aware code-retrieval papers, and code-model reports from StarCoder2 and Code Llama. citeturn1search0turn0search1turn0search3turn0search6turn1search3turn25search11turn19search4turn19search10turn26search0

| Option | Strengths for code | Main liabilities | Best fit | Handover burden |
|---|---|---|---|---|
| Dense decoder-only | Best ecosystem support for completion/chat; easy reuse of modern serving stacks; strong scaling behavior; natural fit for next-token prediction, infilling, and patch generation | Weaker built-in structure for bidirectional conditioning without FIM; knowledge remains mostly parametric unless retrieval is added | General-purpose coding assistant, IDE, code chat, patch generation | Lowest |
| Encoder-decoder | Naturally supports transformation tasks such as translation, summarization, defect detection plus generation; CodeT5-style multi-tasking is elegant | Less standard for production code-assistant serving; ecosystem is smaller; completion UX is usually less natural than decoder-only | Documentation-to-code, refactoring, code translation, code understanding-heavy systems | Moderate |
| Retrieval-augmented generation | Adds provenance, updateability, and strong repo awareness; can outperform pure in-file baselines on repository tasks | Adds retriever/index complexity, prompt-injection surface area, and observability burden | Private repositories, multi-file reasoning, issue-to-patch systems | Moderate to high |
| Retrieval-trained code model | Can learn to use repo context better than pure inference-time retrieval | Harder training pipeline; more moving parts; less modular than explicit RAG | Teams dominated by repository-level coding tasks | High |

The recommended architecture is **decoder-only + FIM + explicit repository retrieval**, not because encoder-decoder models are weak, but because the receiving team is more likely to inherit mature tools, reproducible training code, quantization paths, and serving backends. StarCoder2 explicitly combines a decoder-only LM with FIM training and GQA; Code Llama and Qwen2.5-Coder demonstrate how specialized code continued-pretraining can remain competitive while staying operationally familiar. RepoCoder and RepoFusion show that repository context matters enough that retrieval should be part of the default design if you expect real engineering workflows rather than single-function benchmark tasks. citeturn19search10turn19search4turn33search4turn1search3turn25search11

A good architectural target for the primary model is a modern dense transformer stack using **RoPE**, **RMSNorm**, and **GQA** or **MQA-derived attention** for better decode efficiency, while preserving a conventional enough stack that the receiving team can serve it with vLLM, TensorRT-LLM, or Hugging Face TGI. GQA exists precisely to improve inference performance relative to full multi-head attention without the same quality hit as pure MQA, and RoPE and RMSNorm are now standard design choices in modern LLMs. citeturn32search0turn32search1turn32search2turn32search3turn17search16turn17search17turn17search2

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

The largest architectural trade-off is between **simplicity and freshness**. Pure parametric models are simpler to train and ship, but they age faster and struggle on unseen private repositories. Retrieval-augmented systems are fresher and more auditable, but they add security and latency complexity. For a system that must be handed over, that trade-off usually resolves in favor of **modular explicit retrieval**, because it localizes complexity and makes provenance review possible. citeturn0search6turn1search3turn25search0turn8search8

## Data, licensing, preprocessing, and tokenization

The right dataset portfolio for a coding LLM is not “all public code.” It is a governed mixture of **code**, **tests**, **build/config files**, **documentation**, and **issue/PR discussions**, with repository-level provenance and explicit license handling. BigCode’s The Stack and The Stack v2 are important primary references because they foreground license provenance, opt-outs, PII redaction, malicious-code filtering, and deduplication. Project CodeNet is useful when you need execution-grounded problem/solution pairs and clean testable tasks. Supplementary corpora of issue discussions and notebook text-code pairs are often more valuable for instruction tuning and repository reasoning than for base pretraining. citeturn9search3turn4view0turn9search5turn31search0turn4view2turn3search3turn31search16

The table below compares high-value dataset candidates using official dataset cards, project pages, and terms pages where possible. For Project CodeNet specifically, the repository and paper are official primary sources, while the license note is included with caution because the dataset assets have historically lived through IBM’s DAX/open-data ecosystem and should be re-verified during implementation. citeturn4view0turn31search0turn4view2turn3search3turn30search5turn31search16turn5view0turn5view1

| Candidate | What it contains | Size | License or terms posture | Why it is attractive | Main cautions |
|---|---|---:|---|---|---|
| The Stack v2 | Repository-level source snapshots from Software Heritage, 600+ languages | 67.5 TB full; dedup 32.1 TB; training subset about 900B tokens | Heterogeneous original licenses with provenance; access agreement; opt-out updates | Best large-scale governed starting point for open code; provenance and opt-out machinery are first-class | Must honor original licenses and keep opt-out updates current; bulk content access is controlled |
| The Stack GitHub Issues | GitHub issues and PR discussions | 54 GB; 30.9M files | BigCode governance posture; user content and usernames require privacy review | Strong NL-to-code supervision for bug-fix, review, and repo Q&A workflows | Noisy; prompt-injection and PII surface; not a substitute for code |
| Project CodeNet | Problem statements, accepted and failed submissions, metadata, tests across 50+ languages | About 14M code samples over about 4,000 problems | Open-data posture historically associated with IBM DAX; re-verify current dataset terms before release | Excellent for executable problem/solution tuning and evaluation; rich metadata | Competition-style distribution may overfit benchmark behavior and underrepresent production code |
| GitHub Jupyter text-code pairs | Markdown/code notebook pairs | 451,662 examples | “other” on dataset card; inherited-source review required | Useful for doc-to-code and explanation tasks | Notebook style is biased toward data-science workflows |
| Stack Overflow public content | Q&A, code snippets, explanations | Large recurring public dump; official public content under CC BY-SA 4.0 | CC BY-SA attribution/share-alike obligations | Extremely useful for API usage, error diagnosis, and natural-language coding help | Share-alike and attribution obligations make it risky to mix into releasable model weights without legal review |

The most important licensing recommendation is simple: **build separate pools, not one giant mixed pool**. Keep an **allowlisted permissive/open-data pool** for weights you may eventually release or broadly redistribute. Keep **copyleft or attribution-heavy pools** such as CC BY-SA in a separate path used only when legal has approved the resulting obligations. Keep **internal proprietary code** in its own governed partition with access controls and explicit retention policies. BigCode’s own dataset cards emphasize that original licenses still matter and that the latest usable versions must incorporate removal requests. citeturn31search12turn31search6turn5view0turn5view1

Preprocessing should be treated as a product in its own right. The recommended pipeline is: **snapshot → path- and repo-aware parsing → language ID confirmation → secret scanning → PII redaction → near-deduplication → low-quality filtering → malware/risky-code filtering → benchmark overlap removal → structured packing**. Near-deduplication matters because duplicate code can inflate downstream metrics, a problem explicitly discussed in Project CodeNet, and The Stack work reports that deduplication improves model quality. StarCoder2 also documents PII redaction, malicious-code removal, and developer opt-out handling. citeturn4view2turn9search3turn9search5

Tokenizer choice should be driven by **token efficiency on target languages**, not by habit. SentencePiece and BPE remain the practical default; Code Llama’s tokenizer is BPE based on SentencePiece; and modern code tokenization should be evaluated on whitespace sensitivity, operators, long identifiers, build files, markup, and mixed natural language. For a fresh model or a major continued-pretraining program, train a tokenizer on the actual governed mixture of code, tests, docs, and issue text rather than inheriting a generic tokenizer blindly. In practice, the receiving team should receive both the tokenizer artifacts and a short tokenizer evaluation pack containing compression statistics by language and file type. citeturn18search0turn18search10turn19search15

A concrete tokenizer recommendation is to start with a **SentencePiece BPE or unigram tokenizer**, then benchmark candidate vocabularies on representative corpora from the target ecosystems. If the target is multilingual enterprise code, err toward higher tokenizer robustness to symbols and whitespace; if the target is mostly one or two languages and rich natural-language prompts, measure whether a mixed NL+code tokenizer reduces sequence length materially. This is an engineering inference grounded in the tokenizer literature and official model docs, not a claim that one vocabulary size is universally superior. citeturn18search0turn18search5turn19search15

## Training recipe, compute, and cost

The central strategic choice is **scratch pretraining versus continued pretraining plus post-training**. Scratch pretraining is justified when governance, tokenizer control, target-language mix, or differentiation are so important that inherited model priors are a liability. In most enterprise settings, however, **continued pretraining on a governed code corpus followed by instruction tuning** delivers a far higher return on time and budget. That is consistent with the trajectory of recent code models: StarCoder built on a large code corpus with code-specific post-training, StarCoder2 expanded the governed training set substantially, and Qwen2.5-Coder reports large-scale continued pretraining on a code-specific corpus. citeturn9search7turn19search10turn33search4

The recommended training curriculum has four stages. **Stage one** is broad code-domain continued pretraining using a high-quality governed corpus with heavy emphasis on repositories, tests, configuration, and docs. **Stage two** is specialization on target languages, frameworks, and repo structures; include repository-structure examples, issue-to-patch samples, and unit-test-rich examples. **Stage three** is instruction tuning on coding workflows such as explain, refactor, fix failing test, write test, patch bug, and review diff. **Stage four** is safety and preference tuning, especially around secure code, refusal for risky requests, and prompt-injection resilience in retrieval settings. Fill-in-the-middle examples should be mixed into the pretraining stream by default, because FIM improves infilling without destroying left-to-right quality. citeturn26search0turn1search1turn19search10turn33search4

For implementation, use **BF16 mixed precision as the default stability point**, add **FlashAttention**, and rely on **FSDP2 or ZeRO-3** for dense models up to the mid-sized range. Only push to more aggressive low-precision training such as FP8 once the stack is stable and reproducible on the target hardware, because handover value usually favors reproducibility over absolute throughput. PyTorch FSDP2 and DeepSpeed ZeRO are the most obvious distributed-training choices for a transferable system because their documentation, user bases, and debugging footprints are mature. citeturn16search1turn16search0turn15search2turn15search3

A practical, production-oriented recipe for a 7B–15B dense code model is: **AdamW**, cosine decay, **1–2% warmup**, gradient clipping at **1.0**, a large global token batch, FIM sampling in a meaningful minority of training examples, and staged context expansion from **8K** to **16K** or **32K** only after the base run is stable. Keep **full-precision optimizer states** unless a proven memory-saving path is already standard in your stack. These are recommended defaults inferred from common LLM practice and the cited code-model/system papers, rather than exact hyperparameters claimed by any one source. citeturn15search0turn16search1turn16search0turn19search10turn19search4

The compute estimates below use standard dense-transformer approximations from PaLM and Chinchilla, where training FLOPs are commonly approximated as **about 6 × parameters × training tokens**. To make the numbers operational rather than aspirational, the table assumes a **conservative sustained 250 TFLOPS per H100** for dense BF16-equivalent training, which is far below the H100 SXM headline tensor-core number and is intended to absorb utilization losses. H100 SXM official specs list **80 GB HBM3**, **900 GB/s NVLink**, and **1,979 teraFLOPS BF16 tensor-core throughput with sparsity**; AWS P5, GCP A3 High/Mega, and Azure ND H100 v5 all expose **up to 8 H100s** per host/VM class. Exact provider list prices vary by region and commitment path, so the cost column uses an explicit **$5 per H100-hour baseline assumption** and should be scaled to your actual procurement reality. citeturn15search0turn15search5turn34view0turn35view0turn35view1turn35view2

| Scenario | Model size | Token budget | Approx training FLOPs | Approx GPU-hours | Baseline GPU cost at $5/H100-hour | Example elapsed time |
|---|---:|---:|---:|---:|---:|---:|
| Focused continued pretraining | 7B | 50B | 2.1e21 | ~2,333 | ~$11.7k | ~4.9 days on 20 H100s, or ~1.5 days on 64 H100s |
| Scratch-ish mid-scale run | 7B | 140B | 5.88e21 | ~6,533 | ~$32.7k | ~13.6 days on 20 H100s, or ~4.3 days on 64 H100s |
| Strong medium run | 15B | 300B | 2.7e22 | ~30,000 | ~$150k | ~23.4 days on 64 H100s, or ~58.6 days on 32 H100s |
| Ambitious medium-large run | 15B | 600B | 5.4e22 | ~60,000 | ~$300k | ~39.1 days on 64 H100s |
| Frontier-style code run | 15B+ | 1T+ | 9.0e22+ | 100,000+ | $500k+ | Multi-week to multi-month depending on cluster size |

Those numbers are **training-only engineering estimates**, not total program cost. In practice, the fully-loaded budget should usually be multiplied by **1.5× to 3×** to account for aborted runs, eval sweeps, checkpoint storage, data processing, validation clusters, serving pilots, and team labor. The most common budgeting error is ignoring the non-training costs of repeated benchmark runs, repo indexing, red-team work, and deployment hardening. citeturn15search0turn17search16turn21search2turn22search1

For fine-tuning and adaptation, **QLoRA or other adapter-based paths** are the right default for fast iteration, especially when the receiving team needs to own the adaptation loop later. QLoRA shows how quantized backbones plus low-rank adapters can preserve task performance while dramatically reducing memory requirements; for deployment, **AWQ** and **GPTQ** are among the best-known post-training quantization paths when you need smaller memory footprints and lower cost. citeturn16search2turn16search7turn16search11

## Evaluation, safety, and deployment

A coding model should be evaluated on **more than pass@1 on HumanEval**. The minimum credible protocol is a layered evaluation stack: **function-level correctness**, **multi-sample correctness**, **repo-level completion and repair**, **time-aware freshness**, **static analysis**, **security behavior**, and **human judgment on internal tasks**. HumanEval remains the canonical small benchmark and the Codex paper made pass@k important because repeated sampling materially improves success rates. MBPP adds basic Python programs with tests; APPS adds harder natural-language programming tasks; DS-1000 targets realistic data-science code; MultiPL-E broadens language coverage; LiveCodeBench reduces contamination by using newer competition problems; SWE-bench evaluates issue resolution on real repositories; and RepoBench evaluates repository-level retrieval and completion. citeturn23search0turn23search4turn6search0turn6search1turn7search0turn7search2turn7search3turn7search1turn6search7turn6search11turn25search0

A strong acceptance protocol looks like this. First, report **pass@1, pass@5, and pass@10** on HumanEval or equivalent, plus compile rate and syntax-error rate. Second, report repo-level metrics on tasks that reflect real engineering work: issue-to-patch resolution, repository completion, and retrieval hit rate. Third, run generated code through **CodeQL**, **Semgrep**, and language-specific static analyzers such as **Bandit** for Python. Fourth, perform a **blinded human evaluation** on internal tasks with a rubric that scores correctness, minimality of change, test quality, security hygiene, readability, and whether the model asked for missing context when appropriate. Fifth, pin every benchmark version and keep a strict contamination log. citeturn23search4turn24search0turn24search10turn24search2turn25search0turn6search7

The uploaded *Predictive Evaluation Challenge* is relevant here because it reinforces a deployment-oriented evaluation mindset: do not rely only on static retrospective benchmarks. Include a **predictive evaluation annex** in the handover package that estimates expected quality on newly arriving task slices, then uses active labeling to close the loop quickly when the model or workload drifts. For a transferred coding system, that means the receiving team should inherit not only benchmark scripts, but also a small label-budget playbook for fresh tasks after handover. fileciteturn0file0

Safety should be handled as a layered system, not as a single fine-tuning pass. The most important risks for a coding LLM are: **secure-code failures**, **prompt injection through retrieved repo content**, **training-data memorization and IP leakage**, **secret reproduction**, **license contamination**, and **malicious or risky code suggestions**. OWASP’s prompt-injection guidance and NIST’s GenAI profile are useful framing documents; Carlini et al. showed that training data extraction is possible; BigCode/StarCoder2 document concrete mitigations such as PII redaction, malicious-code removal, and opt-out handling; and CyberSecEval is specifically designed to measure secure-coding and cyber-abuse risks in code-capable models. citeturn8search8turn8search9turn8search3turn9search5turn27search1turn27search3

The practical mitigations are straightforward but must be explicit in the plan. Keep **license manifests and provenance IDs** for every training shard. Maintain a **secrets-and-PII scanning pipeline** before data ever reaches tokenization. Run **memorization tests** before shipping, including canary-string recovery and nearest-neighbor checks for suspicious long spans. Treat all retrieved repo content as **untrusted input**: isolate instructions from retrieved context, strip active markup where possible, and gate tool calls. For security, make **CodeQL/Semgrep/Bandit/CyberSecEval** part of release gates. For alignment, keep a small but carefully reviewed instruction set that teaches the assistant to ask for missing context, cite uncertainty, and avoid overconfident patches. citeturn31search12turn9search5turn24search0turn24search10turn24search2turn27search1turn8search8

Deployment should favor a **boring, observable serving path**. vLLM is strong when throughput and KV-cache efficiency matter because of paged attention and continuous batching; TensorRT-LLM is strong on NVIDIA-first stacks and exposes quantization and speculative-decoding features; TGI is useful in a Hugging Face-centered environment and already supports continuous batching, quantization, and sharded model serving. Inference engineering should separate **interactive low-latency routes** from **higher-reasoning routes**. A good pattern is a small quantized model or distilled student for inline completions, and the larger primary model with retrieval and tool sandboxing for patch creation, repo Q&A, or issue resolution. citeturn17search16turn17search0turn17search9turn17search2turn17search6turn16search7turn16search11turn20search2turn20search11

Quantization and distillation should be treated as first-class production workstreams, not last-minute optimizations. **AWQ** and **GPTQ** are sensible post-training quantization baselines; **QLoRA** is useful for low-cost adaptation; and distillation remains the cleanest path when you need a smaller always-on model that mirrors a stronger teacher’s behavior. Distillation is especially attractive for autocomplete because latency and cost dominate, while the larger model can remain the “expert” behind slower but harder coding workflows. citeturn16search2turn16search7turn16search11turn20search0

## Reproducibility, CI/CD, monitoring, and handover package

Reproducibility is a core part of the transfer itself. Every major asset should be versioned: **data snapshot**, **license manifest**, **tokenizer**, **training config**, **pretraining checkpoint**, **post-training checkpoint**, **eval harness**, **serving config**, and **deployment manifests**. Model Cards and Datasheets for Datasets remain the best compact templates for communicating what the model is, what data shaped it, what it can and cannot do, and what caveats the receiving team must inherit. For experiment lineage and data/model versioning, MLflow and DVC are pragmatic defaults; for environment reproducibility, Docker plus locked dependencies is usually sufficient, and Nix is the stronger option if the organization already supports it. citeturn21search6turn21search1turn22search1turn22search2turn22search7

Monitoring and observability should use a single telemetry model rather than disconnected logs. OpenTelemetry exists precisely to unify traces, metrics, and logs, which is important for a coding assistant because a single bad answer can involve prompt parsing, retrieval, model serving, tool execution, policy checks, and client rendering. At minimum, instrument **request traces, retrieval latency, model latency, time-to-first-token, tokens/sec, batch utilization, context length, static-analysis findings, test-pass rate, fallback rate, and user acceptance rate**. Re-run a scheduled benchmark suite on time-sliced holdouts so the receiving team can detect drift rather than infer it from ticket noise. citeturn21search2turn21search8turn21search11turn7search1

GitHub Actions is a reasonable CI/CD backbone for the transferred system if the organization already uses GitHub; it is designed for CI/CD workflows and is easy for a new team to understand. The point is not the brand of CI runner but that the handover package must include **automated gates** for dataset integrity, training-config linting, smoke fine-tunes, benchmark runs, security scans, model-card generation, registry publication, and canary deployment. citeturn22search0turn22search4turn22search20

```mermaid
flowchart TD
    A[Commit or data snapshot] --> B[CI validation]
    B --> C[Config lint and schema checks]
    C --> D[Data integrity and license manifest checks]
    D --> E[Smoke training or fine-tune]
    E --> F[Benchmark suite]
    F --> G[Security and static-analysis gates]
    G --> H[Model card and datasheet refresh]
    H --> I[Registry publish]
    I --> J[Canary deploy]
    J --> K[Telemetry and drift checks]
    K --> L{Pass gates?}
    L -- Yes --> M[Promote to production]
    L -- No --> N[Rollback and open incident]
```

The handover package should be explicit enough that the receiving team can reconstruct the full lifecycle without asking for tribal knowledge. The minimum set is shown below. The contents are recommended engineering practice supported by the cited reproducibility, reporting, and observability sources. citeturn21search6turn21search1turn22search1turn22search2turn21search2

| Artifact | What must be included | Acceptance check |
|---|---|---|
| Architecture decision record | Model family, retrieval design, tokenizer choice, context length, deployment topology, rejected alternatives | A new team member can explain why the system looks this way |
| Dataset manifest | Source list, snapshot IDs, licenses/terms, opt-out policy, dedup stats, filtering rules, benchmark-overlap exclusions | Legal and infra can reproduce the exact data snapshot |
| Tokenizer package | Tokenizer model, normalizer settings, vocab stats, language/file-type compression report | Training and inference use identical tokenizer artifacts |
| Training configs | YAML or equivalent for every stage, optimizer schedule, seeds, precision modes, FSDP/ZeRO settings, hardware assumptions | A dry-run starts without manual edits |
| Checkpoint lineage | Base checkpoint, CPT checkpoint, SFT/aligned checkpoints, conversion scripts, hashes | Any checkpoint can be traced to code and data provenance |
| Evaluation harness | Benchmark runners, sandbox containers, golden prompts, scoring scripts, regression thresholds | CI can reproduce the current scorecard |
| Serving bundle | vLLM/TensorRT-LLM/TGI configs, quantized weights, routing policy, prompt templates, retrieval config | Staging service can be recreated from repo only |
| Safety pack | Policy rules, prompt-injection tests, memorization tests, secure-code gates, incident runbooks | Security review can rerun all release gates |
| Observability pack | OTel schema, dashboards, alerts, SLOs, sample traces, drift rules | On-call can diagnose a bad request without original authors |
| Reproducible environment | Dockerfiles, lockfiles, Nix expressions if used, infrastructure-as-code, secrets templates | Clean environment setup succeeds from scratch |
| Operations runbook | Deployment, rollback, capacity planning, retraining triggers, cost dashboards | Receiving team can operate the service independently |
| Knowledge-transfer materials | System overview doc, recorded walkthroughs, FAQ, ownership map, support window | Handover does not depend on live Q&A from original authors |

A medium-scope transfer program can be phased as follows. The first milestone is governance and target definition. The second is a reproducible data pipeline with redaction, deduplication, and legal manifests. The third is a baseline model path, usually continued pretraining plus SFT. The fourth is a release-quality eval and security gate. The fifth is production deployment with monitoring. The sixth is the formal handover, shadow support, and exit criteria. citeturn22search0turn22search1turn22search2turn21search2

| Phase | Calendar span | Estimated effort | Milestone |
|---|---:|---:|---|
| Discovery and operating-target definition | 2 weeks | 4–6 person-weeks | Written product target, benchmark list, architecture ADR |
| Data governance and preprocessing pipeline | 3–5 weeks | 10–16 person-weeks | Frozen data snapshot, license manifest, tokenizer decision |
| Baseline model build | 4–6 weeks | 14–24 person-weeks | CPT checkpoint, initial SFT checkpoint, first dashboards |
| Evaluation and safety hardening | 3–4 weeks | 10–14 person-weeks | Stable benchmark suite, static-analysis and CyberSecEval gates |
| Deployment and observability | 3–4 weeks | 10–14 person-weeks | Staging and canary deployment with SLOs and rollback |
| Handover and shadow support | 2 weeks | 6–8 person-weeks | Receiving team runs training, eval, and deploy unaided |

```mermaid
gantt
    title Suggested transfer timeline
    dateFormat  YYYY-MM-DD
    section Planning
    Scope, architecture, acceptance criteria :a1, 2026-05-19, 14d
    section Data
    Governance, manifests, preprocessing     :a2, after a1, 28d
    Tokenizer freeze                         :a3, after a2, 7d
    section Model
    Continued pretraining baseline           :a4, after a3, 28d
    Instruction and safety tuning            :a5, after a4, 14d
    section Validation
    Benchmarks and security gates            :a6, after a5, 21d
    section Deployment
    Canary, telemetry, rollback drills       :a7, after a6, 21d
    section Transfer
    Docs, walkthroughs, shadow support       :a8, after a7, 14d
```

## Open questions and limitations

This report intentionally uses **explicit GPU-hour assumptions** instead of current exact cloud rate cards, because official provider pricing often depends on region, commitment, reservations, or calculators rather than static public tables. The hardware mappings to AWS P5, GCP A3, and Azure ND H100 v5 are official, but the dollar amounts in the compute table are still engineering estimates, not procurement quotes. citeturn35view0turn35view1turn35view2

The largest unresolved design choice is whether the organization needs **a legally pristine scratch-trained model** or **a governed continued-pretraining path**. If release rights, differentiated tokenizer behavior, or tight domain specialization matter enough, scratch pretraining may be justified. If the main objective is a strong, supportable internal coding assistant that another team can inherit quickly, continued pretraining plus retrieval remains the highest-confidence recommendation from the currently available evidence. citeturn15search0turn19search10turn33search4turn25search11

A final practical limitation is that public benchmarks still under-represent some internal enterprise tasks such as multi-step migration work, proprietary framework usage, or repository-local conventions. That is why the handover package should include **internal golden tasks, time-sliced predictive evaluation, and a small active-labeling workflow**, rather than relying only on public leaderboard artifacts. citeturn6search11turn7search1turn25search0fileciteturn0file0