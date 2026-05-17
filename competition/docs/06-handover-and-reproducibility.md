# 06 — Reproducibility, CI/CD, Monitoring & Handover

**Source:** `INSTRUCTIONS.md` § Reproducibility, CI/CD, monitoring, and handover
package. **Binding constraint:** [C-7](./decision-log.md).

## 1. Reproducibility is part of the transfer

Every major asset must be versioned: **data snapshot, license manifest,
tokenizer, training config, pretraining checkpoint, post-training checkpoint,
eval harness, serving config, deployment manifests**.

- **Communication templates:** Model Cards + Datasheets for Datasets.
- **Lineage / versioning:** MLflow + DVC (pragmatic defaults).
- **Environment:** Docker + locked dependencies usually sufficient; Nix is
  stronger if the org already supports it.

## 2. Monitoring & observability — one telemetry model

Use **OpenTelemetry** (unified traces, metrics, logs) — a single bad answer can
span prompt parsing, retrieval, serving, tool execution, policy checks, and
client rendering.

**Instrument at minimum:** request traces, retrieval latency, model latency,
time-to-first-token, tokens/sec, batch utilization, context length,
static-analysis findings, test-pass rate, fallback rate, user acceptance rate.

Re-run a **scheduled benchmark suite on time-sliced holdouts** so the receiving
team detects drift rather than inferring it from ticket noise.

## 3. CI/CD gates

GitHub Actions is a reasonable backbone if the org already uses GitHub. The point
is not the runner brand but that the handover package includes **automated
gates** for: dataset integrity, training-config linting, smoke fine-tunes,
benchmark runs, security scans, model-card generation, registry publication,
canary deployment.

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

## 4. The handover package (minimum set)

| Artifact | Must include | Acceptance check |
|---|---|---|
| Architecture decision record | Model family, retrieval design, tokenizer choice, context length, deployment topology, rejected alternatives | New member can explain why the system looks this way |
| Dataset manifest | Source list, snapshot IDs, licenses/terms, opt-out policy, dedup stats, filtering rules, benchmark-overlap exclusions | Legal + infra can reproduce the exact snapshot |
| Tokenizer package | Tokenizer model, normalizer settings, vocab stats, language/file-type compression report | Training + inference use identical tokenizer artifacts |
| Training configs | YAML per stage, optimizer schedule, seeds, precision, FSDP/ZeRO settings, hardware assumptions | A dry-run starts without manual edits |
| Checkpoint lineage | Base, CPT, SFT/aligned checkpoints, conversion scripts, hashes | Any checkpoint traceable to code + data provenance |
| Evaluation harness | Benchmark runners, sandbox containers, golden prompts, scoring scripts, regression thresholds | CI reproduces the current scorecard |
| Serving bundle | vLLM/TensorRT-LLM/TGI configs, quantized weights, routing policy, prompt templates, retrieval config | Staging service recreated from repo only |
| Safety pack | Policy rules, prompt-injection tests, memorization tests, secure-code gates, incident runbooks | Security review can rerun all release gates |
| Observability pack | OTel schema, dashboards, alerts, SLOs, sample traces, drift rules | On-call can diagnose a bad request without original authors |
| Reproducible environment | Dockerfiles, lockfiles, Nix expressions if used, IaC, secrets templates | Clean-environment setup succeeds from scratch |
| Operations runbook | Deployment, rollback, capacity planning, retraining triggers, cost dashboards | Receiving team operates the service independently |
| Knowledge-transfer materials | System overview, recorded walkthroughs, FAQ, ownership map, support window | Handover does not depend on live Q&A from original authors |

## 5. Phased transfer program

| Phase | Calendar span | Estimated effort | Milestone |
|---|---:|---:|---|
| Discovery & operating-target definition | 2 weeks | 4–6 person-weeks | Written product target, benchmark list, architecture ADR |
| Data governance & preprocessing pipeline | 3–5 weeks | 10–16 person-weeks | Frozen data snapshot, license manifest, tokenizer decision |
| Baseline model build | 4–6 weeks | 14–24 person-weeks | CPT checkpoint, initial SFT checkpoint, first dashboards |
| Evaluation & safety hardening | 3–4 weeks | 10–14 person-weeks | Stable benchmark suite, static-analysis + CyberSecEval gates |
| Deployment & observability | 3–4 weeks | 10–14 person-weeks | Staging + canary deployment with SLOs and rollback |
| Handover & shadow support | 2 weeks | 6–8 person-weeks | Receiving team runs training, eval, deploy unaided |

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
