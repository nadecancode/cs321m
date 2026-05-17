# 03 — Data, Licensing, Preprocessing & Tokenization

**Source:** `INSTRUCTIONS.md` § Data, licensing, preprocessing, and tokenization.
**Binding constraints:** [C-1, C-2, C-3](./decision-log.md).

## 1. The dataset portfolio

Not "all public code." A **governed mixture** of code, tests, build/config files,
documentation, and issue/PR discussions, with repository-level provenance and
explicit license handling.

| Candidate | Contains | Size | License / terms posture | Why attractive | Main cautions |
|---|---|---|---|---|---|
| **The Stack v2** | Repo-level snapshots from Software Heritage, 600+ langs | 67.5 TB full; 32.1 TB dedup; ~900B-token training subset | Heterogeneous original licenses w/ provenance; access agreement; opt-out updates | Best large-scale governed start; provenance + opt-out are first-class | Must honor original licenses, keep opt-out current; bulk access controlled |
| **The Stack GitHub Issues** | GitHub issues + PR discussions | 54 GB; 30.9M files | BigCode governance; user content/usernames need privacy review | Strong NL→code supervision for bug-fix, review, repo Q&A | Noisy; prompt-injection + PII surface; not a code substitute |
| **Project CodeNet** | Problem statements, accepted/failed submissions, metadata, tests, 50+ langs | ~14M samples over ~4,000 problems | Open-data posture historically via IBM DAX; **re-verify current terms before release** | Excellent for executable problem/solution tuning + eval; rich metadata | Competition-style data may overfit benchmark behavior; underrepresents production code |
| **GitHub Jupyter text-code pairs** | Markdown/code notebook pairs | 451,662 examples | "other" on dataset card; inherited-source review required | Useful for doc-to-code and explanation tasks | Notebook style biased toward data-science workflows |
| **Stack Overflow public content** | Q&A, snippets, explanations | Large recurring public dump | CC BY-SA 4.0 — attribution + share-alike | Strong for API usage, error diagnosis, NL coding help | Share-alike/attribution makes it risky in releasable weights without legal review |

## 2. The licensing rule — separate pools, not one mixed pool

This is the single most important licensing recommendation:

| Pool | Contents | Use |
|---|---|---|
| **Permissive / open-data (allowlisted)** | Permissively licensed + open-data sources | Weights you may eventually release or broadly redistribute |
| **Copyleft / attribution-heavy** | e.g., CC BY-SA | Only when legal has approved the resulting obligations |
| **Internal proprietary** | Org's own code | Governed partition, access controls, explicit retention policy |

Original licenses still matter even with provenance; the latest usable dataset
versions must incorporate removal/opt-out requests.

## 3. Preprocessing pipeline (treat as a product)

Mandatory order — do not reorder:

```
snapshot
  → path- and repo-aware parsing
  → language ID confirmation
  → secret scanning
  → PII redaction
  → near-deduplication
  → low-quality filtering
  → malware / risky-code filtering
  → benchmark-overlap removal
  → structured packing
```

Near-deduplication matters because duplicate code inflates downstream metrics
(explicitly discussed in Project CodeNet); The Stack work reports dedup improves
model quality. StarCoder2 documents PII redaction, malicious-code removal, and
developer opt-out handling as concrete precedents.

## 4. Tokenizer strategy

- Driven by **token efficiency on target languages**, not habit.
- **SentencePiece / BPE** remain the practical default (Code Llama's tokenizer is
  BPE based on SentencePiece).
- Evaluate on: whitespace sensitivity, operators, long identifiers, build files,
  markup, mixed natural language.
- For a fresh model or major CPT program, **train the tokenizer on the actual
  governed mixture** (code + tests + docs + issues), not a generic inherited one.
- Concrete start: a **SentencePiece BPE or unigram tokenizer**, then benchmark
  candidate vocabularies on representative target-ecosystem corpora.
  - Multilingual enterprise code → favor robustness to symbols/whitespace.
  - One or two languages + rich NL prompts → measure whether a mixed NL+code
    tokenizer materially reduces sequence length.
- **Deliver to the receiving team:** tokenizer artifacts **plus** a short
  evaluation pack with per-language / per-file-type compression statistics.

This is engineering inference grounded in the tokenizer literature — not a claim
that one vocabulary size is universally superior.
