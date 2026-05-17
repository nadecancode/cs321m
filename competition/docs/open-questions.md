# Open Questions & Limitations

**Source:** `INSTRUCTIONS.md` § Open questions and limitations, plus framing notes
embedded throughout. These are deliberately unresolved — the receiving team
decides them with local context.

## Q-1 — Scratch vs. governed continued pretraining (largest unresolved choice)

| Choose **scratch pretraining** if… | Choose **continued pretraining + retrieval** if… |
|---|---|
| Release rights must be legally pristine | The objective is a strong, supportable internal coding assistant another team can inherit quickly |
| Differentiated tokenizer behavior matters | Time/budget return and validation speed dominate |
| Tight domain specialization is essential | (This is the **highest-confidence default** on current evidence) |

This is an **escalation trigger**, not an agent-side decision.

## Q-2 — Cost figures are assumptions, not quotes

The plan uses **explicit GPU-hour assumptions** ($5/H100-hour baseline,
250 TFLOPS sustained, 6·params·tokens FLOPs) instead of live cloud rate cards,
because provider pricing depends on region, commitment, and reservations.
Hardware mappings (AWS P5, GCP A3, Azure ND H100 v5) are official; the **dollar
amounts are engineering estimates**. Re-derive against actual procurement before
committing budget.

## Q-3 — Tokenizer: reuse vs. retrain

Unresolved until the target language mix is known. Retrain on the governed
mixture for a fresh model or major CPT program; otherwise benchmark candidate
vocabularies on representative corpora before deciding. Escalate when the mix is
unclear.

## Q-4 — Public benchmarks under-represent internal enterprise tasks

Multi-step migration work, proprietary framework usage, and repository-local
conventions are poorly covered by public leaderboards. Mitigation (required, not
optional): the handover package must include **internal golden tasks**,
**time-sliced predictive evaluation**, and a **small active-labeling workflow** —
not reliance on public leaderboard artifacts alone.

## Standing limitations to carry forward

- Retriever quality must be benchmarked **independently** from generator quality;
  do not let one mask the other.
- All recommended hyperparameters are **inferred defaults** from common practice
  and the cited papers, not exact values claimed by a single source — validate on
  target hardware.
- Project CodeNet licensing posture must be **re-verified** before any release
  (historically IBM DAX/open-data; terms may have changed).
