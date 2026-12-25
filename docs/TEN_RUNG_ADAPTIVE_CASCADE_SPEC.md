# 10-Rung Adaptive Cascade, 18-Edge Bi-Temporal Ontology, and 8 Self-Adapting Mechanisms

This specification defines the executable `NodeGrid`-governed routing, graph-safety, and continual-distillation architecture implemented in [`cascade_ontology/`](../cascade_ontology/).

## 1. Eighteen Typed Bi-Temporal Knowledge Graph Edges

Co-occurrence edges alone conflate innocent bystanders with perpetrators and blur notices delivered before versus after repeat misconduct. The ontology separates **18 explicit edge families**:

1. **Identity and Alias Resolution:** `SAME_ENTITY_EXACT`, `SAME_ENTITY_FUZZY_ALIAS`, `SUCCESSOR_OR_PHOENIX_OF`, `DISTINCT_NOT_SAME` (negative anti-merge guard blocking future re-merges).
2. **Bi-Temporal and Mens-Rea Timelines:** `SUPERSEDES` (`valid_from` / `valid_to`), `PRECEDES_TIMELINE`, `NOTICED_BEFORE`, `RECURRED_AFTER_NOTICE`, `KNOWLEDGE_STATE_ON_DATE`.
3. **Financial, Leverage, and Channel Control:** `FUNDS_FLOW_TO`, `GUARANTOR_OR_LEVERAGE_OVER`, `CONTROLS_ARTIFACT_OR_CHANNEL`, `MEDIATED_BY_CHANNEL`.
4. **Epistemic, Contradiction, and Distillation Provenance:** `SUPPORTS_CLAIM`, `CONTRADICTS_CLAIM`, `CORROBORATED_INDEPENDENTLY_BY`, `MISSING_HINGE_FOR`, `DERIVED_FROM_DISTILLATION`.

## 2. Ten Adaptive Compute and Verification Rungs (`R0` through `R9`)

| Rung | Layer | Tier | Typical Role |
| :--- | :--- | :--- | :--- |
| **R0** | `R0_REFLEX_HASH_CACHE` | Client Edge (`$0`) | Exact SHA-256/SimHash dedup, exact ID cache hit, PII firewall, indirect-injection quarantine. |
| **R1** | `R1_LOCAL_DETERMINISTIC_EDGE` | Client Edge (`$0`) | Text standardizer, bidirectional synonym rings, zero-GPU proper-noun/org FST, exact `Decimal` math/dates, local FTS5. |
| **R2** | `R2_BI_TEMPORAL_GRAPH_VECTOR_PPR` | Combined Graph + Vector Sync | Synonym BM25 + delta embeddings + Personalized PageRank (PPR) + bi-temporal validity filter + hub degree cap. |
| **R3** | `R3_MICRO_NANO_ENSEMBLE_GATE` | Edge or Light Cloud | Heterogeneous micro/nano ensemble estimating 6-axis user state, epistemic uncertainty (`sigma_t`), and injection risk. |
| **R4** | `R4_ASK_FIRST_OR_ABSTAIN_GATE` | Control Gate | Fires when `MISSING_HINGE_FOR` or `sigma_t` exceeds ceiling: asks one gentle check-in or abstains cleanly without wasting cloud tokens. |
| **R5** | `R5_SPECIALIST_CLOUD_EXTRACTOR` | Fast Cloud | Compact specialist extraction/reranking on a lean ~1K-token PPR window for messy OCR or code-switching. |
| **R6** | `R6_TOOL_CALLING_AGENT_INVESTIGATOR` | Agentic Cloud | Multi-turn agent calling deterministic math, bi-temporal date, and shortest-path graph verifiers. |
| **R7** | `R7_DEEP_THINKING_QUORUM_VERIFIER` | Quorum Cloud | Cross-model (`Maker != Checker`) verification triggered on `CONTRADICTS_CLAIM` or highest-stakes anomalies (auto-throttled under budget cap). |
| **R8** | `R8_HUMAN_SEALED_WORKBENCH_ESCALATION` | Human in Loop | Sealed local Investigator Workbench escalation for court-grade exhibits, low-confidence OCR, or reversible PII unsealing. |
| **R9** | `R9_OFFLINE_DISTILLATION_AND_PRUNING` | Continual Loop | Shadow-canary gated distillation compiling verified R5-R8 synonyms, aliases, and edges back down into R0/R1/R2 while pruning stale edges. |

## 3. Eight Built-In Self-Adapting Mechanisms

1. **Epistemic Uncertainty & Disagreement Routing (`sigma_t`)**
2. **Episode-Level Somatic Overload Hysteresis Latch** (fixes Turn 2-4 cognitive-budget decay observed in `TR 2026-21`)
3. **Degree-Guarded Hub Protection (`TR 2026-03/09`) + `DISTINCT_NOT_SAME` Anti-Merge Guards**
4. **Bi-Temporal Supersession (`valid_from`/`valid_to`) + Provenance-Backed `RECURRED_AFTER_NOTICE` Detection**
5. **Per-Tenant Monthly Budget Governor (`monthly_budget_cap_cents`)** keeping Teleion Org Brain well inside `$49/month` unit economics
6. **Indirect Prompt-Injection Quarantine (`injection_quarantine_threshold`)** before untrusted documents can poison the graph
7. **Deterministic Post-Formatter & Citation-Grounding Verification**
8. **Fail-Closed Rung-9 Canary Promotion Gate** rejecting any distilled rule that raises lawful-control false alarms or lacks independent corroboration.
