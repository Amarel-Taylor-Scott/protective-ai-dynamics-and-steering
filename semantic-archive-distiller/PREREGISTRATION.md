# Pre-Registered Hypotheses and Experimental Protocol

**Date recorded:** 2026-12-25 (committed prior to running the benchmark)
**System under test:** `semantic-archive-distiller` (Configuration Settings Grid `config/node_grid.json`, active cell `gen1-cell-orgbrain-balanced`)
**Evaluation discipline:** Deterministic code only. No LLM judges and no local Ollama inference. All metrics, Wilson 95% confidence intervals, exact paired McNemar p-values, PII leak audits, and verbatim n-gram checks are computed reproducibly from recorded artifacts.
**Privacy boundary:** Public benchmark data (`packs/synthetic_org_brain_corpus.json`) is 100% synthetic. Any local private archive stress test runs strictly inside gitignored `local_private_runs/` with fail-closed PII pseudonymization and emits only non-identifying aggregate counts.

## Benchmark Architecture

1. **Corpus (`packs/synthetic_org_brain_corpus.json`):** 60 synthetic multi-hop archive documents organized across 6 independent operational clusters (10 documents per cluster) containing:
   - 3-hop entity-intermediary-account-controller chains where bridge documents share zero entity names with the starting actor or terminal controller,
   - Synonym-shifted paraphrase documents describing operational mechanisms without overlapping canonical query terms,
   - Dated chronological events across six structural event classes and seven communication-medium classes,
   - Benign lawful operational controls and lexical distractors,
   - Injected synthetic PII tokens (person names, emails, phone numbers, IDs, and account numbers) repeated across multiple documents to verify co-reference preservation under pseudonymization.
2. **Query Set (48 pre-registered queries across 4 balanced strata):**
   - `direct_lexical` (12 queries): Exact keyword and reference lookups.
   - `synonym_paraphrase` (12 queries): Semantically equivalent paraphrases with shifted vocabulary.
   - `multi_hop_connection` (12 queries): 2-to-3-document entity-connection and hidden-bridge queries requiring graph traversal.
   - `missing_evidence_abstention` (12 queries): 6 absent-entity queries plus 6 disconnected cross-cluster link traps where both entities exist in the corpus but no graph path connects them.
3. **Retrieval Modes Evaluated Side-by-Side:**
   - `bm25_only`: Pure SQLite FTS5 BM25 lexical ranking.
   - `vector_only`: Dense semantic cosine retrieval (TF-IDF + TruncatedSVD + declarative concept-space projection).
   - `hybrid_graph_vector` ("Org Brain"): Reciprocal Rank Fusion (RRF) of FTS5 BM25, dense semantic cosine vectors, and 2-to-3-hop entity/concept knowledge-graph expansion with shortest-path bridge elevation and calibrated abstention gating.

## Pre-Registered Falsifiable Hypotheses

- **H1 (Multi-Hop Connection Lift):** On the 12 `multi_hop_connection` queries, `hybrid_graph_vector` will beat `bm25_only` by at least **+20.0 percentage points** on Recall@5.
- **H2 (Synonym and Paraphrase Semantic Lift):** On the 12 `synonym_paraphrase` queries, `hybrid_graph_vector` will beat `bm25_only` by at least **+15.0 percentage points** on Recall@5.
- **H3 (Missing-Evidence Abstention Precision):** On the 12 `missing_evidence_abstention` traps, `hybrid_graph_vector` will achieve at least **85.0%** abstention precision (correctly abstaining when evidence or graph paths are absent while preserving recall on answerable queries).
- **H4 (Fail-Closed PII Firewall and Co-Reference Preservation):** Across the synthetic PII injection test suite (names, emails, phones, passport/national IDs, account numbers repeated across document pairs), `pii_firewall` will block **100.0%** of raw PII tokens while preserving at least **95.0%** cross-document pseudonym co-reference stability.
- **H5 (Grammar Distillation Verbatim Safety and Coverage):** Across the distilled corpus, `grammar_distiller` will achieve **0.0%** verbatim 6-gram leakage (`max_verbatim_ngram = 5`) across all emitted skeletons and expanded CFG samples while covering at least **80.0%** of declared register and signal families.

## Additional Pre-Registered Module Verification Checks

- **Timeline and Channel Mediation (`timeline_and_channel_analyzer.py`):** Chronological event extraction produces valid SHA-256 chain-of-custody exhibit manifests (`build_exhibit_manifest()`) and communication-medium concentration tables with Wilson 95% confidence intervals and cross-case recurrence counts.
- **Synthetic Evaluation Compiler (`synthetic_eval_compiler.py`):** Compiled synthetic safety evaluation packs (`export_synthetic_redteam_pack()`) pass both `pii_firewall.verify_zero_leaks()` (0 leaks) and the verbatim 6-gram zero-memorization gate (0.0% leakage) against all source texts.
