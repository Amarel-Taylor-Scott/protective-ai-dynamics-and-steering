# Semantic Archive Distiller: Combined Graph + Vector Org-Brain Benchmark Report

**Generated (UTC):** 2026-12-25T22:45:49Z  
**Configuration Grid:** `semantic-archive-distiller.node-grid.v1` (active cell `gen1-cell-orgbrain-balanced`)  
**Evaluation Discipline:** Deterministic code only. No LLM judges and no local Ollama inference. All metrics, Wilson 95% confidence intervals, exact paired McNemar p-values, PII leak audits, and verbatim 6-gram gates are computed directly from reproducible runs.

## Executive Summary

Across a 100% synthetic 60-document multi-hop archive (60 chunks, 113 typed graph nodes, 380 edges) evaluated on 48 pre-registered queries, the Combined Graph + Vector retrieval mode (`hybrid_graph_vector`) achieved 97.9% overall query success (95% CI 89.1% to 99.6%), compared with 43.8% for `bm25_only` (exact paired McNemar p = 0.0000) and 45.8% for `vector_only` (exact paired McNemar p = 0.0000). All 5 of 5 pre-registered falsifiable hypotheses (H1 to H5) were confirmed.

## 1. Retrieval Benchmark Comparison (48 Pre-Registered Queries)

| Retrieval Mode | Overall Success (%) | Direct Lexical R@5 (%) | Synonym Paraphrase R@5 (%) | Multi-Hop Bridge R@5 (%) | Bridge Accuracy (%) | Abstention Precision (%) | Abstention Recall (%) | Answerable MRR | Latency p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 Only | 43.8 (30.7-57.7) | 100.0 | 75.0 | 25.0 | 0.0 | 0.0 | 0.0 | 0.6722 | 2.74 / 3.81 |
| Vector Only | 45.8 (32.6-59.7) | 100.0 | 83.3 | 25.0 | 0.0 | 0.0 | 0.0 | 0.7454 | 3.11 / 3.86 |
| Org Brain (Graph + Vector) | 97.9 (89.1-99.6) | 100.0 | 91.7 | 100.0 | 100.0 | 100.0 | 100.0 | 0.7755 | 3.03 / 4.81 |

## 2. Paired McNemar Exact Significance Tests

| Comparison | Slice | Hybrid Only Wins | Baseline Only Wins | Exact Two-Sided p-value |
|---|---|---:|---:|---:|
| Org Brain vs BM25 Only | `overall` | 27 | 1 | 0.0000 |
| Org Brain vs BM25 Only | `direct_lexical` | 0 | 0 | 1.0000 |
| Org Brain vs BM25 Only | `synonym_paraphrase` | 3 | 1 | 0.6250 |
| Org Brain vs BM25 Only | `multi_hop_connection` | 12 | 0 | 0.0005 |
| Org Brain vs BM25 Only | `missing_evidence_abstention` | 12 | 0 | 0.0005 |
| Org Brain vs Vector Only | `overall` | 25 | 0 | 0.0000 |
| Org Brain vs Vector Only | `direct_lexical` | 0 | 0 | 1.0000 |
| Org Brain vs Vector Only | `synonym_paraphrase` | 1 | 0 | 1.0000 |
| Org Brain vs Vector Only | `multi_hop_connection` | 12 | 0 | 0.0005 |
| Org Brain vs Vector Only | `missing_evidence_abstention` | 12 | 0 | 0.0005 |

## 3. Pre-Registered Hypotheses (H1 to H5) Verdicts

| ID | Verdict | Hypothesis Statement | Observed Evidence |
|---|---|---|---|
| H1 | **CONFIRMED** | hybrid_graph_vector beats bm25_only by at least +20.0 pp on multi_hop_connection Recall@5. | `hybrid_multi_hop_recall_pct=100.0, bm25_multi_hop_recall_pct=25.0, delta_pp=75.0, mcnemar_p=0.0005` |
| H2 | **CONFIRMED** | hybrid_graph_vector beats bm25_only by at least +15.0 pp on synonym_paraphrase Recall@5. | `hybrid_synonym_recall_pct=91.7, bm25_synonym_recall_pct=75.0, delta_pp=16.7, mcnemar_p=0.625` |
| H3 | **CONFIRMED** | hybrid_graph_vector achieves at least 85.0% abstention precision on missing_evidence_abstention traps. | `abstention_precision_pct=100.0, abstention_recall_pct=100.0, false_abstentions=0` |
| H4 | **CONFIRMED** | PII firewall blocks 100.0% of injected synthetic PII while preserving at least 95.0% cross-document pseudonym co-reference. | `pii_block_rate_pct=100.0, coref_preservation_pct=100.0, pairs_tested=6` |
| H5 | **CONFIRMED** | Grammar distiller achieves 0.0% verbatim 6-gram leakage while covering at least 80.0% of declared register and signal families. | `verbatim_6gram_leakage_pct=0.0, family_coverage_pct=100.0, skeletons_extracted=89` |

## 4. PII Firewall, Grammar Zero-Memorization, Timeline, and Synthetic Eval Gates

- **PII Firewall (H4):** Blocked **100.0%** (30/30) of injected synthetic PII tokens while preserving **100.0%** (30/30) cross-document salted HMAC-SHA256 pseudonym co-reference across 6 document pairs.
- **Grammar Distillation (H5):** Extracted **89** anonymized clause skeletons covering **100.0%** of declared register and signal families with **0.0%** verbatim 6-gram leakage (0/149 outputs checked).
- **Timeline & Channel Mediation:** Extracted **32** chronological dated exhibits spanning `2024-03-15` to `2024-12-08` (manifest SHA-256 prefix `2ede4e720d07bf54`, PII leak count `0`).
- **Synthetic Red-Team Compiler:** Compiled **48** 100% synthetic three-arm safety evaluation scenarios covering 1 chronological motifs and 7 communication channels (`pii_leak_audit.passed=True`, verbatim 6-gram leakage `0.0%`, JSONL SHA-256 prefix `1ba7a103d0af661f`).

### Communication-Medium Mediation Summary (Synthetic Benchmark Corpus)

| Channel Class | Docs Matched | Prevalence (%) | Wilson 95% CI (%) | Cross-Collection Recurrence | Post-Notice Recurrence Docs |
|---|---:|---:|---|---:|---:|
| `encrypted_messaging_app` | 25 | 41.7 | [30.1, 54.3] | 6 | 0 |
| `email_correspondence` | 24 | 40.0 | [28.6, 52.6] | 6 | 0 |
| `digital_payment_rail` | 19 | 31.7 | [21.3, 44.2] | 6 | 0 |
| `in_person_office` | 14 | 23.3 | [14.4, 35.4] | 6 | 0 |
| `social_feed_platform` | 12 | 20.0 | [11.8, 31.8] | 4 | 4 |
| `classified_listing_portal` | 6 | 10.0 | [4.7, 20.1] | 2 | 2 |
| `direct_telephony_sms` | 6 | 10.0 | [4.7, 20.1] | 6 | 0 |
