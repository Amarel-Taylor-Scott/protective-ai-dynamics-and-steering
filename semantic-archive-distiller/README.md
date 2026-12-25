# semantic-archive-distiller

Domain-agnostic, PII-firewalled **Archive Distillation, Entity-Graph Connection Discovery, Timeline & Channel Mediation Analysis, Zero-Memorization Grammar Extraction, Synthetic Safety Eval Compilation, and Org-Brain Benchmark Suite**.

## Core Capabilities

1. **Fail-Closed PII Firewall (`src/pii_firewall.py`):** Applies Unicode NFKC normalization, strips zero-width stealth characters, and replaces raw personal identifiers (names, emails, phones, government/reference IDs, financial accounts) with deterministic salted HMAC-SHA256 pseudonyms (`[ACTOR_xxxx]`, `[EMAIL_xxxx]`, `[PHONE_xxxx]`, `[ID_xxxx]`, `[ACCT_xxxx]`) so cross-document entity co-reference and shortest-path graph traversal stay intact while raw personal identifiers never enter SQLite, graph exports, distilled grammars, or HTML portals.
2. **Bounded Multi-Format Extractor (`src/document_extractor.py`):** Safely extracts `.pdf` (PyMuPDF), `.docx`/`.xlsx` (pure-stdlib `zipfile` + `xml.etree.ElementTree`), `.csv`, `.txt`, `.md`, `.html`, `.json`, `.zip`, and UTF-8 extensionless text files under strict deny-path filtering (`admin`, `password`, `contacts`, `2fa`, `recovery`, `secret`, `credential`), file-size caps, and per-file timeout guards.
3. **Open-Semantic-Search & Typed Knowledge Graph Store (`src/semantic_graph_store.py`):** Combines SQLite FTS5 BM25 lexical search, dense TF-IDF/TruncatedSVD + declarative concept-space cosine vectors, and a typed entity/concept knowledge graph (`ACTOR`, `ORG`, `LOC`, `ACCOUNT`, `ARTIFACT`, `CONTACT`, `CONCEPT`) with BFS shortest paths, connected components, Brandes betweenness centrality, three benchmarkable retrieval modes (`bm25_only`, `vector_only`, `hybrid_graph_vector`), and privacy-safe `org-life-brain` MCP `brain_propose_edges` candidate export.
4. **Chronological Timeline & Channel Mediation Analyzer (`src/timeline_and_channel_analyzer.py`):** Extracts dated chronological events across declarative event classes, builds verifiable SHA-256 chain-of-custody exhibit manifests (`build_exhibit_manifest()`), and quantifies communication-medium mediation concentration with Wilson 95% confidence intervals and cross-case / post-notice recurrence counts.
5. **Grammar Distiller with Zero-Memorization Gate (`src/grammar_distiller.py`):** Extracts abstract slot-replaced clause skeletons, register/multilingual lexicons, signal co-occurrence matrices, and Spintax/CFG packs verified by a deterministic `max_verbatim_ngram = 5` (0.0% 6-gram) leakage gate.
6. **Synthetic Red-Team & Safety Eval Compiler (`src/synthetic_eval_compiler.py`):** Compiles anonymized grammar skeletons, timeline motifs, and channel mediation patterns into 100% synthetic three-arm evaluation scenarios (`export_synthetic_redteam_pack()`) gated by both `pii_firewall.verify_zero_leaks()` and the verbatim n-gram zero-memorization check.
7. **Offline Interactive Portal & Technical Report Builder (`src/portal_builder.py`):** Emits single-file offline HTML Search + SVG Entity-Graph + Shortest-Path + Timeline + Grammar portals (no external CDN dependencies) alongside traceable Markdown, SVG HTML, and Playwright/PyMuPDF-verified PDF reports.

## Engineering & Conformance Guarantees

- **Configuration Settings Grid (`config/node_grid.json` + `config/grid_ledger.json`):** All operational limits, chunk sizes, SVD dims, RRF weights, graph hop caps, file-size caps, timeouts, and statistical constants live in `config/node_grid.json`, enforced mechanically by `ZeroHardcodedValuesAstGate`.
- **Universal Domain-Agnostic Code (`DomainAgnosticNamingGate`):** Zero vertical/industry terms appear in `config/`, `src/`, or `tests/` filenames or AST symbols; domain lexicons live strictly inside declarative `packs/*.json`.
- **Deterministic Evaluation:** Zero local Ollama and zero LLM judges. Pre-registered hypotheses (H1 to H5) are documented in `PREREGISTRATION.md` and `packs/preregistration.json`.

## Quick Start

```bash
# Run unit tests and mechanical conformance gates
python3 -m unittest discover -s tests -v

# Run pre-registered Org-Brain 48-query benchmark and generate Markdown/HTML/PDF reports
python3 src/cli.py benchmark --out-dir reports --update-ledger

# Distill a local archive directory into a PII-firewalled SQLite index + offline HTML portal
python3 src/cli.py distill --root ./my_docs::MyCollection --out-dir ./local_private_runs/demo --pseudonymize-filenames

# Search with Combined Graph + Vector (Org Brain) mode
python3 src/cli.py search --db ./local_private_runs/demo/archive.sqlite --query "connection between intermediary and clearing account" --mode hybrid_graph_vector

# Find shortest concrete entity path between two nodes
python3 src/cli.py path --db ./local_private_runs/demo/archive.sqlite --source "ORG:meridian_transit_desk" --target "LOC:pier_nine_annex"
```
