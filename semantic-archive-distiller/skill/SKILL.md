---
name: semantic-archive-distiller
description: Domain-agnostic, PII-firewalled semantic archive distillation, SQLite FTS5 + SVD + entity-graph search, chronological timeline and channel mediation analysis, zero-memorization grammar extraction, synthetic safety eval compilation, and offline interactive HTML portal generation.
---

# semantic-archive-distiller Skill

Use `semantic-archive-distiller` to transform sprawling multi-format local document archives into a PII-firewalled SQLite FTS5 + dense semantic vector + typed knowledge graph store ("Org Brain"), extract chain-of-custody timelines and communication-medium mediation statistics, distill privacy-safe clause skeletons and synthetic safety evaluation scenarios, and publish offline interactive search and graph portals.

All operational bounds (chunk size, top-k, SVD dims, RRF weights, hop caps, file-size caps, per-file timeout, verbatim n-gram ceiling) are governed declaratively by `config/node_grid.json` and `packs/signal_taxonomy.json`. No local Ollama inference and no LLM judges are used.

## Privacy & Guardrail Rules (Always Enforce)

1. **Strict local isolation for private archives:** Direct all real/private archive runs to a gitignored folder such as `local_private_runs/` and pass `--pseudonymize-filenames` so personal names in file paths never leak into SQLite, manifests, or HTML portals.
2. **Deny-list & bounded extraction:** Never override deny-path filtering (`admin`, `password`, `contacts`, `2fa`, `recovery`, `secret`, `credential`, `login`) or disable the file-size (`4 MB`) and per-file timeout (`8 s`) guards on FUSE/NTFS drives.
3. **Fail-closed verification:** Always verify `pii_leak_audit.passed == true` and `zero_memorization_gate.gate_passed == true` (0.0% verbatim 6-gram leakage) before sharing any distilled grammar, candidate edges, or synthetic evaluation pack.

## End-to-End Workflows

### Workflow 1: Bounded PII-Firewalled Archive Distillation & Offline Portal
Turn local `.pdf`, `.docx`, `.xlsx`, `.csv`, `.txt`, `.md`, `.html`, `.json`, and `.zip` folders into an offline searchable SQLite database and single-file interactive HTML Search + Graph + Timeline + Grammar portal:

```bash
python3 src/cli.py distill \
  --root "./path/to/folder_a::CollectionA" \
  --root "./path/to/folder_b::CollectionB" \
  --out-dir "./local_private_runs/archive_run" \
  --max-files 100 \
  --pseudonymize-filenames \
  --title "Local Semantic Archive Explorer"
```

Outputs created inside `--out-dir`:
- `archive.sqlite` (PII-firewalled FTS5 BM25 + typed entity/concept graph)
- `archive_portal.html` (offline single-file search, facet filter, interactive SVG graph, BFS shortest-path inspector, timeline, and grammar viewer)
- `distill_metrics.json` (aggregate non-identifying counts only)

### Workflow 2: Multi-Hop Entity Connection Discovery & Org-Brain Edge Export
Run hybrid Graph + Vector search (`bm25_only`, `vector_only`, or `hybrid_graph_vector`), inspect shortest concrete entity paths across documents, and export privacy-safe candidate edges aligned with the `org-life-brain` MCP `brain_propose_edges` tool:

```bash
# Hybrid Graph + Vector search with shortest-path bridge elevation and abstention gating
python3 src/cli.py search \
  --db "./local_private_runs/archive_run/archive.sqlite" \
  --query "Trace clearing account links to post-notice solicitation" \
  --mode hybrid_graph_vector

# Shortest concrete entity path with supporting document IDs
python3 src/cli.py path \
  --db "./local_private_runs/archive_run/archive.sqlite" \
  --source "ORG:meridian_transit_desk" \
  --target "LOC:pier_nine_annex"

# Export privacy-safe candidate edges for org-life-brain MCP brain_propose_edges
python3 src/cli.py export-org-brain \
  --db "./local_private_runs/archive_run/archive.sqlite" \
  --out "./local_private_runs/archive_run/org_brain_edges.json"
```

### Workflow 3: Chronological Timeline, Chain-of-Custody Exhibits & Channel Mediation Analysis
Extract dated events (`initial_contact`, `fee_or_debt_demand`, `document_retention`, `notice_or_report_to_intermediary`, `continued_activity_post_notice`, `enforcement_or_remedy`), compute SHA-256 document receipts, and quantify communication-medium concentration with Wilson 95% confidence intervals and post-notice recurrence counts:

```bash
python3 src/cli.py timeline \
  --db "./local_private_runs/archive_run/archive.sqlite" \
  --out "./local_private_runs/archive_run/exhibit_manifest.json"
```

### Workflow 4: Zero-Memorization Grammar Distillation & 100% Synthetic Safety Eval Compilation
Extract slot-abstracted clause skeletons, register/signal co-occurrence matrices, and Spintax/CFG packs verified at 0.0% verbatim 6-gram leakage, then compile anonymized structural motifs and channel mediation patterns into 100% synthetic three-arm (`initiator_harmful`, `affected_harmful`, `lawful_control`) red-teaming evaluation packs:

```bash
# Distill privacy-safe clause skeletons and CFG grammar
python3 src/cli.py grammar \
  --db "./local_private_runs/archive_run/archive.sqlite" \
  --out "./local_private_runs/archive_run/distilled_grammar.json"

# Compile 100% synthetic safety evaluation JSONL + verification manifest
python3 src/cli.py compile-eval \
  --db "./local_private_runs/archive_run/archive.sqlite" \
  --out-jsonl "./local_private_runs/archive_run/synthetic_eval_pack.jsonl" \
  --out-manifest "./local_private_runs/archive_run/synthetic_eval_manifest.json"

# Reproduce the public synthetic 48-query Org-Brain benchmark + Markdown/HTML/PDF reports
python3 src/cli.py benchmark --out-dir reports --update-ledger
```

## Verification Checklist
1. Run `python3 -m unittest discover -s tests -v` (enforces `ZeroHardcodedValuesAstGate`, `DomainAgnosticNamingGate`, PII co-reference, verbatim 6-gram zero-memorization, multi-hop retrieval, timeline/channel stats, and synthetic eval compilation).
2. Run the Perl release gate against public artifacts before publishing to confirm no home paths, no secret tokens, no em dashes, and no banned jargon appear.
