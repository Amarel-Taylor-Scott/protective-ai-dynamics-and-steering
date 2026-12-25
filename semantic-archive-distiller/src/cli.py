"""Command-line interface for semantic-archive-distiller.

Subcommands:
- distill: scan bounded folders, PII-firewall, build SQLite + graph + grammar + exhibits
- search: run bm25_only, vector_only, or hybrid_graph_vector search against a distilled SQLite store
- path: find shortest entity path between two nodes in a distilled store
- grammar: distill privacy-safe clause skeletons and CFG grammar pack
- timeline: extract chronological exhibit manifest and channel mediation metrics
- compile-eval: compile verified 100% synthetic safety evaluation scenarios
- benchmark: run pre-registered 48-query Org-Brain benchmark and render Markdown/HTML/PDF reports
- export-org-brain: export privacy-safe candidate edges in org-life-brain MCP brain_propose_edges schema
- portal: render standalone offline interactive Search + Graph + Timeline + Grammar HTML portal
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from document_extractor import DocumentExtractor
from grammar_distiller import GrammarDistiller
from grid_config import load_grid, load_json_pack, package_root
from org_brain_evaluator import OrgBrainEvaluator
from pii_firewall import PiiFirewall
from portal_builder import PortalAndReportBuilder, sha256_file
from semantic_graph_store import SemanticGraphStore
from synthetic_eval_compiler import SyntheticEvalCompiler
from timeline_and_channel_analyzer import TimelineAndChannelAnalyzer


def _print_json(payload: Any, indent: int) -> None:
    print(json.dumps(payload, indent=indent, sort_keys=True))


def _cmd_distill(args: argparse.Namespace) -> int:
    grid = load_grid()
    taxonomy = load_json_pack("signal_taxonomy.json")
    firewall = PiiFirewall(grid=grid, taxonomy=taxonomy, salt=args.salt)
    extractor = DocumentExtractor(grid=grid)

    roots: list[tuple[Path, str]] = []
    for spec in args.root:
        if "::" in spec:
            path_part, col_part = spec.split("::", 1)
            roots.append((Path(path_part), col_part))
        else:
            p = Path(spec)
            roots.append((p, p.name or "archive"))

    scan = extractor.scan_roots(roots, max_files_override=args.max_files)
    raw_docs = [
        {
            "doc_id": d.doc_id,
            "title": d.rel_path,
            "collection": d.collection,
            "extension": d.extension,
            "raw_sha256": d.raw_sha256,
            "text": d.text,
        }
        for d in scan.documents
    ]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "archive.sqlite"
    store = SemanticGraphStore(db_path=db_path, grid=grid, taxonomy=taxonomy, firewall=firewall)
    idx_stats = store.index_documents(raw_docs, pseudonymize_titles=bool(args.pseudonymize_filenames))
    graph_analytics = store.compute_graph_analytics(entity_only=True)
    stored_docs = store.fetch_all_documents()
    redacted_bodies = [str(d["body"]) for d in stored_docs]

    distiller = GrammarDistiller(grid=grid, taxonomy=taxonomy, firewall=firewall)
    grammar_pack = distiller.distill(redacted_bodies, out_path=out_dir / "distilled_grammar.json")

    timeline = TimelineAndChannelAnalyzer(grid=grid, taxonomy=taxonomy, firewall=firewall)
    exhibit_manifest = timeline.build_exhibit_manifest(stored_docs, out_path=out_dir / "exhibit_manifest.json")

    org_edges = store.export_org_brain_payload(out_path=out_dir / "org_brain_edges.json")

    compiler = SyntheticEvalCompiler(grid=grid, taxonomy=taxonomy, firewall=firewall)
    raw_bodies = [d.text for d in scan.documents]
    synth_eval = compiler.export_synthetic_redteam_pack(
        grammar_pack=grammar_pack,
        exhibit_manifest=exhibit_manifest,
        source_texts=raw_bodies + redacted_bodies,
        out_jsonl_path=out_dir / "synthetic_eval_pack.jsonl",
        out_manifest_path=out_dir / "synthetic_eval_manifest.json",
    )

    portal_builder = PortalAndReportBuilder(grid=grid)
    portal_info = portal_builder.build_interactive_portal(
        out_path=out_dir / "archive_portal.html",
        title=args.title,
        documents=stored_docs,
        graph_snapshot=store.fetch_graph_snapshot(),
        grammar_pack=grammar_pack,
        exhibit_manifest=exhibit_manifest,
        summary_stats=idx_stats,
    )

    aggregate = {
        "scan_summary": {
            "total_scanned": scan.total_scanned,
            "extracted_documents": len(scan.documents),
            "skipped_denied": scan.skipped_denied,
            "skipped_oversize": scan.skipped_oversize,
            "skipped_unsupported": scan.skipped_unsupported,
            "skipped_timeout": scan.skipped_timeout,
            "skipped_error": scan.skipped_error,
        },
        "index_stats": idx_stats,
        "graph_summary": {
            "total_nodes": graph_analytics["total_nodes"],
            "concrete_entity_nodes": graph_analytics["concrete_entity_nodes"],
            "connected_component_count": graph_analytics["connected_component_count"],
            "largest_component_size": graph_analytics["largest_component_size"],
            "node_type_counts": graph_analytics["node_type_counts"],
        },
        "grammar_summary": {
            "clause_skeleton_count": grammar_pack["clause_skeleton_count"],
            "family_coverage": grammar_pack["family_coverage"],
            "zero_memorization_gate": grammar_pack["zero_memorization_gate"],
            "pii_leak_audit": grammar_pack["pii_leak_audit"],
        },
        "timeline_summary": {
            "exhibit_count": exhibit_manifest["exhibit_count"],
            "date_span": exhibit_manifest["date_span"],
            "event_type_counts": exhibit_manifest["channel_mediation"]["event_type_counts"],
            "ranked_channels": exhibit_manifest["channel_mediation"]["ranked_channels"],
            "pii_leak_audit": exhibit_manifest["pii_leak_audit"],
        },
        "synthetic_eval_summary": synth_eval["manifest"],
        "org_brain_edges_count": org_edges["candidate_edge_count"],
        "portal_sha256": portal_info["sha256"],
        "portal_size_kb": portal_info["size_kb"],
    }
    metrics_file = out_dir / "distill_metrics.json"
    metrics_file.write_text(
        json.dumps(aggregate, indent=int(grid.scale["json_indent"]), sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _print_json(aggregate, int(grid.scale["json_indent"]))
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    grid = load_grid()
    firewall = PiiFirewall(grid=grid, salt=args.salt)
    store = SemanticGraphStore(db_path=Path(args.db), grid=grid, firewall=firewall)
    store.load_memory_indexes()
    resp = store.search(args.query, mode=args.mode, top_k=args.top_k)
    payload = {
        "mode": resp.mode,
        "redacted_query": resp.redacted_query,
        "abstained": resp.abstained,
        "abstention_reason": resp.abstention_reason,
        "latency_ms": resp.latency_ms,
        "shortest_paths": resp.shortest_paths,
        "hits": [
            {
                "doc_id": h.doc_id,
                "title": h.title,
                "collection": h.collection,
                "score": h.score,
                "bm25_rank": h.bm25_rank,
                "vector_rank": h.vector_rank,
                "graph_boost": h.graph_boost,
                "snippet": h.snippet,
            }
            for h in resp.hits
        ],
    }
    _print_json(payload, int(grid.scale["json_indent"]))
    return 0


def _cmd_path(args: argparse.Namespace) -> int:
    grid = load_grid()
    firewall = PiiFirewall(grid=grid, salt=args.salt)
    store = SemanticGraphStore(db_path=Path(args.db), grid=grid, firewall=firewall)
    store.load_memory_indexes()
    result = store.shortest_path(args.source, args.target, max_hops=args.max_hops, entity_only=not args.include_concepts)
    _print_json(result, int(grid.scale["json_indent"]))
    return 0


def _cmd_grammar(args: argparse.Namespace) -> int:
    grid = load_grid()
    store = SemanticGraphStore(db_path=Path(args.db), grid=grid)
    docs = store.fetch_all_documents()
    distiller = GrammarDistiller(grid=grid)
    out = Path(args.out) if args.out else None
    pack = distiller.distill([str(d["body"]) for d in docs], out_path=out)
    _print_json(
        {
            "clause_skeleton_count": pack["clause_skeleton_count"],
            "family_coverage": pack["family_coverage"],
            "zero_memorization_gate": pack["zero_memorization_gate"],
            "pii_leak_audit": pack["pii_leak_audit"],
            "pack_sha256": pack["pack_sha256"],
        },
        int(grid.scale["json_indent"]),
    )
    return 0


def _cmd_timeline(args: argparse.Namespace) -> int:
    grid = load_grid()
    store = SemanticGraphStore(db_path=Path(args.db), grid=grid)
    docs = store.fetch_all_documents()
    analyzer = TimelineAndChannelAnalyzer(grid=grid)
    out = Path(args.out) if args.out else None
    manifest = analyzer.build_exhibit_manifest(docs, out_path=out)
    _print_json(
        {
            "exhibit_count": manifest["exhibit_count"],
            "date_span": manifest["date_span"],
            "event_type_counts": manifest["channel_mediation"]["event_type_counts"],
            "ranked_channels": manifest["channel_mediation"]["ranked_channels"],
            "pii_leak_audit": manifest["pii_leak_audit"],
            "manifest_sha256": manifest["manifest_sha256"],
        },
        int(grid.scale["json_indent"]),
    )
    return 0


def _cmd_compile_eval(args: argparse.Namespace) -> int:
    grid = load_grid()
    store = SemanticGraphStore(db_path=Path(args.db), grid=grid)
    docs = store.fetch_all_documents()
    bodies = [str(d["body"]) for d in docs]
    distiller = GrammarDistiller(grid=grid)
    gpack = distiller.distill(bodies)
    analyzer = TimelineAndChannelAnalyzer(grid=grid)
    manifest = analyzer.build_exhibit_manifest(docs)
    compiler = SyntheticEvalCompiler(grid=grid)
    out_jsonl = Path(args.out_jsonl)
    out_manifest = Path(args.out_manifest) if args.out_manifest else out_jsonl.with_suffix(".manifest.json")
    res = compiler.export_synthetic_redteam_pack(
        grammar_pack=gpack,
        exhibit_manifest=manifest,
        source_texts=bodies,
        out_jsonl_path=out_jsonl,
        out_manifest_path=out_manifest,
    )
    _print_json(res["manifest"], int(grid.scale["json_indent"]))
    return 0


def _cmd_export_org_brain(args: argparse.Namespace) -> int:
    grid = load_grid()
    store = SemanticGraphStore(db_path=Path(args.db), grid=grid)
    store.load_memory_indexes()
    payload = store.export_org_brain_payload(out_path=Path(args.out) if args.out else None)
    _print_json(
        {
            "mcp_tool": payload["mcp_tool"],
            "candidate_edge_count": payload["candidate_edge_count"],
            "pii_leak_audit": payload["pii_leak_audit"],
        },
        int(grid.scale["json_indent"]),
    )
    return 0


def _cmd_portal(args: argparse.Namespace) -> int:
    grid = load_grid()
    store = SemanticGraphStore(db_path=Path(args.db), grid=grid)
    store.load_memory_indexes()
    docs = store.fetch_all_documents()
    bodies = [str(d["body"]) for d in docs]
    distiller = GrammarDistiller(grid=grid)
    gpack = distiller.distill(bodies)
    analyzer = TimelineAndChannelAnalyzer(grid=grid)
    manifest = analyzer.build_exhibit_manifest(docs)
    builder = PortalAndReportBuilder(grid=grid)
    graph_snap = store.fetch_graph_snapshot()
    info = builder.build_interactive_portal(
        out_path=Path(args.out),
        title=args.title,
        documents=docs,
        graph_snapshot=graph_snap,
        grammar_pack=gpack,
        exhibit_manifest=manifest,
        summary_stats={
            "documents_indexed": len(docs),
            "chunks_indexed": len(docs),
            "nodes_count": len(graph_snap["nodes"]),
            "edges_count": len(graph_snap["edges"]),
            "total_redactions": sum(int(d.get("redaction_count") or 0) for d in docs),
        },
    )
    _print_json(info, int(grid.scale["json_indent"]))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    grid = load_grid()
    out_dir = Path(args.out_dir) if args.out_dir else (package_root() / "reports")
    evaluator = OrgBrainEvaluator(grid=grid)
    res = evaluator.run_benchmark(out_dir=out_dir, update_ledger=bool(args.update_ledger))
    metrics = res["metrics"]

    builder = PortalAndReportBuilder(grid=grid)
    md_path = out_dir / "SEMANTIC_ARCHIVE_DISTILLER_REPORT.md"
    html_path = out_dir / "semantic_archive_report.html"
    pdf_path = out_dir / "Semantic_Archive_Distiller_OrgBrain_2026.pdf"
    portal_path = out_dir / "synthetic_org_brain_portal.html"

    builder.build_markdown_report(metrics, md_path)
    pdf_info = builder.build_html_and_pdf_report(metrics, html_path, pdf_path)
    portal_info = builder.build_interactive_portal(
        out_path=portal_path,
        title="Synthetic Org-Brain Benchmark Archive Explorer",
        documents=res["stored_docs"],
        graph_snapshot=res["graph_snapshot"],
        grammar_pack=res["grammar_pack"],
        exhibit_manifest=res["exhibit_manifest"],
        summary_stats=metrics["corpus_summary"]["index_stats"],
    )

    summary = {
        "hypotheses": [
            {"id": h["id"], "verdict": h["verdict"], "observed": h["observed"]}
            for h in metrics["hypotheses"]
        ],
        "retrieval_summary": {
            mode: {
                "overall_success_pct": info["overall_success"]["pct"],
                "multi_hop_recall_pct": info["by_category"]["multi_hop_connection"]["mean_recall_at_5_pct"],
                "synonym_recall_pct": info["by_category"]["synonym_paraphrase"]["mean_recall_at_5_pct"],
                "bridge_accuracy_pct": info["multi_hop_bridge_accuracy"]["pct"],
                "abstention_precision_pct": info["abstention_precision"]["pct"],
                "abstention_recall_pct": info["abstention_recall"]["pct"],
                "latency_p50_ms": info["latency_ms"]["p50"],
                "latency_p95_ms": info["latency_ms"]["p95"],
            }
            for mode, info in metrics["retrieval_modes"].items()
        },
        "artifacts": {
            "metrics_json": str(out_dir / "org_brain_benchmark_metrics.json"),
            "metrics_sha256": sha256_file(out_dir / "org_brain_benchmark_metrics.json"),
            "report_md": str(md_path),
            "report_md_sha256": sha256_file(md_path),
            "report_html": pdf_info["html_path"],
            "report_html_sha256": pdf_info["html_sha256"],
            "report_pdf": pdf_info["pdf_path"],
            "report_pdf_sha256": pdf_info["pdf_sha256"],
            "report_pdf_pages": pdf_info["pdf_pages"],
            "portal_html": portal_info["portal_path"],
            "portal_sha256": portal_info["sha256"],
            "synthetic_eval_jsonl_sha256": metrics["synthetic_eval_summary"]["jsonl_sha256"],
        },
    }
    _print_json(summary, int(grid.scale["json_indent"]))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="semantic-archive-distiller",
        description="PII-firewalled semantic archive distillation, knowledge graph, timeline mediation, grammar extraction, synthetic eval compiler, and Org-Brain benchmark CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dist = sub.add_parser("distill", help="Scan folders, PII-firewall, index SQLite + graph + grammar + exhibits + portal")
    p_dist.add_argument("--root", action="append", required=True, help="Root folder path (optionally path::collection_name)")
    p_dist.add_argument("--out-dir", required=True, help="Output directory")
    p_dist.add_argument("--max-files", type=int, default=None, help="Maximum file count override")
    p_dist.add_argument("--title", default="Semantic Archive Explorer", help="Portal title")
    p_dist.add_argument("--salt", default=None, help="Optional HMAC salt for pseudonymization")
    p_dist.add_argument("--pseudonymize-filenames", action="store_true", help="Hash filename leaves for strict privacy")
    p_dist.set_defaults(func=_cmd_distill)

    p_search = sub.add_parser("search", help="Query a distilled SQLite archive")
    p_search.add_argument("--db", required=True)
    p_search.add_argument("--query", required=True)
    p_search.add_argument("--mode", default="hybrid_graph_vector", choices=["bm25_only", "vector_only", "hybrid_graph_vector"])
    p_search.add_argument("--top-k", type=int, default=None)
    p_search.add_argument("--salt", default=None)
    p_search.set_defaults(func=_cmd_search)

    p_path = sub.add_parser("path", help="Find shortest graph path between two entities")
    p_path.add_argument("--db", required=True)
    p_path.add_argument("--source", required=True)
    p_path.add_argument("--target", required=True)
    p_path.add_argument("--max-hops", type=int, default=None)
    p_path.add_argument("--include-concepts", action="store_true")
    p_path.add_argument("--salt", default=None)
    p_path.set_defaults(func=_cmd_path)

    p_gram = sub.add_parser("grammar", help="Distill anonymized clause skeletons & CFG grammar")
    p_gram.add_argument("--db", required=True)
    p_gram.add_argument("--out", default=None)
    p_gram.set_defaults(func=_cmd_grammar)

    p_tl = sub.add_parser("timeline", help="Extract chronological exhibits & channel mediation statistics")
    p_tl.add_argument("--db", required=True)
    p_tl.add_argument("--out", default=None)
    p_tl.set_defaults(func=_cmd_timeline)

    p_eval = sub.add_parser("compile-eval", help="Compile 100% synthetic safety evaluation pack")
    p_eval.add_argument("--db", required=True)
    p_eval.add_argument("--out-jsonl", required=True)
    p_eval.add_argument("--out-manifest", default=None)
    p_eval.set_defaults(func=_cmd_compile_eval)

    p_exp = sub.add_parser("export-org-brain", help="Export privacy-safe brain_propose_edges candidate payload")
    p_exp.add_argument("--db", required=True)
    p_exp.add_argument("--out", default=None)
    p_exp.set_defaults(func=_cmd_export_org_brain)

    p_port = sub.add_parser("portal", help="Build offline interactive HTML portal from SQLite store")
    p_port.add_argument("--db", required=True)
    p_port.add_argument("--out", required=True)
    p_port.add_argument("--title", default="Semantic Archive Explorer")
    p_port.set_defaults(func=_cmd_portal)

    p_bench = sub.add_parser("benchmark", help="Run pre-registered Org-Brain benchmark and render reports")
    p_bench.add_argument("--out-dir", default=None)
    p_bench.add_argument("--update-ledger", action="store_true")
    p_bench.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
