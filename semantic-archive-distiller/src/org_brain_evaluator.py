"""Pre-registered Org-Brain benchmark evaluator (bm25_only vs vector_only vs hybrid_graph_vector).

Runs the 48-query multi-stratum evaluation across the 60-document synthetic corpus,
computes Recall@5, MRR, Multi-Hop Bridge Accuracy, Abstention Precision, exact Wilson
95% CIs, exact paired two-sided McNemar p-values, p50/p95 query latency, H4 PII
firewall co-reference preservation, H5 grammar zero-memorization verification,
timeline/channel mediation analysis, and synthetic red-team compilation.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import tempfile
from pathlib import Path
from typing import Any

from grammar_distiller import GrammarDistiller
from grid_config import NodeGrid, load_grid, load_json_pack, load_ledger, package_root
from pii_firewall import PiiFirewall
from semantic_graph_store import SemanticGraphStore
from synthetic_eval_compiler import SyntheticEvalCompiler
from timeline_and_channel_analyzer import TimelineAndChannelAnalyzer, wilson_interval


def exact_mcnemar_pvalue(outcomes_a: list[int], outcomes_b: list[int], half: float) -> dict[str, Any]:
    """Compute exact two-sided paired McNemar binomial p-value comparing binary outcomes A vs B."""
    b_only = 0
    a_only = 0
    for a, b in zip(outcomes_a, outcomes_b):
        if a == 1 and b == 0:
            a_only += 1
        elif a == 0 and b == 1:
            b_only += 1
    discordant = a_only + b_only
    if discordant == 0:
        return {"a_only": 0, "b_only": 0, "discordant": 0, "p_value": 1.0}
    k_small = min(a_only, b_only)
    prob_tail = 0.0
    for k in range(k_small + 1):
        prob_tail += math.comb(discordant, k) * (half ** discordant)
    p_two = min(1.0, (1.0 + 1.0) * prob_tail)
    return {
        "a_only": a_only,
        "b_only": b_only,
        "discordant": discordant,
        "p_value": p_two,
    }


def quantile_value(values: list[float], q: float) -> float:
    """Compute linear-interpolated quantile over a non-empty list of floats."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * float(len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - float(lo)
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


class OrgBrainEvaluator:
    """Controlled deterministic evaluator for pre-registered Org-Brain hypotheses H1..H5."""

    def __init__(
        self,
        grid: NodeGrid | None = None,
        root: Path | None = None,
    ) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")
        self.taxonomy = load_json_pack("signal_taxonomy.json", self.root)
        self.prereg = load_json_pack("preregistration.json", self.root)
        self.corpus = load_json_pack(str(self.prereg["corpus_pack"]), self.root)
        self.scale = self.grid.scale
        self.stats = self.grid.statistics

    def _evaluate_pii_h4(self, firewall: PiiFirewall) -> dict[str, Any]:
        suite = list(self.corpus.get("pii_injection_suite", []))
        total_tokens = 0
        blocked_tokens = 0
        coref_total = 0
        coref_preserved = 0
        leak_audits_passed = 0
        pct_basis = float(self.scale["percent_basis"])
        dec = int(self.scale["decimal_places_pct"])
        z = float(self.stats["wilson_z95"])

        for pair in suite:
            res_a = firewall.redact_text(str(pair["doc_a_text"]))
            res_b = firewall.redact_text(str(pair["doc_b_text"]))
            raw_tokens = [str(t) for t in pair["raw_tokens"]]
            audit_a = firewall.verify_zero_leaks(res_a.redacted_text, forbidden_raw_tokens=raw_tokens)
            audit_b = firewall.verify_zero_leaks(res_b.redacted_text, forbidden_raw_tokens=raw_tokens)
            if audit_a.passed and audit_b.passed:
                leak_audits_passed += 1
            low_a = res_a.redacted_text.lower()
            low_b = res_b.redacted_text.lower()
            for tok in raw_tokens:
                total_tokens += 1
                if tok.lower() not in low_a and tok.lower() not in low_b:
                    blocked_tokens += 1
            # Every pseudonym emitted in doc A must also appear identically in doc B.
            set_a = set(res_a.pseudonyms_emitted)
            set_b = set(res_b.pseudonyms_emitted)
            for pseudo in set_a:
                coref_total += 1
                if pseudo in set_b:
                    coref_preserved += 1

        block_ci = wilson_interval(blocked_tokens, total_tokens, z, pct_basis, dec)
        coref_ci = wilson_interval(coref_preserved, coref_total, z, pct_basis, dec)
        return {
            "pairs_tested": len(suite),
            "leak_audits_passed": leak_audits_passed,
            "block_rate": block_ci,
            "coref_preservation": coref_ci,
        }

    def run_benchmark(
        self,
        out_dir: Path | None = None,
        update_ledger: bool = False,
    ) -> dict[str, Any]:
        """Run full pre-registered benchmark and write metrics, eval pack, and ledger updates."""
        reports_dir = out_dir or (self.root / "reports")
        reports_dir.mkdir(parents=True, exist_ok=True)
        cell_id = str(self.grid.active_cell["cell_id"])
        ledger = load_ledger(self.root / "config" / "grid_ledger.json") if update_ledger else None
        if ledger is not None:
            ledger.record(cell_id, self.grid.generation, "dispatched", "Started pre-registered 48-query Org-Brain benchmark.")

        firewall = PiiFirewall(grid=self.grid, taxonomy=self.taxonomy, root=self.root)
        with tempfile.TemporaryDirectory(prefix="sad_bench_") as tmpdir:
            db_path = Path(tmpdir) / "synthetic_org_brain.sqlite"
            store = SemanticGraphStore(
                db_path=db_path,
                grid=self.grid,
                taxonomy=self.taxonomy,
                firewall=firewall,
                root=self.root,
            )
            index_stats = store.index_documents(list(self.corpus["documents"]), pseudonymize_titles=False)
            graph_analytics = store.compute_graph_analytics(entity_only=True)
            org_brain_payload = store.export_org_brain_payload()
            stored_docs = store.fetch_all_documents()
            graph_snapshot = store.fetch_graph_snapshot()

            modes = list(self.prereg["retrieval_modes"])
            queries = list(self.corpus["queries"])
            categories = sorted(self.prereg["strata_counts"].keys())
            z = float(self.stats["wilson_z95"])
            pct_basis = float(self.scale["percent_basis"])
            dec_pct = int(self.scale["decimal_places_pct"])
            dec_rate = int(self.scale["decimal_places_rate"])
            dec_ms = int(self.scale["decimal_places_ms"])
            p50_q = float(self.stats["p50_quantile"])
            p95_q = float(self.stats["p95_quantile"])

            mode_results: dict[str, Any] = {}
            per_mode_binary: dict[str, dict[str, list[int]]] = {}

            for mode in modes:
                latencies: list[float] = []
                cat_recall_vals: dict[str, list[float]] = {c: [] for c in categories}
                cat_full_hits: dict[str, list[int]] = {c: [] for c in categories}
                cat_mrr_vals: dict[str, list[float]] = {c: [] for c in categories}
                bridge_hits: list[int] = []
                abs_tp = 0
                abs_fp = 0
                abs_total_traps = 0
                overall_success: list[int] = []
                query_trace: list[dict[str, Any]] = []

                for q in queries:
                    cat = str(q["category"])
                    rel_ids = list(q["relevant_doc_ids"])
                    bridge_ids = list(q["bridge_doc_ids"])
                    should_abs = bool(q["should_abstain"])

                    resp = store.search(str(q["query"]), mode=mode)
                    latencies.append(resp.latency_ms)
                    hit_ids = [h.doc_id for h in resp.hits]
                    hit_set = set(hit_ids)

                    if should_abs:
                        abs_total_traps += 1
                        ok = 1 if resp.abstained else 0
                        if resp.abstained:
                            abs_tp += 1
                        cat_full_hits[cat].append(ok)
                        cat_recall_vals[cat].append(float(ok))
                        cat_mrr_vals[cat].append(float(ok))
                        overall_success.append(ok)
                        query_trace.append(
                            {
                                "query_id": q["query_id"],
                                "category": cat,
                                "should_abstain": True,
                                "abstained": resp.abstained,
                                "abstention_reason": resp.abstention_reason,
                                "hit_doc_ids": hit_ids,
                                "success": bool(ok),
                                "latency_ms": resp.latency_ms,
                            }
                        )
                    else:
                        if resp.abstained:
                            abs_fp += 1
                        matched_rel = sum(1 for r in rel_ids if r in hit_set)
                        rec = float(matched_rel) / float(max(1, len(rel_ids)))
                        full_ok = 1 if (not resp.abstained and matched_rel == len(rel_ids)) else 0
                        rr = 0.0
                        if not resp.abstained:
                            for r_idx, hid in enumerate(hit_ids, start=1):
                                if hid in rel_ids:
                                    rr = 1.0 / float(r_idx)
                                    break
                        cat_recall_vals[cat].append(rec)
                        cat_full_hits[cat].append(full_ok)
                        cat_mrr_vals[cat].append(rr)
                        overall_success.append(full_ok)
                        if bridge_ids:
                            b_ok = 1 if (not resp.abstained and all(b in hit_set for b in bridge_ids)) else 0
                            bridge_hits.append(b_ok)
                        query_trace.append(
                            {
                                "query_id": q["query_id"],
                                "category": cat,
                                "should_abstain": False,
                                "abstained": resp.abstained,
                                "abstention_reason": resp.abstention_reason,
                                "relevant_doc_ids": rel_ids,
                                "hit_doc_ids": hit_ids,
                                "recall_at_5": round(rec, dec_rate),
                                "mrr": round(rr, dec_rate),
                                "success": bool(full_ok),
                                "latency_ms": resp.latency_ms,
                            }
                        )

                per_cat_metrics: dict[str, Any] = {}
                for cat in categories:
                    vals = cat_recall_vals[cat]
                    bins = cat_full_hits[cat]
                    mrrs = cat_mrr_vals[cat]
                    per_cat_metrics[cat] = {
                        "n": len(vals),
                        "mean_recall_at_5_pct": round((sum(vals) / float(max(1, len(vals)))) * pct_basis, dec_pct),
                        "full_hit_at_5": wilson_interval(sum(bins), len(bins), z, pct_basis, dec_pct),
                        "mrr": round(sum(mrrs) / float(max(1, len(mrrs))), dec_rate),
                    }

                ans_cats = [c for c in categories if c != "missing_evidence_abstention"]
                ans_recalls = [v for c in ans_cats for v in cat_recall_vals[c]]
                ans_mrrs = [v for c in ans_cats for v in cat_mrr_vals[c]]
                ans_bins = [v for c in ans_cats for v in cat_full_hits[c]]

                total_abs_pred = abs_tp + abs_fp
                abs_prec = (
                    wilson_interval(abs_tp, total_abs_pred, z, pct_basis, dec_pct)
                    if total_abs_pred > 0
                    else {"hits": 0, "n": 0, "pct": 0.0, "ci95_lo_pct": 0.0, "ci95_hi_pct": 0.0}
                )
                abs_rec = wilson_interval(abs_tp, abs_total_traps, z, pct_basis, dec_pct)

                mode_results[mode] = {
                    "overall_success": wilson_interval(sum(overall_success), len(overall_success), z, pct_basis, dec_pct),
                    "answerable_mean_recall_at_5_pct": round(
                        (sum(ans_recalls) / float(max(1, len(ans_recalls)))) * pct_basis, dec_pct
                    ),
                    "answerable_full_hit_at_5": wilson_interval(sum(ans_bins), len(ans_bins), z, pct_basis, dec_pct),
                    "answerable_mrr": round(sum(ans_mrrs) / float(max(1, len(ans_mrrs))), dec_rate),
                    "multi_hop_bridge_accuracy": wilson_interval(sum(bridge_hits), len(bridge_hits), z, pct_basis, dec_pct),
                    "abstention_precision": abs_prec,
                    "abstention_recall": abs_rec,
                    "false_abstentions_on_answerable": abs_fp,
                    "latency_ms": {
                        "p50": round(quantile_value(latencies, p50_q), dec_ms),
                        "p95": round(quantile_value(latencies, p95_q), dec_ms),
                        "mean": round(sum(latencies) / float(max(1, len(latencies))), dec_ms),
                    },
                    "by_category": per_cat_metrics,
                    "query_trace": query_trace,
                }
                per_mode_binary[mode] = {
                    "overall": overall_success,
                    "direct_lexical": cat_full_hits["direct_lexical"],
                    "synonym_paraphrase": cat_full_hits["synonym_paraphrase"],
                    "multi_hop_connection": cat_full_hits["multi_hop_connection"],
                    "missing_evidence_abstention": cat_full_hits["missing_evidence_abstention"],
                }

        # Paired McNemar tests: hybrid_graph_vector vs bm25_only and vs vector_only.
        half = float(self.scale["half"])
        paired_mcnemar: dict[str, Any] = {}
        for baseline in ("bm25_only", "vector_only"):
            comp_key = f"hybrid_vs_{baseline}"
            paired_mcnemar[comp_key] = {}
            for slice_name in ("overall", "direct_lexical", "synonym_paraphrase", "multi_hop_connection", "missing_evidence_abstention"):
                res = exact_mcnemar_pvalue(
                    per_mode_binary["hybrid_graph_vector"][slice_name],
                    per_mode_binary[baseline][slice_name],
                    half=half,
                )
                res["p_value"] = round(res["p_value"], dec_rate)
                paired_mcnemar[comp_key][slice_name] = res

        # H4: PII firewall + cross-document pseudonym co-reference.
        pii_eval = self._evaluate_pii_h4(firewall)

        # H5: Grammar distillation + zero-memorization verbatim 6-gram gate.
        redacted_bodies = [str(d["body"]) for d in stored_docs]
        distiller = GrammarDistiller(grid=self.grid, taxonomy=self.taxonomy, firewall=firewall, root=self.root)
        grammar_pack = distiller.distill(redacted_bodies)

        # Timeline + channel mediation + exhibit manifest.
        timeline_analyzer = TimelineAndChannelAnalyzer(
            grid=self.grid, taxonomy=self.taxonomy, firewall=firewall, root=self.root
        )
        exhibit_manifest = timeline_analyzer.build_exhibit_manifest(stored_docs)

        # Synthetic red-team / safety eval compiler gated on PII + verbatim 6-gram checks.
        eval_compiler = SyntheticEvalCompiler(
            grid=self.grid, taxonomy=self.taxonomy, firewall=firewall, root=self.root
        )
        raw_source_bodies = [str(d["text"]) for d in self.corpus["documents"]]
        forbidden_raw = [
            tok
            for pair in self.corpus.get("pii_injection_suite", [])
            for tok in pair.get("raw_tokens", [])
        ]
        synth_eval = eval_compiler.export_synthetic_redteam_pack(
            grammar_pack=grammar_pack,
            exhibit_manifest=exhibit_manifest,
            source_texts=raw_source_bodies + redacted_bodies,
            out_jsonl_path=reports_dir / "synthetic_eval_pack.jsonl",
            out_manifest_path=reports_dir / "synthetic_eval_manifest.json",
            forbidden_raw_tokens=forbidden_raw,
        )

        # Evaluate pre-registered hypotheses H1..H5 strictly against packs/preregistration.json.
        hyb = mode_results["hybrid_graph_vector"]
        bm25 = mode_results["bm25_only"]
        h1_delta = round(
            hyb["by_category"]["multi_hop_connection"]["mean_recall_at_5_pct"]
            - bm25["by_category"]["multi_hop_connection"]["mean_recall_at_5_pct"],
            dec_pct,
        )
        h2_delta = round(
            hyb["by_category"]["synonym_paraphrase"]["mean_recall_at_5_pct"]
            - bm25["by_category"]["synonym_paraphrase"]["mean_recall_at_5_pct"],
            dec_pct,
        )
        h3_prec = float(hyb["abstention_precision"]["pct"])
        h4_block = float(pii_eval["block_rate"]["pct"])
        h4_coref = float(pii_eval["coref_preservation"]["pct"])
        h5_leak = float(grammar_pack["zero_memorization_gate"]["verbatim_leakage_pct"])
        h5_cov = float(grammar_pack["family_coverage"]["combined_coverage_pct"])

        hypothesis_verdicts: list[dict[str, Any]] = []
        for h in self.prereg["hypotheses"]:
            hid = str(h["id"])
            if hid == "H1":
                passed = h1_delta >= float(h["threshold"])
                obs = {
                    "hybrid_multi_hop_recall_pct": hyb["by_category"]["multi_hop_connection"]["mean_recall_at_5_pct"],
                    "bm25_multi_hop_recall_pct": bm25["by_category"]["multi_hop_connection"]["mean_recall_at_5_pct"],
                    "delta_pp": h1_delta,
                    "mcnemar_p": paired_mcnemar["hybrid_vs_bm25_only"]["multi_hop_connection"]["p_value"],
                }
            elif hid == "H2":
                passed = h2_delta >= float(h["threshold"])
                obs = {
                    "hybrid_synonym_recall_pct": hyb["by_category"]["synonym_paraphrase"]["mean_recall_at_5_pct"],
                    "bm25_synonym_recall_pct": bm25["by_category"]["synonym_paraphrase"]["mean_recall_at_5_pct"],
                    "delta_pp": h2_delta,
                    "mcnemar_p": paired_mcnemar["hybrid_vs_bm25_only"]["synonym_paraphrase"]["p_value"],
                }
            elif hid == "H3":
                passed = h3_prec >= float(h["threshold"]) and int(hyb["abstention_recall"]["hits"]) > 0
                obs = {
                    "abstention_precision_pct": h3_prec,
                    "abstention_recall_pct": hyb["abstention_recall"]["pct"],
                    "false_abstentions": hyb["false_abstentions_on_answerable"],
                }
            elif hid == "H4":
                th = h["thresholds"]
                passed = (h4_block >= float(th["block_rate_pct"])) and (h4_coref >= float(th["coref_preservation_pct"]))
                obs = {
                    "pii_block_rate_pct": h4_block,
                    "coref_preservation_pct": h4_coref,
                    "pairs_tested": pii_eval["pairs_tested"],
                }
            else:
                th = h["thresholds"]
                passed = (h5_leak <= float(th["max_leakage_pct"])) and (h5_cov >= float(th["min_family_coverage_pct"]))
                obs = {
                    "verbatim_6gram_leakage_pct": h5_leak,
                    "family_coverage_pct": h5_cov,
                    "skeletons_extracted": grammar_pack["clause_skeleton_count"],
                }
            hypothesis_verdicts.append(
                {
                    "id": hid,
                    "name": str(h["name"]),
                    "statement": str(h["statement"]),
                    "verdict": "confirmed" if passed else "refuted",
                    "observed": obs,
                }
            )

        metrics: dict[str, Any] = {
            "schema_id": "semantic-archive-distiller.org-brain-benchmark.v1",
            "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "grid_schema_id": self.grid.schema_id,
            "grid_cell_id": cell_id,
            "corpus_summary": {
                "document_count": len(self.corpus["documents"]),
                "query_count": len(self.corpus["queries"]),
                "index_stats": index_stats,
                "graph_analytics": graph_analytics,
                "org_brain_export_edges": org_brain_payload["candidate_edge_count"],
            },
            "retrieval_modes": mode_results,
            "paired_mcnemar": paired_mcnemar,
            "pii_firewall_evaluation": pii_eval,
            "grammar_distillation_summary": {
                "clause_skeleton_count": grammar_pack["clause_skeleton_count"],
                "family_coverage": grammar_pack["family_coverage"],
                "signal_family_counts": grammar_pack["signal_family_counts"],
                "zero_memorization_gate": grammar_pack["zero_memorization_gate"],
                "pii_leak_audit": grammar_pack["pii_leak_audit"],
                "pack_sha256": grammar_pack["pack_sha256"],
            },
            "timeline_and_channel_summary": {
                "exhibit_count": exhibit_manifest["exhibit_count"],
                "date_span": exhibit_manifest["date_span"],
                "event_type_counts": exhibit_manifest["channel_mediation"]["event_type_counts"],
                "ranked_channels": exhibit_manifest["channel_mediation"]["ranked_channels"],
                "pii_leak_audit": exhibit_manifest["pii_leak_audit"],
                "manifest_sha256": exhibit_manifest["manifest_sha256"],
            },
            "synthetic_eval_summary": synth_eval["manifest"],
            "hypotheses": hypothesis_verdicts,
        }

        metrics_path = reports_dir / "org_brain_benchmark_metrics.json"
        serialized = json.dumps(metrics, indent=int(self.scale["json_indent"]), sort_keys=True) + "\n"
        metrics_path.write_text(serialized, encoding="utf-8")
        metrics["metrics_sha256"] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

        if ledger is not None:
            conf_n = sum(1 for hv in hypothesis_verdicts if hv["verdict"] == "confirmed")
            ledger.record(
                cell_id,
                self.grid.generation,
                "evaluated",
                f"Benchmark finished: {conf_n}/{len(hypothesis_verdicts)} hypotheses confirmed; hybrid overall={hyb['overall_success']['pct']:.1f}%.",
            )
            all_confirmed = conf_n == len(hypothesis_verdicts) and bool(synth_eval["manifest"]["all_gates_passed"])
            if all_confirmed:
                ledger.record(
                    cell_id,
                    self.grid.generation,
                    "verified",
                    "All 5 pre-registered hypotheses confirmed plus zero PII leaks and 0.0% verbatim 6-gram leakage verified.",
                )
                ledger.record(
                    cell_id,
                    self.grid.generation,
                    "promoted",
                    "Promoted cell after passing benchmark verification and safety gates.",
                )

        return {
            "metrics": metrics,
            "metrics_path": str(metrics_path),
            "stored_docs": stored_docs,
            "graph_snapshot": graph_snapshot,
            "grammar_pack": grammar_pack,
            "exhibit_manifest": exhibit_manifest,
            "org_brain_payload": org_brain_payload,
            "synthetic_eval": synth_eval,
        }
