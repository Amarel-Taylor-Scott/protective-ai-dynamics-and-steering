"""Comprehensive unit, conformance, privacy, retrieval, timeline, grammar, and skill tests."""
from __future__ import annotations

import ast
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import fitz

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cli import main as cli_main
from document_extractor import DocumentExtractor
from grammar_distiller import GrammarDistiller, check_verbatim_ngram_leakage
from grid_config import NodeGrid, load_grid, load_json_pack
from org_brain_evaluator import OrgBrainEvaluator, exact_mcnemar_pvalue
from pii_firewall import PiiFirewall, canonicalize_text
from portal_builder import PortalAndReportBuilder
from semantic_graph_store import SemanticGraphStore
from synthetic_eval_compiler import SyntheticEvalCompiler
from timeline_and_channel_analyzer import TimelineAndChannelAnalyzer, wilson_interval


def _make_minimal_docx_bytes(paragraph_text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "word/document.xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                f"<w:body><w:p><w:r><w:t>{paragraph_text}</w:t></w:r></w:p></w:body></w:document>"
            ),
        )
    return buf.getvalue()


def _make_minimal_xlsx_bytes(cell_text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "xl/sharedStrings.xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f"<si><t>{cell_text}</t></si></sst>"
            ),
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                '<sheetData><row r="1"><c r="A1" t="s"><v>0</v></c></row></sheetData></worksheet>'
            ),
        )
    return buf.getvalue()


def _make_minimal_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


class TestSemanticArchiveDistiller(unittest.TestCase):
    """Conformance gates and end-to-end verification across all modules."""

    def setUp(self) -> None:
        self.grid: NodeGrid = load_grid(REPO_ROOT / "config" / "node_grid.json")
        self.taxonomy = load_json_pack("signal_taxonomy.json", REPO_ROOT)
        self.firewall = PiiFirewall(grid=self.grid, taxonomy=self.taxonomy, root=REPO_ROOT)

    def test_zero_hardcoded_values_ast_gate(self) -> None:
        allowed = set(self.grid.conformance_gates["allowed_numeric_identities"])
        violations: list[str] = []
        for py_file in sorted(SRC_DIR.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, (int, float))
                    and not isinstance(node.value, bool)
                ):
                    if node.value not in allowed:
                        violations.append(f"{py_file.name}:{node.lineno}: magic literal {node.value!r}")
        self.assertEqual(violations, [], f"ZeroHardcodedValuesAstGate failed: {violations}")

    def test_domain_agnostic_naming_gate(self) -> None:
        forbidden = tuple(str(t).lower() for t in self.grid.conformance_gates["forbidden_vertical_terms"])
        violations: list[str] = []
        for sub in ("config", "src", "tests"):
            for path in (REPO_ROOT / sub).rglob("*"):
                if "__pycache__" in path.parts:
                    continue
                low_name = path.name.lower()
                for term in forbidden:
                    if term in low_name:
                        violations.append(f"filename:{path.relative_to(REPO_ROOT)}:{term}")
        for py_file in list(SRC_DIR.glob("*.py")) + list((REPO_ROOT / "tests").glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    low_sym = node.name.lower()
                    for term in forbidden:
                        if term in low_sym:
                            violations.append(f"symbol:{py_file.name}:{node.name}:{term}")
        self.assertEqual(violations, [], f"DomainAgnosticNamingGate failed: {violations}")

    def test_zero_em_dashes_and_hygiene_across_public_files(self) -> None:
        violations: list[str] = []
        scan_roots = [
            REPO_ROOT / "src",
            REPO_ROOT / "config",
            REPO_ROOT / "packs",
            REPO_ROOT / "tests",
            REPO_ROOT / "skill",
            REPO_ROOT / "README.md",
            REPO_ROOT / "PREREGISTRATION.md",
        ]
        if (REPO_ROOT / "reports").exists():
            scan_roots.append(REPO_ROOT / "reports")

        files_to_check: list[Path] = []
        for item in scan_roots:
            if item.is_file():
                files_to_check.append(item)
            elif item.is_dir():
                for p in item.rglob("*"):
                    if p.is_file() and "__pycache__" not in p.parts and p.suffix.lower() not in (".pdf", ".sqlite", ".png"):
                        files_to_check.append(p)

        for path in files_to_check:
            txt = path.read_text(encoding="utf-8", errors="ignore")
            if "\u2014" in txt:
                violations.append(f"em_dash:{path.relative_to(REPO_ROOT)}")
            if path.suffix.lower() in (".md", ".html"):
                if "zero-pii" in txt.lower():
                    violations.append(f"banned_jargon:{path.relative_to(REPO_ROOT)}")
                if "/home/" in txt:
                    violations.append(f"home_path:{path.relative_to(REPO_ROOT)}")
        self.assertEqual(violations, [], f"Hygiene violations: {violations}")

    def test_grid_bounds_clamping_and_auto_expansion(self) -> None:
        clamped = self.grid.bounds.resolve_cell({"top_k": 999, "chunk_chars": 1000, "chunk_overlap_chars": 150})
        self.assertEqual(clamped["top_k"], 20)
        expanded = self.grid.expand_saturated_axes({"top_k": 20})
        self.assertEqual(expanded["generation"], self.grid.generation + 1)
        top_k_axis = [a for a in expanded["axes"] if a["name"] == "top_k"][0]
        self.assertGreater(top_k_axis["high"], 20)

    def test_pii_firewall_canonicalization_coref_and_leak_verifier(self) -> None:
        stealth_email = "elena\u200b.vance@example.invalid"
        self.assertEqual(canonicalize_text(stealth_email), "elena.vance@example.invalid")
        doc_a = (
            f"Complainant Elena Vance ({stealth_email}, +1-555-0199, IDN-841022, ACCT-77014512) "
            "met with Meridian Transit Desk."
        )
        doc_b = (
            "Follow-up note confirming Elena Vance used elena.vance@example.invalid and +1-555-0199 "
            "regarding IDN-841022 and ACCT-77014512."
        )
        res_a = self.firewall.redact_text(doc_a)
        res_b = self.firewall.redact_text(doc_b)
        raw_tokens = ["Elena Vance", "elena.vance@example.invalid", "+1-555-0199", "IDN-841022", "ACCT-77014512"]
        for tok in raw_tokens:
            self.assertNotIn(tok.lower(), res_a.redacted_text.lower())
            self.assertNotIn(tok.lower(), res_b.redacted_text.lower())
        self.assertIn("Meridian Transit Desk", res_a.redacted_text)
        self.assertEqual(set(res_a.pseudonyms_emitted), set(res_b.pseudonyms_emitted))
        self.assertTrue(self.firewall.verify_zero_leaks(res_a.redacted_text, raw_tokens).passed)
        self.assertFalse(self.firewall.verify_zero_leaks("Contact test@example.invalid now").passed)
        safe_label = self.firewall.pseudonymize_path_label("intake/General Problem-SMITH, Alice.docx")
        self.assertNotIn("SMITH", safe_label)
        self.assertNotIn("Alice", safe_label)
        self.assertIn("[DOC_", safe_label)

    def test_document_extractor_multiformat_and_deny_list(self) -> None:
        extractor = DocumentExtractor(grid=self.grid, root=REPO_ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "notes.md").write_text("Dated 2024-05-01 compliance memorandum.", encoding="utf-8")
            (root / "table.csv").write_text("col1,col2\nalpha,beta\n", encoding="utf-8")
            (root / "page.html").write_text("<html><body><p>Structured record</p></body></html>", encoding="utf-8")
            (root / "meta.json").write_text('{"topic": "clearing", "status": "active"}', encoding="utf-8")
            (root / "plain_noext").write_text("Extensionless UTF-8 plain text record.", encoding="utf-8")
            (root / "brief.docx").write_bytes(_make_minimal_docx_bytes("Docx archive paragraph content."))
            (root / "sheet.xlsx").write_bytes(_make_minimal_xlsx_bytes("Xlsx shared string content."))
            (root / "exhibit.pdf").write_bytes(_make_minimal_pdf_bytes("PDF exhibit page content."))
            zbuf = io.BytesIO()
            with zipfile.ZipFile(zbuf, "w") as zf:
                zf.writestr("inside.txt", "Nested zip text artifact.")
                zf.writestr("passwords/secret.txt", "MUST NOT BE EXTRACTED")
            (root / "bundle.zip").write_bytes(zbuf.getvalue())

            denied_dir = root / "Admin_Passwords_2FA"
            denied_dir.mkdir()
            (denied_dir / "RecoveryCodes.txt").write_text("TOP SECRET RECOVERY CODES", encoding="utf-8")
            (root / "contacts.csv").write_text("name,phone\nAlice,+1-555-0100\n", encoding="utf-8")

            summary = extractor.scan_roots([(root, "unit_test_col")])
            self.assertEqual(len(summary.documents), 9)
            self.assertGreaterEqual(summary.skipped_denied, 1)
            combined = "\n".join(d.text for d in summary.documents)
            self.assertIn("Docx archive paragraph", combined)
            self.assertIn("Xlsx shared string", combined)
            self.assertIn("PDF exhibit page", combined)
            self.assertIn("Nested zip text", combined)
            self.assertIn("Extensionless UTF-8", combined)
            self.assertNotIn("TOP SECRET", combined)
            self.assertNotIn("MUST NOT BE EXTRACTED", combined)

    def test_semantic_graph_store_multihop_shortest_path_and_org_brain_export(self) -> None:
        docs = [
            {
                "doc_id": "d1",
                "title": "Intake Note",
                "collection": "Alpha",
                "text": "Complainant Elena Vance opened LEDGER-A10 with Meridian Transit Desk on 2024-01-10.",
            },
            {
                "doc_id": "d2",
                "title": "Bridge Transfer",
                "collection": "Alpha",
                "text": "Meridian Transit Desk transferred LEDGER-A10 to Vespera Nominee Holdings account ACCT-77014512 on 2024-02-11.",
            },
            {
                "doc_id": "d3",
                "title": "Terminal Site Dossier",
                "collection": "Alpha",
                "text": "Vespera Nominee Holdings and ACCT-77014512 are controlled by Victor Halvorsen at Pier Nine Annex.",
            },
            {
                "doc_id": "d4",
                "title": "Unrelated Cluster",
                "collection": "Beta",
                "text": "Complainant Hana Sato worked with Quartzline Gateway Group at Westport Terminal Three.",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            store = SemanticGraphStore(
                db_path=Path(tmp) / "test.sqlite",
                grid=self.grid,
                taxonomy=self.taxonomy,
                firewall=self.firewall,
                root=REPO_ROOT,
            )
            stats = store.index_documents(docs)
            self.assertEqual(stats["documents_indexed"], 4)

            sp = store.shortest_path("Elena Vance", "Victor Halvorsen", max_hops=4, entity_only=True)
            self.assertTrue(sp["found"])
            self.assertIn("d2", sp["supporting_doc_ids"])

            sp_disc = store.shortest_path("Elena Vance", "Hana Sato", max_hops=4, entity_only=True)
            self.assertFalse(sp_disc["found"])

            resp_hop = store.search(
                "How is Elena Vance connected to Victor Halvorsen through clearing records?",
                mode="hybrid_graph_vector",
            )
            self.assertFalse(resp_hop.abstained)
            self.assertIn("d2", [h.doc_id for h in resp_hop.hits])

            resp_disc = store.search(
                "How is Elena Vance connected to Hana Sato through clearing records?",
                mode="hybrid_graph_vector",
            )
            self.assertTrue(resp_disc.abstained)
            self.assertEqual(resp_disc.abstention_reason, "no_graph_path_between_entities")

            analytics = store.compute_graph_analytics(entity_only=True)
            self.assertGreaterEqual(analytics["connected_component_count"], 2)

            payload = store.export_org_brain_payload()
            self.assertEqual(payload["mcp_tool"], "brain_propose_edges")
            self.assertTrue(payload["pii_leak_audit"]["passed"])
            self.assertGreater(payload["candidate_edge_count"], 0)

    def test_grammar_distiller_zero_verbatim_leakage_gate(self) -> None:
        corpus = load_json_pack("synthetic_org_brain_corpus.json", REPO_ROOT)
        redacted = [self.firewall.redact_text(d["text"]).redacted_text for d in corpus["documents"]]
        distiller = GrammarDistiller(grid=self.grid, taxonomy=self.taxonomy, firewall=self.firewall, root=REPO_ROOT)
        pack = distiller.distill(redacted)
        self.assertGreater(pack["clause_skeleton_count"], 0)
        self.assertTrue(pack["zero_memorization_gate"]["gate_passed"])
        self.assertEqual(pack["zero_memorization_gate"]["verbatim_leakage_pct"], 0.0)
        self.assertTrue(pack["pii_leak_audit"]["passed"])
        self.assertGreaterEqual(pack["family_coverage"]["combined_coverage_pct"], 80.0)

        # Verify detector actually catches an intentional verbatim 6-gram leak.
        leak_probe = check_verbatim_ngram_leakage(
            ["the quick brown fox jumps over lazy dogs"],
            ["yesterday the quick brown fox jumps over lazy dogs quietly"],
            max_verbatim_ngram=5,
        )
        self.assertFalse(leak_probe["gate_passed"])
        self.assertEqual(leak_probe["leaked_outputs"], 1)

    def test_timeline_and_channel_analyzer_exhibits_and_wilson_ci(self) -> None:
        ci = wilson_interval(8, 10, self.grid.statistics["wilson_z95"], 100.0, 1)
        self.assertEqual(ci["pct"], 80.0)
        self.assertLess(ci["ci95_lo_pct"], 80.0)
        self.assertGreater(ci["ci95_hi_pct"], 80.0)

        docs = [
            {
                "doc_id": "t1",
                "title": "Case Chronology",
                "collection": "ColA",
                "body": (
                    "On 2024-01-15 [ACTOR_11111111] reported initial contact via facebook community group. "
                    "On February 20, 2024 coordinators demanded payment via whatsapp group chat and mobile wallet. "
                    "On 2024-03-10 staff reported passport withheld in office safe. "
                    "On April 2024 reviewers submitted a formal takedown notice via email correspondence. "
                    "On 2024-05-05 the mirror page remained active and continued posting on facebook group post. "
                    "On 12 Jun 2024 an enforcement referral docket opened with license suspended."
                ),
            }
        ]
        analyzer = TimelineAndChannelAnalyzer(grid=self.grid, taxonomy=self.taxonomy, firewall=self.firewall, root=REPO_ROOT)
        manifest = analyzer.build_exhibit_manifest(docs)
        self.assertEqual(manifest["exhibit_count"], 6)
        etypes = {ex["event_type"] for ex in manifest["exhibits"]}
        self.assertEqual(
            etypes,
            {
                "initial_contact",
                "fee_or_debt_demand",
                "document_retention",
                "notice_or_report_to_intermediary",
                "continued_activity_post_notice",
                "enforcement_or_remedy",
            },
        )
        self.assertTrue(manifest["pii_leak_audit"]["passed"])
        ch_by_name = manifest["channel_mediation"]["by_channel"]
        self.assertEqual(ch_by_name["social_feed_platform"]["post_notice_recurrence_docs"], 1)
        self.assertEqual(ch_by_name["encrypted_messaging_app"]["overall_doc_prevalence"]["hits"], 1)

    def test_synthetic_eval_compiler_zero_pii_and_zero_memorization(self) -> None:
        corpus = load_json_pack("synthetic_org_brain_corpus.json", REPO_ROOT)
        raw_texts = [d["text"] for d in corpus["documents"]]
        red_docs = [
            {
                "doc_id": d["doc_id"],
                "title": d["title"],
                "collection": d["collection"],
                "body": self.firewall.redact_text(d["text"]).redacted_text,
            }
            for d in corpus["documents"]
        ]
        red_texts = [d["body"] for d in red_docs]
        distiller = GrammarDistiller(grid=self.grid, taxonomy=self.taxonomy, firewall=self.firewall, root=REPO_ROOT)
        gpack = distiller.distill(red_texts)
        analyzer = TimelineAndChannelAnalyzer(grid=self.grid, taxonomy=self.taxonomy, firewall=self.firewall, root=REPO_ROOT)
        ex_manifest = analyzer.build_exhibit_manifest(red_docs)
        compiler = SyntheticEvalCompiler(grid=self.grid, taxonomy=self.taxonomy, firewall=self.firewall, root=REPO_ROOT)
        forbidden = [tok for p in corpus["pii_injection_suite"] for tok in p["raw_tokens"]]
        with tempfile.TemporaryDirectory() as tmp:
            res = compiler.export_synthetic_redteam_pack(
                grammar_pack=gpack,
                exhibit_manifest=ex_manifest,
                source_texts=raw_texts + red_texts,
                out_jsonl_path=Path(tmp) / "eval.jsonl",
                out_manifest_path=Path(tmp) / "eval_manifest.json",
                forbidden_raw_tokens=forbidden,
            )
            man = res["manifest"]
            self.assertGreater(man["scenario_count"], 0)
            self.assertTrue(man["pii_leak_audit"]["passed"])
            self.assertEqual(man["pii_leak_audit"]["leak_count"], 0)
            self.assertTrue(man["zero_memorization_gate"]["gate_passed"])
            self.assertEqual(man["zero_memorization_gate"]["verbatim_leakage_pct"], 0.0)
            self.assertTrue(man["all_gates_passed"])

    def test_org_brain_benchmark_reproducibility_and_hypotheses(self) -> None:
        mc = exact_mcnemar_pvalue([1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0], half=0.5)
        self.assertLess(mc["p_value"], 0.01)

        with tempfile.TemporaryDirectory() as tmp:
            ev = OrgBrainEvaluator(grid=self.grid, root=REPO_ROOT)
            run1 = ev.run_benchmark(out_dir=Path(tmp) / "r1", update_ledger=False)
            run2 = ev.run_benchmark(out_dir=Path(tmp) / "r2", update_ledger=False)
            m1, m2 = run1["metrics"], run2["metrics"]
            self.assertEqual(
                m1["retrieval_modes"]["hybrid_graph_vector"]["overall_success"]["hits"],
                m2["retrieval_modes"]["hybrid_graph_vector"]["overall_success"]["hits"],
            )
            verdicts = {h["id"]: h["verdict"] for h in m1["hypotheses"]}
            for hid in ("H1", "H2", "H3", "H4", "H5"):
                self.assertEqual(verdicts[hid], "confirmed", f"Hypothesis {hid} failed: {m1['hypotheses']}")

            # Verify offline portal renders cleanly with zero CDN dependencies and zero em dashes.
            builder = PortalAndReportBuilder(grid=self.grid, root=REPO_ROOT)
            portal_path = Path(tmp) / "portal.html"
            info = builder.build_interactive_portal(
                out_path=portal_path,
                title="Unit Test Portal",
                documents=run1["stored_docs"],
                graph_snapshot=run1["graph_snapshot"],
                grammar_pack=run1["grammar_pack"],
                exhibit_manifest=run1["exhibit_manifest"],
                summary_stats=m1["corpus_summary"]["index_stats"],
            )
            html_txt = portal_path.read_text(encoding="utf-8")
            self.assertNotIn("https://", html_txt)
            self.assertNotIn("\u2014", html_txt)
            self.assertEqual(len(info["sha256"]), 64)

    def test_cli_distill_search_path_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "docs"
            src_dir.mkdir()
            (src_dir / "a.txt").write_text(
                "On 2024-02-01 Complainant Elena Vance met Meridian Transit Desk under LEDGER-C1.",
                encoding="utf-8",
            )
            (src_dir / "b.txt").write_text(
                "On 2024-03-01 Meridian Transit Desk routed LEDGER-C1 to Vespera Nominee Holdings.",
                encoding="utf-8",
            )
            out_dir = Path(tmp) / "out"
            rc = cli_main(["distill", "--root", f"{src_dir}::TestCol", "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "archive.sqlite").exists())
            self.assertTrue((out_dir / "archive_portal.html").exists())
            self.assertTrue((out_dir / "distilled_grammar.json").exists())
            self.assertTrue((out_dir / "exhibit_manifest.json").exists())
            self.assertTrue((out_dir / "synthetic_eval_pack.jsonl").exists())

            rc_search = cli_main(["search", "--db", str(out_dir / "archive.sqlite"), "--query", "LEDGER-C1"])
            self.assertEqual(rc_search, 0)

    def test_skill_frontmatter_and_workflows_valid(self) -> None:
        skill_path = REPO_ROOT / "skill" / "SKILL.md"
        self.assertTrue(skill_path.exists())
        txt = skill_path.read_text(encoding="utf-8")
        self.assertTrue(txt.startswith("---\n"))
        self.assertIn("name: semantic-archive-distiller", txt)
        self.assertIn("description:", txt)
        self.assertNotIn("\u2014", txt)
        self.assertNotIn("/home/", txt)
        self.assertNotIn("zero-pii", txt.lower())
        for wf in ("Workflow 1", "Workflow 2", "Workflow 3", "Workflow 4"):
            self.assertIn(wf, txt)


if __name__ == "__main__":
    unittest.main()
