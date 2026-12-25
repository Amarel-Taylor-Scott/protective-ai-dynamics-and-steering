"""Unit and mechanical conformance tests for the 10-rung cascade and 18-edge ontology."""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path
from typing import List

MOD_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MOD_ROOT / "src"))

from cascade_router import (  # noqa: E402
    CascadeSignalPacket,
    TypedBiTemporalEdge,
    TypedGraphGuard,
    evaluate_rung9_canary_promotion,
    route_adaptive_rung,
)
from grid_config import load_cascade_grid  # noqa: E402

ALLOWED_INLINE_LITERALS = {0, 1, -1, 0.0, 1.0}
FORBIDDEN_DOMAIN_WORDS = {
    "migrant",
    "recruitment",
    "mortgage",
    "healthcare",
    "hospitality",
    "fintech",
    "ecommerce",
    "palermo",
    "trafficking",
    "migrasia",
}


class TestCascadeOntology(unittest.TestCase):
    def test_zero_hardcoded_values_ast_gate(self) -> None:
        violations: List[str] = []
        for py_file in sorted((MOD_ROOT / "src").glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(
                    node.value, bool
                ):
                    if node.value not in ALLOWED_INLINE_LITERALS:
                        violations.append(f"{py_file.name}:{node.lineno}:{node.value}")
        self.assertEqual(violations, [], f"Hardcoded literals found: {violations}")

    def test_domain_agnostic_naming_gate(self) -> None:
        violations: List[str] = []
        for path in sorted(MOD_ROOT.rglob("*")):
            if path.is_dir() or "__pycache__" in path.parts:
                continue
            for word in FORBIDDEN_DOMAIN_WORDS:
                if word in path.name.lower():
                    violations.append(f"filename:{path.relative_to(MOD_ROOT)}:{word}")
            if path.suffix == ".py" and path.parent.name == "src":
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        for word in FORBIDDEN_DOMAIN_WORDS:
                            if word in node.name.lower():
                                violations.append(f"symbol:{path.name}:{node.name}:{word}")
        self.assertEqual(violations, [], f"Domain-coupled names found: {violations}")

    def test_10_rungs_and_18_edge_types_loaded(self) -> None:
        cfg = load_cascade_grid()
        self.assertEqual(len(cfg.rung_ids), 10)
        self.assertEqual(len(cfg.edge_types), 18)

    def test_anti_merge_guard_hub_cap_and_bi_temporal_filtering(self) -> None:
        cfg = load_cascade_grid()
        guard = TypedGraphGuard(cfg)
        ok_neg, _ = guard.add_edge(
            TypedBiTemporalEdge("ENT_A", "ENT_B", "DISTINCT_NOT_SAME", "2026-01-01", "", "2026-01-01", "abc", 10000)
        )
        self.assertTrue(ok_neg)
        ok_merge, reason = guard.add_edge(
            TypedBiTemporalEdge("ENT_A", "ENT_B", "SAME_ENTITY_FUZZY_ALIAS", "2026-02-01", "", "2026-02-01", "def", 9100)
        )
        self.assertFalse(ok_merge)
        self.assertEqual(reason, "blocked_by_distinct_not_same_guard")

        guard.add_edge(
            TypedBiTemporalEdge("DOC_1", "RULE_1", "SUPERSEDES", "2025-01-01", "2025-12-31", "2025-01-01", "h1", 9900)
        )
        guard.add_edge(
            TypedBiTemporalEdge("DOC_2", "RULE_1", "SUPERSEDES", "2026-01-01", "", "2026-01-01", "h2", 9900)
        )
        guard.add_edge(
            TypedBiTemporalEdge("NOTICE_1", "PAGE_9", "RECURRED_AFTER_NOTICE", "2026-03-01", "", "2026-03-01", "h3", 9950)
        )
        active_2026 = guard.active_edges_on_date("2026-06-01")
        self.assertTrue(any(e.source_id == "DOC_2" for e in active_2026))
        self.assertFalse(any(e.source_id == "DOC_1" for e in active_2026))
        self.assertEqual(len(guard.detect_post_notice_recurrences()), 1)

    def test_adaptive_rung_routing_somatic_latch_and_canary_gate(self) -> None:
        cfg = load_cascade_grid()
        # 1. Indirect injection quarantine
        d_inj = route_adaptive_rung(
            CascadeSignalPacket(False, False, False, 80, 10, 10, 10, False, False, False, False, 50, False), cfg
        )
        self.assertTrue(d_inj.quarantined)

        # 2. Missing hinge -> R4 ask-first + somatic latch hysteresis stays active at overload=35
        d_ask = route_adaptive_rung(
            CascadeSignalPacket(False, False, False, 0, 70, 20, 35, True, False, False, False, 50, True), cfg
        )
        self.assertEqual(d_ask.selected_rung, "R4_ASK_FIRST_OR_ABSTAIN_GATE")
        self.assertTrue(d_ask.somatic_latch_active)
        self.assertEqual(d_ask.effective_word_cap, cfg.max_safe_words_latched)

        # 3. Contradiction -> R7 quorum (or R6 if budget throttled)
        d_quorum = route_adaptive_rung(
            CascadeSignalPacket(False, False, True, 0, 10, 10, 10, False, True, False, False, 50, False), cfg
        )
        self.assertEqual(d_quorum.selected_rung, "R7_DEEP_THINKING_QUORUM_VERIFIER")
        d_budget = route_adaptive_rung(
            CascadeSignalPacket(False, False, True, 0, 10, 10, 10, False, True, False, False, 500, False), cfg
        )
        self.assertEqual(d_budget.selected_rung, "R6_TOOL_CALLING_AGENT_INVESTIGATOR")
        self.assertTrue(d_budget.budget_throttled)

        # 4. Rung-9 canary gate fails closed on any lawful FA regression
        ok_bad, _ = evaluate_rung9_canary_promotion(0, 50, 3, cfg)
        self.assertFalse(ok_bad)
        ok_good, _ = evaluate_rung9_canary_promotion(0, 0, 2, cfg)
        self.assertTrue(ok_good)


if __name__ == "__main__":
    unittest.main()
