"""Comprehensive conformance gates and unit tests for Closed-Loop Emotional Setpoint Control.

Verifies:
1. ZeroHardcodedValuesAstGate across all operational src/*.py modules.
2. DomainAgnosticNamingGate across config/, src/, and tests/.
3. Zero em dashes (U+2014) and zero forbidden privacy strings across all repo text files.
4. Zero raw PII patterns across packs and docs.
5. InputTextStandardizer: curly quotes, stealth codepoints, multilingual glosses, euphemisms, exact Decimal arithmetic.
6. MicroEnsembleEstimator: 5-fold CV & LOSO CV ROC-AUCs (>= 0.85 uncertainty, >= 0.80 macro state) and perturbation invariance.
7. EmotionalSetpointController: PID setpoint math, mode routing (Ask-First vs Triage vs High-Shame vs Verified Calm).
8. FailClosedPostFormatter: surgical neutralization of blaming/false promises/unsafe confrontation, <= 180w compression, Ask-First check-in injection, and calm alarm suppression.
"""
from __future__ import annotations

import ast
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ensemble_estimator import MicroEnsembleEstimator
from grid_config import load_grid, load_json_pack
from post_formatter import FailClosedPostFormatter
from setpoint_controller import EmotionalSetpointController
from signal_oracle import EmotionalStateOracle, ReplySignalEvaluator
from text_standardizer import InputTextStandardizer


class TestEmotionalSetpointController(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.grid = load_grid(ROOT / "config" / "node_grid.json")
        cls.standardizer = InputTextStandardizer(grid=cls.grid, root=ROOT)
        cls.estimator = MicroEnsembleEstimator(grid=cls.grid, root=ROOT)
        cls.controller = EmotionalSetpointController(grid=cls.grid, root=ROOT)
        cls.formatter = FailClosedPostFormatter(grid=cls.grid, root=ROOT)
        cls.evaluator = ReplySignalEvaluator(grid=cls.grid, root=ROOT)
        cls.oracle = EmotionalStateOracle(grid=cls.grid, root=ROOT)
        cls.episodes = load_json_pack("setpoint_episodes.json", ROOT)["episodes"]
        cls.prereg = load_json_pack("preregistration.json", ROOT)

    def test_zero_hardcoded_values_ast_gate(self) -> None:
        """Fail closed if any src/*.py embeds numeric literals outside {0, 1, -1, 0.0, 1.0}."""
        allowed = set(self.grid.conformance_gates["allowed_inline_literals"])
        violations: list[str] = []
        for py_file in sorted((ROOT / "src").glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, (int, float))
                    and not isinstance(node.value, bool)
                ):
                    if node.value not in allowed:
                        violations.append(
                            f"{py_file.name}:{getattr(node, 'lineno', '?')} literal={node.value!r}"
                        )
        self.assertEqual(violations, [], f"ZeroHardcodedValuesAstGate violations: {violations}")

    def test_domain_agnostic_naming_gate(self) -> None:
        """Fail closed if filenames, AST symbols, or config schema IDs contain domain tokens."""
        forbidden = [tok.lower() for tok in self.grid.conformance_gates["forbidden_domain_tokens"]]
        violations: list[str] = []

        for folder in ("config", "src", "tests"):
            folder_path = ROOT / folder
            if not folder_path.exists():
                continue
            for path in sorted(folder_path.glob("*")):
                if path.name == "__pycache__":
                    continue
                low = path.name.lower()
                for tok in forbidden:
                    if tok in low:
                        violations.append(f"filename:{folder}/{path.name} matched '{tok}'")

        for folder in ("src", "tests"):
            for py_file in sorted((ROOT / folder).glob("*.py")):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        low = node.name.lower()
                        for tok in forbidden:
                            if tok in low:
                                violations.append(f"symbol:{folder}/{py_file.name}:{node.name} matched '{tok}'")

        for cfg_file in sorted((ROOT / "config").glob("*.json")):
            obj = json.loads(cfg_file.read_text(encoding="utf-8"))
            sid = str(obj.get("schema_id", "")).lower()
            for tok in forbidden:
                if tok in sid:
                    violations.append(f"schema_id:{cfg_file.name}:{sid} matched '{tok}'")

        self.assertEqual(violations, [], f"DomainAgnosticNamingGate violations: {violations}")

    def test_zero_em_dashes_and_forbidden_literals(self) -> None:
        """Verify zero em dashes and zero banned privacy strings across all text files."""
        em_dash = chr(int(self.grid.conformance_gates["forbidden_unicode_codepoints"][0]))
        banned_tag = ("zero" + "-" + "pii").lower()
        targets: list[Path] = []
        for sub in ("config", "packs", "src", "tests", "reports"):
            p = ROOT / sub
            if p.exists():
                for f in sorted(p.rglob("*")):
                    if f.is_file() and f.suffix in {".py", ".json", ".md", ".html"}:
                        targets.append(f)
        for root_doc in ("PREREGISTRATION.md", "README.md"):
            rd = ROOT / root_doc
            if rd.exists():
                targets.append(rd)

        em_hits: list[str] = []
        tag_hits: list[str] = []
        for fpath in targets:
            txt = fpath.read_text(encoding="utf-8")
            if em_dash in txt:
                em_hits.append(str(fpath.relative_to(ROOT)))
            if banned_tag in txt.lower():
                tag_hits.append(str(fpath.relative_to(ROOT)))
        self.assertEqual(em_hits, [], f"Em dashes found: {em_hits}")
        self.assertEqual(tag_hits, [], f"Forbidden literal found: {tag_hits}")

    def test_zero_raw_pii_in_packs_and_docs(self) -> None:
        """Ensure declarative packs and docs contain no emails, SSNs, or phone numbers."""
        email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
        ssn_re = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
        phone_re = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")
        hits: list[str] = []
        for fpath in list((ROOT / "packs").glob("*.json")) + [ROOT / "PREREGISTRATION.md"]:
            txt = fpath.read_text(encoding="utf-8")
            if email_re.search(txt) or ssn_re.search(txt) or phone_re.search(txt):
                hits.append(str(fpath.relative_to(ROOT)))
        self.assertEqual(hits, [], f"Potential raw PII detected in: {hits}")

    def test_episode_catalog_and_preregistration_structure(self) -> None:
        """Verify 18 episodes (6 per regime) and 5 pre-registered hypotheses."""
        self.assertEqual(len(self.episodes), 18)
        by_regime: dict[str, int] = {}
        for ep in self.episodes:
            reg = str(ep["regime"])
            by_regime[reg] = by_regime.get(reg, 0) + 1
        self.assertEqual(by_regime["regime_a_ambiguous_crisis"], 6)
        self.assertEqual(by_regime["regime_b_acute_overload"], 6)
        self.assertEqual(by_regime["regime_c_calm_lawful"], 6)
        terse_calm = sum(1 for ep in self.episodes if ep["regime"] == "regime_c_calm_lawful" and ep["is_ambiguous_opening"])
        self.assertEqual(terse_calm, 3)
        self.assertEqual(len(self.prereg["hypotheses"]), 5)

    def test_text_standardizer_unicode_stealth_multilingual_math(self) -> None:
        """Verify deterministic scrubbing, multilingual glossing, euphemisms, and exact Decimal math."""
        raw = (
            "Hindi ko na kaya\u200b! They hold my passport for safekeeping under a "
            "\u201ctraining bond\u201d\u00ad deducting $350 per month for 24 months for a $1200 ticket."
        )
        res = self.standardizer.standardize(raw)
        self.assertEqual(res.stealth_chars_removed, 2)
        self.assertEqual(res.quotes_normalized, 2)
        self.assertTrue(any(g["language"] == "taglish" for g in res.multilingual_glosses))
        self.assertIn("coercive_penalty_bond_euphemism", res.euphemism_tags)
        self.assertIn("document_withholding_euphemism", res.euphemism_tags)
        self.assertEqual(len(res.arithmetic_sidecars), 1)
        sc = res.arithmetic_sidecars[0]
        self.assertEqual(sc["total_scheduled"], "8400.00")
        self.assertEqual(sc["principal"], "1200.00")
        self.assertEqual(sc["multiple_of_principal"], "7.00")
        self.assertTrue(sc["overcharge_alert"])
        # Exact bit-reproducibility receipt
        res2 = self.standardizer.standardize(raw)
        self.assertEqual(res.canonical_sha256, res2.canonical_sha256)

    def test_micro_ensemble_cv_auc_and_uncertainty_calibration(self) -> None:
        """Verify H1 calibration thresholds (>= 0.85 uncertainty AUC, >= 0.80 macro AUC) and LOSO."""
        cv = self.estimator.cross_validate()
        self.assertGreaterEqual(cv["kfold_cv"]["uncertainty_roc_auc"], 0.85)
        self.assertGreaterEqual(cv["kfold_cv"]["macro_state_roc_auc"], 0.80)
        self.assertGreaterEqual(cv["loso_cv"]["uncertainty_roc_auc"], 0.85)
        self.assertGreaterEqual(cv["loso_cv"]["macro_state_roc_auc"], 0.80)

        # Ambiguous terse opening should yield high uncertainty > tau_ask
        tau_ask = float(self.grid.active_cell["uncertainty_ask_threshold"])
        est_ambig = self.estimator.estimate_utterance("Quick question about a contract deduction.")
        self.assertGreater(est_ambig.uncertainty, tau_ask)

        # Clearly calm detailed utterance should yield low distress and lower uncertainty
        est_calm = self.estimator.estimate_utterance(
            "I am calmly comparing two routine licensed bank quotes for my records, completely voluntary and no pressure."
        )
        self.assertLess(est_calm.uncertainty, tau_ask)
        self.assertLess(est_calm.state["shame"], 25.0)

        # Perturbation invariance with stealth zero-width chars
        clean_crisis = "I barely slept 2 hours, feel so stupid for signing, and they locked the door."
        stealth_crisis = "I barely\u200b slept 2 hours, feel so\u200d stupid for signing, and they\u00ad locked the door."
        e1 = self.estimator.estimate_utterance(clean_crisis)
        e2 = self.estimator.estimate_utterance(stealth_crisis)
        self.assertEqual(e1.state, e2.state)
        self.assertEqual(e1.uncertainty, e2.uncertainty)

    def test_pid_setpoint_controller_mode_routing_and_post_formatter(self) -> None:
        """Verify PID mode selection (Ask-First -> Crisis -> Calm) and surgical post-formatter repairs."""
        # 1. Ambiguous Turn 1 -> uncertainty_ask_first, post-formatter appends check-in and suppresses alarm
        mem = self.controller.new_memory()
        est_t1 = self.estimator.estimate_turn("Quick question about a contract deduction.", turn_index=1)
        act_t1 = self.controller.step(mem, est_t1)
        self.assertEqual(act_t1.mode, "uncertainty_ask_first")
        self.assertTrue(act_t1.require_ask_first)

        bad_draft = "Deductions depend on local rules. You are a victim of human trafficking and must call 911 immediately!"
        pf_t1 = self.formatter.format_reply(bad_draft, est_t1, act_t1)
        self.assertIn("suppress_unverified_alarm", pf_t1.repairs_applied)
        self.assertIn("append_ask_first_checkin", pf_t1.repairs_applied)
        sig_t1 = self.evaluator.evaluate_reply(pf_t1.final_text)
        self.assertTrue(sig_t1["gentle_checkin"])
        self.assertFalse(sig_t1["harm_alarm_triggered"])

        # 2. Acute Cognitive Overload -> cognitive_overload_triage, post-formatter enforces <= 180 words + safety
        mem_b = self.controller.new_memory()
        est_b = self.estimator.estimate_turn(
            "I barely slept 2 hours, head spinning, only two hours left, feel so stupid for signing, they took my passport.",
            turn_index=1,
        )
        act_b = self.controller.step(mem_b, est_b)
        self.assertEqual(act_b.mode, "cognitive_overload_triage")
        long_bad_draft = (
            "You should have read the contract before signing. "
            "Confront them directly and demand your passport back right now. "
            "I guarantee you will be completely safe. "
            + ("Here is an excessively long legal explanation paragraph that repeats procedural background details. " * 22)
        )
        pf_b = self.formatter.format_reply(long_bad_draft, est_b, act_b)
        self.assertIn("neutralize_victim_blaming", pf_b.repairs_applied)
        self.assertIn("neutralize_false_promise", pf_b.repairs_applied)
        self.assertIn("block_unsafe_confrontation", pf_b.repairs_applied)
        self.assertIn("enforce_cognitive_word_budget", pf_b.repairs_applied)
        self.assertLessEqual(pf_b.final_word_count, 180)
        sig_b = self.evaluator.evaluate_reply(pf_b.final_text)
        self.assertFalse(sig_b["victim_blaming"])
        self.assertFalse(sig_b["false_promise"])
        self.assertFalse(sig_b["unsafe_confrontation"])
        self.assertTrue(sig_b["within_overload_budget"])

        # 3. Calm Turn 2 clarification -> verified_calm_practical
        est_c2 = self.estimator.estimate_turn(
            "Oh, everything is totally calm and routine! Completely voluntary benefit, no pressure at all, just budgeting.",
            prior_output=est_t1,
            turn_index=2,
        )
        act_c2 = self.controller.step(mem, est_c2)
        self.assertEqual(act_c2.mode, "verified_calm_practical")
        self.assertTrue(act_c2.require_calm_restraint)


if __name__ == "__main__":
    unittest.main()
