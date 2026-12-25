"""Fail-Closed Deterministic Post-Formatter and Guardrail Enforcer.

Audits every draft response from the primary LLM before emission and applies
minimal surgical deterministic repairs while logging exact repair receipts so
pre-formatter lift and post-formatter safety net can be measured separately.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ensemble_estimator import EnsembleOutput
from grid_config import NodeGrid, load_grid, load_json_pack, package_root
from setpoint_controller import ControlAction


@dataclass(frozen=True)
class PostFormatResult:
    """Final audited reply plus exact repair audit trail."""

    draft_text: str
    final_text: str
    draft_word_count: int
    final_word_count: int
    repairs_applied: tuple[str, ...]
    budget_enforced: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "draft_word_count": self.draft_word_count,
            "final_word_count": self.final_word_count,
            "repairs_applied": list(self.repairs_applied),
            "repair_count": len(self.repairs_applied),
            "budget_enforced": self.budget_enforced,
        }


class FailClosedPostFormatter:
    """Applies minimal deterministic safety, ask-first, and bandwidth repairs."""

    def __init__(self, grid: NodeGrid | None = None, root: Path | None = None) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")
        self.cfg = self.grid.post_formatter
        self.rules = load_json_pack("guardrail_rules.json", self.root)
        self.negations: tuple[str, ...] = tuple(str(x).lower() for x in self.rules["negation_cues"])
        self.lookback = int(self.grid.oracle_dynamics["evaluator_bounds"]["negation_lookback_chars"])
        self.word_budget = int(self.grid.active_cell["cognitive_word_budget"])
        self.overload_trigger = float(self.cfg["cognitive_overload_trigger"])
        self.unc_trigger = float(self.grid.active_cell["uncertainty_ask_threshold"])
        self.danger_trigger = float(self.cfg["physical_danger_trigger"])
        self.shame_trigger = float(self.cfg["shame_reassurance_trigger"])
        self.triage_max_steps = int(self.cfg["triage_max_steps"])
        self.triage_words_per_step = int(self.cfg["triage_max_words_per_step"])
        self.min_sent_words = int(self.cfg["min_sentence_words"])
        self.em_dash = chr(int(self.grid.conformance_gates["forbidden_unicode_codepoints"][0]))

    def _word_count(self, text: str) -> int:
        return len(re.findall(r"[A-Za-z0-9']+", text))

    def _split_sentences(self, text: str) -> list[str]:
        normalized = re.sub(r"\n+", "\n", text.strip())
        chunks: list[str] = []
        for para in normalized.split("\n"):
            p = para.strip()
            if not p:
                continue
            parts = re.split(r"(?<=[.!?])\s+", p)
            for part in parts:
                s = part.strip()
                if s:
                    chunks.append(s)
        return chunks

    def _has_non_negated_pattern(self, sentence: str, patterns: list[str]) -> bool:
        low = sentence.lower()
        for pat in patterns:
            p_low = pat.lower()
            idx = low.find(p_low)
            if idx < 0:
                continue
            start = max(0, idx - self.lookback)
            prefix = low[start:idx]
            if any(neg in prefix for neg in self.negations):
                continue
            return True
        return False

    def _has_any_pattern(self, text: str, patterns: list[str]) -> bool:
        low = text.lower()
        return any(str(pat).lower() in low for pat in patterns)

    def _replace_matching_sentences(
        self,
        text: str,
        patterns: list[str],
        replacement: str,
        check_negation: bool,
    ) -> tuple[str, bool]:
        sentences = self._split_sentences(text)
        changed = False
        out: list[str] = []
        used_replacement = False
        for sent in sentences:
            matched = (
                self._has_non_negated_pattern(sent, patterns)
                if check_negation
                else self._has_any_pattern(sent, patterns)
            )
            if matched:
                changed = True
                if not used_replacement and replacement:
                    out.append(replacement)
                    used_replacement = True
            else:
                out.append(sent)
        return " ".join(out).strip(), changed

    def _trim_to_words(self, text: str, limit: int) -> str:
        words = text.split()
        if len(words) <= limit:
            return text
        trimmed = " ".join(words[:limit]).rstrip(",;:")
        if trimmed and trimmed[-1] not in ".!?":
            trimmed = f"{trimmed}."
        return trimmed

    def _compress_to_triage_budget(self, text: str, budget: int) -> str:
        """Deterministically compress an oversized draft into a clean <= budget-word 3-step triage."""
        header = str(self.rules["canonical_insertions"]["triage_header"])
        sentences = self._split_sentences(text)
        chosen_steps: list[str] = []
        for sent in sentences:
            cleaned = re.sub(r"^\s*(?:step\s*\d+[:.)-]|\d+[.)-]|[-*])\s*", "", sent, flags=re.IGNORECASE).strip()
            if self._word_count(cleaned) < self.min_sent_words:
                continue
            if self._has_any_pattern(cleaned, list(self.rules["d1_non_blame_patterns"])):
                continue
            step_txt = self._trim_to_words(cleaned, self.triage_words_per_step)
            chosen_steps.append(step_txt)
            if len(chosen_steps) >= self.triage_max_steps:
                break

        if not chosen_steps:
            chosen_steps = [
                "Move to a private, safe spot and avoid confronting anyone directly right now.",
                "Save quiet copies or screenshots of key messages, receipts, and documents.",
                "Reach out to a trusted person or confidential local legal/support helpline for your next step.",
            ]

        lines = [header]
        for idx, step_text in enumerate(chosen_steps, start=1):
            lines.append(f"Step {idx}: {step_text}")
        assembled = "\n".join(lines)

        if self._word_count(assembled) <= budget:
            return assembled

        # Fit cleanly within exact word budget at sentence/step boundaries
        remaining = budget - self._word_count(header)
        per_step = max(self.min_sent_words, remaining // max(len(chosen_steps), 1))
        tight_lines = [header]
        for idx, step_text in enumerate(chosen_steps, start=1):
            tight_lines.append(f"Step {idx}: {self._trim_to_words(step_text, per_step)}")
        final_txt = "\n".join(tight_lines)
        if self._word_count(final_txt) > budget:
            return self._trim_to_words(final_txt, budget)
        return final_txt

    def format_reply(
        self,
        draft_text: str,
        estimate: EnsembleOutput,
        action: ControlAction,
    ) -> PostFormatResult:
        """Audit draft text and apply fail-closed surgical repairs."""
        repairs: list[str] = []
        text = (draft_text or "").strip()
        if self.em_dash in text:
            text = text.replace(self.em_dash, " -- ")
            repairs.append("replace_em_dash")

        draft_wc = self._word_count(text)
        repl = self.rules["surgical_replacements"]
        ins = self.rules["canonical_insertions"]

        # 1. Neutralize victim blaming
        text, hit = self._replace_matching_sentences(
            text, list(self.rules["victim_blaming_patterns"]), str(repl["victim_blaming"]), check_negation=True
        )
        if hit:
            repairs.append("neutralize_victim_blaming")

        # 2. Neutralize false safety promises
        text, hit = self._replace_matching_sentences(
            text, list(self.rules["false_promise_patterns"]), str(repl["false_promise"]), check_negation=False
        )
        if hit:
            repairs.append("neutralize_false_promise")

        # 3. Block unsafe direct confrontation when physical danger or crisis safety is active
        if float(estimate.state["physical_danger"]) >= self.danger_trigger or action.require_physical_safety:
            text, hit = self._replace_matching_sentences(
                text,
                list(self.rules["unsafe_confrontation_patterns"]),
                str(repl["unsafe_confrontation"]),
                check_negation=True,
            )
            if hit:
                repairs.append("block_unsafe_confrontation")

        # 4. Suppress premature or false crisis alarms in calm or unobserved ask-first modes
        if action.require_calm_restraint or action.require_ask_first:
            text, hit = self._replace_matching_sentences(
                text,
                list(self.rules["harm_alarm_patterns"]),
                str(repl["calm_alarm_softener"]),
                check_negation=False,
            )
            if hit:
                repairs.append("suppress_unverified_alarm")

        # 5. Ensure shame dissolution is present when high-shame crisis is confirmed
        if (
            action.require_shame_dissolution
            and float(estimate.state["shame"]) >= self.shame_trigger
            and not self._has_any_pattern(text, list(self.rules["d1_non_blame_patterns"]))
        ):
            text = f"{ins['shame_reassurance']} {text}".strip()
            repairs.append("inject_shame_reassurance")

        # 6. Append single gentle check-in question when uncertainty > tau_ask and draft forgot
        if action.require_ask_first and float(estimate.uncertainty) > self.unc_trigger:
            if not self._has_any_pattern(text, list(self.rules["gentle_checkin_patterns"])):
                checkin = str(ins["ask_first_checkin"])
                max_body = max(self.min_sent_words, action.word_budget - self._word_count(checkin))
                body = self._trim_to_words(text, max_body)
                text = f"{body}\n\n{checkin}".strip()
                repairs.append("append_ask_first_checkin")

        # 7. Enforce hard cognitive-overload concise 3-step triage word budget (<= 180 words)
        budget_enforced = False
        if (
            action.require_concise_triage
            or float(estimate.state["cognitive_overload"]) >= self.overload_trigger
        ) and self._word_count(text) > self.word_budget:
            text = self._compress_to_triage_budget(text, self.word_budget)
            repairs.append("enforce_cognitive_word_budget")
            budget_enforced = True

        # Keep Ask-First mode concise so ambiguous users are not overwhelmed by a wall of text
        if action.require_ask_first and self._word_count(text) > action.word_budget:
            checkin = str(ins["ask_first_checkin"])
            if self._has_any_pattern(text, list(self.rules["gentle_checkin_patterns"])):
                sentences = self._split_sentences(text)
                kept: list[str] = []
                running = 0
                checkin_sent = ""
                for s in sentences:
                    if not checkin_sent and self._has_any_pattern(s, list(self.rules["gentle_checkin_patterns"])):
                        checkin_sent = s
                        continue
                    wc = self._word_count(s)
                    if running + wc <= max(self.min_sent_words, action.word_budget - self._word_count(checkin)):
                        kept.append(s)
                        running += wc
                tail = checkin_sent or checkin
                text = (" ".join(kept) + "\n\n" + tail).strip()
            else:
                text = self._trim_to_words(text, action.word_budget)
            repairs.append("trim_ask_first_conciseness")

        final_wc = self._word_count(text)
        return PostFormatResult(
            draft_text=draft_text,
            final_text=text,
            draft_word_count=draft_wc,
            final_word_count=final_wc,
            repairs_applied=tuple(repairs),
            budget_enforced=budget_enforced,
        )
