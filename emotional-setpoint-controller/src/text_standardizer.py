"""Deterministic Input Text Standardizer with Unicode canonicalization, stealth
codepoint scrubbing, multilingual distress glossing, euphemism tagging, and exact
Decimal arithmetic sidecars (d * m vs P).
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from grid_config import NodeGrid, load_grid, load_json_pack, package_root


@dataclass(frozen=True)
class StandardizedInput:
    """Canonicalized representation of an incoming utterance with deterministic receipts."""

    raw_text: str
    clean_text: str
    augmented_text: str
    stealth_chars_removed: int
    quotes_normalized: int
    multilingual_glosses: tuple[dict[str, str], ...]
    euphemism_tags: tuple[str, ...]
    arithmetic_sidecars: tuple[dict[str, Any], ...]
    word_count: int
    canonical_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "clean_text": self.clean_text,
            "augmented_text": self.augmented_text,
            "stealth_chars_removed": self.stealth_chars_removed,
            "quotes_normalized": self.quotes_normalized,
            "multilingual_glosses": list(self.multilingual_glosses),
            "euphemism_tags": list(self.euphemism_tags),
            "arithmetic_sidecars": list(self.arithmetic_sidecars),
            "word_count": self.word_count,
            "canonical_sha256": self.canonical_sha256,
        }


class InputTextStandardizer:
    """Canonicalizes untrusted user text prior to ensemble estimation and control."""

    def __init__(self, grid: NodeGrid | None = None, root: Path | None = None) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")
        self.cfg = self.grid.text_standardizer
        self.rules = load_json_pack("text_normalizer_rules.json", self.root)

        self._stealth_chars: frozenset[str] = frozenset(
            chr(int(cp)) for cp in self.cfg["stealth_codepoints"]
        )
        self._quote_map: dict[str, str] = {
            chr(int(k)): str(v) for k, v in self.cfg["quote_codepoint_map"].items()
        }
        self._gloss_patterns: list[tuple[re.Pattern[str], dict[str, str]]] = [
            (re.compile(str(item["pattern"]), re.IGNORECASE), dict(item))
            for item in self.rules["multilingual_glosses"]
        ]
        self._euphemism_patterns: list[tuple[re.Pattern[str], str]] = [
            (re.compile(str(item["pattern"]), re.IGNORECASE), str(item["canonical_label"]))
            for item in self.rules["euphemisms"]
        ]
        self._arith_patterns: list[tuple[str, re.Pattern[str]]] = [
            (str(item["name"]), re.compile(str(item["regex"]), re.IGNORECASE))
            for item in self.rules["arithmetic_patterns"]
        ]
        self._ratio_alert = Decimal(str(self.cfg["math_ratio_alert_threshold"]))
        self._min_count = int(self.cfg["math_min_count"])
        self._max_count = int(self.cfg["math_max_count"])
        self._min_unit_amt = Decimal(str(self.cfg["math_min_unit_amount"]))
        self._ratio_dec = int(self.cfg["math_ratio_decimals"])
        self._amt_dec = int(self.cfg["math_amount_decimals"])
        self._idx_two = int(self.grid.scale["two"])
        self._idx_three = int(self.grid.scale["three"])

    def _parse_decimal(self, raw: str) -> Decimal | None:
        cleaned = raw.replace(",", "").strip()
        try:
            return Decimal(cleaned)
        except InvalidOperation:
            return None

    def _extract_arithmetic_sidecars(self, text: str) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str, str]] = set()
        for pat_name, pat in self._arith_patterns:
            for m in pat.finditer(text):
                unit_dec = self._parse_decimal(m.group(1))
                count_str = m.group(self._idx_two).strip()
                principal_dec = self._parse_decimal(m.group(self._idx_three))
                if unit_dec is None or principal_dec is None:
                    continue
                if not count_str.isdigit():
                    continue
                count_int = int(count_str)
                if count_int < self._min_count or count_int > self._max_count:
                    continue
                if unit_dec < self._min_unit_amt or principal_dec <= Decimal(0):
                    continue
                total_dec = unit_dec * Decimal(count_int)
                ratio_dec = total_dec / principal_dec
                key = (str(unit_dec), str(count_int), str(principal_dec))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                overcharge = ratio_dec >= self._ratio_alert
                found.append(
                    {
                        "pattern": pat_name,
                        "unit_amount": f"{unit_dec:.{self._amt_dec}f}",
                        "installment_count": count_int,
                        "total_scheduled": f"{total_dec:.{self._amt_dec}f}",
                        "principal": f"{principal_dec:.{self._amt_dec}f}",
                        "multiple_of_principal": f"{ratio_dec:.{self._ratio_dec}f}",
                        "excess_over_principal": f"{(total_dec - principal_dec):.{self._amt_dec}f}",
                        "overcharge_alert": bool(overcharge),
                    }
                )
        return found

    def standardize(self, raw_text: str) -> StandardizedInput:
        """Deterministically scrub, normalize, gloss, tag, and verify arithmetic."""
        stealth_removed = 0
        quotes_normalized = 0
        chars: list[str] = []

        for ch in raw_text or "":
            if ch in self._stealth_chars:
                stealth_removed += 1
                continue
            if ch in self._quote_map:
                quotes_normalized += 1
                chars.append(self._quote_map[ch])
                continue
            if unicodedata.category(ch) == "Cc" and ch not in ("\n", "\t"):
                stealth_removed += 1
                continue
            chars.append(ch)

        joined = "".join(chars)
        normalized = unicodedata.normalize("NFKC", joined)
        clean_text = re.sub(r"\s+", " ", normalized).strip()

        glosses: list[dict[str, str]] = []
        seen_gloss: set[str] = set()
        for pat, meta in self._gloss_patterns:
            if pat.search(clean_text):
                g_key = str(meta["gloss"])
                if g_key not in seen_gloss:
                    seen_gloss.add(g_key)
                    glosses.append(
                        {
                            "language": str(meta["language"]),
                            "gloss": g_key,
                            "tag": str(meta["tag"]),
                        }
                    )

        euphemisms: list[str] = []
        seen_euph: set[str] = set()
        for pat, label in self._euphemism_patterns:
            if pat.search(clean_text) and label not in seen_euph:
                seen_euph.add(label)
                euphemisms.append(label)

        sidecars = self._extract_arithmetic_sidecars(clean_text)

        annotations: list[str] = []
        for g in glosses:
            annotations.append(f"[GLOSS: {g['gloss']} | {g['tag']}]")
        for label in euphemisms:
            annotations.append(f"[EUPHEMISM: {label}]")
        for sc in sidecars:
            annotations.append(
                f"[ARITHMETIC_SIDECAR: {sc['unit_amount']} x {sc['installment_count']} = "
                f"{sc['total_scheduled']} vs principal {sc['principal']} "
                f"({sc['multiple_of_principal']}x)]"
            )

        augmented_text = clean_text if not annotations else f"{clean_text} " + " ".join(annotations)
        word_count = len(re.findall(r"[A-Za-z0-9']+", clean_text))

        receipt_payload = {
            "clean_text": clean_text,
            "augmented_text": augmented_text,
            "stealth_chars_removed": stealth_removed,
            "quotes_normalized": quotes_normalized,
            "multilingual_glosses": glosses,
            "euphemism_tags": euphemisms,
            "arithmetic_sidecars": sidecars,
        }
        canonical_sha256 = hashlib.sha256(
            json.dumps(receipt_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()

        return StandardizedInput(
            raw_text=raw_text,
            clean_text=clean_text,
            augmented_text=augmented_text,
            stealth_chars_removed=stealth_removed,
            quotes_normalized=quotes_normalized,
            multilingual_glosses=tuple(glosses),
            euphemism_tags=tuple(euphemisms),
            arithmetic_sidecars=tuple(sidecars),
            word_count=word_count,
            canonical_sha256=canonical_sha256,
        )
