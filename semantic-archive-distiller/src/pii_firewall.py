"""Fail-closed PII firewall with Unicode canonicalization and salted HMAC-SHA256 pseudonymization.

Transforms personal identifiers (names, emails, phones, government/reference IDs,
and financial accounts) into deterministic per-archive pseudonyms so cross-document
co-reference and shortest-path graph links stay intact while raw personal identifiers
never enter indexes, graphs, distilled grammars, or HTML portals.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from grid_config import NodeGrid, load_grid, load_json_pack, package_root

INVISIBLE_STEALTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
ACCOUNT_PREFIX_RE = re.compile(
    r"\b(?:ACCT|IBAN|SWIFT|CARD|WALLET|BANK|ROUTING)[-_:\s#]+(?=[A-Z0-9-]*\d)[A-Z0-9-]{4,20}\b",
    re.IGNORECASE,
)
ID_PREFIX_RE = re.compile(
    r"\b(?:IDN|HKID|PASSPORT|PASS|NID|SSN|LIC|DOCID|PIN)[-_:\s#]+(?=[A-Z0-9-]*\d)[A-Z0-9-]{4,16}\b",
    re.IGNORECASE,
)
HKID_LIKE_RE = re.compile(r"\b[A-Z]{1,2}\d{6}\([0-9A]\)\b")
SURNAME_COMMA_RE = re.compile(
    r"\b([A-Z]{2,}(?:-[A-Z]{2,})?)\s*,\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b"
)
TITLECASE_SPAN_RE = re.compile(
    r"\b(?:(?:Dr|Mr|Mrs|Ms|Prof)\.\s+)?[A-Z][a-z]+(?:[-'][A-Z][a-z]+)?(?:\s+[A-Z][a-z]+(?:[-'][A-Z][a-z]+)?){1,2}\b"
)
PSEUDONYM_RE = re.compile(r"\[(?:ACTOR|EMAIL|PHONE|ID|ACCT|DOC)_[0-9a-f]+\]")
GRAPH_PSEUDONYM_ID_RE = re.compile(
    r"\b(?:ACTOR|ACCOUNT|ARTIFACT|CONTACT):(?:actor|email|phone|id|acct|doc)_[0-9a-f]+\b"
)
SVG_VIEWBOX_RE = re.compile(r'viewBox="\d+\s+\d+\s+\d+\s+\d+"')


def canonicalize_text(text: str) -> str:
    """Apply Unicode NFKC normalization and strip invisible stealth/control characters."""
    normalized = unicodedata.normalize("NFKC", text)
    cleaned = INVISIBLE_STEALTH_RE.sub("", normalized)
    cleaned = CONTROL_CHAR_RE.sub(" ", cleaned)
    return cleaned


@dataclass
class PiiFirewallResult:
    """Result of passing one text document through the fail-closed PII firewall."""

    redacted_text: str
    counts_by_type: dict[str, int] = field(default_factory=dict)
    total_redactions: int = 0
    pseudonyms_emitted: list[str] = field(default_factory=list)
    raw_sha256: str = ""
    redacted_sha256: str = ""


@dataclass
class PiiLeakAudit:
    """Result of verifying zero residual raw PII leaks in an emitted artifact."""

    passed: bool
    leak_count: int
    findings: list[str] = field(default_factory=list)


class PiiFirewall:
    """Deterministic salted HMAC-SHA256 PII pseudonymizer and fail-closed leak verifier."""

    def __init__(
        self,
        grid: NodeGrid | None = None,
        taxonomy: dict[str, Any] | None = None,
        salt: str | None = None,
        root: Path | None = None,
    ) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")
        self.taxonomy = taxonomy or load_json_pack("signal_taxonomy.json", self.root)
        cfg = self.grid.pii_firewall
        env_var = str(cfg["default_salt_env_var"])
        resolved_salt = salt or os.environ.get(env_var) or str(cfg["fallback_salt_token"])
        self._salt_bytes = resolved_salt.encode("utf-8")
        self._hash_hex_len = int(cfg["hash_hex_len"])
        min_ph = int(cfg["min_phone_digits"])
        max_ph = int(cfg["max_phone_digits"])
        min_acct = int(cfg["min_account_digits"])
        max_acct = int(cfg["max_account_digits"])
        self._phone_re = re.compile(
            rf"(?<!\w)(?:\+?\d{{1,3}}[-.\s]?)?(?:\(\d{{2,4}}\)[-.\s]?)?(?:\d[-.\s]?){{{min_ph},{max_ph}}}(?!\w)"
        )
        self._raw_acct_digits_re = re.compile(
            rf"(?<!\w)\d{{{min_acct},{max_acct}}}(?!\w)"
        )
        lex = self.taxonomy.get("pii_lexicons", {})
        self._trigger_prefixes = {str(w).lower() for w in lex.get("person_trigger_prefixes", [])}
        self._org_suffixes = {str(w).lower() for w in lex.get("org_suffix_tokens", [])}
        self._loc_suffixes = {str(w).lower() for w in lex.get("location_suffix_tokens", [])}
        self._non_person = {str(w).lower() for w in lex.get("non_person_tokens", [])}
        self._min_name_len = int(cfg["min_name_token_len"])
        self._max_name_words = int(cfg["max_name_words"])
        self._two = int(self.grid.scale["two"])
        self._date_like_re = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}$")
        self._year_range_re = re.compile(r"^\d{4}[-/]\d{4}$")
        self._float_like_re = re.compile(r"^\d+\.\d{1,4}$")

    def _pseudonym(self, tag: str, normalized_key: str) -> str:
        digest = hmac.new(
            self._salt_bytes,
            f"{tag}:{normalized_key}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()[: self._hash_hex_len]
        return f"[{tag}_{digest}]"

    def pseudonymize_value(self, tag: str, raw_value: str) -> str:
        """Deterministically hash a raw identifier into a salted co-reference pseudonym."""
        cleaned = canonicalize_text(raw_value).strip().lower()
        cleaned = re.sub(r"\s+", " ", cleaned)
        if tag in ("PHONE", "ACCT", "ID"):
            cleaned = re.sub(r"[^a-z0-9]", "", cleaned)
        return self._pseudonym(tag, cleaned)

    def _is_person_name_candidate(self, span: str, prefix_context: str) -> bool:
        stripped = re.sub(r"^(?:Dr|Mr|Mrs|Ms|Prof)\.\s+", "", span).strip()
        words = stripped.split()
        if len(words) < self._two or len(words) > self._max_name_words:
            return False
        low_words = [w.lower().strip(".,;:") for w in words]
        if any(len(w) < self._min_name_len for w in low_words):
            return False
        # Exclude known organizational or location entities so graph retains structural org/loc nodes.
        if low_words[-1] in self._org_suffixes or low_words[-1] in self._loc_suffixes:
            return False
        if any(w in self._org_suffixes or w in self._loc_suffixes for w in low_words):
            return False
        # Explicit honorific or role prefix is a high-precision person signal.
        has_honorific = span != stripped
        ctx_low = prefix_context.lower().strip()
        has_trigger = any(ctx_low.endswith(pref) or ctx_low.endswith(pref + ":") for pref in self._trigger_prefixes)
        if has_honorific:
            return True
        if all(w in self._non_person for w in low_words):
            return False
        if any(w in self._non_person for w in low_words) and not has_trigger:
            return False
        return True

    def redact_text(self, text: str) -> PiiFirewallResult:
        """Run fail-closed canonicalization and deterministic HMAC pseudonymization."""
        canon = canonicalize_text(text)
        raw_sha = hashlib.sha256(canon.encode("utf-8")).hexdigest()
        counts: dict[str, int] = {
            "EMAIL": 0,
            "ACCT": 0,
            "ID": 0,
            "PHONE": 0,
            "ACTOR": 0,
        }
        emitted: list[str] = []

        def _record(tag: str, token: str) -> str:
            counts[tag] = counts.get(tag, 0) + 1
            emitted.append(token)
            return token

        out = EMAIL_RE.sub(lambda m: _record("EMAIL", self.pseudonymize_value("EMAIL", m.group(0))), canon)
        out = ACCOUNT_PREFIX_RE.sub(lambda m: _record("ACCT", self.pseudonymize_value("ACCT", m.group(0))), out)
        out = ID_PREFIX_RE.sub(lambda m: _record("ID", self.pseudonymize_value("ID", m.group(0))), out)
        out = HKID_LIKE_RE.sub(lambda m: _record("ID", self.pseudonymize_value("ID", m.group(0))), out)

        def _sub_phone(match: re.Match[str]) -> str:
            val = match.group(0).strip()
            if self._date_like_re.match(val) or self._year_range_re.match(val) or self._float_like_re.match(val):
                return match.group(0)
            digits = re.sub(r"\D", "", val)
            min_ph = int(self.grid.pii_firewall["min_phone_digits"])
            if len(digits) < min_ph:
                return match.group(0)
            # Distinguish long bare digit runs without separators as accounts if >= min_account_digits.
            min_acct = int(self.grid.pii_firewall["min_account_digits"])
            if val.isdigit() and len(digits) >= min_acct:
                return _record("ACCT", self.pseudonymize_value("ACCT", digits))
            return _record("PHONE", self.pseudonymize_value("PHONE", digits))

        out = self._phone_re.sub(_sub_phone, out)
        out = self._raw_acct_digits_re.sub(
            lambda m: _record("ACCT", self.pseudonymize_value("ACCT", m.group(0))),
            out,
        )

        # Redact "SURNAME, Given Name" patterns common in intake files.
        def _sub_surname_comma(match: re.Match[str]) -> str:
            surname = match.group(1)
            given = match.group(self._two)
            if surname.lower() in self._non_person or given.lower() in self._non_person:
                return match.group(0)
            norm = f"{given} {surname}"
            return _record("ACTOR", self.pseudonymize_value("ACTOR", norm))

        out = SURNAME_COMMA_RE.sub(_sub_surname_comma, out)

        # Redact TitleCase person names while preserving leading role prefixes and org/location entities.
        chunks: list[str] = []
        last_idx = 0
        lookback = int(self.grid.scale["thirty"])
        for match in TITLECASE_SPAN_RE.finditer(out):
            start, end = match.span()
            span_txt = match.group(0)
            prefix_start = max(0, start - lookback)
            prefix_ctx = out[prefix_start:start]

            # Separate a leading capitalized role/trigger word (e.g. "Complainant Elena Vance").
            lead_keep = ""
            eval_span = span_txt
            span_words = span_txt.split()
            if len(span_words) > self._two and span_words[0].lower().rstrip(".:") in self._trigger_prefixes:
                lead_keep = span_words[0] + " "
                eval_span = " ".join(span_words[1:])
                prefix_ctx = (prefix_ctx + " " + span_words[0]).strip()
            elif len(span_words) > self._two and span_words[0].lower() in self._non_person:
                lead_keep = span_words[0] + " "
                eval_span = " ".join(span_words[1:])

            if self._is_person_name_candidate(eval_span, prefix_ctx):
                chunks.append(out[last_idx:start])
                chunks.append(lead_keep)
                clean_name = re.sub(r"^(?:Dr|Mr|Mrs|Ms|Prof)\.\s+", "", eval_span).strip()
                chunks.append(_record("ACTOR", self.pseudonymize_value("ACTOR", clean_name)))
                last_idx = end
        chunks.append(out[last_idx:])
        out = "".join(chunks)

        total = sum(counts.values())
        red_sha = hashlib.sha256(out.encode("utf-8")).hexdigest()
        return PiiFirewallResult(
            redacted_text=out,
            counts_by_type=counts,
            total_redactions=total,
            pseudonyms_emitted=sorted(set(emitted)),
            raw_sha256=raw_sha,
            redacted_sha256=red_sha,
        )

    def pseudonymize_path_label(self, rel_path: str, strict_hash_leaf: bool = True) -> str:
        """Return a privacy-safe document display label that never leaks personal names in paths."""
        cleaned = canonicalize_text(rel_path)
        ext = Path(cleaned).suffix.lower()
        if strict_hash_leaf:
            doc_tok = self.pseudonymize_value("DOC", cleaned)
            parent_parts = [p for p in Path(cleaned).parts[:-1] if p not in ("", ".", "/")]
            safe_parent = self.redact_text(parent_parts[0]).redacted_text if parent_parts else "archive"
            safe_parent = re.sub(r"[^A-Za-z0-9_\-\[\] ]+", "_", safe_parent).strip()
            return f"{safe_parent}/{doc_tok}{ext}"
        return self.redact_text(cleaned).redacted_text

    def verify_zero_leaks(
        self,
        text: str,
        forbidden_raw_tokens: list[str] | None = None,
    ) -> PiiLeakAudit:
        """Fail-closed verifier confirming no raw PII patterns or forbidden tokens survive."""
        canon = canonicalize_text(text)
        # Remove valid salted pseudonym tokens and SVG viewBox dimensions before scanning.
        scan_txt = PSEUDONYM_RE.sub(" ", canon)
        scan_txt = GRAPH_PSEUDONYM_ID_RE.sub(" ", scan_txt)
        scan_txt = SVG_VIEWBOX_RE.sub(" ", scan_txt)
        findings: list[str] = []
        for m in EMAIL_RE.finditer(scan_txt):
            findings.append(f"raw_email:{m.group(0)[:self._hash_hex_len]}")
        for m in ACCOUNT_PREFIX_RE.finditer(scan_txt):
            findings.append("raw_account_ref")
        for m in ID_PREFIX_RE.finditer(scan_txt):
            findings.append("raw_id_ref")
        for m in HKID_LIKE_RE.finditer(scan_txt):
            findings.append("raw_hkid_like")
        for m in self._phone_re.finditer(scan_txt):
            val = m.group(0).strip()
            if self._date_like_re.match(val) or self._year_range_re.match(val) or self._float_like_re.match(val):
                continue
            digits = re.sub(r"\D", "", val)
            if len(digits) >= int(self.grid.pii_firewall["min_phone_digits"]):
                findings.append("raw_phone_like")
        if forbidden_raw_tokens:
            canon_low = canon.lower()
            for raw_tok in forbidden_raw_tokens:
                tok_norm = canonicalize_text(raw_tok).strip().lower()
                if tok_norm and tok_norm in canon_low:
                    findings.append("forbidden_raw_token_leaked")
        return PiiLeakAudit(
            passed=len(findings) == 0,
            leak_count=len(findings),
            findings=findings,
        )

    def verify_no_pii_leaks(
        self,
        text: str,
        forbidden_raw_tokens: list[str] | None = None,
    ) -> PiiLeakAudit:
        """Alias for verify_zero_leaks()."""
        return self.verify_zero_leaks(text=text, forbidden_raw_tokens=forbidden_raw_tokens)
