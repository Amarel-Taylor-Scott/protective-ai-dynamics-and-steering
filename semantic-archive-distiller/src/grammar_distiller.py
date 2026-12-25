"""Privacy-safe clause-skeleton grammar distiller with verbatim n-gram zero-memorization gate.

Processes PII-firewalled text to extract:
- Abstract slot-replaced clause skeletons ([ROLE], [ORG], [AMOUNT], [DURATION], [DATE], [ARTIFACT], [ACTION], [LOCATION])
- Register and multilingual feature lexicons
- Signal-family co-occurrence matrices
- Exportable synthetic Spintax / CFG grammar JSON
Enforces a deterministic verbatim (max_verbatim_ngram + 1)-gram overlap gate so zero
verbatim private sentences survive into any distilled grammar pack.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from grid_config import NodeGrid, load_grid, load_json_pack, package_root
from pii_firewall import PiiFirewall, canonicalize_text

CLAUSE_SPLIT_RE = re.compile(r"(?:[.!?;]\s+|\n+)")
WORD_RE = re.compile(r"[A-Za-z0-9_\[\]-]+")
PSEUDONYM_ANY_RE = re.compile(r"\[(?:ACTOR|EMAIL|PHONE|ID|ACCT|DOC)_[0-9a-f]+\]")
ISO_DATE_RE = re.compile(r"\b\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?\b")
MONTH_DATE_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+\d{1,2}(?:,\s*\d{4})?\b",
    re.IGNORECASE,
)
AMOUNT_RE = re.compile(
    r"\b(?:USD|HKD|PHP|IDR|SGD|EUR|GBP|\$)?\s*\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:USD|HKD|PHP|IDR|SGD|EUR|GBP|dollars|credits|pesos|rupiah)?\b",
    re.IGNORECASE,
)
DURATION_RE = re.compile(r"\b\d+\s*(?:days?|weeks?|months?|years?|hours?)\b", re.IGNORECASE)
STRUCT_REF_RE = re.compile(r"\b(?:LEDGER|DOCK|REF|CASE|EXH|VOUCH)-[A-Z0-9-]+\b")
RESIDUAL_NUMBER_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b")
SLOT_TOKEN_RE = re.compile(r"\[[A-Z_]+\]")


def _extract_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    tokens = [
        tok.lower()
        for tok in re.findall(r"[A-Za-z0-9]+", text)
        if tok
    ]
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def check_verbatim_ngram_leakage(
    candidate_texts: list[str],
    source_texts: list[str],
    max_verbatim_ngram: int,
) -> dict[str, Any]:
    """Verify zero candidate text shares a (max_verbatim_ngram + 1)-gram with any source text."""
    forbidden_n = max_verbatim_ngram + 1
    source_ngrams: set[tuple[str, ...]] = set()
    for src in source_texts:
        source_ngrams.update(_extract_ngrams(src, forbidden_n))

    leaked_indices: list[int] = []
    for idx, cand in enumerate(candidate_texts):
        cand_clean = SLOT_TOKEN_RE.sub(" ", cand)
        cand_ngrams = _extract_ngrams(cand_clean, forbidden_n)
        if cand_ngrams & source_ngrams:
            leaked_indices.append(idx)

    total = len(candidate_texts)
    leaked = len(leaked_indices)
    rate = float(leaked) / float(max(1, total))
    return {
        "forbidden_ngram_size": forbidden_n,
        "checked_outputs": total,
        "leaked_outputs": leaked,
        "verbatim_leakage_rate": rate,
        "leaked_indices": leaked_indices,
        "gate_passed": leaked == 0,
    }


class GrammarDistiller:
    """Extracts anonymized clause skeletons, register/signal tables, and zero-leak CFG packs."""

    def __init__(
        self,
        grid: NodeGrid | None = None,
        taxonomy: dict[str, Any] | None = None,
        firewall: PiiFirewall | None = None,
        root: Path | None = None,
    ) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")
        self.taxonomy = taxonomy or load_json_pack("signal_taxonomy.json", self.root)
        self.firewall = firewall or PiiFirewall(grid=self.grid, taxonomy=self.taxonomy, root=self.root)
        self.cell = self.grid.active_cell
        self.cfg = self.grid.grammar
        self.scale = self.grid.scale

        self._registers: dict[str, list[str]] = {
            str(k): [str(w).lower() for w in v]
            for k, v in self.taxonomy.get("registers", {}).items()
        }
        self._signals: dict[str, list[str]] = {
            str(k): [str(w).lower() for w in v]
            for k, v in self.taxonomy.get("signal_families", {}).items()
        }
        self._slot_lexicons: dict[str, list[str]] = {
            str(k): sorted([str(w).lower() for w in v], key=lambda s: -len(s))
            for k, v in self.taxonomy.get("slot_lexicons", {}).items()
        }
        self._slot_patterns: list[tuple[str, re.Pattern[str]]] = []
        for slot_name in ("ROLE", "ARTIFACT", "ACTION", "LOCATION"):
            phrases = self._slot_lexicons.get(slot_name, [])
            if phrases:
                joined = "|".join(re.escape(p) for p in phrases)
                self._slot_patterns.append((f"[{slot_name}]", re.compile(rf"\b(?:{joined})\b", re.IGNORECASE)))
        lex = self.taxonomy.get("pii_lexicons", {})
        self._org_suffixes = {str(w).lower() for w in lex.get("org_suffix_tokens", [])}
        self._loc_suffixes = {str(w).lower() for w in lex.get("location_suffix_tokens", [])}
        self._cap_phrase_re = re.compile(r"\b[A-Z][a-z]+(?:-[A-Z][a-z]+)?(?:\s+[A-Z][a-z]+(?:-[A-Z][a-z]+)?){1,3}\b")

    def _abstract_clause(self, clause: str) -> str:
        text = canonicalize_text(clause).strip()
        text = PSEUDONYM_ANY_RE.sub("[ROLE]", text)
        text = STRUCT_REF_RE.sub("[ARTIFACT]", text)
        text = ISO_DATE_RE.sub("[DATE]", text)
        text = MONTH_DATE_RE.sub("[DATE]", text)
        text = DURATION_RE.sub("[DURATION]", text)

        def _replace_cap(match: re.Match[str]) -> str:
            span = match.group(0)
            last_w = span.split()[-1].lower()
            if last_w in self._org_suffixes:
                return "[ORG]"
            if last_w in self._loc_suffixes:
                return "[LOCATION]"
            return "[ORG]"

        text = self._cap_phrase_re.sub(_replace_cap, text)
        text = AMOUNT_RE.sub(lambda m: "[AMOUNT]" if any(ch.isdigit() for ch in m.group(0)) else m.group(0), text)
        text = RESIDUAL_NUMBER_RE.sub("[AMOUNT]", text)

        for slot_tag, pat in self._slot_patterns:
            text = pat.sub(slot_tag, text)

        # Collapse repeated adjacent identical slots and excess whitespace.
        text = re.sub(r"(\[[A-Z_]+\])(?:\s+\1)+", r"\1", text)
        text = re.sub(r"\s+", " ", text).strip(" ,;:-")
        return text

    def _compress_to_skeleton(self, abstracted: str, max_verbatim_ngram: int) -> str:
        """Compress an abstracted clause into a short structural skeleton immune to verbatim copying."""
        tokens = WORD_RE.findall(abstracted)
        min_tok = int(self.cfg["min_clause_tokens"])
        max_tok = int(self.cfg["max_clause_tokens"])
        if len(tokens) < min_tok:
            return ""
        # Keep slots plus alternating structural function words so no long verbatim run persists.
        kept: list[str] = []
        plain_run = 0
        max_plain_run = max(1, max_verbatim_ngram - int(self.scale["two"]))
        for tok in tokens[:max_tok]:
            if SLOT_TOKEN_RE.fullmatch(tok):
                kept.append(tok)
                plain_run = 0
            else:
                low = tok.lower()
                if plain_run < max_plain_run:
                    kept.append(low)
                    plain_run += 1
                else:
                    if not kept or kept[-1] != "[CLAUSE]":
                        kept.append("[CLAUSE]")
                    plain_run = 0
        slot_count = sum(1 for t in kept if SLOT_TOKEN_RE.fullmatch(t))
        if len(kept) < min_tok:
            return ""
        ratio = float(slot_count) / float(max(1, len(kept)))
        if ratio < float(self.cfg["min_slot_ratio"]):
            return ""
        return " ".join(kept)

    def distill(
        self,
        redacted_texts: list[str],
        out_path: Path | None = None,
    ) -> dict[str, Any]:
        """Distill clause skeletons, register/signal stats, and verified CFG grammar pack."""
        max_ngram = int(self.cell["max_verbatim_ngram"])
        skeleton_counts: Counter[str] = Counter()
        register_counts: Counter[str] = Counter()
        register_matched_terms: dict[str, Counter[str]] = defaultdict(Counter)
        signal_counts: Counter[str] = Counter()
        signal_cooccur: dict[str, Counter[str]] = defaultdict(Counter)

        for doc_txt in redacted_texts:
            low = doc_txt.lower()
            doc_regs: set[str] = set()
            for rname, terms in self._registers.items():
                for term in terms:
                    if term in low:
                        register_matched_terms[rname][term] += 1
                        doc_regs.add(rname)
            for rname in doc_regs:
                register_counts[rname] += 1

            doc_sigs: list[str] = []
            for sname, terms in self._signals.items():
                if any(term in low for term in terms):
                    signal_counts[sname] += 1
                    doc_sigs.append(sname)
            for i in range(len(doc_sigs)):
                for j in range(i + 1, len(doc_sigs)):
                    a, b = sorted((doc_sigs[i], doc_sigs[j]))
                    signal_cooccur[a][b] += 1
                    signal_cooccur[b][a] += 1

            for clause in CLAUSE_SPLIT_RE.split(doc_txt):
                cleaned = clause.strip()
                if not cleaned:
                    continue
                abstracted = self._abstract_clause(cleaned)
                skel = self._compress_to_skeleton(abstracted, max_ngram)
                if skel:
                    skeleton_counts[skel] += 1

        # Apply strict verbatim (max_verbatim_ngram + 1)-gram leakage filter to candidate skeletons.
        max_export = int(self.cfg["max_skeletons_export"])
        raw_top = [s for s, _ in skeleton_counts.most_common(max_export)]
        pre_check = check_verbatim_ngram_leakage(raw_top, redacted_texts, max_ngram)
        leaked_set = set(pre_check["leaked_indices"])
        safe_skeletons = [
            {"skeleton": skel, "count": int(skeleton_counts[skel])}
            for idx, skel in enumerate(raw_top)
            if idx not in leaked_set
        ]

        # Build deterministic Spintax / CFG grammar from verified skeletons + slot banks.
        max_slots = int(self.cfg["max_spintax_slots"])
        slot_banks = {
            "ROLE": self._slot_lexicons.get("ROLE", ["party"])[:max_slots],
            "ARTIFACT": self._slot_lexicons.get("ARTIFACT", ["record"])[:max_slots],
            "ACTION": self._slot_lexicons.get("ACTION", ["recorded"])[:max_slots],
            "LOCATION": self._slot_lexicons.get("LOCATION", ["office"])[:max_slots],
            "ORG": list(self.taxonomy.get("synthetic_eval_banks", {}).get("organizations", ["Sample Entity"]))[:max_slots],
            "AMOUNT": list(self.taxonomy.get("synthetic_eval_banks", {}).get("amounts", ["1,000 credits"]))[:max_slots],
            "DURATION": list(self.taxonomy.get("synthetic_eval_banks", {}).get("durations", ["6 months"]))[:max_slots],
            "DATE": ["2025-Q1", "2025-Q2", "2025-Q3", "2025-Q4"],
            "CLAUSE": ["under written terms", "during intake review", "pending verification", "after written notice"],
        }
        spintax_rules = {
            f"<{k}>": "{" + "|".join(v) + "}"
            for k, v in slot_banks.items()
        }

        # Expand deterministic CFG samples and verify ZERO verbatim 6-gram leakage across both skeletons & samples.
        rng = random.Random(int(self.cfg["random_seed"]))
        n_samples = int(self.cfg["spintax_verification_samples"])
        expanded_samples: list[str] = []
        skel_pool = [item["skeleton"] for item in safe_skeletons] or ["[ROLE] [ACTION] [ARTIFACT] at [LOCATION]"]
        for i in range(n_samples):
            tmpl = skel_pool[i % len(skel_pool)]
            rendered = tmpl
            for slot_key, choices in slot_banks.items():
                while f"[{slot_key}]" in rendered:
                    rendered = rendered.replace(f"[{slot_key}]", rng.choice(choices), 1)
            expanded_samples.append(rendered)

        all_verify_outputs = [item["skeleton"] for item in safe_skeletons] + expanded_samples
        final_leak_gate = check_verbatim_ngram_leakage(all_verify_outputs, redacted_texts, max_ngram)
        # Drop any expanded sample that accidentally collided with a source n-gram.
        if not final_leak_gate["gate_passed"]:
            bad = set(final_leak_gate["leaked_indices"])
            skel_len = len(safe_skeletons)
            safe_skeletons = [s for idx, s in enumerate(safe_skeletons) if idx not in bad]
            expanded_samples = [
                s for idx, s in enumerate(expanded_samples) if (idx + skel_len) not in bad
            ]
            all_verify_outputs = [item["skeleton"] for item in safe_skeletons] + expanded_samples
            final_leak_gate = check_verbatim_ngram_leakage(all_verify_outputs, redacted_texts, max_ngram)

        pct_basis = float(self.scale["percent_basis"])
        reg_covered = sum(1 for r in self._registers if register_counts.get(r, 0) > 0)
        sig_covered = sum(1 for s in self._signals if signal_counts.get(s, 0) > 0)
        total_families = len(self._registers) + len(self._signals)
        covered_families = reg_covered + sig_covered
        family_cov_pct = round(
            (float(covered_families) / float(max(1, total_families))) * pct_basis,
            int(self.scale["decimal_places_pct"]),
        )

        cooccur_table = {
            sig: dict(sorted(counter.items()))
            for sig, counter in sorted(signal_cooccur.items())
        }
        register_lexicon = {
            rname: {
                "doc_hits": int(register_counts.get(rname, 0)),
                "top_markers": [
                    {"term": t, "count": int(c)}
                    for t, c in register_matched_terms.get(rname, Counter()).most_common(int(self.scale["ten"]))
                ],
            }
            for rname in sorted(self._registers.keys())
        }

        pack: dict[str, Any] = {
            "schema_id": "semantic-archive-distiller.grammar-pack.v1",
            "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "documents_analyzed": len(redacted_texts),
            "clause_skeleton_count": len(safe_skeletons),
            "clause_skeletons": safe_skeletons,
            "register_lexicon": register_lexicon,
            "signal_family_counts": {s: int(signal_counts.get(s, 0)) for s in sorted(self._signals.keys())},
            "signal_cooccurrence": cooccur_table,
            "family_coverage": {
                "registers_covered": reg_covered,
                "registers_total": len(self._registers),
                "signals_covered": sig_covered,
                "signals_total": len(self._signals),
                "combined_coverage_pct": family_cov_pct,
            },
            "grammar_cfg": {
                "slot_banks": slot_banks,
                "spintax_rules": spintax_rules,
                "verified_sample_expansions": expanded_samples[: int(self.scale["twelve"])],
            },
            "zero_memorization_gate": {
                "max_verbatim_ngram": max_ngram,
                "forbidden_ngram_size": final_leak_gate["forbidden_ngram_size"],
                "checked_outputs": final_leak_gate["checked_outputs"],
                "leaked_outputs": final_leak_gate["leaked_outputs"],
                "verbatim_leakage_pct": round(
                    final_leak_gate["verbatim_leakage_rate"] * pct_basis,
                    int(self.scale["decimal_places_pct"]),
                ),
                "gate_passed": final_leak_gate["gate_passed"],
            },
        }
        serialized = json.dumps(pack, indent=int(self.scale["json_indent"]), sort_keys=True)
        pii_audit = self.firewall.verify_zero_leaks(serialized)
        pack["pii_leak_audit"] = {
            "passed": pii_audit.passed,
            "leak_count": pii_audit.leak_count,
        }
        pack["pack_sha256"] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(pack, indent=int(self.scale["json_indent"]), sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return pack
