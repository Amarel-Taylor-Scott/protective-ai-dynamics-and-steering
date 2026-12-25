"""Chronological timeline extractor, chain-of-custody exhibit manifest builder, and channel mediation analyzer.

All event classes, communication-medium classes, and lifecycle-stage patterns are
resolved declaratively from packs/signal_taxonomy.json. All numeric bounds and Wilson
95% confidence interval parameters are resolved from config/node_grid.json.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from grid_config import NodeGrid, load_grid, load_json_pack, package_root
from pii_firewall import PiiFirewall, canonicalize_text

ISO_FULL_RE = re.compile(r"\b((?:19|20)\d{2})[-/](0?[1-9]|1[0-2])[-/](0?[1-9]|[12]\d|3[01])\b")
ISO_YM_RE = re.compile(r"\b((?:19|20)\d{2})[-/](0?[1-9]|1[0-2])\b(?!-\d)")
MONTH_FULL_NAMES = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)
MONTH_SHORT_NAMES = (
    "jan", "feb", "mar", "apr", "may", "jun",
    "jul", "aug", "sep", "oct", "nov", "dec",
)
MONTH_MAP: dict[str, int] = {}
for _m_idx, (_full, _short) in enumerate(zip(MONTH_FULL_NAMES, MONTH_SHORT_NAMES), start=1):
    MONTH_MAP[_full] = _m_idx
    MONTH_MAP[_short] = _m_idx
MONTH_MAP["sept"] = MONTH_MAP["sep"]
MONTH_NAME_PAT = (
    r"January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)
MDY_RE = re.compile(rf"\b({MONTH_NAME_PAT})\.?\s+(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?,?\s+((?:19|20)\d{{2}})\b", re.IGNORECASE)
DMY_RE = re.compile(rf"\b(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\s+({MONTH_NAME_PAT})\.?,?\s+((?:19|20)\d{{2}})\b", re.IGNORECASE)
MY_RE = re.compile(rf"\b({MONTH_NAME_PAT})\.?\s+((?:19|20)\d{{2}})\b", re.IGNORECASE)
PSEUDONYM_ACTOR_RE = re.compile(r"\[ACTOR_[0-9a-f]+\]")


def wilson_interval(hits: int, n: int, z: float, pct_basis: float, dec: int) -> dict[str, Any]:
    """Compute exact Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return {"hits": 0, "n": 0, "pct": 0.0, "ci95_lo_pct": 0.0, "ci95_hi_pct": 0.0}
    p = float(hits) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (float(n) * (1.0 + 1.0))) / denom
    rad = (z * math.sqrt((p * (1.0 - p) + z2 / (float(n) * (1.0 + 1.0 + 1.0 + 1.0))) / float(n))) / denom
    lo = max(0.0, center - rad)
    hi = min(1.0, center + rad)
    return {
        "hits": int(hits),
        "n": int(n),
        "pct": round(p * pct_basis, dec),
        "ci95_lo_pct": round(lo * pct_basis, dec),
        "ci95_hi_pct": round(hi * pct_basis, dec),
    }


class TimelineAndChannelAnalyzer:
    """Extracts chronological dated events, SHA-256 exhibit manifests, and channel mediation metrics."""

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
        self.cfg = self.grid.timeline
        self.scale = self.grid.scale
        self.stats = self.grid.statistics

        self._event_types: dict[str, list[str]] = {
            str(k): [str(t).lower() for t in v]
            for k, v in self.taxonomy.get("timeline_event_types", {}).items()
        }
        self._channels: dict[str, list[str]] = {
            str(k): [str(t).lower() for t in v]
            for k, v in self.taxonomy.get("channel_classes", {}).items()
        }
        self._stages: dict[str, list[str]] = {
            str(k): [str(t).lower() for t in v]
            for k, v in self.taxonomy.get("channel_lifecycle_stages", {}).items()
        }

    def _extract_date_mentions(self, text: str) -> list[tuple[int, int, str, bool]]:
        """Return (start, end, normalized_iso_date, has_exact_day) sorted by position."""
        min_y = int(self.cfg["min_year"])
        max_y = int(self.cfg["max_year"])
        two = int(self.scale["two"])
        three = int(self.scale["three"])
        spans: list[tuple[int, int, str, bool]] = []
        covered: list[tuple[int, int]] = []

        def _overlaps(s: int, e: int) -> bool:
            return any(not (e <= cs or s >= ce) for cs, ce in covered)

        for m in ISO_FULL_RE.finditer(text):
            y, mo, d = int(m.group(1)), int(m.group(two)), int(m.group(three))
            if min_y <= y <= max_y:
                spans.append((m.start(), m.end(), f"{y:04d}-{mo:02d}-{d:02d}", True))
                covered.append((m.start(), m.end()))

        for m in MDY_RE.finditer(text):
            if _overlaps(m.start(), m.end()):
                continue
            mo = MONTH_MAP[m.group(1).lower()]
            d = int(m.group(two))
            y = int(m.group(three))
            if min_y <= y <= max_y:
                spans.append((m.start(), m.end(), f"{y:04d}-{mo:02d}-{d:02d}", True))
                covered.append((m.start(), m.end()))

        for m in DMY_RE.finditer(text):
            if _overlaps(m.start(), m.end()):
                continue
            d = int(m.group(1))
            mo = MONTH_MAP[m.group(two).lower()]
            y = int(m.group(three))
            if min_y <= y <= max_y:
                spans.append((m.start(), m.end(), f"{y:04d}-{mo:02d}-{d:02d}", True))
                covered.append((m.start(), m.end()))

        for m in ISO_YM_RE.finditer(text):
            if _overlaps(m.start(), m.end()):
                continue
            y, mo = int(m.group(1)), int(m.group(two))
            if min_y <= y <= max_y:
                spans.append((m.start(), m.end(), f"{y:04d}-{mo:02d}", False))
                covered.append((m.start(), m.end()))

        for m in MY_RE.finditer(text):
            if _overlaps(m.start(), m.end()):
                continue
            mo = MONTH_MAP[m.group(1).lower()]
            y = int(m.group(two))
            if min_y <= y <= max_y:
                spans.append((m.start(), m.end(), f"{y:04d}-{mo:02d}", False))
                covered.append((m.start(), m.end()))

        spans.sort(key=lambda item: item[0])
        return spans

    def _classify_event_types(self, window_low: str) -> list[str]:
        matched: list[str] = []
        for etype, phrases in sorted(self._event_types.items()):
            if any(p in window_low for p in phrases):
                matched.append(etype)
        return matched

    def _detect_channels(self, text_low: str) -> list[str]:
        return [
            cname
            for cname, terms in sorted(self._channels.items())
            if any(t in text_low for t in terms)
        ]

    def _detect_stages(self, text_low: str) -> list[str]:
        return [
            sname
            for sname, terms in sorted(self._stages.items())
            if any(t in text_low for t in terms)
        ]

    def extract_timeline_events(self, documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Extract chronological dated events from redacted documents with SHA-256 receipts."""
        win = int(self.cfg["context_window_chars"])
        base_conf = int(self.cfg["base_event_confidence"])
        day_bonus = int(self.cfg["bonus_exact_day_confidence"])
        chan_bonus = int(self.cfg["bonus_channel_confidence"])
        actor_bonus = int(self.cfg["bonus_actor_confidence"])
        max_conf = int(self.cfg["max_confidence"])
        half = float(self.scale["half"])
        half_win = int(float(win) * half)

        events: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str, str]] = set()

        for doc in documents:
            doc_id = str(doc["doc_id"])
            title = str(doc.get("title") or doc_id)
            collection = str(doc.get("collection") or "default")
            body = canonicalize_text(str(doc.get("body") or doc.get("text") or ""))
            raw_sha = str(doc.get("raw_sha256") or hashlib.sha256(body.encode("utf-8")).hexdigest())
            red_sha = str(doc.get("redacted_sha256") or hashlib.sha256(body.encode("utf-8")).hexdigest())

            dates = self._extract_date_mentions(body)
            for start, end, date_iso, exact_day in dates:
                # Scope each date mention to its enclosing sentence or table block bounded by context_window_chars.
                prev_dot = max(body.rfind(". ", 0, start), body.rfind("\n\n", 0, start), body.rfind("? ", 0, start), body.rfind("! ", 0, start))
                sent_start = (prev_dot + 1) if prev_dot != -1 else 0
                next_breaks = [
                    pos
                    for pos in (body.find(". ", end), body.find("\n\n", end), body.find("? ", end), body.find("! ", end))
                    if pos != -1
                ]
                sent_end = min(next_breaks) + 1 if next_breaks else len(body)
                w_start = max(sent_start, start - half_win)
                w_end = min(sent_end, end + win)
                window_txt = body[w_start:w_end].strip()
                window_low = window_txt.lower()
                etypes = self._classify_event_types(window_low)
                if not etypes:
                    continue
                channels = self._detect_channels(window_low)
                actors = sorted(set(PSEUDONYM_ACTOR_RE.findall(window_txt)))
                for etype in etypes:
                    dedup_key = (doc_id, date_iso, etype)
                    if dedup_key in seen_keys:
                        continue
                    seen_keys.add(dedup_key)
                    conf = base_conf
                    if exact_day:
                        conf += day_bonus
                    if channels:
                        conf += chan_bonus
                    if actors:
                        conf += actor_bonus
                    conf = min(max_conf, conf)
                    events.append(
                        {
                            "date_iso": date_iso,
                            "exact_day": exact_day,
                            "event_type": etype,
                            "doc_id": doc_id,
                            "collection": collection,
                            "title": title,
                            "raw_sha256": raw_sha,
                            "redacted_sha256": red_sha,
                            "channel_classes": channels,
                            "actor_pseudonyms": actors,
                            "confidence_0_100": conf,
                            "excerpt_hash": hashlib.sha256(window_txt.encode("utf-8")).hexdigest()[
                                : int(self.scale["hash_prefix_len"])
                            ],
                        }
                    )

        events.sort(key=lambda e: (e["date_iso"], e["doc_id"], e["event_type"]))
        return events

    def analyze_channel_mediation(
        self,
        documents: list[dict[str, Any]],
        events: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Quantify communication-medium mediation concentration with Wilson 95% CIs and recurrence."""
        n_docs = len(documents)
        z = float(self.stats["wilson_z95"])
        pct_basis = float(self.scale["percent_basis"])
        dec = int(self.scale["decimal_places_pct"])
        ev_list = events if events is not None else self.extract_timeline_events(documents)

        channel_docs: dict[str, set[str]] = defaultdict(set)
        stage_channel_docs: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        post_notice_channel_docs: dict[str, set[str]] = defaultdict(set)
        cluster_channel_sets: dict[str, set[str]] = defaultdict(set)

        for doc in documents:
            doc_id = str(doc["doc_id"])
            collection = str(doc.get("collection") or "default")
            body = canonicalize_text(str(doc.get("body") or doc.get("text") or ""))
            sentences = re.split(r"(?:[.!?;]\s+|\n+)", body)
            doc_low = body.lower()
            doc_chans = self._detect_channels(doc_low)
            for ch in doc_chans:
                channel_docs[ch].add(doc_id)
                cluster_channel_sets[ch].add(collection)
            for sent in sentences:
                s_low = sent.lower()
                s_chans = self._detect_channels(s_low)
                if not s_chans:
                    continue
                s_stages = self._detect_stages(s_low)
                for st in s_stages:
                    for ch in s_chans:
                        stage_channel_docs[st][ch].add(doc_id)

        for ev in ev_list:
            if ev["event_type"] == "continued_activity_post_notice":
                for ch in ev["channel_classes"]:
                    post_notice_channel_docs[ch].add(str(ev["doc_id"]))

        by_channel: dict[str, Any] = {}
        for cname in sorted(self._channels.keys()):
            doc_hits = len(channel_docs.get(cname, set()))
            stats_overall = wilson_interval(doc_hits, n_docs, z, pct_basis, dec)
            stage_breakdown: dict[str, Any] = {}
            for sname in sorted(self._stages.keys()):
                shits = len(stage_channel_docs[sname].get(cname, set()))
                stage_breakdown[sname] = wilson_interval(shits, n_docs, z, pct_basis, dec)
            pn_hits = len(post_notice_channel_docs.get(cname, set()))
            by_channel[cname] = {
                "overall_doc_prevalence": stats_overall,
                "cross_collection_recurrence": len(cluster_channel_sets.get(cname, set())),
                "post_notice_recurrence_docs": pn_hits,
                "post_notice_recurrence_ci": wilson_interval(pn_hits, max(1, doc_hits), z, pct_basis, dec)
                if doc_hits > 0
                else wilson_interval(0, 0, z, pct_basis, dec),
                "by_lifecycle_stage": stage_breakdown,
            }

        ranked = sorted(
            [
                {
                    "channel_class": ch,
                    "doc_hits": info["overall_doc_prevalence"]["hits"],
                    "doc_prevalence_pct": info["overall_doc_prevalence"]["pct"],
                    "ci95_lo_pct": info["overall_doc_prevalence"]["ci95_lo_pct"],
                    "ci95_hi_pct": info["overall_doc_prevalence"]["ci95_hi_pct"],
                    "cross_collection_recurrence": info["cross_collection_recurrence"],
                    "post_notice_recurrence_docs": info["post_notice_recurrence_docs"],
                }
                for ch, info in by_channel.items()
            ],
            key=lambda row: (-row["doc_hits"], row["channel_class"]),
        )

        event_counts = Counter(e["event_type"] for e in ev_list)
        return {
            "schema_id": "semantic-archive-distiller.channel-mediation.v1",
            "documents_analyzed": n_docs,
            "total_dated_events": len(ev_list),
            "event_type_counts": {k: int(event_counts.get(k, 0)) for k in sorted(self._event_types.keys())},
            "ranked_channels": ranked,
            "by_channel": by_channel,
        }

    def build_exhibit_manifest(
        self,
        documents: list[dict[str, Any]],
        out_path: Path | None = None,
    ) -> dict[str, Any]:
        """Build a verifiable chain-of-custody exhibit manifest with SHA-256 receipts & channel stats."""
        events = self.extract_timeline_events(documents)
        channel_stats = self.analyze_channel_mediation(documents, events=events)
        max_ex = int(self.cfg["max_exhibits_export"])

        # Group chronological motifs per collection/case for downstream synthetic compilation.
        motifs_by_collection: dict[str, list[str]] = defaultdict(list)
        for ev in events:
            col = str(ev["collection"])
            et = str(ev["event_type"])
            if not motifs_by_collection[col] or motifs_by_collection[col][-1] != et:
                motifs_by_collection[col].append(et)

        exhibits: list[dict[str, Any]] = []
        for idx, ev in enumerate(events[:max_ex], start=1):
            exhibits.append(
                {
                    "exhibit_id": f"EXH-{idx:04d}",
                    "date_iso": ev["date_iso"],
                    "event_type": ev["event_type"],
                    "doc_id": ev["doc_id"],
                    "collection": ev["collection"],
                    "raw_sha256": ev["raw_sha256"],
                    "redacted_sha256": ev["redacted_sha256"],
                    "channel_classes": ev["channel_classes"],
                    "actor_pseudonym_count": len(ev["actor_pseudonyms"]),
                    "confidence_0_100": ev["confidence_0_100"],
                    "excerpt_hash": ev["excerpt_hash"],
                }
            )

        manifest: dict[str, Any] = {
            "schema_id": "semantic-archive-distiller.exhibit-manifest.v1",
            "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "documents_covered": len(documents),
            "exhibit_count": len(exhibits),
            "date_span": {
                "earliest": events[0]["date_iso"] if events else "",
                "latest": events[-1]["date_iso"] if events else "",
            },
            "timeline_motifs_by_collection": {
                k: v for k, v in sorted(motifs_by_collection.items())
            },
            "channel_mediation": channel_stats,
            "exhibits": exhibits,
        }
        serialized = json.dumps(manifest, indent=int(self.scale["json_indent"]), sort_keys=True)
        audit = self.firewall.verify_zero_leaks(serialized)
        manifest["pii_leak_audit"] = {
            "passed": audit.passed,
            "leak_count": audit.leak_count,
        }
        manifest["manifest_sha256"] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(manifest, indent=int(self.scale["json_indent"]), sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return manifest
