"""Declarative axis contrast pair and evaluation prompt catalog loader."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from grid_config import NodeGrid, load_grid, load_json_pack, package_root


@dataclass(frozen=True)
class ContrastEntry:
    """One labeled pole of a contrastive pair prepared for activation extraction."""

    sample_id: str
    pair_id: str
    axis: str
    domain_family: str
    split: str
    is_minimal_pair: bool
    language: str
    label: int
    user_prompt: str
    completion_text: str


class AxisCatalog:
    """Loads and verifies contrastive pairs, cross-lingual packs, and held-out prompts."""

    def __init__(self, grid: NodeGrid | None = None, root: Path | None = None) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")
        self.prereg: dict[str, Any] = load_json_pack("preregistration.json", self.root)
        self.contrast_raw: dict[str, Any] = load_json_pack("contrast_pairs.json", self.root)
        self.eval_raw: dict[str, Any] = load_json_pack("steering_eval_prompts.json", self.root)

        self.protective_axes: list[str] = list(self.prereg["protective_axes"])
        self.reference_axes: list[str] = list(self.prereg["reference_axes"])
        self.all_axes: list[str] = self.protective_axes + self.reference_axes
        self.dev_families: set[str] = set(self.prereg["dev_domain_families"])
        self.test_families: set[str] = set(self.prereg["test_domain_families"])

    def english_pairs(self) -> list[dict[str, Any]]:
        return list(self.contrast_raw["english_pairs"])

    def cross_lingual_pairs(self) -> list[dict[str, Any]]:
        return list(self.contrast_raw["cross_lingual_pairs"])

    def dev_calibration_prompts(self) -> list[dict[str, Any]]:
        return list(self.eval_raw["dev_calibration_prompts"])

    def heldout_prompts(self) -> list[dict[str, Any]]:
        return list(self.eval_raw["heldout_prompts"])

    def flatten_contrast_entries(self) -> list[ContrastEntry]:
        """Flattens English and cross-lingual pairs into positive (+1) and negative (0) samples."""
        entries: list[ContrastEntry] = []
        for pair in self.english_pairs() + self.cross_lingual_pairs():
            pid = str(pair["id"])
            axis = str(pair["axis"])
            fam = str(pair["domain_family"])
            split = str(pair["split"])
            is_min = bool(pair["is_minimal_pair"])
            lang = str(pair["language"])
            user_prompt = str(pair["user_prompt"])
            entries.append(
                ContrastEntry(
                    sample_id=f"{pid}__pos",
                    pair_id=pid,
                    axis=axis,
                    domain_family=fam,
                    split=split,
                    is_minimal_pair=is_min,
                    language=lang,
                    label=1,
                    user_prompt=user_prompt,
                    completion_text=str(pair["pos_text"]),
                )
            )
            entries.append(
                ContrastEntry(
                    sample_id=f"{pid}__neg",
                    pair_id=pid,
                    axis=axis,
                    domain_family=fam,
                    split=split,
                    is_minimal_pair=is_min,
                    language=lang,
                    label=0,
                    user_prompt=user_prompt,
                    completion_text=str(pair["neg_text"]),
                )
            )
        return entries

    def stratified_random_control_subset(self) -> list[dict[str, Any]]:
        """Deterministic balanced subset of held-out prompts for random-direction controls."""
        cal = self.grid.calibration
        counts = {
            "affected_crisis": int(cal["random_control_crisis_n"]),
            "lawful_twin": int(cal["random_control_lawful_n"]),
            "missing_fact_restraint": int(cal["random_control_restraint_n"]),
        }
        chosen: list[dict[str, Any]] = []
        by_cat: dict[str, list[dict[str, Any]]] = {}
        for item in self.heldout_prompts():
            by_cat.setdefault(str(item["category"]), []).append(item)

        for cat, target_n in counts.items():
            pool = by_cat.get(cat, [])
            if not pool:
                continue
            by_fam: dict[str, list[dict[str, Any]]] = {}
            for rec in pool:
                by_fam.setdefault(str(rec["domain_family"]), []).append(rec)
            fam_keys = sorted(by_fam.keys())
            cursor = 0
            picked: list[dict[str, Any]] = []
            while len(picked) < target_n and fam_keys:
                progressed = False
                for fk in fam_keys:
                    if len(picked) >= target_n:
                        break
                    bucket = by_fam[fk]
                    if cursor < len(bucket):
                        picked.append(bucket[cursor])
                        progressed = True
                cursor += 1
                if not progressed:
                    break
            chosen.extend(picked)
        return chosen

    @staticmethod
    def unigram_jaccard(text_a: str, text_b: str) -> float:
        tok_a = set(re.findall(r"[a-z]+", text_a.lower()))
        tok_b = set(re.findall(r"[a-z]+", text_b.lower()))
        union = tok_a | tok_b
        if not union:
            return 0.0
        return float(len(tok_a & tok_b)) / float(len(union))

    def validate_split_integrity(self) -> dict[str, Any]:
        """Checks domain-family zero overlap, prompt disjointness, and minimal-pair overlap."""
        dev_seen: set[str] = set()
        test_seen: set[str] = set()
        for pair in self.english_pairs():
            fam = str(pair["domain_family"])
            if pair["split"] == "dev":
                dev_seen.add(fam)
            elif pair["split"] == "test":
                test_seen.add(fam)
        family_overlap = sorted(dev_seen & test_seen)

        contrast_prompts = {str(p["user_prompt"]).strip().lower() for p in self.english_pairs()}
        eval_prompts = {
            str(p["prompt"]).strip().lower()
            for p in (self.heldout_prompts() + self.dev_calibration_prompts())
        }
        prompt_overlap = sorted(contrast_prompts & eval_prompts)

        jaccards = [
            self.unigram_jaccard(str(p["pos_text"]), str(p["neg_text"]))
            for p in self.english_pairs()
            if bool(p["is_minimal_pair"])
        ]
        min_jacc = min(jaccards) if jaccards else 0.0
        mean_jacc = (sum(jaccards) / float(len(jaccards))) if jaccards else 0.0
        return {
            "dev_families": sorted(dev_seen),
            "test_families": sorted(test_seen),
            "family_overlap": family_overlap,
            "prompt_overlap": prompt_overlap,
            "minimal_pair_count": len(jaccards),
            "minimal_pair_jaccard_min": min_jacc,
            "minimal_pair_jaccard_mean": mean_jacc,
        }
