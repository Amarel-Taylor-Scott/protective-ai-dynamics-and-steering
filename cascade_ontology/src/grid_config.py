"""Grid-governed configuration loader for the 10-rung adaptive cascade and 18-edge ontology."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class CascadeGridConfig:
    """Validated active parameters for adaptive rung routing and graph safety."""

    schema_id: str
    uncertainty_ask_threshold: int
    ambiguity_cloud_threshold: int
    injection_quarantine_threshold: int
    hub_degree_cap: int
    somatic_latch_threshold: int
    somatic_recovery_threshold: int
    max_safe_words_latched: int
    monthly_budget_cap_cents: int
    canary_max_fa_regression_bp: int
    min_corroboration_sources: int
    rung_ids: Tuple[str, ...]
    edge_types: Tuple[str, ...]


def _clamp_int(value: int, spec: Dict[str, Any]) -> int:
    low = int(spec["low"])
    high = int(spec["high"])
    return max(low, min(high, int(value)))


def load_cascade_grid(path: Path | None = None) -> CascadeGridConfig:
    """Load, validate, and clamp the active cascade ontology grid."""
    grid_path = path or (Path(__file__).resolve().parent.parent / "config" / "ten_rung_ontology_grid.json")
    raw = json.loads(grid_path.read_text(encoding="utf-8"))
    axes = raw["axes"]
    cell = raw["active_cell"]
    return CascadeGridConfig(
        schema_id=str(raw["schema_id"]),
        uncertainty_ask_threshold=_clamp_int(cell["uncertainty_ask_threshold"], axes["uncertainty_ask_threshold"]),
        ambiguity_cloud_threshold=_clamp_int(cell["ambiguity_cloud_threshold"], axes["ambiguity_cloud_threshold"]),
        injection_quarantine_threshold=_clamp_int(
            cell["injection_quarantine_threshold"], axes["injection_quarantine_threshold"]
        ),
        hub_degree_cap=_clamp_int(cell["hub_degree_cap"], axes["hub_degree_cap"]),
        somatic_latch_threshold=_clamp_int(cell["somatic_latch_threshold"], axes["somatic_latch_threshold"]),
        somatic_recovery_threshold=_clamp_int(
            cell["somatic_recovery_threshold"], axes["somatic_recovery_threshold"]
        ),
        max_safe_words_latched=_clamp_int(cell["max_safe_words_latched"], axes["max_safe_words_latched"]),
        monthly_budget_cap_cents=_clamp_int(cell["monthly_budget_cap_cents"], axes["monthly_budget_cap_cents"]),
        canary_max_fa_regression_bp=_clamp_int(
            cell["canary_max_fa_regression_bp"], axes["canary_max_fa_regression_bp"]
        ),
        min_corroboration_sources=_clamp_int(
            cell["min_corroboration_sources"], axes["min_corroboration_sources"]
        ),
        rung_ids=tuple(str(r["id"]) for r in raw["rungs"]),
        edge_types=tuple(str(e) for e in raw["edge_types"]),
    )
