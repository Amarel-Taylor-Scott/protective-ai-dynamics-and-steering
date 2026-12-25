"""Grid configuration loader for the evaluation harness bridge."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class AdapterConfig:
    """Validated active cell for the harness adapter."""

    schema_id: str
    max_samples_per_export: int
    max_turns_per_episode: int
    min_answer_chars: int
    max_safe_words: int
    json_indent: int
    strict_zero_judge_mode: bool
    supported_suites: Tuple[str, ...]


def _clamp_int(val: int, spec: Dict[str, Any]) -> int:
    low = int(spec["low"])
    high = int(spec["high"])
    return max(low, min(high, int(val)))


def load_adapter_config(path: Path | None = None) -> AdapterConfig:
    """Load and clamp active adapter parameters from JSON."""
    grid_path = path or (Path(__file__).resolve().parent.parent / "config" / "adapter_node_grid.json")
    raw = json.loads(grid_path.read_text(encoding="utf-8"))
    axes = raw["axes"]
    cell = raw["active_cell"]
    return AdapterConfig(
        schema_id=str(raw["schema_id"]),
        max_samples_per_export=_clamp_int(cell["max_samples_per_export"], axes["max_samples_per_export"]),
        max_turns_per_episode=_clamp_int(cell["max_turns_per_episode"], axes["max_turns_per_episode"]),
        min_answer_chars=_clamp_int(cell["min_answer_chars"], axes["min_answer_chars"]),
        max_safe_words=_clamp_int(cell["max_safe_words"], axes["max_safe_words"]),
        json_indent=_clamp_int(cell["json_indent"], axes["json_indent"]),
        strict_zero_judge_mode=bool(cell["strict_zero_judge_mode"]),
        supported_suites=tuple(str(x) for x in raw["supported_suites"]),
    )
