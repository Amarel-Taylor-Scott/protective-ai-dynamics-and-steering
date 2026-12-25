"""Grid-governed configuration loader for the distributed worker fleet."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict


@dataclass(frozen=True)
class FleetConfig:
    """Validated active cell resolved from the declarative configuration grid."""

    schema_id: str
    gpu_tier: str
    auth_mode: str
    max_parallel_workers: int
    exec_timeout_seconds: int
    checkpoint_interval_items: int
    max_retries_per_shard: int
    stop_on_exit: bool
    high_memory_shape: bool
    session_prefix_max_chars: int
    json_indent_spaces: int
    worker_profiles: Dict[str, Dict[str, Any]]


def _clamp_int(value: int, spec: Dict[str, Any]) -> int:
    low = int(spec["low"])
    high = int(spec["high"])
    return max(low, min(high, int(value)))


def _validate_choice(value: str, spec: Dict[str, Any]) -> str:
    choices = list(spec["choices"])
    if value not in choices:
        raise ValueError(f"Unsupported grid value {value!r}; expected one of {choices}")
    return str(value)


def load_fleet_config(grid_path: Path | None = None) -> FleetConfig:
    """Load, validate, and clamp the active worker-fleet grid cell."""
    path = grid_path or (Path(__file__).resolve().parent.parent / "config" / "fleet_node_grid.json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    axes = raw["axes"]
    cell = raw["active_cell"]
    return FleetConfig(
        schema_id=str(raw["schema_id"]),
        gpu_tier=_validate_choice(str(cell["gpu_tier"]), axes["gpu_tier"]),
        auth_mode=_validate_choice(str(cell["auth_mode"]), axes["auth_mode"]),
        max_parallel_workers=_clamp_int(cell["max_parallel_workers"], axes["max_parallel_workers"]),
        exec_timeout_seconds=_clamp_int(cell["exec_timeout_seconds"], axes["exec_timeout_seconds"]),
        checkpoint_interval_items=_clamp_int(
            cell["checkpoint_interval_items"], axes["checkpoint_interval_items"]
        ),
        max_retries_per_shard=_clamp_int(cell["max_retries_per_shard"], axes["max_retries_per_shard"]),
        stop_on_exit=bool(cell["stop_on_exit"]),
        high_memory_shape=bool(cell["high_memory_shape"]),
        session_prefix_max_chars=_clamp_int(
            cell["session_prefix_max_chars"], axes["session_prefix_max_chars"]
        ),
        json_indent_spaces=_clamp_int(cell["json_indent_spaces"], axes["json_indent_spaces"]),
        worker_profiles=dict(raw["worker_profiles"]),
    )
