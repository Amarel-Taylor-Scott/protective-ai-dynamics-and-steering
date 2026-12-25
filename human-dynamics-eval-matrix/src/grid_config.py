"""Grid-first configuration, ParameterBounds clamping, and GridLedger tracking.

Strictly adheres to ZeroHardcodedValuesAstGate and DomainAgnosticNamingGate.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def package_root() -> Path:
    return Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class ParameterBounds:
    """Clamps operational parameters against declarative NodeGrid axis bounds."""

    axes: dict[str, dict[str, Any]]

    def clamp(self, name: str, value: Any) -> Any:
        spec = self.axes.get(name)
        if spec is None:
            return value
        kind = spec["kind"]
        if kind == "integer_range":
            low = int(spec["low"])
            high = int(spec["high"])
            val = int(value)
            if val < low:
                return low
            if val > high:
                return high
            return val
        if kind == "choice":
            allowed = list(spec["values"])
            return value if value in allowed else spec["default"]
        if kind == "boolean":
            return bool(value)
        return value


class NodeGrid:
    """Typed wrapper over config/node_grid.json with runtime clamping."""

    def __init__(self, raw: dict[str, Any], path: Path) -> None:
        self.raw = raw
        self.path = path
        self.schema_id = str(raw["schema_id"])
        self.generation = int(raw["generation"])
        self.axes_map: dict[str, dict[str, Any]] = {
            str(ax["name"]): dict(ax) for ax in raw["axes"]
        }
        self.bounds = ParameterBounds(self.axes_map)
        self.active_cell: dict[str, Any] = {
            k: self.bounds.clamp(k, v) for k, v in raw["active_cell"].items()
        }
        self.matrix_bounds: dict[str, Any] = dict(raw["matrix_bounds"])
        self.grading_bounds: dict[str, Any] = dict(raw["grading_bounds"])
        self.hypothesis_thresholds: dict[str, Any] = dict(raw["hypothesis_thresholds"])
        self.scale: dict[str, Any] = dict(raw["scale"])
        self.statistics: dict[str, Any] = dict(raw["statistics"])
        self.model_roster: list[dict[str, Any]] = [dict(m) for m in raw["model_roster"]]
        self.conformance_gates: dict[str, Any] = dict(raw["conformance_gates"])
        self.colab_notebook: dict[str, Any] = dict(raw["colab_notebook"])
        self.svg_layout: dict[str, Any] = dict(raw["svg_layout"])
        self.pdf_layout: dict[str, Any] = dict(raw["pdf_layout"])

    def model_by_alias(self, alias: str) -> dict[str, Any]:
        for item in self.model_roster:
            if item["alias"] == alias:
                return item
        raise KeyError(f"Unknown model alias: {alias}")

    def max_tokens_for(self, alias: str) -> int:
        info = self.model_by_alias(alias)
        if bool(info.get("is_reasoning", False)):
            return int(self.active_cell["max_output_tokens_reasoning"])
        return int(self.active_cell["max_output_tokens_standard"])


class GridLedger:
    """Append-only lifecycle ledger for NodeGrid cells."""

    def __init__(self, raw: dict[str, Any], path: Path) -> None:
        self.raw = raw
        self.path = path
        self.allowed_states: tuple[str, ...] = tuple(raw["lifecycle_states"])

    def record(self, cell_id: str, generation: int, state: str, notes: str) -> dict[str, Any]:
        if state not in self.allowed_states:
            raise ValueError(f"Invalid lifecycle state: {state}")
        entry = {
            "cell_id": cell_id,
            "generation": generation,
            "state": state,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "notes": notes,
        }
        self.raw["entries"].append(entry)
        self.path.write_text(json.dumps(self.raw, indent=1) + "\n", encoding="utf-8")
        return entry


def load_grid(path: Path | None = None) -> NodeGrid:
    grid_path = path or (package_root() / "config" / "node_grid.json")
    raw = json.loads(grid_path.read_text(encoding="utf-8"))
    return NodeGrid(raw=raw, path=grid_path)


def load_ledger(path: Path | None = None) -> GridLedger:
    ledger_path = path or (package_root() / "config" / "grid_ledger.json")
    raw = json.loads(ledger_path.read_text(encoding="utf-8"))
    return GridLedger(raw=raw, path=ledger_path)
