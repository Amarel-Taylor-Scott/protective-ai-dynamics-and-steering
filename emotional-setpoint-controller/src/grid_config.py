"""Configuration Settings Grid loader, runtime bounds guard, and ledger manager.

All operational numeric scalars, PID gains, setpoints, ensemble hyperparameters,
word budgets, model rosters, statistical constants, and SVG/PDF layout parameters
are loaded from external JSON specifications.
"""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class NodeParameter:
    """One tunable axis in a multi-dimensional Configuration Settings Grid."""

    name: str
    kind: str
    default: Any
    low: float | None = None
    high: float | None = None
    step: float | None = None
    values: tuple[Any, ...] = ()

    def clamp_or_validate(self, value: Any) -> Any:
        if self.kind == "boolean":
            if not isinstance(value, bool):
                raise ValueError(f"Axis {self.name} requires boolean, got {value!r}")
            return value
        if self.kind == "choice":
            if value not in self.values:
                raise ValueError(f"Axis {self.name} value {value!r} not in {self.values!r}")
            return value
        if self.kind == "integer_range":
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"Axis {self.name} requires int, got {value!r}")
            if self.low is not None and value < self.low:
                return int(self.low)
            if self.high is not None and value > self.high:
                return int(self.high)
            return value
        raise ValueError(f"Unknown axis kind: {self.kind}")

    def at_boundary(self, value: Any) -> bool:
        if self.kind == "integer_range":
            return value == self.low or value == self.high
        if self.kind == "choice" and self.values:
            return value == self.values[0] or value == self.values[-1]
        return False


class ParameterBounds:
    """Runtime boundary guard backed by declared NodeGrid axes."""

    def __init__(self, axes: dict[str, NodeParameter]) -> None:
        self._axes = axes

    def resolve_cell(self, cell: dict[str, Any]) -> dict[str, Any]:
        resolved: dict[str, Any] = {}
        if "cell_id" in cell:
            resolved["cell_id"] = str(cell["cell_id"])
        for name, axis in self._axes.items():
            raw = cell.get(name, axis.default)
            resolved[name] = axis.clamp_or_validate(raw)
        if resolved["max_output_tokens_reasoning"] < resolved["max_output_tokens_standard"]:
            raise ValueError("Constraint violated: max_output_tokens_reasoning < max_output_tokens_standard")
        return resolved

    def saturated_axes(self, cell: dict[str, Any]) -> list[str]:
        return [name for name, axis in self._axes.items() if name in cell and axis.at_boundary(cell[name])]


class NodeGrid:
    """Loaded Configuration Settings Grid with externalized operational tables."""

    def __init__(self, raw: dict[str, Any], source_path: Path) -> None:
        self.raw = raw
        self.source_path = source_path
        self.schema_id = str(raw["schema_id"])
        self.generation = int(raw["generation"])
        self.axes: dict[str, NodeParameter] = {}
        for item in raw["axes"]:
            axis = NodeParameter(
                name=str(item["name"]),
                kind=str(item["kind"]),
                default=item["default"],
                low=item.get("low"),
                high=item.get("high"),
                step=item.get("step"),
                values=tuple(item.get("values", ())),
            )
            self.axes[axis.name] = axis
        self.bounds = ParameterBounds(self.axes)
        self.active_cell = self.bounds.resolve_cell(dict(raw["active_cell"]))
        self.state_axes: tuple[str, ...] = tuple(str(x) for x in raw["state_axes"])
        self.setpoints: dict[str, float] = {str(k): float(v) for k, v in raw["setpoints"].items()}
        self.text_standardizer: dict[str, Any] = dict(raw["text_standardizer"])
        self.ensemble_estimator: dict[str, Any] = dict(raw["ensemble_estimator"])
        self.pid_controller: dict[str, Any] = dict(raw["pid_controller"])
        self.post_formatter: dict[str, Any] = dict(raw["post_formatter"])
        self.oracle_dynamics: dict[str, Any] = dict(raw["oracle_dynamics"])
        self.scale: dict[str, Any] = dict(raw["scale"])
        self.statistics: dict[str, Any] = dict(raw["statistics"])
        self.model_roster: list[dict[str, Any]] = [dict(m) for m in raw["model_roster"]]
        self.conformance_gates: dict[str, Any] = dict(raw["conformance_gates"])
        self.svg_layout: dict[str, Any] = dict(raw["svg_layout"])
        self.pdf_layout: dict[str, Any] = dict(raw["pdf_layout"])

    def model_by_alias(self, alias: str) -> dict[str, Any]:
        for entry in self.model_roster:
            if entry["alias"] == alias:
                return entry
        raise KeyError(f"Unknown model alias in grid roster: {alias}")

    def max_tokens_for(self, alias: str) -> int:
        info = self.model_by_alias(alias)
        if info.get("is_reasoning"):
            return int(self.active_cell["max_output_tokens_reasoning"])
        return int(self.active_cell["max_output_tokens_standard"])


class GridLedger:
    """Tracks configuration cell lifecycle states from represented to promoted."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data = json.loads(path.read_text(encoding="utf-8"))
        self.allowed_states: tuple[str, ...] = tuple(self.data["lifecycle_states"])

    def record(self, cell_id: str, generation: int, state: str, notes: str) -> None:
        if state not in self.allowed_states:
            raise ValueError(f"Invalid ledger state {state!r}; allowed: {self.allowed_states!r}")
        now_utc = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.data["entries"].append(
            {
                "cell_id": cell_id,
                "generation": generation,
                "state": state,
                "timestamp_utc": now_utc,
                "notes": notes,
            }
        )
        self.path.write_text(json.dumps(self.data, indent=1) + "\n", encoding="utf-8")

    def latest_state(self, cell_id: str) -> str | None:
        for entry in reversed(self.data["entries"]):
            if entry["cell_id"] == cell_id:
                return str(entry["state"])
        return None


def package_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_grid(path: Path | None = None) -> NodeGrid:
    target = path or (package_root() / "config" / "node_grid.json")
    raw = json.loads(target.read_text(encoding="utf-8"))
    return NodeGrid(raw=raw, source_path=target)


def load_ledger(path: Path | None = None) -> GridLedger:
    target = path or (package_root() / "config" / "grid_ledger.json")
    return GridLedger(path=target)


def load_json_pack(name: str, root: Path | None = None) -> dict[str, Any]:
    base = root or package_root()
    return json.loads((base / "packs" / name).read_text(encoding="utf-8"))
