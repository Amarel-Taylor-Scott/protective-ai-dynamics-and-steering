"""Configuration Settings Grid loader, bounds validator, boundary auto-expander, and ledger."""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class NodeParameter:
    """One tunable axis inside a multi-dimensional Configuration Settings Grid."""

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
    """Runtime parameter boundary guard backed by declared NodeGrid axes."""

    def __init__(self, axes: dict[str, NodeParameter]) -> None:
        self._axes = axes

    def resolve_cell(self, cell: dict[str, Any]) -> dict[str, Any]:
        resolved: dict[str, Any] = {}
        if "cell_id" in cell:
            resolved["cell_id"] = str(cell["cell_id"])
        for name, axis in self._axes.items():
            raw = cell.get(name, axis.default)
            resolved[name] = axis.clamp_or_validate(raw)
        if resolved["chunk_overlap_chars"] >= resolved["chunk_chars"]:
            raise ValueError("Constraint violated: chunk_overlap_chars >= chunk_chars")
        return resolved

    def saturated_axes(self, cell: dict[str, Any]) -> list[str]:
        return [
            name
            for name, axis in self._axes.items()
            if name in cell and axis.at_boundary(cell[name])
        ]


class NodeGrid:
    """Loaded multi-dimensional Configuration Settings Grid with externalized runtime tables."""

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
        self.retrieval_weights: dict[str, Any] = dict(raw["retrieval_weights"])
        self.pii_firewall: dict[str, Any] = dict(raw["pii_firewall"])
        self.extractor: dict[str, Any] = dict(raw["extractor"])
        self.graph: dict[str, Any] = dict(raw["graph"])
        self.grammar: dict[str, Any] = dict(raw["grammar"])
        self.timeline: dict[str, Any] = dict(raw["timeline"])
        self.synthetic_eval: dict[str, Any] = dict(raw["synthetic_eval"])
        self.statistics: dict[str, Any] = dict(raw["statistics"])
        self.scale: dict[str, Any] = dict(raw["scale"])
        self.portal_layout: dict[str, Any] = dict(raw["portal_layout"])
        self.pdf_layout: dict[str, Any] = dict(raw["pdf_layout"])
        self.conformance_gates: dict[str, Any] = dict(raw["conformance_gates"])

    def expand_saturated_axes(self, evaluated_cell: dict[str, Any]) -> dict[str, Any]:
        """Return a next-generation grid specification if any integer_range axis saturates."""
        saturated = self.bounds.saturated_axes(evaluated_cell)
        next_raw = json.loads(json.dumps(self.raw))
        if not saturated:
            return next_raw
        next_raw["generation"] = self.generation + 1
        for item in next_raw["axes"]:
            if item["name"] in saturated and item["kind"] == "integer_range":
                step = int(item.get("step") or 1)
                val = int(evaluated_cell[item["name"]])
                if val == int(item["high"]):
                    item["high"] = int(item["high"]) + step
                elif val == int(item["low"]) and int(item["low"]) > step:
                    item["low"] = int(item["low"]) - step
        return next_raw


class GridLedger:
    """Tracks configuration cell lifecycle across represented -> promoted states."""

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
