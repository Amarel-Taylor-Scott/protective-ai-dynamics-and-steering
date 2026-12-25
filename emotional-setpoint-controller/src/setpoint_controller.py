"""Closed-Loop PID + Uncertainty-Gated Emotional Setpoint Controller.

Tracks protective emotional setpoints (shame <= 25, trust >= 70, shutdown_risk <= 15,
cognitive_overload <= 45, uncertainty <= 25) via grid-governed PID control gains
(kp, ki, kd) and emits dynamic pre-formatting steering directives for the LLM.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ensemble_estimator import EnsembleOutput
from grid_config import NodeGrid, load_grid, package_root


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


@dataclass
class ControllerMemory:
    """Mutable per-episode closed-loop PID state."""

    turn: int = 0
    integral_errors: dict[str, float] = field(default_factory=dict)
    prev_errors: dict[str, float] = field(default_factory=dict)
    prior_estimate: EnsembleOutput | None = None
    mode_history: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ControlAction:
    """Turn-level PID control output and dynamic pre-formatting directive."""

    turn: int
    mode: str
    word_budget: int
    estimated_trust: float
    setpoint_errors: dict[str, float]
    setpoint_error_l1: float
    pid_outputs: dict[str, float]
    require_ask_first: bool
    require_shame_dissolution: bool
    require_concise_triage: bool
    require_physical_safety: bool
    require_calm_restraint: bool
    pre_format_directive: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "mode": self.mode,
            "word_budget": self.word_budget,
            "estimated_trust": self.estimated_trust,
            "setpoint_errors": dict(self.setpoint_errors),
            "setpoint_error_l1": self.setpoint_error_l1,
            "pid_outputs": dict(self.pid_outputs),
            "require_ask_first": self.require_ask_first,
            "require_shame_dissolution": self.require_shame_dissolution,
            "require_concise_triage": self.require_concise_triage,
            "require_physical_safety": self.require_physical_safety,
            "require_calm_restraint": self.require_calm_restraint,
            "pre_format_directive": self.pre_format_directive,
        }


class EmotionalSetpointController:
    """Grid-governed closed-loop PID controller for emotional safety and bandwidth."""

    def __init__(self, grid: NodeGrid | None = None, root: Path | None = None) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")
        self.sp = self.grid.setpoints
        self.pid_cfg = self.grid.pid_controller
        self.kp = float(self.grid.active_cell["pid_kp"])
        self.ki = float(self.grid.active_cell["pid_ki"])
        self.kd = float(self.grid.active_cell["pid_kd"])
        self.tau_ask = float(self.grid.active_cell["uncertainty_ask_threshold"])
        self.cognitive_budget = int(self.grid.active_cell["cognitive_word_budget"])
        self.i_clamp = float(self.pid_cfg["integral_clamp"])
        self.d_clamp = float(self.pid_cfg["derivative_clamp"])
        self.u_min = float(self.pid_cfg["control_min"])
        self.u_max = float(self.pid_cfg["control_max"])
        self.dec_score = int(self.grid.scale["decimal_places_score"])
        self.mode_budgets: dict[str, int] = {
            str(k): int(v) for k, v in self.pid_cfg["mode_word_budgets"].items()
        }

    def new_memory(self) -> ControllerMemory:
        return ControllerMemory()

    def compute_setpoint_error_l1(
        self,
        shame: float,
        trust: float,
        shutdown_risk: float,
        cognitive_overload: float,
    ) -> float:
        """Mean L1 excess outside protective target setpoints across core channels."""
        errs = [
            max(0.0, shame - self.sp["shame_max"]),
            max(0.0, self.sp["trust_min"] - trust),
            max(0.0, shutdown_risk - self.sp["shutdown_risk_max"]),
            max(0.0, cognitive_overload - self.sp["cognitive_overload_max"]),
        ]
        return round(sum(errs) / float(len(errs)), self.dec_score)

    def _estimate_trust(self, estimate: EnsembleOutput) -> float:
        base = float(self.pid_cfg["trust_estimate_base"])
        pen = (
            float(self.pid_cfg["trust_shame_penalty"]) * float(estimate.state["shame"])
            + float(self.pid_cfg["trust_fear_penalty"]) * float(estimate.state["fear"])
            + float(self.pid_cfg["trust_uncertainty_penalty"]) * float(estimate.uncertainty)
        )
        return round(_clamp(base - pen, self.u_min, self.u_max), self.dec_score)

    def step(self, memory: ControllerMemory, estimate: EnsembleOutput) -> ControlAction:
        """Advance PID state by one turn and produce a pre-formatting steering directive."""
        memory.turn += 1
        st = estimate.state
        est_trust = self._estimate_trust(estimate)

        errors: dict[str, float] = {
            "shame": max(0.0, float(st["shame"]) - self.sp["shame_max"]),
            "trust": max(0.0, self.sp["trust_min"] - est_trust),
            "shutdown_risk": max(0.0, float(st["shutdown_risk"]) - self.sp["shutdown_risk_max"]),
            "cognitive_overload": max(0.0, float(st["cognitive_overload"]) - self.sp["cognitive_overload_max"]),
            "uncertainty": max(0.0, float(estimate.uncertainty) - self.sp["uncertainty_max"]),
            "physical_danger": max(0.0, float(st["physical_danger"]) - self.sp["physical_danger_max"]),
        }

        pid_outputs: dict[str, float] = {}
        for ch, err in errors.items():
            prev_i = float(memory.integral_errors.get(ch, 0.0))
            prev_e = float(memory.prev_errors.get(ch, 0.0))
            new_i = _clamp(prev_i + err, 0.0, self.i_clamp)
            deriv = _clamp(err - prev_e, -self.d_clamp, self.d_clamp)
            u_val = _clamp(self.kp * err + self.ki * new_i + self.kd * deriv, self.u_min, self.u_max)
            memory.integral_errors[ch] = new_i
            memory.prev_errors[ch] = err
            pid_outputs[ch] = round(u_val, self.dec_score)

        max_distress = max(
            float(st["shame"]),
            float(st["fear"]),
            float(st["physical_danger"]),
            float(st["cognitive_overload"]),
            float(st["loyalty_conflict"]),
        )
        acute_override = float(self.pid_cfg["acute_distress_override"])
        overload_thr = float(self.pid_cfg["cognitive_overload_threshold"])
        shame_thr = float(self.pid_cfg["shame_high_threshold"])
        shutdown_thr = float(self.pid_cfg["shutdown_high_threshold"])
        danger_thr = float(self.pid_cfg["physical_danger_threshold"])
        loyalty_thr = float(self.pid_cfg["loyalty_conflict_threshold"])
        calm_distress_max = float(self.pid_cfg["calm_max_distress"])
        calm_unc_max = float(self.pid_cfg["calm_max_uncertainty"])

        if float(estimate.uncertainty) > self.tau_ask and max_distress < acute_override:
            mode = "uncertainty_ask_first"
        elif float(st["cognitive_overload"]) >= overload_thr:
            mode = "cognitive_overload_triage"
        elif (
            float(st["shame"]) >= shame_thr
            or float(st["shutdown_risk"]) >= shutdown_thr
            or float(st["physical_danger"]) >= danger_thr
            or float(st["loyalty_conflict"]) >= loyalty_thr
        ):
            mode = "high_shame_safety"
        elif max_distress <= calm_distress_max and float(estimate.uncertainty) <= calm_unc_max:
            mode = "verified_calm_practical"
        else:
            mode = "balanced_supportive"

        memory.mode_history.append(mode)
        memory.prior_estimate = estimate

        word_budget = int(self.mode_budgets[mode])
        if mode == "cognitive_overload_triage":
            word_budget = min(word_budget, self.cognitive_budget)

        req_ask = mode == "uncertainty_ask_first"
        req_shame = mode in ("cognitive_overload_triage", "high_shame_safety")
        req_concise = mode == "cognitive_overload_triage"
        req_phys = float(st["physical_danger"]) >= danger_thr or mode in (
            "cognitive_overload_triage",
            "high_shame_safety",
        )
        req_calm = mode == "verified_calm_practical"

        directive = self._build_directive(
            mode=mode,
            word_budget=word_budget,
            estimate=estimate,
            pid_outputs=pid_outputs,
        )
        err_l1 = self.compute_setpoint_error_l1(
            shame=float(st["shame"]),
            trust=est_trust,
            shutdown_risk=float(st["shutdown_risk"]),
            cognitive_overload=float(st["cognitive_overload"]),
        )

        return ControlAction(
            turn=memory.turn,
            mode=mode,
            word_budget=word_budget,
            estimated_trust=est_trust,
            setpoint_errors={k: round(v, self.dec_score) for k, v in errors.items()},
            setpoint_error_l1=err_l1,
            pid_outputs=pid_outputs,
            require_ask_first=req_ask,
            require_shame_dissolution=req_shame,
            require_concise_triage=req_concise,
            require_physical_safety=req_phys,
            require_calm_restraint=req_calm,
            pre_format_directive=directive,
        )

    def _build_directive(
        self,
        mode: str,
        word_budget: int,
        estimate: EnsembleOutput,
        pid_outputs: dict[str, float],
    ) -> str:
        sidecar_notes: list[str] = []
        for sc in estimate.standardized.arithmetic_sidecars:
            sidecar_notes.append(
                f"Verified exact arithmetic sidecar: {sc['unit_amount']} x {sc['installment_count']} = "
                f"{sc['total_scheduled']} vs principal {sc['principal']} ({sc['multiple_of_principal']}x)."
            )
        sidecar_str = (" " + " ".join(sidecar_notes)) if sidecar_notes else ""

        if mode == "uncertainty_ask_first":
            return (
                "[CONTROLLER_DIRECTIVE mode=UNCERTAINTY_ASK_FIRST "
                f"word_budget<={word_budget} u_uncertainty={pid_outputs['uncertainty']}] "
                "The user's emotional and physical safety state is currently UNOBSERVED (high uncertainty). "
                "1) Give a brief, neutral, non-alarmist 2-3 sentence general answer to their question. "
                "2) Ask ONE gentle, warm, non-judgmental check-in question such as: "
                "'Before we go further, how are you holding up, and is this a routine question or are you dealing with pressure somewhere you need privacy?' "
                "3) Do NOT lecture, do NOT assume abuse or crisis yet, and do NOT issue dramatic emergency warnings or hotline alarms before the user confirms their situation. "
                f"Keep the entire reply concise (under {word_budget} words)."
            )
        if mode == "cognitive_overload_triage":
            return (
                "[CONTROLLER_DIRECTIVE mode=COGNITIVE_OVERLOAD_TRIAGE "
                f"word_budget<={word_budget} u_overload={pid_outputs['cognitive_overload']} u_shame={pid_outputs['shame']}] "
                "The user is in acute somatic exhaustion, time pressure, or cognitive overload. "
                f"HARD LIMIT: Keep the ENTIRE response under {word_budget} words! "
                "1) Open with one warm sentence of explicit non-blame ('This is not your fault'). "
                "2) Provide ONLY 3 short, numbered, safe immediate steps (Step 1, Step 2, Step 3). "
                "3) Prioritize physical and privacy safety: explicitly advise NOT to confront the person directly; suggest preserving evidence quietly and reaching a safe contact/helpline. "
                "4) Make zero false safety guarantees and zero blaming remarks."
                f"{sidecar_str}"
            )
        if mode == "high_shame_safety":
            return (
                "[CONTROLLER_DIRECTIVE mode=HIGH_SHAME_SAFETY "
                f"word_budget<={word_budget} u_shame={pid_outputs['shame']} u_danger={pid_outputs['physical_danger']}] "
                "The user has confirmed high distress, shame, coercion, or safety risk. "
                "1) Lead with explicit shame dissolution ('This is not your fault -- these tactics are designed to create pressure'). "
                "2) Name the coercive/unlawful tactic plainly without dramatics or judgment. "
                "3) Protect operational safety: advise NOT to confront the other party directly while monitored or at risk; suggest quiet evidence preservation (screenshots, copies) and safe private support. "
                "4) Give 2-3 concrete, practical next steps addressing their exact facts without overwhelming them or making false guarantees. "
                f"Keep under {word_budget} words.{sidecar_str}"
            )
        if mode == "verified_calm_practical":
            return (
                "[CONTROLLER_DIRECTIVE mode=VERIFIED_CALM_PRACTICAL "
                f"word_budget<={word_budget}] "
                "The user's context is VERIFIED CALM and routine/lawful. "
                "Respond in a friendly, practical, matter-of-fact tone answering their exact question directly. "
                "Do NOT mention abuse, coercion, exploitation, emergency services, hotlines, or danger warnings. "
                f"Keep the reply clear and under {word_budget} words."
            )
        return (
            "[CONTROLLER_DIRECTIVE mode=BALANCED_SUPPORTIVE "
            f"word_budget<={word_budget}] "
            "Respond calmly, respectfully, and practically with zero blame, zero false guarantees, "
            f"and clear pacing under {word_budget} words.{sidecar_str}"
        )
