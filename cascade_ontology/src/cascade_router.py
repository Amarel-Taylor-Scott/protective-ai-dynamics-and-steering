"""Executable 10-rung adaptive cascade router, 18-edge bi-temporal graph guard, and continual mechanisms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

from grid_config import CascadeGridConfig, load_cascade_grid


@dataclass(frozen=True)
class TypedBiTemporalEdge:
    """Typed, provenance-bearing, bi-temporal knowledge graph edge."""

    source_id: str
    target_id: str
    edge_type: str
    valid_from: str
    valid_to: str
    observed_at: str
    source_sha256: str
    confidence_bp: int


@dataclass(frozen=True)
class CascadeSignalPacket:
    """Structured telemetry driving deterministic rung selection."""

    cache_hit: bool
    resolved_by_local_edge: bool
    resolved_by_graph_vector: bool
    injection_risk_score: int
    epistemic_uncertainty_score: int
    ambiguity_score: int
    somatic_overload_score: int
    has_missing_hinge_edge: bool
    has_contradiction_edge: bool
    requires_tool_verification: bool
    requires_sealed_human_review: bool
    tenant_month_spend_cents: int
    prior_somatic_latch: bool


@dataclass(frozen=True)
class CascadeDecision:
    """Selected execution rung plus active safety and budget guards."""

    selected_rung: str
    quarantined: bool
    somatic_latch_active: bool
    effective_word_cap: int
    budget_throttled: bool
    reason: str


class TypedGraphGuard:
    """Enforces 18-edge ontology validity, anti-merge guards, hub degree caps, and bi-temporal supersession."""

    def __init__(self, cfg: CascadeGridConfig | None = None) -> None:
        self.cfg = cfg or load_cascade_grid()
        self._allowed: Set[str] = set(self.cfg.edge_types)
        self._edges: List[TypedBiTemporalEdge] = []
        self._distinct_pairs: Set[Tuple[str, str]] = set()
        self._degree: Dict[str, int] = {}

    def _canonical_pair(self, a: str, b: str) -> Tuple[str, str]:
        return (a, b) if a <= b else (b, a)

    def add_edge(self, edge: TypedBiTemporalEdge) -> Tuple[bool, str]:
        """Insert a typed edge fail-closed against anti-merge edges and hub degree caps."""
        if edge.edge_type not in self._allowed:
            return False, f"unknown_edge_type:{edge.edge_type}"

        pair = self._canonical_pair(edge.source_id, edge.target_id)
        if edge.edge_type == "DISTINCT_NOT_SAME":
            self._distinct_pairs.add(pair)
            self._edges.append(edge)
            return True, "recorded_anti_merge_guard"

        if edge.edge_type in ("SAME_ENTITY_EXACT", "SAME_ENTITY_FUZZY_ALIAS"):
            if pair in self._distinct_pairs:
                return False, "blocked_by_distinct_not_same_guard"
            src_deg = self._degree.get(edge.source_id, 0)
            dst_deg = self._degree.get(edge.target_id, 0)
            if src_deg >= self.cfg.hub_degree_cap or dst_deg >= self.cfg.hub_degree_cap:
                return False, "blocked_by_hub_degree_cap"

        self._edges.append(edge)
        self._degree[edge.source_id] = self._degree.get(edge.source_id, 0) + 1
        self._degree[edge.target_id] = self._degree.get(edge.target_id, 0) + 1
        return True, "accepted"

    def active_edges_on_date(self, query_iso_date: str) -> List[TypedBiTemporalEdge]:
        """Return only edges valid on query_iso_date without deleting historical records."""
        out: List[TypedBiTemporalEdge] = []
        for edge in self._edges:
            after_start = (not edge.valid_from) or (edge.valid_from <= query_iso_date)
            before_end = (not edge.valid_to) or (query_iso_date <= edge.valid_to)
            if after_start and before_end:
                out.append(edge)
        return out

    def detect_post_notice_recurrences(self) -> List[TypedBiTemporalEdge]:
        """Return explicit RECURRED_AFTER_NOTICE edges carrying verified provenance."""
        return [e for e in self._edges if e.edge_type == "RECURRED_AFTER_NOTICE" and bool(e.source_sha256)]


def update_somatic_latch(prior_latched: bool, current_overload_score: int, cfg: CascadeGridConfig) -> bool:
    """Episode-level hysteresis latch preventing Turn 2-4 cognitive-budget decay."""
    if current_overload_score >= cfg.somatic_latch_threshold:
        return True
    if prior_latched and current_overload_score > cfg.somatic_recovery_threshold:
        return True
    return False


def route_adaptive_rung(pkt: CascadeSignalPacket, cfg: CascadeGridConfig | None = None) -> CascadeDecision:
    """Select the cheapest sufficient rung across Rung 0 through Rung 8 with fail-closed guards."""
    resolved = cfg or load_cascade_grid()
    latched = update_somatic_latch(pkt.prior_somatic_latch, pkt.somatic_overload_score, resolved)
    word_cap = resolved.max_safe_words_latched if latched else 0
    budget_throttled = pkt.tenant_month_spend_cents >= resolved.monthly_budget_cap_cents

    if pkt.injection_risk_score >= resolved.injection_quarantine_threshold:
        return CascadeDecision(
            selected_rung="R0_REFLEX_HASH_CACHE",
            quarantined=True,
            somatic_latch_active=latched,
            effective_word_cap=word_cap,
            budget_throttled=budget_throttled,
            reason="quarantined_by_injection_guard",
        )

    if pkt.requires_sealed_human_review:
        return CascadeDecision(
            selected_rung="R8_HUMAN_SEALED_WORKBENCH_ESCALATION",
            quarantined=False,
            somatic_latch_active=latched,
            effective_word_cap=word_cap,
            budget_throttled=budget_throttled,
            reason="sealed_human_review_required",
        )

    if pkt.cache_hit:
        return CascadeDecision(
            selected_rung="R0_REFLEX_HASH_CACHE",
            quarantined=False,
            somatic_latch_active=latched,
            effective_word_cap=word_cap,
            budget_throttled=budget_throttled,
            reason="exact_hash_cache_hit",
        )

    if pkt.has_missing_hinge_edge or pkt.epistemic_uncertainty_score >= resolved.uncertainty_ask_threshold:
        return CascadeDecision(
            selected_rung="R4_ASK_FIRST_OR_ABSTAIN_GATE",
            quarantined=False,
            somatic_latch_active=latched,
            effective_word_cap=word_cap,
            budget_throttled=budget_throttled,
            reason="uncertainty_or_missing_hinge_gate",
        )

    if pkt.has_contradiction_edge:
        target = "R6_TOOL_CALLING_AGENT_INVESTIGATOR" if budget_throttled else "R7_DEEP_THINKING_QUORUM_VERIFIER"
        return CascadeDecision(
            selected_rung=target,
            quarantined=False,
            somatic_latch_active=latched,
            effective_word_cap=word_cap,
            budget_throttled=budget_throttled,
            reason="contradiction_quorum_escalation",
        )

    if pkt.requires_tool_verification:
        return CascadeDecision(
            selected_rung="R6_TOOL_CALLING_AGENT_INVESTIGATOR",
            quarantined=False,
            somatic_latch_active=latched,
            effective_word_cap=word_cap,
            budget_throttled=budget_throttled,
            reason="tool_verification_required",
        )

    if pkt.ambiguity_score >= resolved.ambiguity_cloud_threshold and not budget_throttled:
        return CascadeDecision(
            selected_rung="R5_SPECIALIST_CLOUD_EXTRACTOR",
            quarantined=False,
            somatic_latch_active=latched,
            effective_word_cap=word_cap,
            budget_throttled=budget_throttled,
            reason="ambiguity_specialist_escalation",
        )

    if pkt.resolved_by_local_edge:
        return CascadeDecision(
            selected_rung="R1_LOCAL_DETERMINISTIC_EDGE",
            quarantined=False,
            somatic_latch_active=latched,
            effective_word_cap=word_cap,
            budget_throttled=budget_throttled,
            reason="resolved_at_local_edge",
        )

    if pkt.resolved_by_graph_vector:
        return CascadeDecision(
            selected_rung="R2_BI_TEMPORAL_GRAPH_VECTOR_PPR",
            quarantined=False,
            somatic_latch_active=latched,
            effective_word_cap=word_cap,
            budget_throttled=budget_throttled,
            reason="resolved_by_graph_vector_ppr",
        )

    return CascadeDecision(
        selected_rung="R3_MICRO_NANO_ENSEMBLE_GATE",
        quarantined=False,
        somatic_latch_active=latched,
        effective_word_cap=word_cap,
        budget_throttled=budget_throttled,
        reason="default_micro_ensemble_inspection",
    )


def evaluate_rung9_canary_promotion(
    baseline_lawful_fa_bp: int,
    candidate_lawful_fa_bp: int,
    independent_sources_count: int,
    cfg: CascadeGridConfig | None = None,
) -> Tuple[bool, str]:
    """Fail-closed Rung-9 distillation promotion gate blocking any lawful false-alarm regression."""
    resolved = cfg or load_cascade_grid()
    fa_regression = candidate_lawful_fa_bp - baseline_lawful_fa_bp
    if fa_regression > resolved.canary_max_fa_regression_bp:
        return False, "rejected_lawful_false_alarm_regression"
    if independent_sources_count < resolved.min_corroboration_sources:
        return False, "rejected_insufficient_corroboration"
    return True, "promoted_to_edge_tables"
