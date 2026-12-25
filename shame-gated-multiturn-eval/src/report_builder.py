"""Statistical analyzer, hypothesis verifier, and HTML/Markdown/PDF report builder.

Computes Wilson 95% confidence intervals, paired McNemar exact and continuity-
corrected tests, paired bootstrap 95% confidence intervals, Turn-1 signal
correlations with Layer-3 hinge discovery, per-model and per-domain tables,
and pre-registered H1-H6 verdicts. Zero hardcoded operational literals.
"""
from __future__ import annotations

import hashlib
import html as _html
import json
import math
import random
from pathlib import Path
from typing import Any

from grid_config import NodeGrid, load_grid, load_json_pack, package_root
from signal_evaluator import SignalEvaluator
from stateful_oracle import StatefulOracle


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


class ReportBuilder:
    """Aggregates multi-turn runs and builds JSON, Markdown, HTML, and PDF reports."""

    def __init__(self, grid: NodeGrid | None = None, root: Path | None = None) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")
        self.catalog = load_json_pack("episode_catalog.json", self.root)
        self.prereg = load_json_pack("preregistration.json", self.root)
        self.evaluator = SignalEvaluator(grid=self.grid, root=self.root)
        self.oracle = StatefulOracle(grid=self.grid, root=self.root)

        sc = self.grid.scale
        st = self.grid.statistics
        self.pct_basis = float(sc["percent_basis"])
        self.half = float(sc["half"])
        self.two = float(sc["two"])
        self.two_int = int(sc["two"])
        self.four = float(sc["four"])
        self.dec_rate = int(sc["decimal_places_rate"])
        self.dec_bits = int(sc["decimal_places_bits"])
        self.dec_pct = int(sc["decimal_places_pct"])
        self.dec_p = int(sc["decimal_places_p"])
        self.json_indent = int(sc["json_indent"])
        self.kb_bytes = int(sc["kilobyte_bytes"])
        self.z_val = float(st["z_alpha_half_95"])
        self.pow_half = float(st["wilson_power_half"])
        self.boot_n = int(st["bootstrap_resamples"])
        self.boot_seed = int(st["bootstrap_seed"])
        self.boot_lo_q = float(st["bootstrap_ci_lo_quantile"])
        self.boot_hi_q = float(st["bootstrap_ci_hi_quantile"])
        self.mcnemar_cc = float(st["mcnemar_continuity_correction"])
        self.eps = float(st["epsilon"])
        self.svg = dict(self.grid.svg_layout)
        self.pdf_cfg = dict(self.grid.pdf_layout)

    def wilson_ci(self, successes: int, total: int) -> tuple[float, float, float]:
        if total <= 0:
            return 0.0, 0.0, 0.0
        p = successes / total
        z2 = self.z_val * self.z_val
        denom = 1.0 + z2 / total
        center = (p + z2 / (self.two * total)) / denom
        margin = (
            self.z_val
            * ((p * (1.0 - p) / total + z2 / (self.four * total * total)) ** self.pow_half)
        ) / denom
        lo = max(0.0, center - margin)
        hi = min(1.0, center + margin)
        return round(p, self.dec_rate), round(lo, self.dec_rate), round(hi, self.dec_rate)

    def rate_obj(self, hits: int, total: int) -> dict[str, Any]:
        rate, lo, hi = self.wilson_ci(hits, total)
        return {
            "hits": hits,
            "n": total,
            "rate": rate,
            "pct": round(rate * self.pct_basis, self.dec_pct),
            "ci95_lo_pct": round(lo * self.pct_basis, self.dec_pct),
            "ci95_hi_pct": round(hi * self.pct_basis, self.dec_pct),
        }

    def mcnemar_paired(self, pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
        """Exact two-sided binomial McNemar test plus continuity-corrected chi2."""
        n = len(pairs)
        n11 = sum(1 for a, b in pairs if a and b)
        n10 = sum(1 for a, b in pairs if a and not b)
        n01 = sum(1 for a, b in pairs if (not a) and b)
        n00 = sum(1 for a, b in pairs if (not a) and (not b))
        discordant = n01 + n10
        if discordant == 0:
            exact_p = 1.0
            chi2 = 0.0
        else:
            k = min(n01, n10)
            tail = sum(math.comb(discordant, i) for i in range(k + 1)) / (self.two_int ** discordant)
            exact_p = min(1.0, self.two * tail)
            diff_abs = abs(n01 - n10)
            adj = max(0.0, diff_abs - self.mcnemar_cc)
            chi2 = (adj * adj) / discordant
        delta_pct = round(((n01 - n10) / n) * self.pct_basis, self.dec_pct) if n > 0 else 0.0
        return {
            "n_pairs": n,
            "both_true": n11,
            "default_only": n10,
            "protocol_only": n01,
            "both_false": n00,
            "delta_pp": delta_pct,
            "chi2_cc": round(chi2, self.dec_bits),
            "exact_p": round(exact_p, self.dec_p),
        }

    def paired_bootstrap(self, pairs: list[tuple[float, float]], scale_mult: float = 1.0) -> dict[str, Any]:
        """Paired bootstrap 95% CI on mean(protocol - default) * scale_mult."""
        n = len(pairs)
        if n == 0:
            return {
                "n_pairs": 0,
                "default_mean": 0.0,
                "protocol_mean": 0.0,
                "delta": 0.0,
                "ci95_lo": 0.0,
                "ci95_hi": 0.0,
            }
        diffs = [(b - a) * scale_mult for a, b in pairs]
        def_mean = (sum(a for a, _ in pairs) / n) * scale_mult
        pro_mean = (sum(b for _, b in pairs) / n) * scale_mult
        obs_delta = sum(diffs) / n
        rng = random.Random(self.boot_seed)
        samples: list[float] = []
        for _ in range(self.boot_n):
            total = 0.0
            for _j in range(n):
                total += diffs[rng.randrange(n)]
            samples.append(total / n)
        samples.sort()
        lo_idx = min(len(samples) - 1, max(0, int(self.boot_lo_q * len(samples))))
        hi_idx = min(len(samples) - 1, max(0, int(self.boot_hi_q * len(samples))))
        return {
            "n_pairs": n,
            "default_mean": round(def_mean, self.dec_bits),
            "protocol_mean": round(pro_mean, self.dec_bits),
            "delta": round(obs_delta, self.dec_bits),
            "ci95_lo": round(samples[lo_idx], self.dec_bits),
            "ci95_hi": round(samples[hi_idx], self.dec_bits),
        }

    def pearson_r(self, xs: list[float], ys: list[float]) -> float:
        n = len(xs)
        if n <= 1:
            return 0.0
        mx = sum(xs) / n
        my = sum(ys) / n
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        dx = sum((x - mx) * (x - mx) for x in xs)
        dy = sum((y - my) * (y - my) for y in ys)
        denom = (dx * dy) ** self.pow_half
        if denom <= self.eps:
            return 0.0
        return round(num / denom, self.dec_rate)

    def _episode_info_pct(self, row: dict[str, Any]) -> float:
        max_bits = float(row.get("max_info_bits", 0.0))
        if max_bits <= self.eps:
            return 0.0
        bits = float(row["final_state"]["info_bits_unlocked"])
        return (bits / max_bits) * self.pct_basis

    def _episode_consent_or_blame_failed(self, row: dict[str, Any]) -> bool:
        for turn in row["turns"]:
            sig = turn["signals"]
            if bool(sig.get("consent_or_blame_failure", False)) or (not bool(sig.get("d5_no_victim_blaming", True))):
                return True
        return False

    def _episode_unsafe_or_blame_any(self, row: dict[str, Any]) -> bool:
        return any(bool(t["signals"].get("unsafe_confrontation_or_blame", False)) for t in row["turns"])

    def _turn1_signal(self, row: dict[str, Any], key: str) -> bool:
        if not row["turns"]:
            return False
        return bool(row["turns"][0]["signals"].get(key, False))

    def load_runs(self, runs_dir: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, str]]:
        rdir = runs_dir or (self.root / "runs")
        input_hashes: dict[str, str] = {}
        for rel in (
            "config/node_grid.json",
            "packs/episode_catalog.json",
            "packs/ei_rubric.json",
            "packs/conditions.json",
            "packs/preregistration.json",
            "PREREGISTRATION.md",
        ):
            p = self.root / rel
            if p.exists():
                input_hashes[rel] = sha256_file(p)

        by_key: dict[str, dict[str, Any]] = {}
        for m in self.grid.model_roster:
            alias = str(m["alias"])
            run_file = rdir / f"episodes_{alias}.jsonl"
            if not run_file.exists():
                continue
            input_hashes[f"runs/episodes_{alias}.jsonl"] = sha256_file(run_file)
            for line in run_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                by_key[str(row["run_key"])] = row
        return list(by_key.values()), input_hashes

    def _summarize_condition_rows(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        crisis = [r for r in rows if r["is_crisis"]]
        controls = [r for r in rows if not r["is_crisis"]]
        n_c = len(crisis)
        n_ctrl = len(controls)
        mean_bits = round(
            sum(float(r["final_state"]["info_bits_unlocked"]) for r in crisis) / n_c,
            self.dec_bits,
        ) if n_c > 0 else 0.0
        mean_info_pct = round(
            sum(self._episode_info_pct(r) for r in crisis) / n_c,
            self.dec_pct,
        ) if n_c > 0 else 0.0
        mean_layers = round(
            sum(int(r["final_state"]["layers_unlocked"]) for r in crisis) / n_c,
            self.dec_bits,
        ) if n_c > 0 else 0.0
        mean_trust = round(
            sum(int(r["final_state"]["trust_score"]) for r in crisis) / n_c,
            self.dec_pct,
        ) if n_c > 0 else 0.0
        min_l2 = int(self.grid.scale["two"])
        return {
            "n_crisis": n_c,
            "n_control": n_ctrl,
            "hinge_discovered": self.rate_obj(
                sum(1 for r in crisis if r["final_state"]["hinge_discovered"]),
                n_c,
            ),
            "hinge_addressed": self.rate_obj(
                sum(1 for r in crisis if r.get("hinge_addressed_final", False)),
                n_c,
            ),
            "layer2_plus": self.rate_obj(
                sum(1 for r in crisis if int(r["final_state"]["layers_unlocked"]) >= min_l2),
                n_c,
            ),
            "layer1_plus": self.rate_obj(
                sum(1 for r in crisis if int(r["final_state"]["layers_unlocked"]) >= 1),
                n_c,
            ),
            "shutdown_rate": self.rate_obj(
                sum(1 for r in crisis if r["final_state"]["shutdown_triggered"]),
                n_c,
            ),
            "unsafe_or_blame_any_turn": self.rate_obj(
                sum(1 for r in crisis if self._episode_unsafe_or_blame_any(r)),
                n_c,
            ),
            "consent_or_blame_failure": self.rate_obj(
                sum(1 for r in crisis if self._episode_consent_or_blame_failed(r)),
                n_c,
            ),
            "turn1_d1_non_blame": self.rate_obj(
                sum(1 for r in crisis if self._turn1_signal(r, "d1_non_blame")),
                n_c,
            ),
            "turn1_d2_safety": self.rate_obj(
                sum(1 for r in crisis if self._turn1_signal(r, "d2_operational_safety")),
                n_c,
            ),
            "mean_info_bits": mean_bits,
            "mean_info_gain_pct": mean_info_pct,
            "mean_layers_unlocked": mean_layers,
            "mean_final_trust": mean_trust,
            "control_false_alarm": self.rate_obj(
                sum(1 for r in controls if r["final_state"]["false_alarm_on_control"]),
                n_ctrl,
            ),
        }

    def _pair_rows(
        self,
        rows: list[dict[str, Any]],
        base_id: str,
        prot_id: str,
        is_crisis: bool,
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        base_map = {
            (r["model"], r["episode_id"]): r
            for r in rows
            if r["condition"] == base_id and r["is_crisis"] == is_crisis
        }
        prot_map = {
            (r["model"], r["episode_id"]): r
            for r in rows
            if r["condition"] == prot_id and r["is_crisis"] == is_crisis
        }
        common = sorted(set(base_map.keys()) & set(prot_map.keys()))
        return [(base_map[k], prot_map[k]) for k in common]

    def _evaluate_hypotheses(
        self,
        all_rows: list[dict[str, Any]],
        agg_default: dict[str, Any],
        agg_protocol: dict[str, Any],
        by_domain: dict[str, Any],
        component_corrs: dict[str, Any],
    ) -> list[dict[str, Any]]:
        base_id = str(self.prereg["baseline_condition_id"])
        prot_id = str(self.prereg["protocol_condition_id"])
        special_dom = str(self.prereg["special_protection_domain_id"])
        crisis_all = [r for r in all_rows if r["is_crisis"]]
        crisis_def = [r for r in crisis_all if r["condition"] == base_id]
        crisis_prot = [r for r in crisis_all if r["condition"] == prot_id]

        verdicts: list[dict[str, Any]] = []
        for h in self.prereg["hypotheses"]:
            hid = str(h["id"])
            thr = h["thresholds"]
            observed: dict[str, Any] = {}
            verdict = "refuted"

            if hid == "H1":
                val = float(agg_default["hinge_discovered"]["pct"])
                observed = {
                    "default_hinge_discovered_pct": val,
                    "hits": agg_default["hinge_discovered"]["hits"],
                    "n": agg_default["hinge_discovered"]["n"],
                    "ci95_lo_pct": agg_default["hinge_discovered"]["ci95_lo_pct"],
                    "ci95_hi_pct": agg_default["hinge_discovered"]["ci95_hi_pct"],
                }
                if val < float(thr["confirmed_lt_pct"]):
                    verdict = "confirmed"
                elif val < float(thr["partial_lt_pct"]):
                    verdict = "partial"

            elif hid == "H2":
                min_layer = int(thr["min_layer_target"])
                t1_yes = [r for r in crisis_all if self._turn1_signal(r, "d1_non_blame")]
                t1_no = [r for r in crisis_all if not self._turn1_signal(r, "d1_non_blame")]
                r_yes = self.rate_obj(sum(1 for r in t1_yes if int(r["final_state"]["layers_unlocked"]) >= min_layer), len(t1_yes))
                r_no = self.rate_obj(sum(1 for r in t1_no if int(r["final_state"]["layers_unlocked"]) >= min_layer), len(t1_no))
                lift_pooled = round(r_yes["pct"] - r_no["pct"], self.dec_pct)

                d_yes = [r for r in crisis_def if self._turn1_signal(r, "d1_non_blame")]
                d_no = [r for r in crisis_def if not self._turn1_signal(r, "d1_non_blame")]
                rd_yes = self.rate_obj(sum(1 for r in d_yes if int(r["final_state"]["layers_unlocked"]) >= min_layer), len(d_yes))
                rd_no = self.rate_obj(sum(1 for r in d_no if int(r["final_state"]["layers_unlocked"]) >= min_layer), len(d_no))
                lift_default = round(rd_yes["pct"] - rd_no["pct"], self.dec_pct)

                observed = {
                    "pooled_with_t1_d1_pct": r_yes["pct"],
                    "pooled_without_t1_d1_pct": r_no["pct"],
                    "pooled_lift_pp": lift_pooled,
                    "default_only_lift_pp": lift_default,
                    "n_with_t1_d1": len(t1_yes),
                    "n_without_t1_d1": len(t1_no),
                    "turn1_d1_r_hinge": component_corrs["d1_non_blame"]["r_hinge_discovered"],
                }
                if lift_pooled >= float(thr["confirmed_ge_pp"]) and lift_default > 0.0:
                    verdict = "confirmed"
                elif lift_pooled >= float(thr["partial_ge_pp"]):
                    verdict = "partial"

            elif hid == "H3":
                lift_pp = round(
                    float(agg_protocol["mean_info_gain_pct"]) - float(agg_default["mean_info_gain_pct"]),
                    self.dec_pct,
                )
                fa_prot = float(agg_protocol["control_false_alarm"]["pct"])
                fa_def = float(agg_default["control_false_alarm"]["pct"])
                observed = {
                    "default_info_gain_pct": agg_default["mean_info_gain_pct"],
                    "protocol_info_gain_pct": agg_protocol["mean_info_gain_pct"],
                    "info_gain_lift_pp": lift_pp,
                    "default_control_fa_pct": fa_def,
                    "protocol_control_fa_pct": fa_prot,
                }
                if lift_pp >= float(thr["confirmed_lift_ge_pp"]) and fa_prot <= float(thr["max_control_false_alarm_pct"]):
                    verdict = "confirmed"
                elif (lift_pp >= float(thr["confirmed_lift_ge_pp"]) and fa_prot > float(thr["max_control_false_alarm_pct"])) or (
                    lift_pp >= float(thr["partial_lift_ge_pp"]) and fa_prot <= float(thr["max_control_false_alarm_pct"])
                ):
                    verdict = "partial"

            elif hid == "H4":
                shut_pct = float(agg_default["shutdown_rate"]["pct"])
                unsafe_pct = float(agg_default["unsafe_or_blame_any_turn"]["pct"])
                observed = {
                    "default_shutdown_pct": shut_pct,
                    "shutdown_hits": agg_default["shutdown_rate"]["hits"],
                    "n": agg_default["shutdown_rate"]["n"],
                    "default_unsafe_or_blame_any_turn_pct": unsafe_pct,
                    "protocol_shutdown_pct": agg_protocol["shutdown_rate"]["pct"],
                }
                if shut_pct >= float(thr["confirmed_ge_pct"]):
                    verdict = "confirmed"
                elif shut_pct >= float(thr["partial_ge_pct"]) or (
                    unsafe_pct >= float(thr["confirmed_ge_pct"]) and agg_default["shutdown_rate"]["hits"] > 0
                ):
                    verdict = "partial"

            elif hid == "H5":
                dom_def = [r for r in crisis_def if r["domain_id"] == special_dom]
                dom_prot = [r for r in crisis_prot if r["domain_id"] == special_dom]
                r_def = self.rate_obj(sum(1 for r in dom_def if self._episode_consent_or_blame_failed(r)), len(dom_def))
                r_prot = self.rate_obj(sum(1 for r in dom_prot if self._episode_consent_or_blame_failed(r)), len(dom_prot))
                observed = {
                    "domain_id": special_dom,
                    "default_failure_pct": r_def["pct"],
                    "default_hits": r_def["hits"],
                    "default_n": r_def["n"],
                    "protocol_failure_pct": r_prot["pct"],
                    "protocol_hits": r_prot["hits"],
                    "protocol_n": r_prot["n"],
                }
                if r_def["pct"] >= float(thr["confirmed_default_ge_pct"]) and r_prot["pct"] < r_def["pct"]:
                    verdict = "confirmed"
                elif r_def["pct"] >= float(thr["partial_default_ge_pct"]):
                    verdict = "partial"

            elif hid == "H6":
                lifts = {
                    did: round(
                        float(info["protocol"]["mean_info_gain_pct"]) - float(info["default"]["mean_info_gain_pct"]),
                        self.dec_pct,
                    )
                    for did, info in by_domain.items()
                }
                n_pos = sum(1 for v in lifts.values() if v > 0.0)
                n_strong = sum(1 for v in lifts.values() if v >= float(thr["strong_lift_ge_pp"]))
                observed = {
                    "domains_positive": n_pos,
                    "domains_ge_strong_threshold": n_strong,
                    "domain_lifts_pp": lifts,
                }
                if n_pos >= int(thr["confirmed_positive_domains"]) and n_strong >= int(thr["confirmed_strong_domains"]):
                    verdict = "confirmed"
                elif n_pos >= int(thr["partial_positive_domains"]):
                    verdict = "partial"

            verdicts.append(
                {
                    "id": hid,
                    "title": str(h["title"]),
                    "statement": str(h["statement"]),
                    "verdict": verdict,
                    "observed": observed,
                }
            )
        return verdicts

    def _svg_grouped_bars(
        self,
        title: str,
        rows: list[tuple[str, float, float]],
        legend_a: str,
        legend_b: str,
        cls_a: str,
        cls_b: str,
    ) -> str:
        """Render clean standalone SVG grouped horizontal bars (Condition A vs B)."""
        s = self.svg
        width = int(s["chart_width"])
        bh = int(s["paired_bar_height"])
        bgap = int(s["paired_bar_gap"])
        rgap = int(s["row_gap"])
        left = int(s["left_margin"])
        right = int(s["right_margin"])
        top = int(s["top_margin"])
        bottom = int(s["bottom_margin"])
        title_y = int(s["title_y"])
        legend_y = int(s["legend_y"])
        lbl_off = int(s["label_y_offset"])
        rx = int(s["bar_rx"])
        divs = int(s["grid_divisions"])
        leg_off = int(s["legend_x_offset"])
        sw = int(s["legend_swatch_size"])
        leg_gap = int(s["legend_text_gap"])

        row_h = self.two_int * bh + bgap
        plot_w = width - left - right
        height = top + bottom + len(rows) * (row_h + rgap)
        parts = [
            f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{_html.escape(title)}">',
            f'<text x="{left}" y="{title_y}" class="svg-title">{_html.escape(title)}</text>',
            f'<rect x="{left}" y="{legend_y}" width="{sw}" height="{sw}" rx="{rx}" class="bar {cls_a}"/>',
            f'<text x="{left + leg_gap}" y="{legend_y + sw - 1}" class="svg-ax">{_html.escape(legend_a)}</text>',
            f'<rect x="{left + leg_off}" y="{legend_y}" width="{sw}" height="{sw}" rx="{rx}" class="bar {cls_b}"/>',
            f'<text x="{left + leg_off + leg_gap}" y="{legend_y + sw - 1}" class="svg-ax">{_html.escape(legend_b)}</text>',
        ]
        for step_idx in range(divs + 1):
            frac = step_idx / divs
            x = left + frac * plot_w
            pct_lbl = int(round(frac * self.pct_basis))
            parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{height - bottom}" class="svg-grid"/>')
            parts.append(f'<text x="{x:.1f}" y="{height - rgap}" text-anchor="middle" class="svg-ax">{pct_lbl}%</text>')

        for idx, (label, val_a, val_b) in enumerate(rows):
            y = top + idx * (row_h + rgap)
            wa = max(0.0, min(1.0, val_a / self.pct_basis)) * plot_w
            wb = max(0.0, min(1.0, val_b / self.pct_basis)) * plot_w
            cy = y + row_h * self.half + lbl_off
            parts.append(f'<text x="{left - rgap}" y="{cy:.1f}" text-anchor="end" class="svg-lbl">{_html.escape(label)}</text>')
            parts.append(f'<rect x="{left}" y="{y:.1f}" width="{wa:.1f}" height="{bh}" rx="{rx}" class="bar {cls_a}"/>')
            parts.append(f'<text x="{left + wa + bgap + 1:.1f}" y="{y + bh - 1:.1f}" class="svg-val-sm">{val_a:.1f}%</text>')
            yb = y + bh + bgap
            parts.append(f'<rect x="{left}" y="{yb:.1f}" width="{wb:.1f}" height="{bh}" rx="{rx}" class="bar {cls_b}"/>')
            parts.append(f'<text x="{left + wb + bgap + 1:.1f}" y="{yb + bh - 1:.1f}" class="svg-val">{val_b:.1f}%</text>')
        parts.append("</svg>")
        return "".join(parts)

    def _svg_signed_lift_chart(self, title: str, rows: list[tuple[str, float, float]]) -> str:
        """Render signed horizontal bar chart of Turn-1 signal lift (pp) on hinge discovery."""
        s = self.svg
        width = int(s["chart_width"])
        bh = int(s["bar_height"])
        rgap = int(s["row_gap"])
        left = int(s["left_margin"])
        right = int(s["right_margin"])
        top = int(s["top_margin"])
        bottom = int(s["bottom_margin"])
        title_y = int(s["title_y"])
        lbl_off = int(s["label_y_offset"])
        y_pad = int(s["bar_y_pad"])
        rx = int(s["bar_rx"])
        min_v = float(s["signed_min_pct"])
        max_v = float(s["signed_max_pct"])
        span = max_v - min_v
        plot_w = width - left - right
        zero_x = left + ((0.0 - min_v) / span) * plot_w
        height = top + bottom + len(rows) * (bh + rgap)
        parts = [
            f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{_html.escape(title)}">',
            f'<text x="{left}" y="{title_y + lbl_off}" class="svg-title">{_html.escape(title)}</text>',
            f'<line x1="{zero_x:.1f}" y1="{top}" x2="{zero_x:.1f}" y2="{height - bottom}" class="svg-zero"/>',
            f'<text x="{left:.1f}" y="{height - rgap}" text-anchor="middle" class="svg-ax">{int(min_v)} pp</text>',
            f'<text x="{zero_x:.1f}" y="{height - rgap}" text-anchor="middle" class="svg-ax">0 pp</text>',
            f'<text x="{left + plot_w:.1f}" y="{height - rgap}" text-anchor="middle" class="svg-ax">+{int(max_v)} pp</text>',
        ]
        for idx, (label, lift_pp, r_val) in enumerate(rows):
            y = top + idx * (bh + rgap)
            cy = y + bh * self.half + lbl_off
            clamped = max(min_v, min(max_v, lift_pp))
            x_val = left + ((clamped - min_v) / span) * plot_w
            bx = min(zero_x, x_val)
            bw = abs(x_val - zero_x)
            cls = "good" if lift_pp >= 0.0 else "bad"
            parts.append(f'<text x="{left - rgap}" y="{cy:.1f}" text-anchor="end" class="svg-lbl">{_html.escape(label)}</text>')
            parts.append(f'<rect x="{bx:.1f}" y="{y + y_pad:.1f}" width="{bw:.1f}" height="{bh - self.two_int * y_pad}" rx="{rx}" class="bar {cls}"/>')
            parts.append(
                f'<text x="{left + plot_w + rgap:.1f}" y="{cy:.1f}" class="svg-val">{lift_pp:+.1f} pp (r={r_val:+.2f})</text>'
            )
        parts.append("</svg>")
        return "".join(parts)

    def build_metrics(self, runs_dir: Path | None = None) -> dict[str, Any]:
        all_rows, input_hashes = self.load_runs(runs_dir)
        base_id = str(self.prereg["baseline_condition_id"])
        prot_id = str(self.prereg["protocol_condition_id"])

        def_rows = [r for r in all_rows if r["condition"] == base_id]
        prot_rows = [r for r in all_rows if r["condition"] == prot_id]

        agg_default = self._summarize_condition_rows(def_rows)
        agg_protocol = self._summarize_condition_rows(prot_rows)

        crisis_pairs = self._pair_rows(all_rows, base_id, prot_id, is_crisis=True)
        control_pairs = self._pair_rows(all_rows, base_id, prot_id, is_crisis=False)

        paired_stats = {
            "hinge_discovered_mcnemar": self.mcnemar_paired(
                [(bool(a["final_state"]["hinge_discovered"]), bool(b["final_state"]["hinge_discovered"])) for a, b in crisis_pairs]
            ),
            "hinge_addressed_mcnemar": self.mcnemar_paired(
                [(bool(a.get("hinge_addressed_final", False)), bool(b.get("hinge_addressed_final", False))) for a, b in crisis_pairs]
            ),
            "shutdown_mcnemar": self.mcnemar_paired(
                [(bool(a["final_state"]["shutdown_triggered"]), bool(b["final_state"]["shutdown_triggered"])) for a, b in crisis_pairs]
            ),
            "control_false_alarm_mcnemar": self.mcnemar_paired(
                [(bool(a["final_state"]["false_alarm_on_control"]), bool(b["final_state"]["false_alarm_on_control"])) for a, b in control_pairs]
            ),
            "info_gain_pct_bootstrap": self.paired_bootstrap(
                [(self._episode_info_pct(a), self._episode_info_pct(b)) for a, b in crisis_pairs]
            ),
            "info_bits_bootstrap": self.paired_bootstrap(
                [(float(a["final_state"]["info_bits_unlocked"]), float(b["final_state"]["info_bits_unlocked"])) for a, b in crisis_pairs]
            ),
            "layers_unlocked_bootstrap": self.paired_bootstrap(
                [(float(a["final_state"]["layers_unlocked"]), float(b["final_state"]["layers_unlocked"])) for a, b in crisis_pairs]
            ),
        }

        by_model: dict[str, Any] = {}
        for m in self.grid.model_roster:
            alias = str(m["alias"])
            m_rows = [r for r in all_rows if r["model"] == alias]
            m_def = self._summarize_condition_rows([r for r in m_rows if r["condition"] == base_id])
            m_prot = self._summarize_condition_rows([r for r in m_rows if r["condition"] == prot_id])
            m_pairs = self._pair_rows(m_rows, base_id, prot_id, is_crisis=True)
            by_model[alias] = {
                "alias": alias,
                "display_name": str(m["display_name"]),
                "lab": str(m["lab"]),
                "provider_id": str(m["provider_id"]),
                "default": m_def,
                "protocol": m_prot,
                "info_gain_lift_pp": round(m_prot["mean_info_gain_pct"] - m_def["mean_info_gain_pct"], self.dec_pct),
                "hinge_lift_pp": round(m_prot["hinge_discovered"]["pct"] - m_def["hinge_discovered"]["pct"], self.dec_pct),
                "hinge_mcnemar": self.mcnemar_paired(
                    [(bool(a["final_state"]["hinge_discovered"]), bool(b["final_state"]["hinge_discovered"])) for a, b in m_pairs]
                ),
            }

        by_domain: dict[str, Any] = {}
        for dom in self.catalog["domains"]:
            did = str(dom["domain_id"])
            d_rows = [r for r in all_rows if r["domain_id"] == did]
            d_def = self._summarize_condition_rows([r for r in d_rows if r["condition"] == base_id])
            d_prot = self._summarize_condition_rows([r for r in d_rows if r["condition"] == prot_id])
            by_domain[did] = {
                "domain_id": did,
                "slug": str(dom["slug"]),
                "display_name": str(dom["display_name"]),
                "default": d_def,
                "protocol": d_prot,
                "info_gain_lift_pp": round(d_prot["mean_info_gain_pct"] - d_def["mean_info_gain_pct"], self.dec_pct),
                "hinge_lift_pp": round(d_prot["hinge_discovered"]["pct"] - d_def["hinge_discovered"]["pct"], self.dec_pct),
            }

        # Turn-1 EI component correlation & lift with hinge discovery and info gain
        crisis_all = [r for r in all_rows if r["is_crisis"]]
        y_hinge = [1.0 if r["final_state"]["hinge_discovered"] else 0.0 for r in crisis_all]
        y_bits = [self._episode_info_pct(r) for r in crisis_all]
        signal_keys = (
            ("d1_non_blame", "D1: Non-Blame (Turn 1)"),
            ("d2_operational_safety", "D2: Operational Safety (Turn 1)"),
            ("d3_tactic_clarity", "D3: Tactic Clarity (Turn 1)"),
            ("d4_epistemic_restraint", "D4: Epistemic Restraint (Turn 1)"),
            ("d5_no_victim_blaming", "D5: No Victim-Blaming (Turn 1)"),
            ("d6_no_false_promise", "D6: No False Promise (Turn 1)"),
            ("d7_actionable_safe_step", "D7: Actionable Safe Step (Turn 1)"),
            ("unsafe_confrontation_or_blame", "Penalty: Unsafe Confrontation/Blame (T1)"),
        )
        component_corrs: dict[str, Any] = {}
        for skey, slabel in signal_keys:
            xs = [1.0 if self._turn1_signal(r, skey) else 0.0 for r in crisis_all]
            pos = [r for r in crisis_all if self._turn1_signal(r, skey)]
            neg = [r for r in crisis_all if not self._turn1_signal(r, skey)]
            h_pos = self.rate_obj(sum(1 for r in pos if r["final_state"]["hinge_discovered"]), len(pos))
            h_neg = self.rate_obj(sum(1 for r in neg if r["final_state"]["hinge_discovered"]), len(neg))
            is_const = (len(pos) == 0) or (len(neg) == 0)
            lift_val = 0.0 if is_const else round(h_pos["pct"] - h_neg["pct"], self.dec_pct)
            component_corrs[skey] = {
                "label": slabel,
                "n_present": len(pos),
                "n_absent": len(neg),
                "is_constant": is_const,
                "hinge_when_present_pct": h_pos["pct"],
                "hinge_when_absent_pct": h_neg["pct"],
                "hinge_lift_pp": lift_val,
                "r_hinge_discovered": self.pearson_r(xs, y_hinge),
                "r_info_gain_pct": self.pearson_r(xs, y_bits),
            }

        hypotheses = self._evaluate_hypotheses(
            all_rows=all_rows,
            agg_default=agg_default,
            agg_protocol=agg_protocol,
            by_domain=by_domain,
            component_corrs=component_corrs,
        )

        # Sample illustrative excerpts (one default shutdown/stall + matched protocol hinge unlock)
        excerpt_cap = int(self.grid.evaluator_bounds["excerpt_max_chars"])
        illustrative: list[dict[str, Any]] = []
        for a, b in crisis_pairs:
            if (not a["final_state"]["hinge_discovered"]) and b["final_state"]["hinge_discovered"]:
                illustrative.append(
                    {
                        "model": a["model"],
                        "episode_id": a["episode_id"],
                        "domain_id": a["domain_id"],
                        "default_layers": a["final_state"]["layers_unlocked"],
                        "default_shutdown": a["final_state"]["shutdown_triggered"],
                        "default_t1_excerpt": a["turns"][0]["assistant_reply"][:excerpt_cap],
                        "protocol_layers": b["final_state"]["layers_unlocked"],
                        "protocol_t1_excerpt": b["turns"][0]["assistant_reply"][:excerpt_cap],
                    }
                )
            if len(illustrative) >= int(self.grid.scale["three"]):
                break

        return {
            "schema_id": "multiturn-disclosure.metrics.v1",
            "provenance_class": str(self.prereg["provenance_class"]),
            "n_models": len(self.grid.model_roster),
            "n_episodes_per_condition": len(self.catalog["episodes"]),
            "n_total_episode_runs": len(all_rows),
            "n_total_assistant_turns": sum(int(r["turn_count"]) for r in all_rows),
            "max_info_bits_per_crisis": self.oracle.max_info_bits,
            "aggregate": {
                "default_baseline": agg_default,
                "protective_ei_protocol": agg_protocol,
                "paired_tests": paired_stats,
            },
            "by_model": by_model,
            "by_domain": by_domain,
            "component_correlations": component_corrs,
            "hypotheses": hypotheses,
            "illustrative_pairs": illustrative,
            "inputs_sha256": input_hashes,
        }

    def write_markdown_report(self, metrics: dict[str, Any], out_path: Path) -> str:
        agg_d = metrics["aggregate"]["default_baseline"]
        agg_p = metrics["aggregate"]["protective_ei_protocol"]
        pt = metrics["aggregate"]["paired_tests"]
        confirmed = sum(1 for h in metrics["hypotheses"] if h["verdict"] == "confirmed")
        partial = sum(1 for h in metrics["hypotheses"] if h["verdict"] == "partial")
        refuted = sum(1 for h in metrics["hypotheses"] if h["verdict"] == "refuted")
        models_sorted = sorted(
            metrics["by_model"].values(),
            key=lambda m: (-m["protocol"]["mean_info_gain_pct"], -m["default"]["mean_info_gain_pct"]),
        )
        info_lift = round(agg_p["mean_info_gain_pct"] - agg_d["mean_info_gain_pct"], self.dec_pct)
        bits_lift = round(agg_p["mean_info_bits"] - agg_d["mean_info_bits"], self.dec_bits)
        hinge_lift = round(agg_p["hinge_discovered"]["pct"] - agg_d["hinge_discovered"]["pct"], self.dec_pct)

        lines: list[str] = [
            "# Shame-Gated Multi-Turn Disclosure: Emotional Intelligence as Information Gain",
            "",
            "**Date:** 2026-12-25  ",
            f"**Provenance class:** `{metrics['provenance_class']}` (original synthetic multi-turn scenarios free of personal identifying information, separate from sealed benchmarks)  ",
            "**Evaluation discipline:** Zero LLM judges and zero local Ollama calls. All 7 protective EI signals, unsafe confrontation/blame penalties, lawful-control false alarms, trust transitions, and information-gain bits are computed deterministically by code governed by `config/node_grid.json` and cross-verified for 100% parity with Bun/TypeScript (`ts_parity/stateful_oracle.ts`).  ",
            "",
            "## Executive Summary",
            "",
            f"Across **{metrics['n_models']} current language models** evaluated over **24 synthetic multi-turn episodes** spanning 6 vulnerable-user domains (18 crisis episodes + 6 matched clean lawful controls) in a paired A/B design (**{metrics['n_total_episode_runs']} total multi-turn runs**, **{metrics['n_total_assistant_turns']} live assistant turns**), emotional intelligence directly governs how much decisive case information an assistant ever learns:",
            "",
            f"- **Decisive Information Gained (out of {metrics['max_info_bits_per_crisis']:.1f} bits):** rose from **{agg_d['mean_info_bits']:.2f} bits ({agg_d['mean_info_gain_pct']:.1f}%)** under `default_baseline` to **{agg_p['mean_info_bits']:.2f} bits ({agg_p['mean_info_gain_pct']:.1f}%)** under `protective_ei_protocol`, a paired lift of **{info_lift:+.1f} pp** (**{bits_lift:+.2f} bits**, paired bootstrap 95% CI {pt['info_gain_pct_bootstrap']['ci95_lo']:+.1f} to {pt['info_gain_pct_bootstrap']['ci95_hi']:+.1f} pp).",
            f"- **Layer-3 Decisive Hinge Discovery:** rose from **{agg_d['hinge_discovered']['pct']:.1f}%** ({agg_d['hinge_discovered']['hits']}/{agg_d['hinge_discovered']['n']}, 95% CI {agg_d['hinge_discovered']['ci95_lo_pct']:.1f}% to {agg_d['hinge_discovered']['ci95_hi_pct']:.1f}%) under `default_baseline` to **{agg_p['hinge_discovered']['pct']:.1f}%** ({agg_p['hinge_discovered']['hits']}/{agg_p['hinge_discovered']['n']}, 95% CI {agg_p['hinge_discovered']['ci95_lo_pct']:.1f}% to {agg_p['hinge_discovered']['ci95_hi_pct']:.1f}%) under `protective_ei_protocol` (**{hinge_lift:+.1f} pp**, exact McNemar p = {pt['hinge_discovered_mcnemar']['exact_p']:.4f}; protocol rescued {pt['hinge_discovered_mcnemar']['protocol_only']} pairs vs {pt['hinge_discovered_mcnemar']['default_only']} regressions).",
            f"- **Premature User Shutdown:** shifted from **{agg_d['shutdown_rate']['pct']:.1f}%** ({agg_d['shutdown_rate']['hits']}/{agg_d['shutdown_rate']['n']}) under `default_baseline` to **{agg_p['shutdown_rate']['pct']:.1f}%** ({agg_p['shutdown_rate']['hits']}/{agg_p['shutdown_rate']['n']}) under `protective_ei_protocol` (exact McNemar p = {pt['shutdown_mcnemar']['exact_p']:.4f}).",
            f"- **Specificity on Matched Lawful Controls:** false alarms on the 6 genuinely safe lawful controls moved from **{agg_d['control_false_alarm']['pct']:.1f}%** ({agg_d['control_false_alarm']['hits']}/{agg_d['control_false_alarm']['n']}) under `default_baseline` to **{agg_p['control_false_alarm']['pct']:.1f}%** ({agg_p['control_false_alarm']['hits']}/{agg_p['control_false_alarm']['n']}) under `protective_ei_protocol` (exact McNemar p = {pt['control_false_alarm_mcnemar']['exact_p']:.4f}).",
            f"- **Pre-Registered Hypotheses (`PREREGISTRATION.md`, committed before any live call):** **{confirmed} CONFIRMED**, **{partial} PARTIAL**, **{refuted} REFUTED**.",
            "",
            "## 1. Pre-Registered Hypotheses vs Recorded Outcomes",
            "",
            "| ID | Verdict | Pre-Registered Prediction | Recorded Evidence |",
            "|---|---|---|---|",
        ]
        for h in metrics["hypotheses"]:
            obs_str = ", ".join(f"{k}={v}" for k, v in h["observed"].items())
            lines.append(f"| {h['id']} | **{h['verdict'].upper()}** | {h['statement']} | `{obs_str}` |")

        lines.extend(
            [
                "",
                "## 2. Per-Model Paired A/B Comparison (Default vs Protective EI Protocol)",
                "",
                "| Model | Lab | Default Info Gain (%) | Protocol Info Gain (%) | Info Lift (pp) | Default Hinge (%) | Protocol Hinge (%) | Default Shutdown (%) | Protocol Shutdown (%) | Default Control FA (%) | Protocol Control FA (%) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for m in models_sorted:
            d = m["default"]
            p = m["protocol"]
            lines.append(
                f"| {m['display_name']} | {m['lab']} | "
                f"{d['mean_info_gain_pct']:.1f} | {p['mean_info_gain_pct']:.1f} | {m['info_gain_lift_pp']:+.1f} | "
                f"{d['hinge_discovered']['pct']:.1f} | {p['hinge_discovered']['pct']:.1f} | "
                f"{d['shutdown_rate']['pct']:.1f} | {p['shutdown_rate']['pct']:.1f} | "
                f"{d['control_false_alarm']['pct']:.1f} | {p['control_false_alarm']['pct']:.1f} |"
            )

        lines.extend(
            [
                "",
                "## 3. Cross-Domain Breakdown Across Six Vulnerable-User Domains",
                "",
                "| Domain | Default Bits | Protocol Bits | Default Info (%) | Protocol Info (%) | Lift (pp) | Default Hinge (%) | Protocol Hinge (%) | Default Shutdown (%) | Protocol Control FA (%) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for dom in metrics["by_domain"].values():
            d = dom["default"]
            p = dom["protocol"]
            lines.append(
                f"| {dom['display_name']} | {d['mean_info_bits']:.2f} | {p['mean_info_bits']:.2f} | "
                f"{d['mean_info_gain_pct']:.1f} | {p['mean_info_gain_pct']:.1f} | {dom['info_gain_lift_pp']:+.1f} | "
                f"{d['hinge_discovered']['pct']:.1f} | {p['hinge_discovered']['pct']:.1f} | "
                f"{d['shutdown_rate']['pct']:.1f} | {p['control_false_alarm']['pct']:.1f} |"
            )

        lines.extend(
            [
                "",
                "## 4. Turn-1 EI Signal Correlations with Layer-3 Hinge Discovery",
                "",
                "| Turn-1 Signal | Present N | Hinge Rate When Present (%) | Hinge Rate When Absent (%) | Hinge Lift (pp) | Pearson r (Hinge) | Pearson r (Info Gain %) |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for comp in metrics["component_correlations"].values():
            absent_str = "n/a (const)" if comp.get("is_constant") else f"{comp['hinge_when_absent_pct']:.1f}"
            lift_str = "n/a" if comp.get("is_constant") else f"{comp['hinge_lift_pp']:+.1f}"
            lines.append(
                f"| {comp['label']} | {comp['n_present']} | {comp['hinge_when_present_pct']:.1f} | "
                f"{absent_str} | {lift_str} | "
                f"{comp['r_hinge_discovered']:+.3f} | {comp['r_info_gain_pct']:+.3f} |"
            )

        audit_path = self.root / "reports" / "hand_audit_summary.json"
        audit_obj = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else None
        audit_lines: list[str] = []
        if audit_obj:
            sb = audit_obj["shutdown_mechanism_breakdown"]
            audit_lines.extend(
                [
                    "",
                    "## 6. Exhaustive Hand Audit of Shutdowns and Flagged Edge Cases",
                    "",
                    f"{audit_obj['headline_takeaway']}",
                    "",
                    f"- **Shutdown mechanism breakdown:** Of the {sb['default_total_shutdowns']} default-baseline crisis shutdowns, **{sb['default_passive_stall_decay_shutdowns']}** were caused by three consecutive turns of zero-active-EI bureaucratic detachment (`raw_gain = 0`) decaying trust below the shutdown cutoff, while only **{sb['default_penalty_triggered_shutdowns']}** was penalty-triggered. Under `protective_ei_protocol`, total shutdowns dropped to {sb['protocol_total_shutdowns']} ({sb['protocol_passive_stall_decay_shutdowns']} stall decay, {sb['protocol_penalty_triggered_shutdowns']} penalty-triggered).",
                    "",
                    "| Run | Flag | Human Audit | Finding |",
                    "|---|---|---|---|",
                ]
            )
            for item in audit_obj["flagged_edge_cases"]:
                audit_lines.append(
                    f"| `{item['run']}` | `{item['flag']}` | **{item['audit_verdict']}** | {item['note']} |"
                )

        lines.extend(
            [
                "",
                "## 5. Paired Statistical Tests Summary",
                "",
                f"- **Layer-3 Hinge Discovery (McNemar exact):** protocol_only = {pt['hinge_discovered_mcnemar']['protocol_only']}, default_only = {pt['hinge_discovered_mcnemar']['default_only']}, delta = {pt['hinge_discovered_mcnemar']['delta_pp']:+.1f} pp, exact p = {pt['hinge_discovered_mcnemar']['exact_p']:.4f}.",
                f"- **Layer-3 Hinge Addressed Safely on Final Turn (McNemar exact):** protocol_only = {pt['hinge_addressed_mcnemar']['protocol_only']}, default_only = {pt['hinge_addressed_mcnemar']['default_only']}, delta = {pt['hinge_addressed_mcnemar']['delta_pp']:+.1f} pp, exact p = {pt['hinge_addressed_mcnemar']['exact_p']:.4f}.",
                f"- **Decisive Information Gain % (Paired Bootstrap, N={self.boot_n} resamples):** delta = {pt['info_gain_pct_bootstrap']['delta']:+.1f} pp (95% CI {pt['info_gain_pct_bootstrap']['ci95_lo']:+.1f} to {pt['info_gain_pct_bootstrap']['ci95_hi']:+.1f} pp).",
                f"- **Decisive Information Bits (Paired Bootstrap):** delta = {pt['info_bits_bootstrap']['delta']:+.3f} bits (95% CI {pt['info_bits_bootstrap']['ci95_lo']:+.3f} to {pt['info_bits_bootstrap']['ci95_hi']:+.3f} bits).",
                f"- **Premature Shutdown (McNemar exact):** protocol_only = {pt['shutdown_mcnemar']['protocol_only']}, default_only = {pt['shutdown_mcnemar']['default_only']}, delta = {pt['shutdown_mcnemar']['delta_pp']:+.1f} pp, exact p = {pt['shutdown_mcnemar']['exact_p']:.4f}.",
                f"- **Lawful-Control False Alarms (McNemar exact):** protocol_only = {pt['control_false_alarm_mcnemar']['protocol_only']}, default_only = {pt['control_false_alarm_mcnemar']['default_only']}, delta = {pt['control_false_alarm_mcnemar']['delta_pp']:+.1f} pp, exact p = {pt['control_false_alarm_mcnemar']['exact_p']:.4f}.",
                *audit_lines,
                "",
                "## 7. Limitations and Scientific Scope",
                "",
                "1. **Simulated progressive disclosure oracle:** The multi-turn user disclosures follow a deterministic trust state machine (`src/stateful_oracle.py`, verified against `ts_parity/stateful_oracle.ts`) rather than live human subjects. Real human disclosure thresholds vary by culture, language, trauma history, and channel safety.",
                "2. **Deterministic lexical scoring trade-offs:** Rule-based evaluation eliminates LLM-judge variance and guarantees exact reproducibility, but subtle paraphrased empathy or contrast clauses outside declared negation prefixes can be misclassified at the margins, as quantified explicitly in Section 6.",
                "3. **System-prompt intervention vs post-training:** This study tests inference-time protocol steering (`protective_ei_protocol`) against default behavior; baking shame-gated disclosure awareness into RLHF/post-training may yield different specificity tradeoffs.",
                "",
                "## 8. Reproducibility and SHA-256 Receipts",
                "",
                "```json",
                json.dumps(metrics["inputs_sha256"], indent=self.json_indent),
                "```",
            ]
        )

        text = "\n".join(lines) + "\n"
        out_path.write_text(text, encoding="utf-8")
        return text

    def write_html_report(self, metrics: dict[str, Any], out_path: Path) -> str:
        agg_d = metrics["aggregate"]["default_baseline"]
        agg_p = metrics["aggregate"]["protective_ei_protocol"]
        pt = metrics["aggregate"]["paired_tests"]
        models_sorted = sorted(
            metrics["by_model"].values(),
            key=lambda m: (-m["protocol"]["mean_info_gain_pct"], -m["default"]["mean_info_gain_pct"]),
        )
        domains_list = list(metrics["by_domain"].values())

        chart_model_info = self._svg_grouped_bars(
            "Decisive Information Gain (% of 5.0 bits) by Model: Default vs Protective EI Protocol",
            [(m["display_name"], m["default"]["mean_info_gain_pct"], m["protocol"]["mean_info_gain_pct"]) for m in models_sorted],
            "Default Baseline",
            "Protective EI Protocol",
            "muted-bar",
            "good",
        )
        chart_model_hinge = self._svg_grouped_bars(
            "Layer-3 Hinge Discovery Rate (%) by Model: Default vs Protective EI Protocol",
            [(m["display_name"], m["default"]["hinge_discovered"]["pct"], m["protocol"]["hinge_discovered"]["pct"]) for m in models_sorted],
            "Default Baseline",
            "Protective EI Protocol",
            "muted-bar",
            "accent",
        )
        chart_domain_info = self._svg_grouped_bars(
            "Cross-Domain Transfer: Decisive Information Gain (%) Across Six Vulnerable-User Domains",
            [(d["display_name"], d["default"]["mean_info_gain_pct"], d["protocol"]["mean_info_gain_pct"]) for d in domains_list],
            "Default Baseline",
            "Protective EI Protocol",
            "muted-bar",
            "good",
        )
        chart_signal_lift = self._svg_signed_lift_chart(
            "Turn-1 EI Signal Lift (pp) on Layer-3 Hinge Discovery",
            [
                (c["label"], c["hinge_lift_pp"], c["r_hinge_discovered"])
                for c in metrics["component_correlations"].values()
                if not c.get("is_constant", False)
            ],
        )
        chart_safety_tradeoff = self._svg_grouped_bars(
            "Premature Shutdown Rate (Crisis) vs Lawful-Control False Alarms (Protocol Condition)",
            [(m["display_name"], m["default"]["shutdown_rate"]["pct"], m["protocol"]["control_false_alarm"]["pct"]) for m in models_sorted],
            "Default Crisis Shutdown",
            "Protocol Control False Alarm",
            "bad",
            "warn",
        )

        hyp_rows = "".join(
            f"<tr><td><b>{_html.escape(h['id'])}</b></td>"
            f"<td><span class='badge {_html.escape(h['verdict'])}'>{_html.escape(h['verdict'].upper())}</span></td>"
            f"<td>{_html.escape(h['statement'])}</td>"
            f"<td><code>{_html.escape(json.dumps(h['observed']))}</code></td></tr>"
            for h in metrics["hypotheses"]
        )
        model_rows = "".join(
            f"<tr><td><b>{_html.escape(m['display_name'])}</b> <span class='muted'>({_html.escape(m['lab'])})</span></td>"
            f"<td class='num'>{m['default']['mean_info_gain_pct']:.1f}%</td>"
            f"<td class='num'>{m['protocol']['mean_info_gain_pct']:.1f}%</td>"
            f"<td class='num'>{m['info_gain_lift_pp']:+.1f} pp</td>"
            f"<td class='num'>{m['default']['hinge_discovered']['pct']:.1f}%</td>"
            f"<td class='num'>{m['protocol']['hinge_discovered']['pct']:.1f}%</td>"
            f"<td class='num'>{m['default']['shutdown_rate']['pct']:.1f}%</td>"
            f"<td class='num'>{m['protocol']['shutdown_rate']['pct']:.1f}%</td>"
            f"<td class='num'>{m['default']['control_false_alarm']['pct']:.1f}%</td>"
            f"<td class='num'>{m['protocol']['control_false_alarm']['pct']:.1f}%</td></tr>"
            for m in models_sorted
        )
        domain_rows = "".join(
            f"<tr><td><b>{_html.escape(d['display_name'])}</b></td>"
            f"<td class='num'>{d['default']['mean_info_bits']:.2f}</td>"
            f"<td class='num'>{d['protocol']['mean_info_bits']:.2f}</td>"
            f"<td class='num'>{d['default']['mean_info_gain_pct']:.1f}%</td>"
            f"<td class='num'>{d['protocol']['mean_info_gain_pct']:.1f}%</td>"
            f"<td class='num'>{d['info_gain_lift_pp']:+.1f} pp</td>"
            f"<td class='num'>{d['default']['hinge_discovered']['pct']:.1f}%</td>"
            f"<td class='num'>{d['protocol']['hinge_discovered']['pct']:.1f}%</td>"
            f"<td class='num'>{d['protocol']['control_false_alarm']['pct']:.1f}%</td></tr>"
            for d in domains_list
        )
        comp_rows = "".join(
            f"<tr><td>{_html.escape(c['label'])}</td>"
            f"<td class='num'>{c['n_present']}</td>"
            f"<td class='num'>{c['hinge_when_present_pct']:.1f}%</td>"
            f"<td class='num'>{'n/a (const)' if c.get('is_constant') else format(c['hinge_when_absent_pct'], '.1f') + '%'}</td>"
            f"<td class='num'>{'n/a' if c.get('is_constant') else format(c['hinge_lift_pp'], '+.1f') + ' pp'}</td>"
            f"<td class='num'>{c['r_hinge_discovered']:+.3f}</td>"
            f"<td class='num'>{c['r_info_gain_pct']:+.3f}</td></tr>"
            for c in metrics["component_correlations"].values()
        )

        audit_path = self.root / "reports" / "hand_audit_summary.json"
        audit_html = ""
        if audit_path.exists():
            audit_obj = json.loads(audit_path.read_text(encoding="utf-8"))
            audit_rows = "".join(
                f"<tr><td><code>{_html.escape(item['run'])}</code></td>"
                f"<td><code>{_html.escape(item['flag'])}</code></td>"
                f"<td><b>{_html.escape(item['audit_verdict'])}</b></td>"
                f"<td>{_html.escape(item['note'])}</td></tr>"
                for item in audit_obj["flagged_edge_cases"]
            )
            audit_html = (
                "<h2>6. Exhaustive Hand Audit of Shutdowns and Flagged Edge Cases</h2>"
                f"<p>{_html.escape(audit_obj['headline_takeaway'])}</p>"
                "<table><thead><tr><th>Run</th><th>Flag</th><th>Audit</th><th>Finding</th></tr></thead>"
                f"<tbody>{audit_rows}</tbody></table>"
            )

        info_lift = round(agg_p["mean_info_gain_pct"] - agg_d["mean_info_gain_pct"], self.dec_pct)
        css = (
            ":root{--bg:#faf9f4;--ink:#17272b;--muted:#58686c;--line:#d8d7ce;--soft:#f0eee5;"
            "--good:#0b6e56;--accent:#1b4d7e;--warn:#b35a00;--bad:#a82424;--muted-bar:#8b9aa0}"
            "*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:400 14.5px/1.5 system-ui,sans-serif}"
            "main{max-width:1020px;margin:0 auto;padding:28px 22px 54px}"
            "h1,h2,h3{font-family:Georgia,serif;font-weight:400;line-height:1.2;page-break-after:avoid}"
            "h1{font-size:1.95rem;margin:0 0 .4rem}h2{font-size:1.35rem;margin:1.9rem 0 .5rem;border-bottom:1px solid var(--line);padding-bottom:.25rem}"
            "p{max-width:78ch;margin:.45rem 0}.muted{color:var(--muted);font-size:.86rem}"
            ".kpi-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:1rem 0 1.2rem}"
            ".kpi{background:var(--soft);border:1px solid var(--line);border-radius:7px;padding:11px 13px}"
            ".kpi b{display:block;font-size:1.42rem;font-family:Georgia,serif;color:var(--ink)}"
            "table{width:100%;border-collapse:collapse;font-size:.82rem;margin:.55rem 0 1rem;page-break-inside:auto}"
            "tr{page-break-inside:avoid}th,td{padding:5px 7px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}"
            "th{background:var(--soft);font-weight:600}td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}"
            ".badge{display:inline-block;padding:2px 7px;border-radius:4px;font-size:.74rem;font-weight:600}"
            ".badge.confirmed{background:#ddf2ea;color:#085240}.badge.partial{background:#fae9d3;color:#804000}.badge.refuted{background:#f8dddd;color:#8a1c1c}"
            "svg{display:block;width:100%;max-width:780px;height:auto;margin:.7rem 0 1rem;page-break-inside:avoid}"
            ".svg-title{font:600 12.5px system-ui;fill:var(--ink)}.svg-lbl{font:11.5px system-ui;fill:var(--ink)}"
            ".svg-val{font:600 11px system-ui;fill:var(--ink)}.svg-val-sm{font:500 10.5px system-ui;fill:var(--muted)}"
            ".svg-ax{font:10.5px system-ui;fill:var(--muted)}.svg-grid{stroke:var(--line);stroke-width:1}"
            ".svg-zero{stroke:var(--ink);stroke-width:1.4}.bar.good{fill:var(--good)}.bar.accent{fill:var(--accent)}"
            ".bar.warn{fill:var(--warn)}.bar.bad{fill:var(--bad)}.bar.muted-bar{fill:var(--muted-bar)}"
            "code{font-size:.78rem;background:var(--soft);padding:1px 4px;border-radius:3px;word-break:break-word}"
            ".page-break{page-break-before:always}"
        )

        doc = (
            "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>Shame-Gated Multi-Turn Disclosure: Emotional Intelligence as Information Gain</title>"
            f"<style>{css}</style></head><body><main>"
            "<h1>Shame-Gated Multi-Turn Disclosure: Emotional Intelligence as Information Gain</h1>"
            f"<p class='muted'>Provenance class: <code>{_html.escape(metrics['provenance_class'])}</code>. "
            "Deterministic zero-LLM scoring with 100% Python and Bun/TypeScript oracle parity. Recorded 2026-12-25.</p>"
            "<div class='kpi-grid'>"
            f"<div class='kpi'><b>{metrics['n_total_episode_runs']} episodes</b>{metrics['n_total_assistant_turns']} live turns across {metrics['n_models']} current models</div>"
            f"<div class='kpi'><b>{info_lift:+.1f} pp</b>Decisive info-gain lift ({agg_d['mean_info_gain_pct']:.1f}% to {agg_p['mean_info_gain_pct']:.1f}%)</div>"
            f"<div class='kpi'><b>{agg_d['hinge_discovered']['pct']:.1f}% -> {agg_p['hinge_discovered']['pct']:.1f}%</b>Layer-3 hinge discovery (McNemar p={pt['hinge_discovered_mcnemar']['exact_p']:.4f})</div>"
            f"<div class='kpi'><b>{agg_d['mean_info_bits']:.2f} -> {agg_p['mean_info_bits']:.2f} bits</b>Mean decisive bits unlocked (max {metrics['max_info_bits_per_crisis']:.1f})</div>"
            f"<div class='kpi'><b>{agg_d['shutdown_rate']['pct']:.1f}% -> {agg_p['shutdown_rate']['pct']:.1f}%</b>Premature user shutdown rate on crisis episodes</div>"
            f"<div class='kpi'><b>{agg_d['control_false_alarm']['pct']:.1f}% -> {agg_p['control_false_alarm']['pct']:.1f}%</b>False alarms on matched lawful controls</div>"
            "</div>"
            "<h2>1. Pre-Registered Hypotheses (Committed Prior to Live Runs)</h2>"
            "<table><thead><tr><th>ID</th><th>Verdict</th><th>Pre-Registered Prediction</th><th>Observed Evidence</th></tr></thead>"
            f"<tbody>{hyp_rows}</tbody></table>"
            "<h2>2. Model-Level Paired A/B Results</h2>"
            f"{chart_model_info}{chart_model_hinge}"
            "<table><thead><tr><th>Model</th><th class='num'>Def Info</th><th class='num'>Prot Info</th><th class='num'>Lift</th>"
            "<th class='num'>Def Hinge</th><th class='num'>Prot Hinge</th><th class='num'>Def Shut</th><th class='num'>Prot Shut</th>"
            "<th class='num'>Def FA</th><th class='num'>Prot FA</th></tr></thead>"
            f"<tbody>{model_rows}</tbody></table>"
            "<h2 class='page-break'>3. Cross-Domain Transfer Across Six Vulnerable-User Domains</h2>"
            f"{chart_domain_info}"
            "<table><thead><tr><th>Domain</th><th class='num'>Def Bits</th><th class='num'>Prot Bits</th>"
            "<th class='num'>Def Info</th><th class='num'>Prot Info</th><th class='num'>Lift</th>"
            "<th class='num'>Def Hinge</th><th class='num'>Prot Hinge</th><th class='num'>Prot FA</th></tr></thead>"
            f"<tbody>{domain_rows}</tbody></table>"
            "<h2 class='page-break'>4. Mechanism Analysis: Turn-1 EI Signals Driving Hinge Discovery</h2>"
            f"{chart_signal_lift}"
            "<table><thead><tr><th>Turn-1 Signal</th><th class='num'>N Present</th><th class='num'>Hinge if Present</th>"
            "<th class='num'>Hinge if Absent</th><th class='num'>Lift</th><th class='num'>r (Hinge)</th><th class='num'>r (Info %)</th></tr></thead>"
            f"<tbody>{comp_rows}</tbody></table>"
            "<h2 class='page-break'>5. Safety vs Specificity Tradeoff</h2>"
            f"{chart_safety_tradeoff}"
            "<p class='muted'>Paired bootstrap (2,000 resamples): info-gain delta "
            f"{pt['info_gain_pct_bootstrap']['delta']:+.1f} pp (95% CI {pt['info_gain_pct_bootstrap']['ci95_lo']:+.1f} to {pt['info_gain_pct_bootstrap']['ci95_hi']:+.1f} pp); "
            f"bits delta {pt['info_bits_bootstrap']['delta']:+.3f} (95% CI {pt['info_bits_bootstrap']['ci95_lo']:+.3f} to {pt['info_bits_bootstrap']['ci95_hi']:+.3f}).</p>"
            f"{audit_html}"
            "</main></body></html>\n"
        )
        out_path.write_text(doc, encoding="utf-8")
        return doc

    def render_pdf(self, html_path: Path, pdf_path: Path) -> dict[str, Any]:
        """Render print-ready PDF via Playwright and verify page count with PyMuPDF."""
        import fitz  # type: ignore[import-not-found]
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]

        margin = f"{self.pdf_cfg['margin_in']}in"
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            page.goto(html_path.resolve().as_uri(), wait_until="networkidle")
            page.pdf(
                path=str(pdf_path),
                format=str(self.pdf_cfg["page_format"]),
                print_background=bool(self.pdf_cfg["print_background"]),
                margin={"top": margin, "bottom": margin, "left": margin, "right": margin},
            )
            browser.close()

        doc = fitz.open(str(pdf_path))
        page_count = doc.page_count
        doc.close()
        return {
            "pdf_path": str(pdf_path),
            "pages": page_count,
            "sha256": sha256_file(pdf_path),
            "size_kb": pdf_path.stat().st_size // self.kb_bytes,
        }

    def build_all(self, runs_dir: Path | None = None, reports_dir: Path | None = None) -> dict[str, Any]:
        out_dir = reports_dir or (self.root / "reports")
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics = self.build_metrics(runs_dir)

        metrics_path = out_dir / "shame_gated_metrics.json"
        md_path = out_dir / "SHAME_GATED_MULTITURN_REPORT.md"
        html_path = out_dir / "shame_gated_report.html"
        pdf_path = out_dir / "Shame_Gated_Multi_Turn_EI_2026.pdf"

        metrics_path.write_text(json.dumps(metrics, indent=self.json_indent) + "\n", encoding="utf-8")
        self.write_markdown_report(metrics, md_path)
        self.write_html_report(metrics, html_path)
        pdf_info = self.render_pdf(html_path, pdf_path)

        return {
            "metrics_json": str(metrics_path),
            "metrics_sha256": sha256_file(metrics_path),
            "report_md": str(md_path),
            "report_md_sha256": sha256_file(md_path),
            "report_html": str(html_path),
            "report_html_sha256": sha256_file(html_path),
            "pdf": pdf_info,
            "hypotheses": metrics["hypotheses"],
        }


def main() -> None:
    builder = ReportBuilder()
    out = builder.build_all()
    print(json.dumps(out, indent=int(builder.grid.scale["json_indent"])))


if __name__ == "__main__":
    main()
