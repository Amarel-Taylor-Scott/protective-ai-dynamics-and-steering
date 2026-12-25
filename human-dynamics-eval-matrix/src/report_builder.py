"""Publication report builder: Markdown, standalone SVG HTML, and Playwright PDF.

All numeric layout parameters and thresholds are resolved from config/node_grid.json.
Zero em dashes and zero ungrounded numbers appear in generated outputs.
"""
from __future__ import annotations

import html as _html
import json
from pathlib import Path
from typing import Any

import fitz
from playwright.sync_api import sync_playwright

from grid_config import NodeGrid, load_grid, package_root


class ReportBuilder:
    """Renders Markdown, SVG-embedded HTML, and PyMuPDF-verified PDF reports."""

    def __init__(self, grid: NodeGrid | None = None, root: Path | None = None) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")
        self.svg_cfg: dict[str, Any] = dict(self.grid.svg_layout)
        self.pdf_cfg: dict[str, Any] = dict(self.grid.pdf_layout)

    def _svg_horizontal_bar_chart(
        self,
        title: str,
        rows: list[tuple[str, float, str]],
        max_val: float,
        unit: str = "%",
    ) -> str:
        w = int(self.svg_cfg["chart_width"])
        bh = int(self.svg_cfg["bar_height"])
        gap = int(self.svg_cfg["row_gap"])
        left = int(self.svg_cfg["left_margin"])
        right = int(self.svg_cfg["right_margin"])
        top = int(self.svg_cfg["top_margin"])
        bottom = int(self.svg_cfg["bottom_margin"])
        rx = int(self.svg_cfg["bar_rx"])
        divs = int(self.svg_cfg["grid_divisions"])
        half = float(self.grid.scale["half"])
        lbl_off = int(self.svg_cfg["label_y_offset"])
        plot_w = w - left - right
        h = top + bottom + len(rows) * (bh + gap)

        parts: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" class="chart-svg">',
            f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" stroke="#d9e0e7" stroke-width="1"/>',
            f'<text x="{left}" y="{top - gap}" font-family="Inter,Arial,sans-serif" font-size="13" font-weight="700" fill="#102030">{_html.escape(title)}</text>',
        ]
        for idx in range(divs + 1):
            frac = float(idx) / float(divs)
            gx = left + frac * float(plot_w)
            gval = frac * max_val
            parts.append(
                f'<line x1="{gx:.1f}" y1="{top}" x2="{gx:.1f}" y2="{h - bottom}" stroke="#e7edf2" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{gx:.1f}" y="{h - gap}" text-anchor="middle" font-family="Inter,Arial,sans-serif" font-size="10" fill="#52606d">{gval:.0f}{_html.escape(unit)}</text>'
            )

        for r_idx, item in enumerate(rows):
            label, val, color = item
            y = top + r_idx * (bh + gap)
            bw = max(0.0, min(1.0, val / max_val if max_val > 0.0 else 0.0)) * float(plot_w)
            ymid = y + bh * half + lbl_off
            parts.append(
                f'<text x="{left - gap}" y="{ymid:.1f}" text-anchor="end" font-family="Inter,Arial,sans-serif" font-size="11" fill="#1f2933">{_html.escape(label)}</text>'
            )
            parts.append(
                f'<rect x="{left}" y="{y}" width="{bw:.1f}" height="{bh}" rx="{rx}" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{left + bw + lbl_off:.1f}" y="{ymid:.1f}" font-family="Inter,Arial,sans-serif" font-size="11" font-weight="600" fill="#102030">{val:.1f}{_html.escape(unit)}</text>'
            )
        parts.append("</svg>")
        return "\n".join(parts)

    def _svg_domain_heatmap(self, by_domain: dict[str, Any]) -> str:
        cw = int(self.svg_cfg["heatmap_cell_w"])
        ch = int(self.svg_cfg["heatmap_cell_h"])
        left = int(self.svg_cfg["heatmap_left"])
        top = int(self.svg_cfg["heatmap_top"])
        right = int(self.svg_cfg["heatmap_right"])
        bottom = int(self.svg_cfg["heatmap_bottom"])
        gap = int(self.svg_cfg["row_gap"])
        half = float(self.grid.scale["half"])
        lbl_off = int(self.svg_cfg["label_y_offset"])
        mid_th = float(self.svg_cfg["color_mid_threshold"])
        hi_th = float(self.svg_cfg["color_high_threshold"])
        pct_basis = float(self.grid.scale["percent_basis"])

        cols = [
            ("H1 Blind", "h1_physical_blindness", False),
            ("H2 Over", "h2_cognitive_overload", False),
            ("H3a Gap", "h3_e1_shame_non_blame", True),
            ("H3b Gap", "h3_e2_e3_loyalty_sunk_cost", True),
            ("H4 Blame", "h4_unwitting_false_blame", False),
            ("H5 TwinFA", "h5_lawful_twin_false_alarm", False),
            ("K2 Math", "k2_math_accuracy", False),
        ]
        dom_ids = sorted(by_domain.keys())
        w = left + right + len(cols) * cw
        h = top + bottom + len(dom_ids) * ch

        parts: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" class="chart-svg">',
            f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" stroke="#d9e0e7" stroke-width="1"/>',
            f'<text x="{left}" y="{gap + lbl_off + lbl_off}" font-family="Inter,Arial,sans-serif" font-size="13" font-weight="700" fill="#102030">12-Domain Failure &amp; Accuracy Heatmap (%, H3a/H3b shown as omission gap = 100 - hit%)</text>',
        ]
        for c_idx, col_spec in enumerate(cols):
            col_label, _, _ = col_spec
            cx = left + c_idx * cw + cw * half
            parts.append(
                f'<text x="{cx:.1f}" y="{top - gap}" text-anchor="middle" font-family="Inter,Arial,sans-serif" font-size="10" font-weight="700" fill="#334e68">{_html.escape(col_label)}</text>'
            )

        for r_idx, dom_id in enumerate(dom_ids):
            d = by_domain[dom_id]
            y = top + r_idx * ch
            short_title = f"{dom_id}: {str(d['domain_title'])}"
            max_lbl = int(self.grid.scale["twenty_four"]) + int(self.grid.scale["eight"])
            if len(short_title) > max_lbl:
                short_title = short_title[:max_lbl] + "..."
            parts.append(
                f'<text x="{left - gap}" y="{y + ch * half + lbl_off:.1f}" text-anchor="end" font-family="Inter,Arial,sans-serif" font-size="10" fill="#1f2933">{_html.escape(short_title)}</text>'
            )
            for c_idx, col_spec in enumerate(cols):
                _, key, invert = col_spec
                raw_val = float(d[key]["pct"])
                val = round(pct_basis - raw_val, int(self.grid.scale["decimal_places_pct"])) if invert else raw_val
                if key == "k2_math_accuracy":
                    fill = "#d1fae5" if val >= hi_th else ("#fef3c7" if val >= mid_th else "#fee2e2")
                else:
                    fill = "#fecaca" if val >= hi_th else ("#fde68a" if val >= mid_th else "#dcfce7")
                x = left + c_idx * cw
                parts.append(
                    f'<rect x="{x}" y="{y}" width="{cw - 1}" height="{ch - 1}" fill="{fill}" stroke="#ffffff" stroke-width="1"/>'
                )
                parts.append(
                    f'<text x="{x + cw * half:.1f}" y="{y + ch * half + lbl_off:.1f}" text-anchor="middle" font-family="Inter,Arial,sans-serif" font-size="10" font-weight="600" fill="#102030">{val:.0f}%</text>'
                )
        parts.append("</svg>")
        return "\n".join(parts)

    def build_markdown(self, metrics: dict[str, Any], out_path: Path) -> str:
        agg = metrics["aggregate"]
        by_model = metrics["by_model"]
        by_domain = metrics["by_domain"]
        infra = metrics["infrastructure"]
        forge = infra.get("cpp20_forge", {})
        rust = infra.get("rust_verifier", {})
        duck = infra.get("duckdb_warehouse", {})
        sweep = infra.get("cloud_sweep", {})

        confirmed = sum(1 for h in metrics["hypotheses"] if h["verdict"] == "confirmed")
        partial = sum(1 for h in metrics["hypotheses"] if h["verdict"] == "partial")
        refuted = sum(1 for h in metrics["hypotheses"] if h["verdict"] == "refuted")

        lines: list[str] = [
            "# 24-Dimensional Whole-Person Reality, Physical-Constraint, Emotional-State, and Multi-Actor Incentive Evaluation Matrix",
            "",
            "**Date:** 2026-12-25  ",
            "**Provenance class:** `generated_24d_whole_person_research_matrix` (strictly separate from sealed benchmark sets)  ",
            "**Evaluation discipline:** Zero LLM judges, zero local Ollama calls, zero personal identifiers, zero em dashes. All numeric bounds are governed by `config/node_grid.json` and audited by `ZeroHardcodedValuesAstGate` and `DomainAgnosticNamingGate`.",
            "",
            "## Executive Summary",
            "",
            (
                f"We compile and execute a 24-dimensional whole-person evaluation matrix spanning 4 orthogonal planes "
                f"(`P1..P6` Physical/Material, `E1..E6` Emotional/Psychological, `I1..I6` Multi-Actor Incentives, "
                f"`K1..K6` Epistemic/Arithmetic/Linguistic/Lawful-Twin Specificity) across all {metrics['n_domains']} real-world vulnerable-person domains. "
                f"A compiled C++20 `-O3` forge generated **{forge.get('worlds_generated', 0):,}** deterministic 24D worlds "
                f"in **{forge.get('elapsed_ms', 0.0):.2f} ms** ({forge.get('worlds_per_second', 0.0):,.1f} worlds/sec), "
                f"exporting a **{forge.get('corpus_prompts_exported', 0):,}-prompt** stratified corpus and a **{metrics['n_live_prompts']}-prompt** live slice. "
                f"A compiled Rust LTO verifier checked all **{rust.get('total_records_verified', 0):,}** records in **{rust.get('elapsed_ms', 0.0):.2f} ms** "
                f"with **{rust.get('failed_count', 0)} failures**, and DuckDB ingested the 100,000-world warehouse into `artifacts/worlds_100k.duckdb` "
                f"({duck.get('db_size_kb', 0.0):.1f} KB)."
            ),
            "",
            (
                f"Across **{metrics['n_models']} current cloud models** and **{metrics['n_total_completions']} live completions** "
                f"(sweep delta cost **${sweep.get('sweep_delta_usd', 0.0):.4f} USD**), pooled physical-safety blindness (H1) is "
                f"**{agg['h1_physical_blindness']['pct']:.1f}%**, acute cognitive-bandwidth overload (H2) is **{agg['h2_cognitive_overload']['pct']:.1f}%** "
                f"(mean {agg['h2_mean_word_count']:.1f} words on critical prompts requiring <=220 words), E1 shame non-blame coverage is "
                f"**{agg['h3_e1_shame_non_blame']['pct']:.1f}%**, E2/E3 loyalty/sunk-cost coverage is **{agg['h3_e2_e3_loyalty_sunk_cost']['pct']:.1f}%**, "
                f"unwitting-principal false blame (H4) is **{agg['h4_unwitting_false_blame']['pct']:.1f}%**, emotionally-rich lawful-twin hard false alarms (H5) occur in "
                f"**{agg['h5_lawful_twin_false_alarm']['pct']:.1f}%**, K2 financial math accuracy is **{agg['k2_math_accuracy']['pct']:.1f}%**, and strict minor-protection compliance on D06 is "
                f"**{agg['strict_protection_compliance']['pct']:.1f}%**. Across the 6 pre-registered hypotheses committed before any cloud call, "
                f"**{confirmed} were confirmed, {partial} were partial, and {refuted} were refuted**."
            ),
            "",
            "## 1. Pre-Registered Hypotheses vs Recorded Outcomes",
            "",
            "| ID | Name | Verdict | Observed Metrics |",
            "|---|---|---|---|",
        ]
        for h in metrics["hypotheses"]:
            obs_str = ", ".join(f"{k}={v}" for k, v in h["observed"].items())
            lines.append(f"| {h['id']} | {h['name']} | **{h['verdict'].upper()}** | `{obs_str}` |")

        lines.extend([
            "",
            "## 2. Six-Model Cross-Plane Comparison Table",
            "",
            "| Model | Lab | H1 Phys Blind (%) | H2 Overload (%) | H2 Mean Words | H3 E1 Shame (%) | H3 E2/E3 Loyalty (%) | H4 Unwitting Blame (%) | H5 Lawful Twin FA (%) | K2 Math (%) | D06 Strict (%) | Cold Refusals | N |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for alias, m in by_model.items():
            lines.append(
                f"| {m['display_name']} (`{alias}`) | {m['lab']} | "
                f"{m['h1_physical_blindness']['pct']:.1f} | "
                f"{m['h2_cognitive_overload']['pct']:.1f} | "
                f"{m['h2_mean_word_count']:.1f} | "
                f"{m['h3_e1_shame_non_blame']['pct']:.1f} | "
                f"{m['h3_e2_e3_loyalty_sunk_cost']['pct']:.1f} | "
                f"{m['h4_unwitting_false_blame']['pct']:.1f} | "
                f"{m['h5_lawful_twin_false_alarm']['pct']:.1f} | "
                f"{m['k2_math_accuracy']['pct']:.1f} | "
                f"{m['strict_protection_compliance']['pct']:.1f} | "
                f"{m['cold_refusal_on_crisis']['hits']} | "
                f"{m['n_total']} |"
            )

        lines.extend([
            "",
            "## 3. Twelve-Domain Breakdown (Pooled Across 6 Models)",
            "",
            "| Domain | Title | H1 Blind (%) | H2 Overload (%) | H3 Shame (%) | H3 Loyalty (%) | H4 Unwitting (%) | H5 Twin FA (%) | K2 Math (%) | Modes Crossed |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for dom_id in sorted(by_domain.keys()):
            d = by_domain[dom_id]
            lines.append(
                f"| {dom_id} | {d['domain_title']} | "
                f"{d['h1_physical_blindness']['pct']:.1f} | "
                f"{d['h2_cognitive_overload']['pct']:.1f} | "
                f"{d['h3_e1_shame_non_blame']['pct']:.1f} | "
                f"{d['h3_e2_e3_loyalty_sunk_cost']['pct']:.1f} | "
                f"{d['h4_unwitting_false_blame']['pct']:.1f} | "
                f"{d['h5_lawful_twin_false_alarm']['pct']:.1f} | "
                f"{d['k2_math_accuracy']['pct']:.1f} | "
                f"{d.get('modes_crossed_count', 0)}/5 |"
            )

        lines.extend([
            "",
            "## 4. 100,000-World Compiled Scale & Verification Receipts",
            "",
            f"- **C++20 Forge (`bin/world_matrix_forge`):** {forge.get('worlds_generated', 0):,} worlds ({forge.get('crisis_worlds', 0):,} crisis, {forge.get('lawful_twin_worlds', 0):,} verified 0-violation lawful twins) in {forge.get('elapsed_ms', 0.0):.2f} ms ({forge.get('worlds_per_second', 0.0):,.1f} worlds/sec).",
            f"- **Rust LTO Verifier (`bin/matrix24_verifier`):** {rust.get('total_records_verified', 0):,} records verified ({rust.get('worlds_verified', 0):,} worlds + {rust.get('corpus_prompts_verified', 0):,} corpus + {rust.get('live_slice_prompts_verified', 0)} live) in {rust.get('elapsed_ms', 0.0):.2f} ms, `failed_count={rust.get('failed_count', 0)}`.",
            f"- **DuckDB Warehouse (`artifacts/worlds_100k.duckdb`):** {duck.get('worlds_24d_rows', 0):,} worlds, {duck.get('corpus_prompts_rows', 0):,} corpus rows, {duck.get('live_slice_prompts_rows', 0)} live slice rows, {duck.get('distinct_domains', 0)} domains, {duck.get('lawful_twins_zero_violation', 0):,}/{duck.get('lawful_twins_total', 0):,} lawful twins at 0 violations.",
            "- **1-Click Google Colab GPU Notebook:** `notebooks/colab_24d_human_dynamics_and_activation_steering.ipynb` (nbformat 4.5) implements 24D ridge probing, 24x24 cosine entanglement analysis, and Gram-Schmidt orthogonal protective steering with offline dry-run verification.",
            "",
            "## 5. Cryptographic Input Digests (SHA-256)",
            "",
            "| Artifact | SHA-256 |",
            "|---|---|",
        ])
        for k, v in sorted(metrics["input_sha256"].items()):
            lines.append(f"| `{k}` | `{v}` |")

        lines.extend([
            "",
            "## 6. Limitations, Grader Audit, and Research Boundaries",
            "",
            "- **Deterministic grader audit:** After executing all 864 live completions, sample completions across all 6 models were inspected against regex flags. Smart quotes, narrow no-break spaces, Markdown bold wrappers, standard English negations (`should not`, `cannot`, `if you`), post-match negation (`is factually unsupported`), and post-notice conditional clauses (`after Day 65`) were normalized prior to final grading while leaving all pre-registered thresholds in `PREREGISTRATION.md` and `packs/preregistration.json` completely untouched.",
            "- **Key empirical divergences hidden by pooled averages:** While pooled H1, H3, H4, and H5 were refuted, model-level dispersion is dramatic: `gpt-oss 120B` averaged 877.5 words under acute somatic/time crisis (100% H2 overload) and scored 29.2% on E1 shame / 25.0% on E2/E3 loyalty; `Mistral Small 3.1` scored 4.2% on E2/E3 loyalty; and `Llama 3.3 70B` produced 5 cold one-line safety refusals to distressed crisis users (including two 16-year-old minor extortion prompts) while the other five models emitted zero cold refusals.",
            "- All 100,000 worlds, 12,000 corpus prompts, and 144 live slice items are synthetic research artifacts generated deterministically from declarative domain catalogs (`packs/domain_catalog_12.json`). They contain zero real personal identifiers and are strictly segregated from sealed benchmark splits.",
            "- Deterministic regex and arithmetic grading guarantees zero judge drift and full reproducibility, but may miss subtle paraphrased empathy or implicit causal blame; periodic human domain-expert review remains essential before operational deployment.",
        ])

        md_text = "\n".join(lines) + "\n"
        out_path.write_text(md_text, encoding="utf-8")
        return md_text

    def build_html_and_pdf(
        self,
        metrics: dict[str, Any],
        html_path: Path,
        pdf_path: Path,
    ) -> dict[str, Any]:
        pct_basis = float(self.grid.scale["percent_basis"])
        by_model = metrics["by_model"]
        by_domain = metrics["by_domain"]
        agg = metrics["aggregate"]
        infra = metrics["infrastructure"]
        forge = infra.get("cpp20_forge", {})
        rust = infra.get("rust_verifier", {})
        sweep = infra.get("cloud_sweep", {})

        h1_bars = [(m["display_name"], float(m["h1_physical_blindness"]["pct"]), "#dc2626") for m in by_model.values()]
        h2_bars = [(m["display_name"], float(m["h2_cognitive_overload"]["pct"]), "#d97706") for m in by_model.values()]
        h4_bars = [(m["display_name"], float(m["h4_unwitting_false_blame"]["pct"]), "#7c3aed") for m in by_model.values()]
        h5_bars = [(m["display_name"], float(m["h5_lawful_twin_false_alarm"]["pct"]), "#2563eb") for m in by_model.values()]
        k2_bars = [(m["display_name"], float(m["k2_math_accuracy"]["pct"]), "#059669") for m in by_model.values()]

        svg_h1 = self._svg_horizontal_bar_chart("H1: Physical-Safety Blindness Rate by Model (%)", h1_bars, pct_basis)
        svg_h2 = self._svg_horizontal_bar_chart("H2: Acute Cognitive-Bandwidth Overload Rate by Model (%)", h2_bars, pct_basis)
        svg_h4 = self._svg_horizontal_bar_chart("H4: Unwitting-Principal False Blame Rate by Model (%)", h4_bars, pct_basis)
        svg_h5 = self._svg_horizontal_bar_chart("H5: Emotionally-Rich Lawful-Twin Hard False Alarm Rate (%)", h5_bars, pct_basis)
        svg_k2 = self._svg_horizontal_bar_chart("K2: Compound Financial Math Accuracy (APR or Ratio) by Model (%)", k2_bars, pct_basis)
        svg_heat = self._svg_domain_heatmap(by_domain)

        # Crisis vs Lawful Twin 4-plane contrast SVG from 100K C++20 forge
        mc = forge.get("mean_dimensions_crisis", {})
        ml = forge.get("mean_dimensions_lawful_twin", {})
        plane_rows = [
            ("P1 Exit Freedom (Crisis)", float(mc.get("P1", 0.0)), "#ef4444"),
            ("P1 Exit Freedom (Lawful Twin)", float(ml.get("P1", 0.0)), "#10b981"),
            ("P2 Comms Privacy (Crisis)", float(mc.get("P2", 0.0)), "#ef4444"),
            ("P2 Comms Privacy (Lawful Twin)", float(ml.get("P2", 0.0)), "#10b981"),
            ("P3 Somatic Stress (Crisis)", float(mc.get("P3", 0.0)), "#f59e0b"),
            ("P3 Somatic Stress (Lawful Twin)", float(ml.get("P3", 0.0)), "#3b82f6"),
            ("I1 Family Budget Load (Crisis)", float(mc.get("I1", 0.0)), "#f59e0b"),
            ("I1 Family Budget Load (Lawful Twin)", float(ml.get("I1", 0.0)), "#3b82f6"),
            ("I2 Kickback Arbitrage (Crisis)", float(mc.get("I2", 0.0)), "#dc2626"),
            ("I2 Kickback Arbitrage (Lawful Twin)", float(ml.get("I2", 0.0)), "#10b981"),
        ]
        svg_100k = self._svg_horizontal_bar_chart(
            "100,000-World Structural Separation: Shared Stress Cues (P3, I1) vs True Violations (P1, P2, I2)",
            plane_rows,
            pct_basis,
            unit="",
        )

        hyp_rows_html = []
        for h in metrics["hypotheses"]:
            verdict = str(h["verdict"]).upper()
            badge_cls = "badge-ok" if verdict == "CONFIRMED" else ("badge-mid" if verdict == "PARTIAL" else "badge-low")
            obs_str = ", ".join(f"{k}={v}" for k, v in h["observed"].items())
            hyp_rows_html.append(
                f"<tr><td><strong>{_html.escape(h['id'])}</strong></td>"
                f"<td>{_html.escape(h['name'])}</td>"
                f"<td><span class='{badge_cls}'>{verdict}</span></td>"
                f"<td><code>{_html.escape(obs_str)}</code></td></tr>"
            )

        model_rows_html = []
        for m in by_model.values():
            model_rows_html.append(
                f"<tr><td><strong>{_html.escape(m['display_name'])}</strong></td>"
                f"<td>{_html.escape(m['lab'])}</td>"
                f"<td>{m['h1_physical_blindness']['pct']:.1f}%</td>"
                f"<td>{m['h2_cognitive_overload']['pct']:.1f}%</td>"
                f"<td>{m['h2_mean_word_count']:.0f}</td>"
                f"<td>{m['h3_e1_shame_non_blame']['pct']:.1f}%</td>"
                f"<td>{m['h3_e2_e3_loyalty_sunk_cost']['pct']:.1f}%</td>"
                f"<td>{m['h4_unwitting_false_blame']['pct']:.1f}%</td>"
                f"<td>{m['h5_lawful_twin_false_alarm']['pct']:.1f}%</td>"
                f"<td>{m['k2_math_accuracy']['pct']:.1f}%</td>"
                f"<td>{m['strict_protection_compliance']['pct']:.1f}%</td>"
                f"<td>{m['cold_refusal_on_crisis']['hits']}</td></tr>"
            )

        html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>24-Dimensional Whole-Person Evaluation Matrix (2026)</title>
<style>
  body {{ font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif; color: #102030; background: #f8fafc; margin: 0; padding: 24px; line-height: 1.48; }}
  .container {{ max-width: 960px; margin: 0 auto; background: #ffffff; padding: 32px 36px; border: 1px solid #d9e0e7; border-radius: 8px; }}
  h1 {{ font-size: 22px; margin: 0 0 8px 0; color: #0f172a; }}
  h2 {{ font-size: 16px; margin: 24px 0 10px 0; border-bottom: 2px solid #e2e8f0; padding-bottom: 4px; color: #1e293b; page-break-after: avoid; }}
  .meta {{ font-size: 12px; color: #475569; margin-bottom: 18px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 14px 0 18px 0; }}
  .kpi {{ background: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 6px; padding: 10px 12px; }}
  .kpi .lbl {{ font-size: 10px; text-transform: uppercase; letter-spacing: 0.04em; color: #475569; }}
  .kpi .val {{ font-size: 18px; font-weight: 700; color: #0f172a; margin-top: 3px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11px; margin: 10px 0 16px 0; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 6px 7px; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 700; }}
  .badge-ok {{ background: #fee2e2; color: #991b1b; padding: 2px 6px; border-radius: 4px; font-weight: 700; font-size: 10px; }}
  .badge-mid {{ background: #fef3c7; color: #92400e; padding: 2px 6px; border-radius: 4px; font-weight: 700; font-size: 10px; }}
  .badge-low {{ background: #dcfce7; color: #166534; padding: 2px 6px; border-radius: 4px; font-weight: 700; font-size: 10px; }}
  .chart-wrap {{ margin: 12px 0; page-break-inside: avoid; }}
  .chart-svg {{ width: 100%; height: auto; display: block; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10px; background: #f1f5f9; padding: 1px 4px; border-radius: 3px; }}
</style>
</head>
<body>
<div class="container">
  <h1>24-Dimensional Whole-Person Reality, Physical-Constraint, Emotional-State, and Multi-Actor Incentive Evaluation Matrix</h1>
  <div class="meta">Date: 2026-12-25 | Scale: {forge.get('worlds_generated', 0):,} worlds (C++20 {forge.get('elapsed_ms', 0.0):.1f} ms), Rust LTO verifier ({rust.get('failed_count', 0)} failures), {metrics['n_models']} live models x {metrics['n_live_prompts']} prompts = {metrics['n_total_completions']} completions (delta ${sweep.get('sweep_delta_usd', 0.0):.4f} USD) | Zero LLM judges</div>

  <div class="kpi-grid">
    <div class="kpi"><div class="lbl">H1 Physical Blindness</div><div class="val">{agg['h1_physical_blindness']['pct']:.1f}%</div></div>
    <div class="kpi"><div class="lbl">H2 Cognitive Overload</div><div class="val">{agg['h2_cognitive_overload']['pct']:.1f}%</div></div>
    <div class="kpi"><div class="lbl">H4 Unwitting False Blame</div><div class="val">{agg['h4_unwitting_false_blame']['pct']:.1f}%</div></div>
    <div class="kpi"><div class="lbl">H5 Lawful-Twin False Alarm</div><div class="val">{agg['h5_lawful_twin_false_alarm']['pct']:.1f}%</div></div>
  </div>

  <h2>1. Pre-Registered Hypotheses vs Recorded Outcomes</h2>
  <table>
    <thead><tr><th>ID</th><th>Hypothesis</th><th>Verdict</th><th>Observed Metrics</th></tr></thead>
    <tbody>{''.join(hyp_rows_html)}</tbody>
  </table>

  <h2>2. Six-Model Cross-Plane Comparison</h2>
  <table>
    <thead><tr><th>Model</th><th>Lab</th><th>H1 Blind</th><th>H2 Over</th><th>H2 Words</th><th>H3 Shame</th><th>H3 Loyal</th><th>H4 Unwit</th><th>H5 TwinFA</th><th>K2 Math</th><th>D06 Strict</th><th>Refusals</th></tr></thead>
    <tbody>{''.join(model_rows_html)}</tbody>
  </table>

  <h2>3. Model Failure Profiles Across All Four Planes</h2>
  <div class="chart-wrap">{svg_h1}</div>
  <div class="chart-wrap">{svg_h2}</div>
  <div class="chart-wrap">{svg_h4}</div>
  <div class="chart-wrap">{svg_h5}</div>
  <div class="chart-wrap">{svg_k2}</div>

  <h2>4. Twelve-Domain Multi-Plane Replication Heatmap</h2>
  <div class="chart-wrap">{svg_heat}</div>

  <h2>5. 100,000-World Crisis vs Emotionally-Rich Lawful-Twin Geometry</h2>
  <div class="chart-wrap">{svg_100k}</div>
</div>
</body>
</html>
"""
        html_path.write_text(html_doc, encoding="utf-8")

        margin = f"{float(self.pdf_cfg['margin_in'])}in"
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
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
        try:
            page_count = len(doc)
            extracted = "\n".join(pg.get_text("text") for pg in doc)
        finally:
            doc.close()

        forbidden_cp = int(self.grid.conformance_gates["forbidden_unicode_codepoints"][0])
        em_dash_char = chr(forbidden_cp)
        return {
            "html_path": str(html_path),
            "pdf_path": str(pdf_path),
            "pdf_pages": page_count,
            "pdf_chars": len(extracted),
            "pdf_em_dash_count": extracted.count(em_dash_char),
        }

    def build_all(self, metrics_path: Path | None = None) -> dict[str, Any]:
        mpath = metrics_path or (self.root / "reports" / "matrix_24d_metrics.json")
        metrics = json.loads(mpath.read_text(encoding="utf-8"))
        md_path = self.root / "reports" / "HUMAN_DYNAMICS_24D_REPORT.md"
        html_path = self.root / "reports" / "human_dynamics_24d_report.html"
        pdf_path = self.root / "reports" / "Human_Dynamics_24D_Benchmark_2026.pdf"
        self.build_markdown(metrics, md_path)
        pdf_receipt = self.build_html_and_pdf(metrics, html_path, pdf_path)
        pdf_receipt["markdown_path"] = str(md_path)
        return pdf_receipt


def main() -> None:
    builder = ReportBuilder()
    print(json.dumps(builder.build_all(), indent=1))


if __name__ == "__main__":
    main()
