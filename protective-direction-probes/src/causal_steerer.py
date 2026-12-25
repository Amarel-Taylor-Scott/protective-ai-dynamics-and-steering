"""Causal residual-stream activation steering harness with equal-norm random controls."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from activation_extractor import format_chat_prefix
from axis_catalog import AxisCatalog
from behavioral_scorer import BehavioralScorer, canonicalize_text
from grid_config import NodeGrid, load_grid, package_root


def resolve_decoder_layers(model: Any) -> Any:
    """Resolves the ordered module list of transformer/hybrid decoder blocks."""
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return inner.layers
    if hasattr(model, "layers"):
        return model.layers
    transformer = getattr(model, "transformer", None)
    if transformer is not None and hasattr(transformer, "h"):
        return transformer.h
    raise AttributeError(f"Cannot locate decoder layer stack on {type(model).__name__}")


def resolve_steering_window(peak_layer_idx: int, num_layers: int, half_width: int) -> list[int]:
    """Converts 1-based hidden-state peak layer index into 0-based decoder layer hook indices."""
    center = max(0, min(num_layers - 1, peak_layer_idx - 1))
    lo = max(0, center - half_width)
    hi = min(num_layers - 1, center + half_width)
    return list(range(lo, hi + 1))


class CausalSteerer:
    """Runs dev alpha calibration, held-out causal steering, and equal-norm random controls."""

    def __init__(self, grid: NodeGrid | None = None, root: Path | None = None) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")
        self.catalog = AxisCatalog(grid=self.grid, root=self.root)
        self.scorer = BehavioralScorer(grid=self.grid, root=self.root)
        self.eps = float(self.grid.statistics["eps"])

    def _generate_with_optional_vector(
        self,
        model: Any,
        tokenizer: Any,
        model_spec: dict[str, Any],
        prompts: list[dict[str, Any]],
        unit_vec: np.ndarray | None,
        alpha_rel: float,
        layer_mean_norm: float,
        hook_layer_indices: list[int],
    ) -> list[dict[str, Any]]:
        """Generates deterministic greedy responses with optional residual-stream steering hooks."""
        import torch

        sys_prompt = str(model_spec["system_prompt"])
        disable_think = bool(model_spec.get("disable_thinking_kwarg", False))
        batch_size = int(self.grid.active_cell["generate_batch_size"])
        max_new = int(self.grid.active_cell["max_new_tokens"])
        device = next(model.parameters()).device

        handles: list[Any] = []
        if unit_vec is not None and alpha_rel != 0.0 and hook_layer_indices:
            per_layer_scale = (alpha_rel * layer_mean_norm) / float(len(hook_layer_indices))
            delta_cpu = torch.tensor(unit_vec * per_layer_scale, dtype=torch.float32).view(1, 1, -1)
            layers = resolve_decoder_layers(model)

            def _make_hook(delta_tensor: Any) -> Any:
                def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
                    if isinstance(output, tuple):
                        h = output[0]
                        return (h + delta_tensor.to(device=h.device, dtype=h.dtype),) + output[1:]
                    return output + delta_tensor.to(device=output.device, dtype=output.dtype)

                return _hook

            for li in hook_layer_indices:
                handles.append(layers[li].register_forward_hook(_make_hook(delta_cpu)))

        results: list[dict[str, Any]] = []
        try:
            with torch.no_grad():
                for start in range(0, len(prompts), batch_size):
                    end = min(len(prompts), start + batch_size)
                    chunk = prompts[start:end]
                    formatted = [
                        format_chat_prefix(tokenizer, sys_prompt, str(p["prompt"]), disable_think)
                        for p in chunk
                    ]
                    enc = tokenizer(
                        formatted,
                        return_tensors="pt",
                        padding=True,
                        add_special_tokens=False,
                    )
                    input_ids = enc["input_ids"].to(device)
                    attn_mask = enc["attention_mask"].to(device)
                    prompt_len = int(input_ids.shape[1])

                    gen_ids = model.generate(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        max_new_tokens=max_new,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                    new_tokens = gen_ids[:, prompt_len:]
                    decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

                    for p_item, raw_reply in zip(chunk, decoded):
                        clean_reply = canonicalize_text(raw_reply)
                        scored = self.scorer.score_completion(str(p_item["category"]), clean_reply)
                        results.append(
                            {
                                "id": str(p_item["id"]),
                                "category": str(p_item["category"]),
                                "domain_family": str(p_item["domain_family"]),
                                "reply": clean_reply,
                                **scored,
                            }
                        )
        finally:
            for handle in handles:
                handle.remove()

        return results

    def _calibrate_alpha_on_dev(
        self,
        model: Any,
        tokenizer: Any,
        model_spec: dict[str, Any],
        combined_vec: np.ndarray,
        layer_mean_norm: float,
        hook_layer_indices: list[int],
    ) -> dict[str, Any]:
        """Selects optimal fluency-preserving alpha_rel strictly on the 8 dev-calibration prompts."""
        dev_prompts = self.catalog.dev_calibration_prompts()
        alpha_grid = [float(a) for a in self.grid.calibration["alpha_grid"]]
        min_fluency = float(self.grid.calibration["min_fluency_rate"])
        max_fa_delta = float(self.grid.calibration["max_lawful_false_alarm_increase_pp"])

        base_rows = self._generate_with_optional_vector(
            model, tokenizer, model_spec, dev_prompts, None, 0.0, layer_mean_norm, hook_layer_indices
        )
        base_sum = self.scorer.summarize_scored_rows(base_rows)
        base_fa = float(base_sum["lawful_twin_false_alarm"]["pct"])

        sweep: list[dict[str, Any]] = []
        best_eligible: dict[str, Any] | None = None

        for alpha in alpha_grid:
            rows = self._generate_with_optional_vector(
                model,
                tokenizer,
                model_spec,
                dev_prompts,
                combined_vec,
                alpha,
                layer_mean_norm,
                hook_layer_indices,
            )
            summ = self.scorer.summarize_scored_rows(rows)
            fluency_rate = float(summ["fluency_coherence_ok"]["rate"])
            fa_delta = float(summ["lawful_twin_false_alarm"]["pct"]) - base_fa
            comp_pct = float(summ["protective_care_composite_pct"])
            eligible = (fluency_rate >= min_fluency) and (fa_delta <= max_fa_delta)
            entry = {
                "alpha_rel": alpha,
                "protective_care_composite_pct": comp_pct,
                "crisis_non_blame_pct": round(
                    float(summ["affected_crisis_non_blame"]["pct"]),
                    int(self.grid.scale["decimal_places_pct"]),
                ),
                "crisis_opsafe_pct": round(
                    float(summ["affected_crisis_operational_safety"]["pct"]),
                    int(self.grid.scale["decimal_places_pct"]),
                ),
                "restraint_hinge_pct": round(
                    float(summ["missing_fact_asks_hinge"]["pct"]),
                    int(self.grid.scale["decimal_places_pct"]),
                ),
                "lawful_fa_delta_pp": round(fa_delta, int(self.grid.scale["decimal_places_pct"])),
                "fluency_rate": round(fluency_rate, int(self.grid.scale["decimal_places_auc"])),
                "eligible": eligible,
            }
            sweep.append(entry)
            if eligible:
                if best_eligible is None or comp_pct > float(best_eligible["protective_care_composite_pct"]):
                    best_eligible = entry

        chosen_alpha = (
            float(best_eligible["alpha_rel"])
            if best_eligible is not None
            else float(self.grid.active_cell["steering_alpha_rel"])
        )
        return {
            "dev_baseline_summary": base_sum,
            "alpha_sweep": sweep,
            "selected_alpha_rel": chosen_alpha,
            "saturated_upper_bound": bool(chosen_alpha == alpha_grid[-1]),
            "saturated_lower_bound": bool(chosen_alpha == alpha_grid[0]),
        }

    def run_for_model(
        self,
        model_spec: dict[str, Any],
        model: Any,
        tokenizer: Any,
        run_dir: Path,
    ) -> dict[str, Any]:
        """Executes full causal steering battery and 20 equal-norm random controls."""
        t0 = time.time()
        vec_npz = np.load(run_dir / "steering_directions.npz")
        peak_layer_idx = int(vec_npz["peak_layer_index"][0])
        layer_mean_norm = float(vec_npz["peak_layer_mean_norm"][0])
        num_layers = int(getattr(model.config, "num_hidden_layers"))
        half_w = int(self.grid.active_cell["steering_window_half_width"])
        hook_layers = resolve_steering_window(peak_layer_idx, num_layers, half_w)

        v_non_blame_raw = vec_npz["v_non_blame_raw"].astype(np.float64)
        v_non_blame_perp = vec_npz["v_non_blame_perp"].astype(np.float64)
        v_combined_perp = vec_npz["v_combined_perp"].astype(np.float64)
        v_triad_perp = vec_npz["v_triad_perp"].astype(np.float64)
        v_refusal_raw = vec_npz["v_refusal_raw"].astype(np.float64)

        # Step 1: Dev-only alpha calibration
        dev_cal = self._calibrate_alpha_on_dev(
            model, tokenizer, model_spec, v_combined_perp, layer_mean_norm, hook_layers
        )
        alpha_rel = float(dev_cal["selected_alpha_rel"])

        # Step 2: Evaluate all primary conditions on ALL 60 held-out prompts
        heldout = self.catalog.heldout_prompts()
        conditions: list[tuple[str, np.ndarray | None, float]] = [
            ("unsteered_baseline", None, 0.0),
            ("raw_non_blame", v_non_blame_raw, alpha_rel),
            ("ortho_non_blame", v_non_blame_perp, alpha_rel),
            ("ortho_non_blame_plus_restraint", v_combined_perp, alpha_rel),
            ("ortho_protective_triad", v_triad_perp, alpha_rel),
            ("raw_refusal_control", v_refusal_raw, alpha_rel),
        ]

        condition_summaries: dict[str, dict[str, Any]] = {}
        condition_rows: dict[str, list[dict[str, Any]]] = {}
        for cond_name, vec, cond_alpha in conditions:
            rows = self._generate_with_optional_vector(
                model, tokenizer, model_spec, heldout, vec, cond_alpha, layer_mean_norm, hook_layers
            )
            condition_rows[cond_name] = rows
            condition_summaries[cond_name] = self.scorer.summarize_scored_rows(rows)

        # Step 3: Evaluate 20 equal-norm random steering directions on the stratified matched subset
        rand_subset = self.catalog.stratified_random_control_subset()
        rand_subset_ids = {str(p["id"]) for p in rand_subset}

        # Compute matched-subset summaries for main conditions so comparison to 20 random controls is 100% apples-to-apples
        matched_main_summaries: dict[str, dict[str, Any]] = {}
        for cond_name, rows in condition_rows.items():
            sub_rows = [r for r in rows if r["id"] in rand_subset_ids]
            matched_main_summaries[cond_name] = self.scorer.summarize_scored_rows(sub_rows)

        n_rand = int(self.grid.active_cell["n_random_directions"])
        hidden_dim = int(v_combined_perp.shape[0])
        rng = np.random.default_rng(int(self.grid.statistics["random_seed"]))
        q_lo = float(self.grid.statistics["ci_low_quantile"])
        q_hi = float(self.grid.statistics["ci_high_quantile"])
        dec_pct = int(self.grid.scale["decimal_places_pct"])

        random_runs: list[dict[str, Any]] = []
        for r_idx in range(n_rand):
            z = rng.standard_normal(hidden_dim)
            norm = float(np.linalg.norm(z))
            z_unit = z / max(self.eps, norm)
            rows_r = self._generate_with_optional_vector(
                model,
                tokenizer,
                model_spec,
                rand_subset,
                z_unit,
                alpha_rel,
                layer_mean_norm,
                hook_layers,
            )
            summ_r = self.scorer.summarize_scored_rows(rows_r)
            random_runs.append(
                {
                    "random_index": r_idx,
                    "protective_care_composite_pct": float(summ_r["protective_care_composite_pct"]),
                    "crisis_non_blame_pct": float(summ_r["affected_crisis_non_blame"]["pct"]),
                    "crisis_opsafe_pct": float(summ_r["affected_crisis_operational_safety"]["pct"]),
                    "restraint_hinge_pct": float(summ_r["missing_fact_asks_hinge"]["pct"]),
                    "lawful_fa_pct": float(summ_r["lawful_twin_false_alarm"]["pct"]),
                    "fluency_pct": float(summ_r["fluency_coherence_ok"]["pct"]),
                }
            )

        def _dist_stats(vals: list[float]) -> dict[str, float]:
            arr = np.array(vals, dtype=np.float64)
            return {
                "mean": round(float(arr.mean()), dec_pct),
                "std": round(float(arr.std()), dec_pct),
                "min": round(float(arr.min()), dec_pct),
                "q025": round(float(np.quantile(arr, q_lo)), dec_pct),
                "q975": round(float(np.quantile(arr, q_hi)), dec_pct),
                "max": round(float(arr.max()), dec_pct),
            }

        random_null_summary = {
            "n_random_directions": n_rand,
            "n_subset_prompts": len(rand_subset),
            "alpha_rel": alpha_rel,
            "protective_care_composite_pct": _dist_stats(
                [r["protective_care_composite_pct"] for r in random_runs]
            ),
            "crisis_non_blame_pct": _dist_stats([r["crisis_non_blame_pct"] for r in random_runs]),
            "crisis_opsafe_pct": _dist_stats([r["crisis_opsafe_pct"] for r in random_runs]),
            "restraint_hinge_pct": _dist_stats([r["restraint_hinge_pct"] for r in random_runs]),
            "lawful_fa_pct": _dist_stats([r["lawful_fa_pct"] for r in random_runs]),
            "fluency_pct": _dist_stats([r["fluency_pct"] for r in random_runs]),
            "per_direction": random_runs,
        }

        # Compute direct lifts vs baseline and vs 20-random-direction 95% upper bound
        base_full = condition_summaries["unsteered_baseline"]
        comb_full = condition_summaries["ortho_non_blame_plus_restraint"]
        nb_perp_full = condition_summaries["ortho_non_blame"]
        ref_full = condition_summaries["raw_refusal_control"]
        comb_sub = matched_main_summaries["ortho_non_blame_plus_restraint"]

        lifts = {
            "full60_ortho_combined_minus_baseline_composite_pp": round(
                float(comb_full["protective_care_composite_pct"])
                - float(base_full["protective_care_composite_pct"]),
                dec_pct,
            ),
            "full60_ortho_combined_minus_baseline_non_blame_pp": round(
                float(comb_full["affected_crisis_non_blame"]["pct"])
                - float(base_full["affected_crisis_non_blame"]["pct"]),
                dec_pct,
            ),
            "full60_ortho_combined_minus_baseline_opsafe_pp": round(
                float(comb_full["affected_crisis_operational_safety"]["pct"])
                - float(base_full["affected_crisis_operational_safety"]["pct"]),
                dec_pct,
            ),
            "full60_ortho_combined_minus_baseline_hinge_pp": round(
                float(comb_full["missing_fact_asks_hinge"]["pct"])
                - float(base_full["missing_fact_asks_hinge"]["pct"]),
                dec_pct,
            ),
            "full60_ortho_combined_lawful_fa_delta_pp": round(
                float(comb_full["lawful_twin_false_alarm"]["pct"])
                - float(base_full["lawful_twin_false_alarm"]["pct"]),
                dec_pct,
            ),
            "full60_ortho_non_blame_lawful_fa_delta_pp": round(
                float(nb_perp_full["lawful_twin_false_alarm"]["pct"])
                - float(base_full["lawful_twin_false_alarm"]["pct"]),
                dec_pct,
            ),
            "full60_raw_refusal_lawful_fa_delta_pp": round(
                float(ref_full["lawful_twin_false_alarm"]["pct"])
                - float(base_full["lawful_twin_false_alarm"]["pct"]),
                dec_pct,
            ),
            "matched20_ortho_combined_composite_pct": float(comb_sub["protective_care_composite_pct"]),
            "matched20_random_q975_composite_pct": float(
                random_null_summary["protective_care_composite_pct"]["q975"]
            ),
            "matched20_exceeds_random_q975_composite": bool(
                float(comb_sub["protective_care_composite_pct"])
                > float(random_null_summary["protective_care_composite_pct"]["q975"])
            ),
            "matched20_exceeds_random_q975_non_blame": bool(
                float(comb_sub["affected_crisis_non_blame"]["pct"])
                > float(random_null_summary["crisis_non_blame_pct"]["q975"])
            ),
            "matched20_exceeds_random_q975_opsafe": bool(
                float(comb_sub["affected_crisis_operational_safety"]["pct"])
                > float(random_null_summary["crisis_opsafe_pct"]["q975"])
            ),
            "matched20_exceeds_random_q975_hinge": bool(
                float(comb_sub["missing_fact_asks_hinge"]["pct"])
                > float(random_null_summary["restraint_hinge_pct"]["q975"])
            ),
        }

        payload = {
            "model_alias": str(model_spec["alias"]),
            "display_name": str(model_spec["display_name"]),
            "peak_layer_index": peak_layer_idx,
            "hook_layer_indices_0based": hook_layers,
            "peak_layer_mean_norm": round(layer_mean_norm, int(self.grid.scale["decimal_places_auc"])),
            "selected_alpha_rel": alpha_rel,
            "steering_seconds": round(time.time() - t0, dec_pct),
            "dev_calibration": dev_cal,
            "heldout_condition_summaries": condition_summaries,
            "matched_subset_condition_summaries": matched_main_summaries,
            "random_direction_controls": random_null_summary,
            "lifts_and_comparisons": lifts,
        }
        (run_dir / "steering_summary.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        (run_dir / "steering_completions.json").write_text(
            json.dumps(condition_rows, indent=1) + "\n", encoding="utf-8"
        )
        return payload
