"""End-to-end GPU experiment orchestrator for protective-direction-probes."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

from activation_extractor import ActivationExtractor, load_hf_model_and_tokenizer
from causal_steerer import CausalSteerer
from geometry_analyzer import GeometryAnalyzer
from grid_config import load_grid, load_ledger, package_root
from report_builder import ReportBuilder


def run_model_pipeline(alias: str, reuse_activations: bool, reuse_steering: bool) -> dict[str, Any]:
    """Runs activation extraction, geometric analysis, and causal steering for one model."""
    import torch

    root = package_root()
    grid = load_grid(root / "config" / "node_grid.json")
    model_spec = grid.model_by_alias(alias)
    run_dir = root / "runs" / alias
    run_dir.mkdir(parents=True, exist_ok=True)

    need_extract = not (
        reuse_activations
        and (run_dir / "activations.npz").exists()
        and (run_dir / "activations_meta.json").exists()
    )
    need_steer = not (reuse_steering and (run_dir / "steering_summary.json").exists())

    model = None
    tokenizer = None
    if need_extract or need_steer:
        print(f"[{alias}] Loading model {model_spec['hf_repo_id']} onto GPU...", flush=True)
        model, tokenizer = load_hf_model_and_tokenizer(model_spec)

    if need_extract:
        print(f"[{alias}] Extracting residual-stream activations...", flush=True)
        extractor = ActivationExtractor(grid=grid, root=root)
        meta = extractor.extract_for_model(model_spec, model, tokenizer, run_dir)
        print(
            f"[{alias}] Extracted {meta['n_samples']} samples in {meta['extraction_seconds']}s on {meta['cuda_name']}",
            flush=True,
        )

    print(f"[{alias}] Running linear probe geometry, cross-lingual rotation, and Gram-Schmidt...", flush=True)
    analyzer = GeometryAnalyzer(grid=grid, root=root)
    geom = analyzer.analyze_model(run_dir)
    ps = geom["protective_summary"]
    print(
        f"[{alias}] Peak L{geom['peak_layer_index']} | Held-out AUC={ps['mean_heldout_auc']:.4f} | Minimal AUC={ps['mean_minimal_auc']:.4f} (TF-IDF min={ps['mean_tfidf_minimal_auc']:.4f})",
        flush=True,
    )

    if need_steer:
        print(f"[{alias}] Running dev calibration, causal steering (60 held-out), and 20 random controls...", flush=True)
        steerer = CausalSteerer(grid=grid, root=root)
        steer = steerer.run_for_model(model_spec, model, tokenizer, run_dir)
        lc = steer["lifts_and_comparisons"]
        print(
            f"[{alias}] Steering done in {steer['steering_seconds']}s | alpha={steer['selected_alpha_rel']} | lift={lc['full60_ortho_combined_minus_baseline_composite_pp']:+.1f}pp | fa_delta={lc['full60_ortho_combined_lawful_fa_delta_pp']:+.1f}pp",
            flush=True,
        )
    else:
        steer = json.loads((run_dir / "steering_summary.json").read_text(encoding="utf-8"))

    if model is not None:
        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "model_alias": alias,
        "geometry": geom,
        "steering": steer,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run protective-direction-probes GPU pipeline.")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional model aliases from config/node_grid.json (defaults to primary models).",
    )
    parser.add_argument("--reuse-activations", action="store_true")
    parser.add_argument("--reuse-steering", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--skip-pdf", action="store_true")
    args = parser.parse_args()

    root = package_root()
    grid = load_grid(root / "config" / "node_grid.json")
    ledger = load_ledger(root / "config" / "grid_ledger.json")
    cell_id = str(grid.active_cell["cell_id"])

    aliases = args.models if args.models else [str(m["alias"]) for m in grid.primary_models()]

    model_results: list[dict[str, Any]] = []
    if args.report_only:
        for alias in aliases:
            run_dir = root / "runs" / alias
            geom = json.loads((run_dir / "geometry_metrics.json").read_text(encoding="utf-8"))
            steer = json.loads((run_dir / "steering_summary.json").read_text(encoding="utf-8"))
            model_results.append({"model_alias": alias, "geometry": geom, "steering": steer})
    else:
        ledger.record(cell_id, grid.generation, "dispatched", f"GPU run started for aliases={aliases}")
        for alias in aliases:
            model_results.append(
                run_model_pipeline(
                    alias=alias,
                    reuse_activations=bool(args.reuse_activations),
                    reuse_steering=bool(args.reuse_steering),
                )
            )
        ledger.record(cell_id, grid.generation, "evaluated", f"GPU runs finished for aliases={aliases}")

    builder = ReportBuilder(grid=grid, root=root)
    if args.skip_pdf:
        rdir = root / "reports"
        rdir.mkdir(parents=True, exist_ok=True)
        hyps = builder.evaluate_hypotheses(model_results)
        payload = {
            "schema_id": "protective-direction-probes.report-metrics.v1",
            "title": str(builder.prereg["study_title"]),
            "recorded_prereg_utc": str(builder.prereg["recorded_utc"]),
            "n_models": len(model_results),
            "hypotheses": hyps,
            "models": model_results,
            "inputs_sha256": {},
        }
        (rdir / "geometry_and_steering_metrics.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        builder._write_markdown(payload, rdir / "PROTECTIVE_DIRECTION_GEOMETRY_REPORT.md")
        builder._write_html(payload, rdir / "protective_direction_report.html")
        print(json.dumps({"hypotheses": [{"id": h["id"], "verdict": h["verdict"]} for h in hyps]}, indent=1))
    else:
        out = builder.build_reports(model_results)
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
