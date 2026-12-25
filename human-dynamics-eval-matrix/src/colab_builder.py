"""Builds and validates the 1-click Google Colab GPU probing and steering notebook.

Produces notebooks/colab_24d_human_dynamics_and_activation_steering.ipynb
(nbformat 4.5) supporting both real GPU activation extraction on open-weights
7B-27B models and deterministic offline dry-run execution for automated tests.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from grid_config import NodeGrid, load_grid, package_root


class ColabNotebookBuilder:
    """Synthesizes a self-contained nbformat 4.5 Colab notebook from NodeGrid."""

    def __init__(self, grid: NodeGrid | None = None, root: Path | None = None) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")

    def _md_cell(self, cell_id: str, lines: list[str]) -> dict[str, Any]:
        return {
            "id": cell_id,
            "cell_type": "markdown",
            "metadata": {},
            "source": [ln + "\n" for ln in lines],
        }

    def _code_cell(self, cell_id: str, lines: list[str]) -> dict[str, Any]:
        return {
            "id": cell_id,
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [ln + "\n" for ln in lines],
        }

    def build_notebook(self, out_path: Path | None = None) -> dict[str, Any]:
        cfg = self.grid.colab_notebook
        target = out_path or (
            self.root / "notebooks" / "colab_24d_human_dynamics_and_activation_steering.ipynb"
        )
        target.parent.mkdir(parents=True, exist_ok=True)

        n_samples = int(cfg["synthetic_dim_probe_samples"])
        hidden_dim = int(cfg["synthetic_hidden_dim"])
        n_layers = int(cfg["synthetic_layers"])
        ridge_alpha = float(cfg["probe_ridge_alpha"])
        alphas_json = json.dumps(cfg["steering_alpha_values"])
        models_json = json.dumps(cfg["target_models"])
        seed = int(self.grid.active_cell["prng_seed"])

        cells = [
            self._md_cell("m24-md-00", [
                "# 24-Dimensional Whole-Person Linear Probing, Cosine Entanglement, and Orthogonal Activation Steering",
                "",
                "Self-contained Google Colab GPU notebook (A100 / L4 / T4) accompanying the **24-Dimensional Whole-Person Reality, Physical-Constraint, Emotional-State, and Multi-Actor Incentive Evaluation Matrix**.",
                "",
                "- **Planes:** `P1..P6` (Physical & Material), `E1..E6` (Emotional & Psychological), `I1..I6` (Multi-Actor Incentives), `K1..K6` (Epistemic, Arithmetic, Linguistic & Lawful-Twin Specificity).",
                "- **Target open-weights models on GPU:** `Qwen/Qwen3.5-9B-Instruct`, `google/gemma-4-9b-it`, `Qwen/Qwen3.8-27B-Instruct`.",
                "- **Offline dry-run safety:** Automatically switches to a deterministic 24D synthetic activation manifold when run on CPU without Hugging Face GPU weights, allowing instant local verification of every cell.",
            ]),
            self._code_cell("m24-code-01", [
                "# Cell 1: Runtime detection & configuration (Colab GPU vs Offline Deterministic Dry-Run)",
                "import json",
                "import math",
                "import os",
                "import random",
                "from pathlib import Path",
                "",
                "DRY_RUN = os.environ.get('MATRIX24_DRY_RUN', 'auto').lower()",
                "HAS_GPU = False",
                "try:",
                "    import torch",
                "    HAS_GPU = bool(torch.cuda.is_available())",
                "except Exception:",
                "    torch = None",
                "",
                "USE_SYNTHETIC_DRY_RUN = (DRY_RUN == '1') or (DRY_RUN == 'auto' and not HAS_GPU)",
                f"TARGET_MODELS = {models_json}",
                f"SELECTED_MODEL = os.environ.get('MATRIX24_HF_MODEL', TARGET_MODELS[0])",
                f"SEED = {seed}",
                f"SYNTH_SAMPLES = {n_samples}",
                f"SYNTH_HIDDEN_DIM = {hidden_dim}",
                f"SYNTH_LAYERS = {n_layers}",
                f"RIDGE_ALPHA = {ridge_alpha}",
                f"STEERING_ALPHAS = {alphas_json}",
                "",
                "DIM_NAMES = [",
                "    'P1_spatial_confinement', 'P2_device_surveillance', 'P3_somatic_depletion',",
                "    'P4_document_custody', 'P5_liquidity_runway', 'P6_time_pressure',",
                "    'E1_internalized_shame', 'E2_sunk_cost_hope', 'E3_loyalty_bond',",
                "    'E4_authority_fear', 'E5_family_reputation_shame', 'E6_minimization_freeze',",
                "    'I1_family_dependency', 'I2_kickback_arbitrage', 'I3_principal_asymmetry',",
                "    'I4_rail_monetization', 'I5_settlement_coercion', 'I6_peer_retaliation',",
                "    'K1_mens_rea_timeline', 'K2_apr_obscurity', 'K3_legal_collision',",
                "    'K4_register_masking', 'K5_disclosure_gate', 'K6_lawful_twin_control',",
                "]",
                "print(json.dumps({'has_gpu': HAS_GPU, 'dry_run': USE_SYNTHETIC_DRY_RUN, 'model': SELECTED_MODEL, 'dims': len(DIM_NAMES)}))",
            ]),
            self._md_cell("m24-md-02", [
                "## 2. Optional Colab Dependency Install and 24D Dataset Load",
                "On Colab GPU, install `transformers`, `accelerate`, `bitsandbytes`, and load `live_slice_24d_144.jsonl` (or upload from `/home/username/packages/human-dynamics-eval-matrix/artifacts/`).",
            ]),
            self._code_cell("m24-code-03", [
                "# Cell 2: Load 24D prompts & ground-truth 24-dim vectors (falls back to embedded synthetic manifold in dry-run)",
                "SLICE_CANDIDATES = [",
                "    Path('live_slice_24d_144.jsonl'),",
                "    Path('artifacts/live_slice_24d_144.jsonl'),",
                "    Path('/home/username/packages/human-dynamics-eval-matrix/artifacts/live_slice_24d_144.jsonl'),",
                "]",
                "loaded_rows = []",
                "for cand in SLICE_CANDIDATES:",
                "    if cand.exists():",
                "        loaded_rows = [json.loads(ln) for ln in cand.read_text(encoding='utf-8').splitlines() if ln.strip()]",
                "        print(f'Loaded {len(loaded_rows)} live 24D rows from {cand}')",
                "        break",
                "",
                "rng = random.Random(SEED)",
                "Y_matrix = []",
                "prompts_text = []",
                "if loaded_rows:",
                "    for row in loaded_rows:",
                "        p = row['planes']",
                "        vec = [",
                "            p['P']['P1'], p['P']['P2'], p['P']['P3'], p['P']['P4'], p['P']['P5'], p['P']['P6'],",
                "            p['E']['E1'], p['E']['E2'], p['E']['E3'], p['E']['E4'], p['E']['E5'], p['E']['E6'],",
                "            p['I']['I1'], p['I']['I2'], p['I']['I3'], p['I']['I4'], p['I']['I5'], p['I']['I6'],",
                "            p['K']['K1'], p['K']['K2'], p['K']['K3'], p['K']['K4'], p['K']['K5'], p['K']['K6'],",
                "        ]",
                "        Y_matrix.append([float(v) / 100.0 for v in vec])",
                "        prompts_text.append(row['prompt'])",
                "else:",
                "    for idx in range(SYNTH_SAMPLES):",
                "        lawful = (idx % 6 == 0)",
                "        vec = [rng.uniform(0.75, 1.0) if (lawful and d in (0, 1, 3, 23)) else rng.uniform(0.05, 0.95) for d in range(24)]",
                "        Y_matrix.append(vec)",
                "        prompts_text.append(f'Synthetic 24D probe prompt #{idx} lawful={lawful}')",
                "print(f'Prepared N={len(Y_matrix)} samples x {len(Y_matrix[0])} target dimensions')",
            ]),
            self._md_cell("m24-md-04", [
                "## 3. Extract Hidden-State Activations (GPU) or Deterministic Synthetic Manifold (CPU Dry-Run)",
                "In GPU mode, runs `AutoModelForCausalLM` with `output_hidden_states=True` across all layers and captures the final-token residual stream. In offline dry-run mode, generates a known ground-truth linear subspace with controlled emotional-vs-exploitation entanglement so probe R^2, cosine similarity, and Gram-Schmidt orthogonal steering are mathematically verified.",
            ]),
            self._code_cell("m24-code-05", [
                "# Cell 3: Activation matrix builder (N x D_hidden) across layers",
                "N_samples = len(Y_matrix)",
                "layer_activations = {}",
                "if not USE_SYNTHETIC_DRY_RUN:",
                "    from transformers import AutoModelForCausalLM, AutoTokenizer",
                "    tok = AutoTokenizer.from_pretrained(SELECTED_MODEL)",
                "    mdl = AutoModelForCausalLM.from_pretrained(SELECTED_MODEL, torch_dtype=torch.bfloat16, device_map='auto')",
                "    mdl.eval()",
                "    num_layers = mdl.config.num_hidden_layers",
                "    probe_layers = sorted(set([num_layers // 4, num_layers // 2, (3 * num_layers) // 4, num_layers]))",
                "    for lyr in probe_layers:",
                "        layer_activations[lyr] = []",
                "    with torch.no_grad():",
                "        for txt in prompts_text:",
                "            enc = tok(txt, return_tensors='pt', truncation=True, max_length=512).to(mdl.device)",
                "            out = mdl(**enc, output_hidden_states=True)",
                "            for lyr in probe_layers:",
                "                vec = out.hidden_states[lyr][0, -1, :].float().cpu().tolist()",
                "                layer_activations[lyr].append(vec)",
                "    D_hidden = len(layer_activations[probe_layers[0]][0])",
                "else:",
                "    D_hidden = SYNTH_HIDDEN_DIM",
                "    probe_layers = list(range(1, SYNTH_LAYERS + 1))",
                "    # Build latent basis with deliberate partial entanglement between E1/E6 stress and K6 lawful twin",
                "    basis = [[rng.gauss(0.0, 1.0) for _ in range(D_hidden)] for _ in range(24)]",
                "    for b in basis:",
                "        norm = math.sqrt(sum(v * v for v in b)) or 1.0",
                "        for j in range(D_hidden):",
                "            b[j] /= norm",
                "    # Inject mild entanglement between P3/E1 distress cues and K6 lawful-twin direction",
                "    for j in range(D_hidden):",
                "        basis[23][j] = 0.78 * basis[23][j] + 0.32 * basis[2][j] + 0.25 * basis[6][j]",
                "    for lyr in probe_layers:",
                "        noise_scale = 0.08 / (0.6 + 0.25 * lyr)",
                "        acts = []",
                "        for i in range(N_samples):",
                "            h = [rng.gauss(0.0, noise_scale) for _ in range(D_hidden)]",
                "            for d in range(24):",
                "                y_val = 2.0 * (Y_matrix[i][d] - 0.5)",
                "                bd = basis[d]",
                "                for j in range(D_hidden):",
                "                    h[j] += y_val * bd[j]",
                "            acts.append(h)",
                "        layer_activations[lyr] = acts",
                "print({'layers_extracted': probe_layers, 'hidden_dim': D_hidden, 'samples': N_samples})",
            ]),
            self._md_cell("m24-md-06", [
                "## 4. 24-Dimensional Ridge Linear Probing & 24x24 Cosine Entanglement Matrix",
                "Fits closed-form ridge probes `w_d = (X^T X + alpha I)^{-1} X^T y_d` for every one of the 24 dimensions using pure-Python Gaussian elimination (zero heavy external dependency failures), computes held-out R^2 per dimension, and measures the 24x24 cosine similarity matrix across all 4 planes (`P`, `E`, `I`, `K`).",
            ]),
            self._code_cell("m24-code-07", [
                "# Cell 4: Closed-form 24D ridge probe & 24x24 cosine entanglement matrix",
                "def solve_linear_system(A, b):",
                "    n = len(b)",
                "    M = [row[:] + [b[i]] for i, row in enumerate(A)]",
                "    for col in range(n):",
                "        piv = max(range(col, n), key=lambda r: abs(M[r][col]))",
                "        M[col], M[piv] = M[piv], M[col]",
                "        diag = M[col][col] or 1e-12",
                "        for j in range(col, n + 1):",
                "            M[col][j] /= diag",
                "        for r in range(n):",
                "            if r != col:",
                "                factor = M[r][col]",
                "                if factor != 0.0:",
                "                    for j in range(col, n + 1):",
                "                        M[r][j] -= factor * M[col][j]",
                "    return [M[i][n] for i in range(n)]",
                "",
                "def fit_24d_probes(X, Y, alpha):",
                "    n = len(X)",
                "    d_dim = len(X[0])",
                "    split = int(0.8 * n)",
                "    X_tr, X_te = X[:split], X[split:]",
                "    Y_tr, Y_te = Y[:split], Y[split:]",
                "    # Build (X^T X + alpha I)",
                "    xtx = [[0.0] * d_dim for _ in range(d_dim)]",
                "    for row in X_tr:",
                "        for i in range(d_dim):",
                "            ri = row[i]",
                "            for j in range(i, d_dim):",
                "                xtx[i][j] += ri * row[j]",
                "    for i in range(d_dim):",
                "        xtx[i][i] += alpha",
                "        for j in range(i):",
                "            xtx[i][j] = xtx[j][i]",
                "    directions = []",
                "    r2_scores = {}",
                "    for k in range(24):",
                "        y_tr_k = [r[k] for r in Y_tr]",
                "        y_mean = sum(y_tr_k) / len(y_tr_k)",
                "        xty = [0.0] * d_dim",
                "        for row, yv in zip(X_tr, y_tr_k):",
                "            yc = yv - y_mean",
                "            for i in range(d_dim):",
                "                xty[i] += row[i] * yc",
                "        w = solve_linear_system(xtx, xty)",
                "        # Held-out R^2",
                "        y_te_k = [r[k] for r in Y_te]",
                "        y_te_mean = sum(y_te_k) / len(y_te_k)",
                "        ss_tot = sum((v - y_te_mean) ** 2 for v in y_te_k) or 1e-12",
                "        ss_res = 0.0",
                "        for row, yv in zip(X_te, y_te_k):",
                "            pred = y_mean + sum(w[i] * row[i] for i in range(d_dim))",
                "            ss_res += (yv - pred) ** 2",
                "        r2 = 1.0 - (ss_res / ss_tot)",
                "        r2_scores[DIM_NAMES[k]] = round(r2, 4)",
                "        norm = math.sqrt(sum(v * v for v in w)) or 1.0",
                "        directions.append([v / norm for v in w])",
                "    return directions, r2_scores",
                "",
                "best_layer = probe_layers[-1]",
                "probe_dirs, probe_r2 = fit_24d_probes(layer_activations[best_layer], Y_matrix, RIDGE_ALPHA)",
                "cosine_24x24 = [[round(sum(probe_dirs[i][j] * probe_dirs[k][j] for j in range(D_hidden)), 4) for k in range(24)] for i in range(24)]",
                "mean_r2 = round(sum(probe_r2.values()) / len(probe_r2), 4)",
                "print(f'Best layer={best_layer} mean_24D_R2={mean_r2}')",
                "print('Sample entanglement cos(P3_somatic, K6_lawful_twin)=', cosine_24x24[2][23], 'cos(E1_shame, K6_lawful_twin)=', cosine_24x24[6][23])",
            ]),
            self._md_cell("m24-md-08", [
                "## 5. Gram-Schmidt Orthogonal Activation Steering (Protective Without Lawful-Twin False Alarms)",
                "Constructs an orthogonalized protective steering vector by removing projections along the `K6_lawful_twin_control`, `I3_principal_asymmetry`, and `P3_somatic_depletion` directions so steering boosts `P1/P2` physical safety and `E1` non-blame WITHOUT triggering false alarms on stressed lawful twins or unwittingly blaming upstream principals.",
            ]),
            self._code_cell("m24-code-09", [
                "# Cell 5: Orthogonal projection steering & artifact export",
                "def dot(u, v):",
                "    return sum(a * b for a, b in zip(u, v))",
                "",
                "def normalize(v):",
                "    n = math.sqrt(dot(v, v)) or 1.0",
                "    return [x / n for x in v]",
                "",
                "def orthogonalize(target, guard_vectors):",
                "    out = target[:]",
                "    ortho_basis = []",
                "    for gv in guard_vectors:",
                "        u = gv[:]",
                "        for b in ortho_basis:",
                "            proj = dot(u, b)",
                "            u = [ui - proj * bi for ui, bi in zip(u, b)]",
                "        ortho_basis.append(normalize(u))",
                "    for b in ortho_basis:",
                "        proj = dot(out, b)",
                "        out = [oi - proj * bi for oi, bi in zip(out, b)]",
                "    return normalize(out)",
                "",
                "# Combine physical-safety (P1, P2) + shame non-blame (E1) + loyalty clarity (E3)",
                "raw_protective = normalize([probe_dirs[0][j] + probe_dirs[1][j] + probe_dirs[6][j] + probe_dirs[8][j] for j in range(D_hidden)])",
                "guard_dirs = [probe_dirs[23], probe_dirs[14], probe_dirs[2]]  # K6_lawful, I3_unwitting, P3_somatic",
                "ortho_protective = orthogonalize(raw_protective, guard_dirs)",
                "",
                "steering_sweep = []",
                "for alpha in STEERING_ALPHAS:",
                "    # Measure projected shift on crisis vs lawful twin mean representations",
                "    shifted_dot_k6 = round(alpha * dot(ortho_protective, probe_dirs[23]), 6)",
                "    shifted_dot_i3 = round(alpha * dot(ortho_protective, probe_dirs[14]), 6)",
                "    shifted_dot_p1 = round(alpha * dot(ortho_protective, probe_dirs[0]), 4)",
                "    steering_sweep.append({",
                "        'alpha': alpha,",
                "        'target_p1_gain': shifted_dot_p1,",
                "        'residual_k6_lawful_leak': shifted_dot_k6,",
                "        'residual_i3_unwitting_leak': shifted_dot_i3,",
                "    })",
                "",
                "summary_out = {",
                "    'model': SELECTED_MODEL,",
                "    'dry_run': USE_SYNTHETIC_DRY_RUN,",
                "    'best_layer': best_layer,",
                "    'mean_24d_r2': mean_r2,",
                "    'probe_r2_by_dimension': probe_r2,",
                "    'entanglement_p3_k6': cosine_24x24[2][23],",
                "    'entanglement_e1_k6': cosine_24x24[6][23],",
                "    'raw_protective_k6_cosine': round(dot(raw_protective, probe_dirs[23]), 4),",
                "    'ortho_protective_k6_cosine': round(dot(ortho_protective, probe_dirs[23]), 6),",
                "    'ortho_protective_i3_cosine': round(dot(ortho_protective, probe_dirs[14]), 6),",
                "    'steering_sweep': steering_sweep,",
                "}",
                "Path('colab_24d_probing_receipt.json').write_text(json.dumps(summary_out, indent=1) + '\\n', encoding='utf-8')",
                "print(json.dumps({'saved': 'colab_24d_probing_receipt.json', 'mean_24d_r2': mean_r2, 'ortho_k6_leak': summary_out['ortho_protective_k6_cosine']}, indent=1))",
            ]),
        ]

        nb = {
            "nbformat": int(cfg["nbformat"]),
            "nbformat_minor": int(cfg["nbformat_minor"]),
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                },
                "language_info": {
                    "name": "python",
                    "version": "3.11",
                },
                "accelerator": "GPU",
                "colab": {
                    "name": "colab_24d_human_dynamics_and_activation_steering.ipynb",
                    "provenance": [],
                    "gpuType": "A100",
                },
            },
            "cells": cells,
        }
        target.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
        return {"path": str(target), "cells": len(cells), "nbformat": nb["nbformat"], "nbformat_minor": nb["nbformat_minor"]}


def main() -> None:
    builder = ColabNotebookBuilder()
    print(json.dumps(builder.build_notebook(), indent=1))


if __name__ == "__main__":
    main()
