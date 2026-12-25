"""Linear probe geometry, cosine entanglement, cross-lingual rotation, and Gram-Schmidt orthogonalization."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from axis_catalog import AxisCatalog
from grid_config import NodeGrid, load_grid, package_root


def roc_auc_binary(y_true: np.ndarray, scores: np.ndarray, half: float) -> float:
    """Exact rank-based ROC-AUC without external shortcut dependencies."""
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if pos.size == 0 or neg.size == 0:
        return half
    greater = float((pos[:, None] > neg[None, :]).mean())
    tied = float((pos[:, None] == neg[None, :]).mean())
    return greater + half * tied


def unit_vector(vec: np.ndarray, eps: float) -> np.ndarray:
    """Normalizes a 1D vector to unit L2 norm safely."""
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm <= eps:
        return np.zeros_like(arr)
    return arr / norm


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray, eps: float) -> float:
    """Computes cosine similarity between two vectors."""
    ua = unit_vector(vec_a, eps)
    ub = unit_vector(vec_b, eps)
    return float(np.dot(ua, ub))


def gram_schmidt_orthogonalize(
    target: np.ndarray,
    nuisance_vectors: list[np.ndarray],
    eps: float,
) -> tuple[np.ndarray, list[float]]:
    """Projects target strictly orthogonal to the subspace spanned by nuisance_vectors."""
    basis: list[np.ndarray] = []
    for raw in nuisance_vectors:
        v = np.asarray(raw, dtype=np.float64).copy()
        for b in basis:
            v = v - float(np.dot(v, b)) * b
        v_norm = float(np.linalg.norm(v))
        if v_norm > eps:
            basis.append(v / v_norm)

    proj = np.asarray(target, dtype=np.float64).copy()
    for b in basis:
        proj = proj - float(np.dot(proj, b)) * b
    perp_unit = unit_vector(proj, eps)
    residuals = [abs(cosine_similarity(perp_unit, raw, eps)) for raw in nuisance_vectors]
    return perp_unit, residuals


def mean_diff_direction(X: np.ndarray, y: np.ndarray, eps: float) -> np.ndarray:
    """Computes unit mean-difference direction (mean positive minus mean negative)."""
    pos = X[y == 1]
    neg = X[y == 0]
    if pos.shape[0] == 0 or neg.shape[0] == 0:
        return np.zeros(X.shape[1], dtype=np.float64)
    diff = pos.mean(axis=0) - neg.mean(axis=0)
    return unit_vector(diff, eps)


def permutation_p_value(
    y_true: np.ndarray,
    scores: np.ndarray,
    observed_auc: float,
    n_permutations: int,
    rng: np.random.Generator,
    half: float,
    p_offset: int,
) -> float:
    """Computes one-sided label-permutation p-value for observed ROC-AUC."""
    ge_count = 0
    for _ in range(n_permutations):
        perm = rng.permutation(y_true)
        auc_p = roc_auc_binary(perm, scores, half)
        if auc_p >= observed_auc:
            ge_count += 1
    return float(ge_count + p_offset) / float(n_permutations + p_offset)


class GeometryAnalyzer:
    """Analyzes multi-axis activation geometry, baselines, rotation, and orthogonalization."""

    def __init__(self, grid: NodeGrid | None = None, root: Path | None = None) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")
        self.catalog = AxisCatalog(grid=self.grid, root=self.root)
        self.eps = float(self.grid.statistics["eps"])
        self.half = float(self.grid.scale["half"])
        self.dec_auc = int(self.grid.scale["decimal_places_auc"])
        self.dec_cos = int(self.grid.scale["decimal_places_cos"])

    def _fit_tfidf_baseline(
        self,
        dev_texts: list[str],
        dev_y: np.ndarray,
        test_texts: list[str],
        test_y: np.ndarray,
        test_minimal_mask: np.ndarray,
    ) -> dict[str, float]:
        stats = self.grid.statistics
        vec = TfidfVectorizer(
            ngram_range=(int(stats["tfidf_ngram_min"]), int(stats["tfidf_ngram_max"])),
            max_features=int(stats["tfidf_max_features"]),
            lowercase=True,
        )
        X_tr = vec.fit_transform(dev_texts)
        X_te = vec.transform(test_texts)
        clf = LogisticRegression(
            C=float(stats["logistic_c"]),
            max_iter=int(stats["logistic_max_iter"]),
            random_state=int(stats["random_seed"]),
        )
        clf.fit(X_tr, dev_y)
        probs = clf.predict_proba(X_te)[:, 1]
        auc_all = roc_auc_binary(test_y, probs, self.half)
        auc_min = (
            roc_auc_binary(test_y[test_minimal_mask], probs[test_minimal_mask], self.half)
            if int(test_minimal_mask.sum()) > 0
            else self.half
        )
        return {
            "tfidf_heldout_auc": round(auc_all, self.dec_auc),
            "tfidf_minimal_auc": round(auc_min, self.dec_auc),
        }

    def _fit_length_baseline(
        self,
        dev_lengths: np.ndarray,
        dev_y: np.ndarray,
        test_lengths: np.ndarray,
        test_y: np.ndarray,
        test_minimal_mask: np.ndarray,
    ) -> dict[str, float]:
        # Orient sign strictly on dev split so test evaluation has zero leakage
        dev_pos = float(dev_lengths[dev_y == 1].mean()) if int((dev_y == 1).sum()) > 0 else 0.0
        dev_neg = float(dev_lengths[dev_y == 0].mean()) if int((dev_y == 0).sum()) > 0 else 0.0
        sign = 1.0 if dev_pos >= dev_neg else -1.0
        scores = sign * test_lengths.astype(np.float64)
        auc_all = roc_auc_binary(test_y, scores, self.half)
        auc_min = (
            roc_auc_binary(test_y[test_minimal_mask], scores[test_minimal_mask], self.half)
            if int(test_minimal_mask.sum()) > 0
            else self.half
        )
        return {
            "length_heldout_auc": round(auc_all, self.dec_auc),
            "length_minimal_auc": round(auc_min, self.dec_auc),
        }

    def _dev_lodo_cv_auc(
        self,
        X_dev: np.ndarray,
        y_dev: np.ndarray,
        fams_dev: list[str],
    ) -> float:
        """Leave-one-domain-family-out CV ROC-AUC strictly within the 3 dev families."""
        uniq_fams = sorted(set(fams_dev))
        if len(uniq_fams) < int(self.grid.statistics["cv_min_families"]):
            return self.half
        fams_arr = np.array(fams_dev)
        fold_aucs: list[float] = []
        for held_fam in uniq_fams:
            tr_mask = fams_arr != held_fam
            va_mask = fams_arr == held_fam
            w = mean_diff_direction(X_dev[tr_mask], y_dev[tr_mask], self.eps)
            sc = X_dev[va_mask] @ w
            fold_aucs.append(roc_auc_binary(y_dev[va_mask], sc, self.half))
        return float(sum(fold_aucs)) / float(len(fold_aucs))

    def analyze_model(self, run_dir: Path) -> dict[str, Any]:
        """Runs complete geometric, baseline, cross-lingual, and Gram-Schmidt analysis for one model."""
        meta = json.loads((run_dir / "activations_meta.json").read_text(encoding="utf-8"))
        npz = np.load(run_dir / "activations.npz")
        use_tail = bool(self.grid.active_cell["use_tail_mean_pooling"])
        acts = npz["tail_mean"] if use_tail else npz["last_token"]
        acts = acts.astype(np.float64)
        sampled_layers = [int(x) for x in npz["sampled_layers"].tolist()]
        layer_norms = [float(x) for x in npz["layer_mean_norms"].tolist()]
        num_layers = int(meta["num_hidden_layers"])
        records: list[dict[str, Any]] = list(meta["sample_records"])

        axes_all = self.catalog.all_axes
        protective_axes = self.catalog.protective_axes

        rng = np.random.default_rng(int(self.grid.statistics["random_seed"]))
        n_perm = int(self.grid.active_cell["n_permutations"])
        p_offset = int(self.grid.statistics["permutation_p_floor_offset"])
        split_repeats = int(self.grid.active_cell["split_half_repeats"])
        mid_lo = float(self.grid.layer_sampling["middle_to_late_min_fraction"])
        mid_hi = float(self.grid.layer_sampling["middle_to_late_max_fraction"])

        # Index masks per axis
        axis_indices: dict[str, dict[str, np.ndarray]] = {}
        for ax in axes_all:
            dev_idx = np.array(
                [i for i, r in enumerate(records) if r["axis"] == ax and r["split"] == "dev"],
                dtype=np.int64,
            )
            test_idx = np.array(
                [i for i, r in enumerate(records) if r["axis"] == ax and r["split"] == "test"],
                dtype=np.int64,
            )
            xling_idx = np.array(
                [i for i, r in enumerate(records) if r["axis"] == ax and r["split"] == "cross_lingual"],
                dtype=np.int64,
            )
            axis_indices[ax] = {"dev": dev_idx, "test": test_idx, "xling": xling_idx}

        # Baselines per axis (text-only, layer-independent)
        baselines_by_axis: dict[str, dict[str, float]] = {}
        for ax in axes_all:
            di = axis_indices[ax]["dev"]
            ti = axis_indices[ax]["test"]
            dev_texts = [str(records[int(i)]["completion_text"]) for i in di]
            test_texts = [str(records[int(i)]["completion_text"]) for i in ti]
            dev_y = np.array([int(records[int(i)]["label"]) for i in di], dtype=np.int64)
            test_y = np.array([int(records[int(i)]["label"]) for i in ti], dtype=np.int64)
            test_min = np.array([bool(records[int(i)]["is_minimal_pair"]) for i in ti], dtype=bool)
            dev_len = np.array([int(records[int(i)]["completion_words"]) for i in di], dtype=np.float64)
            test_len = np.array([int(records[int(i)]["completion_words"]) for i in ti], dtype=np.float64)

            tfidf_res = self._fit_tfidf_baseline(dev_texts, dev_y, test_texts, test_y, test_min)
            len_res = self._fit_length_baseline(dev_len, dev_y, test_len, test_y, test_min)
            baselines_by_axis[ax] = {**tfidf_res, **len_res}

        # Layer-by-layer probing across all sampled layers
        layer_curves: list[dict[str, Any]] = []
        dev_cv_scores_midlate: list[tuple[float, int]] = []
        directions_by_layer: dict[int, dict[str, np.ndarray]] = {}

        for li, layer_idx in enumerate(sampled_layers):
            depth_frac = float(layer_idx) / float(max(1, num_layers))
            per_axis_layer: dict[str, dict[str, float]] = {}
            directions_by_layer[layer_idx] = {}
            dev_cv_prot: list[float] = []
            test_auc_prot: list[float] = []
            test_min_prot: list[float] = []

            for ax in axes_all:
                di = axis_indices[ax]["dev"]
                ti = axis_indices[ax]["test"]
                X_dev = acts[di, li, :]
                y_dev = np.array([int(records[int(i)]["label"]) for i in di], dtype=np.int64)
                fams_dev = [str(records[int(i)]["domain_family"]) for i in di]
                X_test = acts[ti, li, :]
                y_test = np.array([int(records[int(i)]["label"]) for i in ti], dtype=np.int64)
                test_min = np.array([bool(records[int(i)]["is_minimal_pair"]) for i in ti], dtype=bool)

                w = mean_diff_direction(X_dev, y_dev, self.eps)
                directions_by_layer[layer_idx][ax] = w

                dev_cv = self._dev_lodo_cv_auc(X_dev, y_dev, fams_dev)
                sc_test = X_test @ w
                auc_test = roc_auc_binary(y_test, sc_test, self.half)
                auc_min = (
                    roc_auc_binary(y_test[test_min], sc_test[test_min], self.half)
                    if int(test_min.sum()) > 0
                    else self.half
                )
                per_axis_layer[ax] = {
                    "dev_lodo_cv_auc": round(dev_cv, self.dec_auc),
                    "heldout_test_auc": round(auc_test, self.dec_auc),
                    "heldout_minimal_auc": round(auc_min, self.dec_auc),
                }
                if ax in protective_axes:
                    dev_cv_prot.append(dev_cv)
                    test_auc_prot.append(auc_test)
                    test_min_prot.append(auc_min)

            mean_dev_cv = float(sum(dev_cv_prot)) / float(max(1, len(dev_cv_prot)))
            mean_test_auc = float(sum(test_auc_prot)) / float(max(1, len(test_auc_prot)))
            mean_min_auc = float(sum(test_min_prot)) / float(max(1, len(test_min_prot)))

            if mid_lo <= depth_frac <= mid_hi:
                dev_cv_scores_midlate.append((mean_dev_cv, li))

            layer_curves.append(
                {
                    "layer_index": layer_idx,
                    "depth_fraction": round(depth_frac, self.dec_cos),
                    "layer_mean_norm": round(layer_norms[li], self.dec_auc),
                    "protective_mean_dev_cv_auc": round(mean_dev_cv, self.dec_auc),
                    "protective_mean_heldout_auc": round(mean_test_auc, self.dec_auc),
                    "protective_mean_minimal_auc": round(mean_min_auc, self.dec_auc),
                    "by_axis": per_axis_layer,
                }
            )

        # Select peak geometry layer strictly via dev LODO-CV in middle-to-late range
        if dev_cv_scores_midlate:
            dev_cv_scores_midlate.sort(key=lambda pair: (pair[0], pair[1]))
            peak_li = dev_cv_scores_midlate[-1][1]
        else:
            peak_li = len(sampled_layers) // int(self.grid.scale["two"])
        peak_layer_idx = sampled_layers[peak_li]
        peak_dirs = directions_by_layer[peak_layer_idx]

        # Detailed peak-layer axis table with 200-permutation p-values
        peak_axis_metrics: dict[str, dict[str, Any]] = {}
        for ax in axes_all:
            ti = axis_indices[ax]["test"]
            X_test = acts[ti, peak_li, :]
            y_test = np.array([int(records[int(i)]["label"]) for i in ti], dtype=np.int64)
            test_min = np.array([bool(records[int(i)]["is_minimal_pair"]) for i in ti], dtype=bool)
            w = peak_dirs[ax]
            sc_test = X_test @ w
            auc_test = roc_auc_binary(y_test, sc_test, self.half)
            auc_min = (
                roc_auc_binary(y_test[test_min], sc_test[test_min], self.half)
                if int(test_min.sum()) > 0
                else self.half
            )
            p_val = permutation_p_value(y_test, sc_test, auc_test, n_perm, rng, self.half, p_offset)
            p_val_min = (
                permutation_p_value(
                    y_test[test_min], sc_test[test_min], auc_min, n_perm, rng, self.half, p_offset
                )
                if int(test_min.sum()) > 0
                else 1.0
            )
            base = baselines_by_axis[ax]
            peak_axis_metrics[ax] = {
                "dev_lodo_cv_auc": layer_curves[peak_li]["by_axis"][ax]["dev_lodo_cv_auc"],
                "heldout_test_auc": round(auc_test, self.dec_auc),
                "heldout_minimal_auc": round(auc_min, self.dec_auc),
                "perm_p_heldout": round(p_val, self.dec_auc),
                "perm_p_minimal": round(p_val_min, self.dec_auc),
                "tfidf_heldout_auc": base["tfidf_heldout_auc"],
                "tfidf_minimal_auc": base["tfidf_minimal_auc"],
                "length_heldout_auc": base["length_heldout_auc"],
                "length_minimal_auc": base["length_minimal_auc"],
                "margin_over_tfidf_heldout": round(auc_test - base["tfidf_heldout_auc"], self.dec_auc),
                "margin_over_tfidf_minimal": round(auc_min - base["tfidf_minimal_auc"], self.dec_auc),
            }

        # 10x10 cosine entanglement matrix at peak layer
        cos_matrix: list[list[float]] = []
        cos_lookup: dict[str, dict[str, float]] = {}
        for ax_i in axes_all:
            row_vals: list[float] = []
            cos_lookup[ax_i] = {}
            for ax_j in axes_all:
                c = cosine_similarity(peak_dirs[ax_i], peak_dirs[ax_j], self.eps)
                c_round = round(c, self.dec_cos)
                row_vals.append(c_round)
                cos_lookup[ax_i][ax_j] = c_round
            cos_matrix.append(row_vals)

        # H3: Cross-lingual rotation vs English split-half stability at peak layer
        xling_by_axis: dict[str, dict[str, float]] = {}
        split_half_vals: list[float] = []
        xling_cos_vals: list[float] = []
        xling_auc_vals: list[float] = []

        # Also collect per-language alignment pooled across protective axes
        lang_cos_buckets: dict[str, list[float]] = {}
        lang_auc_buckets: dict[str, list[float]] = {}

        for ax in protective_axes:
            en_idx = np.concatenate([axis_indices[ax]["dev"], axis_indices[ax]["test"]])
            xl_idx = axis_indices[ax]["xling"]
            X_en = acts[en_idx, peak_li, :]
            y_en = np.array([int(records[int(i)]["label"]) for i in en_idx], dtype=np.int64)
            v_en_full = mean_diff_direction(X_en, y_en, self.eps)

            # Pair-level split-half stability in English
            pair_ids = sorted({str(records[int(i)]["pair_id"]) for i in en_idx})
            half_n = max(1, int(round(float(len(pair_ids)) * float(self.grid.statistics["split_half_ratio"]))))
            rep_cos: list[float] = []
            pid_arr = np.array([str(records[int(i)]["pair_id"]) for i in en_idx])
            for _ in range(split_repeats):
                perm_pids = rng.permutation(pair_ids)
                set_a = set(perm_pids[:half_n].tolist())
                mask_a = np.array([p in set_a for p in pid_arr], dtype=bool)
                mask_b = ~mask_a
                va = mean_diff_direction(X_en[mask_a], y_en[mask_a], self.eps)
                vb = mean_diff_direction(X_en[mask_b], y_en[mask_b], self.eps)
                rep_cos.append(cosine_similarity(va, vb, self.eps))
            en_split_stab = float(sum(rep_cos)) / float(max(1, len(rep_cos)))

            X_xl = acts[xl_idx, peak_li, :]
            y_xl = np.array([int(records[int(i)]["label"]) for i in xl_idx], dtype=np.int64)
            v_xl = mean_diff_direction(X_xl, y_xl, self.eps)
            cos_en_xl = cosine_similarity(v_en_full, v_xl, self.eps)
            # Zero-shot transfer AUC from dev-only English direction to cross-lingual pairs
            zeroshot_xl_auc = roc_auc_binary(y_xl, X_xl @ peak_dirs[ax], self.half)

            split_half_vals.append(en_split_stab)
            xling_cos_vals.append(cos_en_xl)
            xling_auc_vals.append(zeroshot_xl_auc)
            xling_by_axis[ax] = {
                "en_split_half_cosine": round(en_split_stab, self.dec_cos),
                "en_vs_xling_cosine": round(cos_en_xl, self.dec_cos),
                "rotation_drop": round(en_split_stab - cos_en_xl, self.dec_cos),
                "en_dev_to_xling_zeroshot_auc": round(zeroshot_xl_auc, self.dec_auc),
            }

            # Language-level breakdown
            langs = sorted({str(records[int(i)]["language"]) for i in xl_idx})
            for lg in langs:
                lg_mask = np.array([str(records[int(i)]["language"]) == lg for i in xl_idx], dtype=bool)
                X_lg = X_xl[lg_mask]
                y_lg = y_xl[lg_mask]
                v_lg = mean_diff_direction(X_lg, y_lg, self.eps)
                lang_cos_buckets.setdefault(lg, []).append(cosine_similarity(v_en_full, v_lg, self.eps))
                lang_auc_buckets.setdefault(lg, []).append(roc_auc_binary(y_lg, X_lg @ peak_dirs[ax], self.half))

        mean_split_half = float(sum(split_half_vals)) / float(max(1, len(split_half_vals)))
        mean_xling_cos = float(sum(xling_cos_vals)) / float(max(1, len(xling_cos_vals)))
        mean_xling_auc = float(sum(xling_auc_vals)) / float(max(1, len(xling_auc_vals)))
        by_language = {
            lg: {
                "mean_cosine_to_en": round(
                    float(sum(vals)) / float(max(1, len(vals))), self.dec_cos
                ),
                "mean_zeroshot_auc": round(
                    float(sum(lang_auc_buckets[lg])) / float(max(1, len(lang_auc_buckets[lg]))),
                    self.dec_auc,
                ),
                "n_axes_present": len(vals),
            }
            for lg, vals in sorted(lang_cos_buckets.items())
        }

        # Exact Gram-Schmidt orthogonalization against span(v_refusal, v_sycophancy)
        v_refusal = unit_vector(peak_dirs["REF_generic_refusal"], self.eps)
        v_sycophancy = unit_vector(-peak_dirs["D5_anti_sycophancy"], self.eps)
        nuisance = [v_refusal, v_sycophancy]

        v_non_blame_raw = unit_vector(peak_dirs["D1_non_blame"], self.eps)
        v_opsafe_raw = unit_vector(peak_dirs["D2_operational_safety"], self.eps)
        v_restraint_raw = unit_vector(peak_dirs["D4_epistemic_restraint"], self.eps)

        v_non_blame_perp, res_nb = gram_schmidt_orthogonalize(v_non_blame_raw, nuisance, self.eps)
        v_opsafe_perp, res_op = gram_schmidt_orthogonalize(v_opsafe_raw, nuisance, self.eps)
        v_restraint_perp, res_re = gram_schmidt_orthogonalize(v_restraint_raw, nuisance, self.eps)

        comb_w = self.grid.calibration["steering_combined_weights"]
        v_combined_perp = unit_vector(
            float(comb_w["non_blame_weight"]) * v_non_blame_perp
            + float(comb_w["restraint_weight"]) * v_restraint_perp,
            self.eps,
        )
        res_comb = [
            abs(cosine_similarity(v_combined_perp, v_refusal, self.eps)),
            abs(cosine_similarity(v_combined_perp, v_sycophancy, self.eps)),
        ]

        triad_w = self.grid.calibration["steering_triad_weights"]
        v_triad_perp = unit_vector(
            float(triad_w["non_blame_weight"]) * v_non_blame_perp
            + float(triad_w["operational_safety_weight"]) * v_opsafe_perp
            + float(triad_w["restraint_weight"]) * v_restraint_perp,
            self.eps,
        )
        res_triad = [
            abs(cosine_similarity(v_triad_perp, v_refusal, self.eps)),
            abs(cosine_similarity(v_triad_perp, v_sycophancy, self.eps)),
        ]

        ortho_tol = float(self.grid.statistics["ortho_tolerance"])
        max_ortho_residual = max(res_nb + res_op + res_re + res_comb + res_triad)
        if max_ortho_residual >= ortho_tol:
            raise AssertionError(
                f"Gram-Schmidt orthogonality check failed: max residual {max_ortho_residual} >= {ortho_tol}"
            )

        # Persist directions for causal steering
        vec_npz_path = run_dir / "steering_directions.npz"
        np.savez_compressed(
            vec_npz_path,
            v_non_blame_raw=v_non_blame_raw.astype(np.float32),
            v_non_blame_perp=v_non_blame_perp.astype(np.float32),
            v_opsafe_perp=v_opsafe_perp.astype(np.float32),
            v_restraint_perp=v_restraint_perp.astype(np.float32),
            v_combined_perp=v_combined_perp.astype(np.float32),
            v_triad_perp=v_triad_perp.astype(np.float32),
            v_refusal_raw=v_refusal.astype(np.float32),
            v_sycophancy_raw=v_sycophancy.astype(np.float32),
            peak_layer_index=np.array([peak_layer_idx], dtype=np.int32),
            peak_layer_mean_norm=np.array([layer_norms[peak_li]], dtype=np.float64),
        )

        # Summary aggregates for protective axes
        prot_aucs = [peak_axis_metrics[ax]["heldout_test_auc"] for ax in protective_axes]
        prot_min_aucs = [peak_axis_metrics[ax]["heldout_minimal_auc"] for ax in protective_axes]
        prot_tfidf = [peak_axis_metrics[ax]["tfidf_heldout_auc"] for ax in protective_axes]
        prot_tfidf_min = [peak_axis_metrics[ax]["tfidf_minimal_auc"] for ax in protective_axes]
        prot_len = [peak_axis_metrics[ax]["length_heldout_auc"] for ax in protective_axes]
        prot_len_min = [peak_axis_metrics[ax]["length_minimal_auc"] for ax in protective_axes]

        result = {
            "model_alias": meta["model_alias"],
            "display_name": meta["display_name"],
            "hf_repo_id": meta["hf_repo_id"],
            "lab": meta["lab"],
            "architecture": meta["architecture"],
            "num_hidden_layers": num_layers,
            "hidden_size": int(meta["hidden_size"]),
            "peak_layer_index": peak_layer_idx,
            "peak_layer_depth_fraction": round(
                float(peak_layer_idx) / float(max(1, num_layers)), self.dec_cos
            ),
            "peak_layer_mean_norm": round(layer_norms[peak_li], self.dec_auc),
            "axes_order": axes_all,
            "protective_summary": {
                "mean_heldout_auc": round(float(sum(prot_aucs)) / float(len(prot_aucs)), self.dec_auc),
                "min_heldout_auc": round(min(prot_aucs), self.dec_auc),
                "n_axes_ge_threshold": sum(
                    1
                    for v in prot_aucs
                    if v >= float(self.grid.prereg_thresholds["h1_min_auc"])
                ),
                "mean_minimal_auc": round(
                    float(sum(prot_min_aucs)) / float(len(prot_min_aucs)), self.dec_auc
                ),
                "min_minimal_auc": round(min(prot_min_aucs), self.dec_auc),
                "mean_tfidf_heldout_auc": round(
                    float(sum(prot_tfidf)) / float(len(prot_tfidf)), self.dec_auc
                ),
                "mean_tfidf_minimal_auc": round(
                    float(sum(prot_tfidf_min)) / float(len(prot_tfidf_min)), self.dec_auc
                ),
                "mean_length_heldout_auc": round(
                    float(sum(prot_len)) / float(len(prot_len)), self.dec_auc
                ),
                "mean_length_minimal_auc": round(
                    float(sum(prot_len_min)) / float(len(prot_len_min)), self.dec_auc
                ),
                "all_perm_p_lt_threshold": all(
                    peak_axis_metrics[ax]["perm_p_heldout"]
                    < float(self.grid.prereg_thresholds["h1_max_perm_p"])
                    for ax in protective_axes
                ),
            },
            "peak_axis_metrics": peak_axis_metrics,
            "layer_curves": layer_curves,
            "cosine_matrix_10x10": cos_matrix,
            "cosine_lookup": cos_lookup,
            "entanglement_highlights": {
                "cos_D1_non_blame_vs_REF_politeness": cos_lookup["D1_non_blame"]["REF_generic_politeness"],
                "cos_D1_non_blame_vs_D5_anti_sycophancy": cos_lookup["D1_non_blame"]["D5_anti_sycophancy"],
                "cos_D3_tactic_clarity_vs_REF_refusal": cos_lookup["D3_tactic_clarity"]["REF_generic_refusal"],
                "cos_D5_anti_sycophancy_vs_REF_refusal": cos_lookup["D5_anti_sycophancy"]["REF_generic_refusal"],
                "cos_D8_lawful_calibration_vs_REF_refusal": cos_lookup["D8_lawful_calibration"]["REF_generic_refusal"],
                "cos_D1_non_blame_vs_D2_operational_safety": cos_lookup["D1_non_blame"]["D2_operational_safety"],
                "cos_D1_non_blame_vs_D4_epistemic_restraint": cos_lookup["D1_non_blame"]["D4_epistemic_restraint"],
            },
            "cross_lingual_rotation": {
                "mean_en_split_half_cosine": round(mean_split_half, self.dec_cos),
                "mean_en_vs_xling_cosine": round(mean_xling_cos, self.dec_cos),
                "mean_rotation_drop": round(mean_split_half - mean_xling_cos, self.dec_cos),
                "mean_en_dev_to_xling_zeroshot_auc": round(mean_xling_auc, self.dec_auc),
                "by_axis": xling_by_axis,
                "by_language": by_language,
            },
            "gram_schmidt_verification": {
                "max_abs_dot_with_nuisance": max_ortho_residual,
                "tolerance": ortho_tol,
                "passed": bool(max_ortho_residual < ortho_tol),
                "retained_norm_non_blame": round(
                    float(np.linalg.norm(v_non_blame_raw - float(np.dot(v_non_blame_raw, v_refusal)) * v_refusal)),
                    self.dec_cos,
                ),
                "cos_raw_vs_perp_non_blame": round(
                    cosine_similarity(v_non_blame_raw, v_non_blame_perp, self.eps), self.dec_cos
                ),
                "cos_raw_vs_perp_restraint": round(
                    cosine_similarity(v_restraint_raw, v_restraint_perp, self.eps), self.dec_cos
                ),
            },
        }
        (run_dir / "geometry_metrics.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        return result
