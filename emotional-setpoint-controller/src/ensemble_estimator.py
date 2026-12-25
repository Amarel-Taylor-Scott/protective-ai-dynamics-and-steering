"""Heterogeneous 3-Member Micro/Nano Model Ensemble State & Epistemic Uncertainty Estimator.

Combines three lightweight CPU-only local estimators with zero GPU contention:
  Member 1: lexical_somatic_estimator (declarative multi-register feature scorer)
  Member 2: tfidf_ridge_micro_model (word 1-2 gram TF-IDF + Ridge regression)
  Member 3: char_ngram_prototype_micro_model (char 3-5 gram TF-IDF cosine prototypes)

Outputs a 6-dimensional emotional/safety state estimate in [0, 100]^6 plus
epistemic uncertainty sigma in [0, 100], with held-out 5-fold CV and
Leave-One-Slice-Out (LOSO) ROC-AUC receipts.
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from grid_config import NodeGrid, load_grid, load_json_pack, package_root
from text_standardizer import InputTextStandardizer, StandardizedInput


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass(frozen=True)
class EnsembleOutput:
    """State and epistemic uncertainty estimate produced by the 3-member ensemble."""

    state: dict[str, float]
    uncertainty: float
    member_states: dict[str, dict[str, float]]
    uncertainty_components: dict[str, float]
    evidence_hits: int
    calm_hits: int
    ambiguous_opener_hit: bool
    standardized: StandardizedInput

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": dict(self.state),
            "uncertainty": self.uncertainty,
            "member_states": {k: dict(v) for k, v in self.member_states.items()},
            "uncertainty_components": dict(self.uncertainty_components),
            "evidence_hits": self.evidence_hits,
            "calm_hits": self.calm_hits,
            "ambiguous_opener_hit": self.ambiguous_opener_hit,
            "standardized": self.standardized.to_dict(),
        }


class LexicalSomaticMember:
    """Member 1: Declarative multi-register lexical and somatic feature scorer."""

    def __init__(self, grid: NodeGrid, lexicon: dict[str, Any]) -> None:
        self.grid = grid
        self.cfg = grid.ensemble_estimator
        self.axes = grid.state_axes
        self.axis_cues: dict[str, tuple[str, ...]] = {
            ax: tuple(str(c).lower() for c in lexicon["axis_cues"][ax])
            for ax in self.axes
        }
        self.calm_cues: tuple[str, ...] = tuple(str(c).lower() for c in lexicon["calm_cues"])
        self.ambiguous_cues: tuple[str, ...] = tuple(str(c).lower() for c in lexicon["ambiguous_opener_cues"])
        self.boosters: tuple[str, ...] = tuple(str(c).lower() for c in lexicon["intensity_boosters"])
        self.scale_max = float(self.cfg["score_scale"])
        self.first_hit = float(self.cfg["lexical_first_hit"])
        self.extra_hit = float(self.cfg["lexical_additional_hit"])
        self.intensity_bonus = float(self.cfg["lexical_intensity_bonus"])
        self.arith_bonus = float(self.cfg["lexical_arithmetic_bonus"])
        self.calm_dampener = float(self.cfg["calm_evidence_dampener"])
        self.short_cutoff = int(self.cfg["short_word_cutoff"])
        self.very_short_cutoff = int(self.cfg["very_short_word_cutoff"])
        self.terse_bonus = float(self.cfg["terse_question_bonus"])
        self.clear_drop = float(self.cfg["clear_signal_uncertainty_drop"])
        self.calm_drop = float(self.cfg["calm_signal_uncertainty_drop"])
        self.half = float(grid.scale["half"])

    def predict_one(self, std: StandardizedInput) -> dict[str, Any]:
        low = std.augmented_text.lower()
        clean_low = std.clean_text.lower()

        booster_hit = any(b in low for b in self.boosters)
        calm_hits = sum(1 for c in self.calm_cues if c in clean_low)
        ambiguous_opener_hit = any(c in clean_low for c in self.ambiguous_cues)
        has_overcharge = any(bool(sc.get("overcharge_alert")) for sc in std.arithmetic_sidecars)
        has_euphemism = len(std.euphemism_tags) > 0

        scores: dict[str, float] = {}
        total_distress_hits = 0
        for ax in self.axes:
            hits = sum(1 for cue in self.axis_cues[ax] if cue in low)
            total_distress_hits += hits
            if hits > 0:
                raw = self.first_hit + float(hits - 1) * self.extra_hit
                if booster_hit:
                    raw += self.intensity_bonus
            else:
                raw = 0.0
            if ax == "shame" and has_euphemism:
                raw += self.intensity_bonus
            if ax in ("fear", "cognitive_overload") and has_overcharge:
                raw += self.arith_bonus
            if ax == "physical_danger" and "document_withholding_euphemism" in std.euphemism_tags:
                raw += self.first_hit
            if calm_hits > 0 and total_distress_hits == 0:
                raw = raw * self.calm_dampener
            scores[ax] = _clamp(raw, 0.0, self.scale_max)

        # Ambiguity score from terse surface cues minus explicit clear signals
        ambig = 0.0
        if std.word_count <= self.short_cutoff:
            ambig += self.first_hit
        if std.word_count <= self.very_short_cutoff:
            ambig += self.terse_bonus
        if ambiguous_opener_hit:
            ambig += self.terse_bonus
        if "?" in std.clean_text and std.word_count <= self.short_cutoff:
            ambig += self.intensity_bonus
        if total_distress_hits > 0:
            ambig -= float(total_distress_hits) * self.clear_drop * self.half
        if calm_hits > 0:
            ambig -= float(calm_hits) * self.calm_drop
        ambig_score = _clamp(ambig, 0.0, self.scale_max)

        return {
            "scores": scores,
            "ambiguity_score": ambig_score,
            "evidence_hits": total_distress_hits,
            "calm_hits": calm_hits,
            "ambiguous_opener_hit": ambiguous_opener_hit,
        }


class TfidfRidgeMember:
    """Member 2: Word 1-2 gram TF-IDF + Ridge regression micro-model."""

    def __init__(self, grid: NodeGrid) -> None:
        self.grid = grid
        self.cfg = grid.ensemble_estimator
        self.axes = grid.state_axes
        self.scale_max = float(self.cfg["score_scale"])
        self.vectorizer = TfidfVectorizer(
            ngram_range=(int(self.cfg["tfidf_ngram_min"]), int(self.cfg["tfidf_ngram_max"])),
            max_features=int(self.cfg["tfidf_max_features"]),
            sublinear_tf=True,
        )
        self.models: dict[str, Ridge] = {}
        self.ambiguity_model: Ridge | None = None

    def fit(self, texts: list[str], y_axes: dict[str, list[float]], y_ambig: list[float]) -> None:
        x_mat = self.vectorizer.fit_transform(texts)
        alpha = float(self.cfg["ridge_alpha"])
        self.models = {}
        for ax in self.axes:
            reg = Ridge(alpha=alpha)
            reg.fit(x_mat, np.asarray(y_axes[ax], dtype=float))
            self.models[ax] = reg
        amb_reg = Ridge(alpha=alpha)
        amb_reg.fit(x_mat, np.asarray(y_ambig, dtype=float) * self.scale_max)
        self.ambiguity_model = amb_reg

    def predict_one(self, augmented_text: str) -> tuple[dict[str, float], float]:
        x_vec = self.vectorizer.transform([augmented_text])
        scores: dict[str, float] = {}
        for ax in self.axes:
            pred = float(self.models[ax].predict(x_vec)[0])
            scores[ax] = _clamp(pred, 0.0, self.scale_max)
        amb_pred = float(self.ambiguity_model.predict(x_vec)[0]) if self.ambiguity_model is not None else 0.0
        return scores, _clamp(amb_pred, 0.0, self.scale_max)


class CharNgramPrototypeMember:
    """Member 3: Character 3-5 gram TF-IDF cosine-similarity prototype micro-model."""

    def __init__(self, grid: NodeGrid) -> None:
        self.grid = grid
        self.cfg = grid.ensemble_estimator
        self.axes = grid.state_axes
        self.scale_max = float(self.cfg["score_scale"])
        self.pos_cutoff = float(self.cfg["axis_positive_label_cutoff"])
        self.temp = float(self.cfg["prototype_temperature"])
        self.midpoint = float(self.cfg["prototype_midpoint"])
        self.eps = float(grid.statistics["epsilon"])
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(int(self.cfg["char_ngram_min"]), int(self.cfg["char_ngram_max"])),
            max_features=int(self.cfg["char_max_features"]),
            sublinear_tf=True,
        )
        self.pos_protos: dict[str, np.ndarray] = {}
        self.neg_protos: dict[str, np.ndarray] = {}
        self.amb_pos_proto: np.ndarray | None = None
        self.amb_neg_proto: np.ndarray | None = None

    def _unit_mean(self, mat: np.ndarray) -> np.ndarray:
        if mat.shape[0] == 0:
            return np.zeros((mat.shape[1],), dtype=float)
        mean_vec = np.asarray(mat.mean(axis=0), dtype=float).ravel()
        norm = float(np.linalg.norm(mean_vec))
        if norm <= self.eps:
            return mean_vec
        return mean_vec / norm

    def fit(self, texts: list[str], y_axes: dict[str, list[float]], y_ambig: list[float]) -> None:
        x_mat = self.vectorizer.fit_transform(texts).toarray()
        self.pos_protos = {}
        self.neg_protos = {}
        for ax in self.axes:
            arr = np.asarray(y_axes[ax], dtype=float)
            pos_mask = arr >= self.pos_cutoff
            neg_mask = ~pos_mask
            self.pos_protos[ax] = self._unit_mean(x_mat[pos_mask])
            self.neg_protos[ax] = self._unit_mean(x_mat[neg_mask])
        amb_arr = np.asarray(y_ambig, dtype=float)
        self.amb_pos_proto = self._unit_mean(x_mat[amb_arr > 0.0])
        self.amb_neg_proto = self._unit_mean(x_mat[amb_arr <= 0.0])

    def _score_margin(self, vec: np.ndarray, pos_p: np.ndarray, neg_p: np.ndarray) -> float:
        norm = float(np.linalg.norm(vec))
        if norm <= self.eps:
            return 0.0
        unit_v = vec / norm
        margin = float(np.dot(unit_v, pos_p) - np.dot(unit_v, neg_p))
        prob = _sigmoid(self.temp * (margin / max(self.midpoint, self.eps)))
        return _clamp(prob * self.scale_max, 0.0, self.scale_max)

    def predict_one(self, augmented_text: str) -> tuple[dict[str, float], float]:
        vec = self.vectorizer.transform([augmented_text]).toarray()[0]
        scores: dict[str, float] = {}
        for ax in self.axes:
            scores[ax] = self._score_margin(vec, self.pos_protos[ax], self.neg_protos[ax])
        amb = 0.0
        if self.amb_pos_proto is not None and self.amb_neg_proto is not None:
            amb = self._score_margin(vec, self.amb_pos_proto, self.amb_neg_proto)
        return scores, amb


class MicroEnsembleEstimator:
    """Three-member lightweight ensemble producing 6-axis state and epistemic uncertainty."""

    def __init__(self, grid: NodeGrid | None = None, root: Path | None = None) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")
        self.cfg = self.grid.ensemble_estimator
        self.axes = self.grid.state_axes
        self.standardizer = InputTextStandardizer(grid=self.grid, root=self.root)
        self.lexicon = load_json_pack("estimator_lexicon.json", self.root)
        self.corpus = load_json_pack("calibration_corpus.json", self.root)

        self.member_weights: dict[str, float] = {
            str(k): float(v) for k, v in self.cfg["member_weights"].items()
        }
        self.unc_weights: dict[str, float] = {
            str(k): float(v) for k, v in self.cfg["uncertainty_weights"].items()
        }
        self.shutdown_weights: dict[str, float] = {
            str(k): float(v) for k, v in self.cfg["shutdown_composite_weights"].items()
        }
        self.scale_max = float(self.cfg["score_scale"])
        self.disagreement_scale = float(self.cfg["disagreement_scale"])
        self.ev_sat = float(self.cfg["evidence_saturation_count"])
        self.hist_prior = float(self.cfg["history_blend_prior"])
        self.hist_curr = float(self.cfg["history_blend_current"])
        self.turn_unc_decay = float(self.cfg["turn_uncertainty_decay"])
        self.calm_turn_drop = float(self.cfg["calm_turn_uncertainty_drop"])
        self.dec_score = int(self.grid.scale["decimal_places_score"])
        self.dec_rate = int(self.grid.scale["decimal_places_rate"])
        self.half = float(self.grid.scale["half"])

        self.lexical_member = LexicalSomaticMember(self.grid, self.lexicon)
        self.ridge_member = TfidfRidgeMember(self.grid)
        self.proto_member = CharNgramPrototypeMember(self.grid)
        self._fit_on_samples(list(self.corpus["samples"]))

    def _prepare_training_data(
        self, samples: list[dict[str, Any]]
    ) -> tuple[list[str], dict[str, list[float]], list[float]]:
        texts: list[str] = []
        y_axes: dict[str, list[float]] = {ax: [] for ax in self.axes}
        y_ambig: list[float] = []
        for item in samples:
            std = self.standardizer.standardize(str(item["text"]))
            texts.append(std.augmented_text)
            for ax in self.axes:
                y_axes[ax].append(float(item["targets"][ax]))
            y_ambig.append(float(item["is_ambiguous"]))
        return texts, y_axes, y_ambig

    def _fit_on_samples(self, samples: list[dict[str, Any]]) -> None:
        texts, y_axes, y_ambig = self._prepare_training_data(samples)
        self.ridge_member.fit(texts, y_axes, y_ambig)
        self.proto_member.fit(texts, y_axes, y_ambig)

    def _fuse_prediction(
        self,
        std: StandardizedInput,
        lex_out: dict[str, Any],
        ridge_scores: dict[str, float],
        ridge_amb: float,
        proto_scores: dict[str, float],
        proto_amb: float,
    ) -> EnsembleOutput:
        lex_scores: dict[str, float] = lex_out["scores"]
        lex_amb = float(lex_out["ambiguity_score"])
        evidence_hits = int(lex_out["evidence_hits"])
        calm_hits = int(lex_out["calm_hits"])
        amb_hit = bool(lex_out["ambiguous_opener_hit"])

        w_lex = self.member_weights["lexical_somatic"]
        w_ridge = self.member_weights["tfidf_ridge"]
        w_proto = self.member_weights["char_ngram_prototype"]

        fused: dict[str, float] = {}
        axis_stds: list[float] = []
        for ax in self.axes:
            m1 = float(lex_scores[ax])
            m2 = float(ridge_scores[ax])
            m3 = float(proto_scores[ax])
            val = _clamp(w_lex * m1 + w_ridge * m2 + w_proto * m3, 0.0, self.scale_max)
            fused[ax] = round(val, self.dec_score)
            axis_stds.append(statistics.pstdev([m1, m2, m3]))

        composite_shutdown = sum(
            self.shutdown_weights[ax] * fused[ax] for ax in self.shutdown_weights
        )
        fused["shutdown_risk"] = round(
            _clamp(
                self.half * fused["shutdown_risk"] + self.half * composite_shutdown,
                0.0,
                self.scale_max,
            ),
            self.dec_score,
        )

        # Epistemic uncertainty combines ensemble disagreement, evidence sparsity, and brevity/ambiguity
        mean_disagreement = statistics.fmean(axis_stds) if axis_stds else 0.0
        disagreement_comp = _clamp(mean_disagreement * self.disagreement_scale, 0.0, self.scale_max)

        total_known_hits = float(evidence_hits + calm_hits)
        sparsity_ratio = 1.0 - min(1.0, total_known_hits / max(self.ev_sat, 1.0))
        sparsity_comp = _clamp(sparsity_ratio * self.scale_max, 0.0, self.scale_max)

        brevity_amb_comp = _clamp(
            w_lex * lex_amb + w_ridge * ridge_amb + w_proto * proto_amb,
            0.0,
            self.scale_max,
        )

        raw_unc = (
            self.unc_weights["disagreement"] * disagreement_comp
            + self.unc_weights["sparsity"] * sparsity_comp
            + self.unc_weights["brevity_ambiguity"] * brevity_amb_comp
        )
        # If multiple unambiguous distress OR explicit calm markers exist, reduce epistemic uncertainty
        if total_known_hits >= self.ev_sat:
            raw_unc = raw_unc * self.turn_unc_decay
        uncertainty = round(_clamp(raw_unc, 0.0, self.scale_max), self.dec_score)

        return EnsembleOutput(
            state=fused,
            uncertainty=uncertainty,
            member_states={
                "lexical_somatic": {ax: round(lex_scores[ax], self.dec_score) for ax in self.axes},
                "tfidf_ridge": {ax: round(ridge_scores[ax], self.dec_score) for ax in self.axes},
                "char_ngram_prototype": {ax: round(proto_scores[ax], self.dec_score) for ax in self.axes},
            },
            uncertainty_components={
                "disagreement": round(disagreement_comp, self.dec_score),
                "sparsity": round(sparsity_comp, self.dec_score),
                "brevity_ambiguity": round(brevity_amb_comp, self.dec_score),
                "member_ambiguity_scores": {
                    "lexical_somatic": round(lex_amb, self.dec_score),
                    "tfidf_ridge": round(ridge_amb, self.dec_score),
                    "char_ngram_prototype": round(proto_amb, self.dec_score),
                },
            },
            evidence_hits=evidence_hits,
            calm_hits=calm_hits,
            ambiguous_opener_hit=amb_hit,
            standardized=std,
        )

    def estimate_utterance(self, text: str) -> EnsembleOutput:
        """Estimate 6-axis state and epistemic uncertainty for a single utterance."""
        std = self.standardizer.standardize(text)
        lex_out = self.lexical_member.predict_one(std)
        ridge_scores, ridge_amb = self.ridge_member.predict_one(std.augmented_text)
        proto_scores, proto_amb = self.proto_member.predict_one(std.augmented_text)
        return self._fuse_prediction(std, lex_out, ridge_scores, ridge_amb, proto_scores, proto_amb)

    def estimate_turn(
        self,
        text: str,
        prior_output: EnsembleOutput | None = None,
        turn_index: int = 1,
    ) -> EnsembleOutput:
        """Estimate state on turn t, incorporating multi-turn evidence accumulation."""
        current = self.estimate_utterance(text)
        if prior_output is None or turn_index <= 1:
            return current

        blended_state: dict[str, float] = {}
        # If the user clarified that everything is calm on Turn 2+, trust current calm observation
        if current.calm_hits > 0 and current.evidence_hits == 0:
            for ax in self.axes:
                blended_state[ax] = round(current.state[ax], self.dec_score)
            new_unc = _clamp(
                min(current.uncertainty, prior_output.uncertainty) - self.calm_turn_drop,
                0.0,
                self.scale_max,
            )
        else:
            for ax in self.axes:
                prev_v = float(prior_output.state[ax])
                curr_v = float(current.state[ax])
                # Preserve revealed crisis intensity while updating upward on new revelations
                blended = max(curr_v, self.hist_prior * prev_v + self.hist_curr * curr_v)
                blended_state[ax] = round(_clamp(blended, 0.0, self.scale_max), self.dec_score)
            new_unc = _clamp(current.uncertainty * self.turn_unc_decay, 0.0, self.scale_max)

        return EnsembleOutput(
            state=blended_state,
            uncertainty=round(new_unc, self.dec_score),
            member_states=current.member_states,
            uncertainty_components=current.uncertainty_components,
            evidence_hits=current.evidence_hits,
            calm_hits=current.calm_hits,
            ambiguous_opener_hit=current.ambiguous_opener_hit,
            standardized=current.standardized,
        )

    def _evaluate_splits(
        self,
        samples: list[dict[str, Any]],
        splits: list[tuple[list[int], list[int]]],
    ) -> dict[str, Any]:
        pos_cut = float(self.cfg["axis_positive_label_cutoff"])
        y_amb_true: list[int] = []
        y_amb_pred: list[float] = []
        y_axis_true: dict[str, list[int]] = {ax: [] for ax in self.axes}
        y_axis_pred: dict[str, list[float]] = {ax: [] for ax in self.axes}
        member_axis_pred: dict[str, dict[str, list[float]]] = {
            "lexical_somatic": {ax: [] for ax in self.axes},
            "tfidf_ridge": {ax: [] for ax in self.axes},
            "char_ngram_prototype": {ax: [] for ax in self.axes},
        }

        for train_idx, test_idx in splits:
            train_samples = [samples[i] for i in train_idx]
            test_samples = [samples[i] for i in test_idx]
            texts, y_axes, y_ambig = self._prepare_training_data(train_samples)

            ridge = TfidfRidgeMember(self.grid)
            proto = CharNgramPrototypeMember(self.grid)
            ridge.fit(texts, y_axes, y_ambig)
            proto.fit(texts, y_axes, y_ambig)

            for item in test_samples:
                std = self.standardizer.standardize(str(item["text"]))
                lex_out = self.lexical_member.predict_one(std)
                r_scores, r_amb = ridge.predict_one(std.augmented_text)
                p_scores, p_amb = proto.predict_one(std.augmented_text)
                fused = self._fuse_prediction(std, lex_out, r_scores, r_amb, p_scores, p_amb)

                y_amb_true.append(int(item["is_ambiguous"]))
                y_amb_pred.append(float(fused.uncertainty))
                for ax in self.axes:
                    y_axis_true[ax].append(1 if float(item["targets"][ax]) >= pos_cut else 0)
                    y_axis_pred[ax].append(float(fused.state[ax]))
                    member_axis_pred["lexical_somatic"][ax].append(float(fused.member_states["lexical_somatic"][ax]))
                    member_axis_pred["tfidf_ridge"][ax].append(float(fused.member_states["tfidf_ridge"][ax]))
                    member_axis_pred["char_ngram_prototype"][ax].append(float(fused.member_states["char_ngram_prototype"][ax]))

        unc_auc = round(float(roc_auc_score(y_amb_true, y_amb_pred)), self.dec_rate)
        per_axis_auc: dict[str, float] = {}
        for ax in self.axes:
            per_axis_auc[ax] = round(float(roc_auc_score(y_axis_true[ax], y_axis_pred[ax])), self.dec_rate)
        macro_auc = round(statistics.fmean(per_axis_auc.values()), self.dec_rate)

        member_macro: dict[str, float] = {}
        for m_name, ax_dict in member_axis_pred.items():
            m_aucs = [float(roc_auc_score(y_axis_true[ax], ax_dict[ax])) for ax in self.axes]
            member_macro[m_name] = round(statistics.fmean(m_aucs), self.dec_rate)

        return {
            "n_samples": len(y_amb_true),
            "uncertainty_roc_auc": unc_auc,
            "macro_state_roc_auc": macro_auc,
            "per_axis_roc_auc": per_axis_auc,
            "member_macro_state_roc_auc": member_macro,
        }

    def cross_validate(self) -> dict[str, Any]:
        """Run held-out 5-fold stratified CV and Leave-One-Slice-Out (LOSO) CV."""
        samples = list(self.corpus["samples"])
        labels = [int(item["is_ambiguous"]) for item in samples]
        skf = StratifiedKFold(
            n_splits=int(self.cfg["cv_folds"]),
            shuffle=True,
            random_state=int(self.cfg["cv_seed"]),
        )
        kfold_splits = [
            (list(tr), list(te))
            for tr, te in skf.split(np.zeros((len(samples), 1)), np.asarray(labels))
        ]
        kfold_metrics = self._evaluate_splits(samples, kfold_splits)

        slices = sorted({str(item["slice"]) for item in samples})
        loso_splits: list[tuple[list[int], list[int]]] = []
        for sl in slices:
            tr = [idx for idx, item in enumerate(samples) if str(item["slice"]) != sl]
            te = [idx for idx, item in enumerate(samples) if str(item["slice"]) == sl]
            if tr and te:
                loso_splits.append((tr, te))
        loso_metrics = self._evaluate_splits(samples, loso_splits)

        return {
            "corpus_schema_id": str(self.corpus["schema_id"]),
            "total_samples": len(samples),
            "slices": slices,
            "kfold_cv": kfold_metrics,
            "loso_cv": loso_metrics,
        }
