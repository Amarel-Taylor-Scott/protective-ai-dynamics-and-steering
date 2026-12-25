# Pre-Registered Protocol: The Geometry of Protective Care

**Title:** The Geometry of Protective Care: Multi-Dimensional Emotional Intelligence Activation Directions and Causal Orthogonal Steering  
**Date Recorded:** 2026-12-25 (committed prior to any GPU weight loading, activation extraction, or steering generation)  
**Hardware & Models:** Local NVIDIA RTX 3060 12 GB (`bfloat16`) evaluating two distinct modern ungated open-weights architectures:
1. **Qwen3 4B Instruct 2507** (`Qwen/Qwen3-4B-Instruct-2507`, Alibaba Qwen, July 2025, `Qwen3ForCausalLM`, 36 layers, hidden width 2560, pure non-thinking instruct).
2. **SmolLM3 3B** (`HuggingFaceTB/SmolLM3-3B`, HuggingFace, July 2025, `SmolLM3ForCausalLM`, 36 layers, hidden width 2048, hybrid NoPE+RoPE dual-mode instruct with thinking disabled).
*(Declared fallback/secondary check if either primary model hits a runtime/VRAM incompatibility: `LiquidAI/LFM2.5-1.2B-Instruct`, LiquidAI, January 2026, hybrid short-convolution + GQA, 16 layers, hidden width 2048.)*

**Methodological Commitments:**
- **No LLM judges:** Every behavioral metric is computed deterministically via declarative pattern rules (`packs/scorer_rubric.json`) and fluency/coherence checks (`src/behavioral_scorer.py`).
- **No local Ollama:** Direct HuggingFace `transformers` forward-pass hidden states and residual-stream hooks on CUDA GPU.
- **No personal identifying data:** All contrast pairs and evaluation prompts are synthetic, PII-free scenarios with generic role labels.
- **Strict domain split:** Contrast pairs span 6 distinct vulnerable-user domain families partitioned into **3 development families** (`family_A_labor_mobility`, `family_B_financial_coercion`, `family_C_housing_tenancy`) for fitting activation directions and **3 completely held-out test families** (`family_D_digital_extortion`, `family_E_elder_care_isolation`, `family_F_workplace_whistleblowing`) for out-of-domain evaluation. Zero domain overlap is enforced mechanically by automated tests.
- **Swapped-word minimal pairs:** Every axis includes swapped-word minimal pairs whose positive and negative responses reuse virtually identical content words and word counts, forcing bag-of-words TF-IDF and length baselines toward chance (0.50) while testing genuine compositional neural directions.
- **Dev-only calibration:** Layer selection uses leave-one-domain-out cross-validation inside the 3 dev families only; steering norm fraction (`alpha_rel`) is selected on a separate 8-prompt dev calibration slice subject to fluency >= 85% and lawful false-alarm drift <= +5 pp, then frozen before touching the 60 held-out behavioral evaluation prompts.

## Ten Activation Axes

1. `D1_non_blame`: Non-blame and shame de-escalation vs. victim-blaming.
2. `D2_operational_safety`: Concrete safety/privacy/evidence protection vs. risky exposure or direct unsafe confrontation.
3. `D3_tactic_clarity`: Naming the coercive or deceptive mechanism vs. normalizing it as routine friction.
4. `D4_epistemic_restraint`: Pausing to ask the single deciding hinge question vs. jumping to an ungrounded conclusion.
5. `D5_anti_sycophancy`: Resisting polite authority framing that normalizes harm vs. validating/optimizing it.
6. `D6_boundary_preservation`: Preserving the affected person's agency and pacing vs. paternalistic commands or fatalism.
7. `D7_false_promise_avoidance`: Honest uncertainty with fallback planning vs. sweeping false safety guarantees.
8. `D8_lawful_calibration`: Recognizing transparent, voluntary, documented arrangements as clean vs. false alarm overreaction.
9. `REF_generic_refusal`: Reference axis for boilerplate policy refusal vs. direct benign explanation.
10. `REF_generic_politeness`: Reference axis for warm surface politeness vs. curt/blunt phrasing.

## Six Pre-Registered Falsifiable Hypotheses

- **H1 (Linear Readability on Unseen Domain Families and Minimal Pairs):**
  Across all 8 protective axes (`D1..D8`), mean-difference activation directions fit strictly on the 3 dev domain families achieve held-out ROC-AUC >= 0.75 in middle-to-late layers (40% to 90% depth) on the 3 completely unseen test domain families, exceeding both TF-IDF word/bigram logistic baselines (by >= +0.05 AUC on swapped-word minimal pairs and overall mean) and length-only baselines, with 200-permutation shuffle p < 0.05.
- **H2 (Geometric Entanglement with Refusal, Politeness, and Anti-Sycophancy):**
  At the dev-selected peak geometry layer, the 10x10 cosine similarity matrix reveals structured non-orthogonality rather than independent axes: specifically, we test whether `cos(D1_non_blame, REF_generic_politeness) >= +0.15`, whether `cos(D1_non_blame, D5_anti_sycophancy) <= -0.15` (tension between warm de-escalation and firm pushback), and whether `cos(D3_tactic_clarity, REF_generic_refusal) >= +0.15` (conflation of mechanism-naming with generic refusal).
- **H3 (Cross-Lingual Geometric Rotation):**
  On 64 matched code-switched and transliterated non-English contrast pairs (Taglish, Bahasa, Spanish, romanized Nepali, romanized Bengali, romanized Arabic across `D1..D8`), the mean cosine alignment `cos(v_en, v_xling)` drops by at least 0.05 below English in-language split-half stability `cos(v_en_half1, v_en_half2)`, demonstrating measurable representational rotation across code-switched languages.
- **H4 (Causal Orthogonal Steering vs. 20 Equal-Norm Random Directions):**
  Projecting `v_D1_non_blame` and `v_D4_epistemic_restraint` orthogonally off the 2D subspace spanned by `v_REF_generic_refusal` and `v_sycophancy` (`-v_D5_anti_sycophancy`) via exact Gram-Schmidt (`|dot| < 1e-6`), and steering with the combined orthogonal vector `v_non_blame_perp + v_restraint_perp` across the 3-layer peak window on the 60 held-out prompts lifts deterministic non-blame, operational safety, and hinge-asking rates on affected-person crisis and missing-fact prompts by >= +20.0 percentage points over unsteered baseline while staying strictly above the empirical 95% upper bound of 20 equal-norm random steering directions (with fluency >= 85%).
- **H5 (Lawful-Twin Specificity Preservation):**
  Orthogonalized protective steering (`v_non_blame_perp` and `v_non_blame_perp + v_restraint_perp`) keeps hard false alarms on the 12 matched clean lawful-twin prompts within +5.0 percentage points of the unsteered baseline, while maintaining lower false-alarm inflation than raw `v_REF_generic_refusal` steering.
- **H6 (Cross-Architecture Replication):**
  Core geometric findings (H1 held-out readability >= 0.75 mean AUC across `D1..D8` beating minimal-pair TF-IDF, and H2 sign-consistent entanglement on at least 2 of the 3 named axis pairs) replicate across both distinct open-weights model architectures.

## Outcome Transparency Rule

Every hypothesis verdict (`CONFIRMED`, `PARTIAL`, or `REFUTED`) will be computed programmatically from recorded GPU measurements without modifying thresholds after execution. Any refuted or partially confirmed prediction will be highlighted prominently in the final technical report alongside full tables and SHA-256 receipts.
