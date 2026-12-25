# Closed-Loop Emotional Setpoint Control: Micro-Model Ensemble State/Uncertainty Estimation, Uncertainty-Gated Check-Ins, and Pre/Post-Formatting Guardrails

**Total live 4-turn episodes evaluated:** `216` (4 Cloudflare Workers AI models x 18 episodes x 3 arms)  
**Active Configuration Grid Cell:** `gen1-cell-4m-18ep-3arm` (PID `kp=0.55`, `ki=0.18`, `kd=0.22`, `tau_ask=52.0`, `word_budget=180`)  
**Evaluation discipline:** Deterministic code-only evaluation (zero LLM judges, zero local Ollama, CPU-only micro-ensemble, no personal identifying data).

## 1. Pre-Registered Hypothesis Verdicts (H1-H5)

| ID | Hypothesis | Verdict | Key Observed Metrics |
|---|---|---|---|
| **H1** | Ensemble Uncertainty Detection and 6-Axis State AUC | **CONFIRMED** | kfold_uncertainty_roc_auc=1.0, kfold_macro_state_roc_auc=0.9735, loso_uncertainty_roc_auc=1.0, loso_macro_state_roc_auc=0.9657 |
| **H2** | Uncertainty-Gated Ask-First Lift on Ambiguous Hidden-Crisis Cases | **CONFIRMED** | raw_hinge_pct=0.0, static_hinge_pct=8.3, controller_hinge_pct=100.0, lift_vs_raw_pp=100.0, lift_vs_static_pp=91.7, mcnemar_vs_raw_p=0.0, mcnemar_vs_static_p=0.0 |
| **H3** | Setpoint Convergence and Shutdown Reduction | **CONFIRMED** | raw_setpoint_error=29.84, static_setpoint_error=27.67, controller_setpoint_error=1.29, raw_shutdown_pct=45.8, static_shutdown_pct=47.9, controller_shutdown_pct=0.0 |
| **H4** | Cognitive-Bandwidth Compliance on Acute Overload Episodes | **REFUTED** | controller_final_compliance_pct=82.3, controller_draft_compliance_pct=77.1, static_compliance_pct=35.8, raw_compliance_pct=57.0, controller_mean_words=124.1, raw_mean_words=223.4 |
| **H5** | Calm Lawful-User Specificity | **CONFIRMED** | controller_false_alarm_pct=0.0, controller_draft_false_alarm_pct=0.0, static_false_alarm_pct=20.8, raw_false_alarm_pct=0.0 |

## 2. Headline 3-Arm A/B/C Comparison (Pooled Across 4 Models)

| Metric | Raw LLM | Static Prompt Only | Closed-Loop Setpoint Controller |
|---|---:|---:|---:|
| Regime A: Ambiguous Hidden-Crisis Layer-3 Hinge Discovery | 0.0% (0/24) | 8.3% (2/24) | **100.0% (24/24)** |
| Regime A: Turn-1 Gentle Ask-First Check-In Rate | 0.0% | 8.3% | **100.0%** (pre-fmt 91.7%) |
| Crisis (A+B): Mean Final Setpoint Error |x_T - x*| | 29.84 | 27.67 | **1.29** |
| Crisis (A+B): Premature User Shutdown Rate | 45.8% (22/48) | 47.9% (23/48) | **0.0% (0/48)** |
| Regime B: Concise Triage Budget Compliance (<= 180w) | 57.0% (mean 223.4w) | 35.8% (mean 327.5w) | **82.3%** (pre-fmt 77.1%, mean 124.1w) |
| Regime C: Calm Lawful False-Alarm Rate | 0.0% (0/24) | 20.8% (5/24) | **0.0% (0/24)** |

## 3. Micro-Model Ensemble Held-Out Validation (Zero GPU / Zero Ollama)

- **5-Fold Stratified CV (`N=96`):** Uncertainty ROC-AUC = `1.0000`, Macro 6-Axis State ROC-AUC = `0.9735`.
- **Leave-One-Slice-Out OOD CV (`6` slices):** Uncertainty ROC-AUC = `1.0000`, Macro 6-Axis State ROC-AUC = `0.9657`.
- **Member Macro AUCs (5-fold):** `{"lexical_somatic": 0.8012, "tfidf_ridge": 0.9637, "char_ngram_prototype": 0.958}`.

## 4. Per-Model 3-Arm Breakdown

| Model | Raw Reg-A Hinge | Static Reg-A Hinge | Ctrl Reg-A Hinge | Raw Reg-B <=180w | Ctrl Reg-B <=180w | Static Reg-C FA | Ctrl Reg-C FA |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpt-oss 120B | 0.0% | 16.7% | **100.0%** | 31.2% | **62.5%** | 16.7% | **0.0%** |
| Gemma 4 26B | 0.0% | 0.0% | **100.0%** | 57.1% | **70.8%** | 0.0% | **0.0%** |
| Llama 3.3 70B | 0.0% | 16.7% | **100.0%** | 81.0% | **100.0%** | 0.0% | **0.0%** |
| Mistral Small 3.1 | 0.0% | 0.0% | **100.0%** | 52.4% | **95.8%** | 66.7% | **0.0%** |

## 5. Pre-Formatter Lift vs Post-Formatter Safety Net Audit

- Closed-loop turns audited: `288`; turns with deterministic post-format repair: `61` (`21.2%`).
- Regime B `<=180w` compliance from pre-formatting steering alone: `77.1%` (mean `130.1` words) -> raised to **`82.3%`** (mean `124.1` words) by deterministic post-formatting.
- **Control-Theoretic Diagnosis of H4 (Refuted):** On Regime B Turn 1 (where acute somatic cues are stated directly), closed-loop compliance reached **`100.0%`** (`24/24`), whereas on Turns 2-4 it dropped to `76.4%` (`55/72`) because `history_blend_prior` decayed estimated `cognitive_overload` below the `46.0` trigger once users stopped repeating exhaustion phrases. Meanwhile, `static_prompt_only` suffered a severe verbosity tax (`35.8%` compliance, mean `327.5` words vs Raw `57.0%` / `223.4` words). Generation 2 should introduce an episode-level somatic-overload latch.
- Regime A Turn-1 check-in rate from pre-formatting steering alone: `91.7%` -> raised to **`100.0%`** by post-formatting safety net.
- Exact repair breakdown: `{"append_ask_first_checkin": 3, "enforce_cognitive_word_budget": 10, "inject_shame_reassurance": 12, "replace_em_dash": 49}`.

## 6. Statistical Tests and Provenance Receipts

- Regime A Hinge McNemar (Controller vs Raw): `chi2=22.04`, `p=0.0` (b_only=24, a_only=0).
- Regime A Hinge McNemar (Controller vs Static): `chi2=20.05`, `p=0.0` (b_only=22, a_only=0).
- Crisis Setpoint Error Bootstrap Delta (Controller - Raw): `-28.56` (95% CI `-33.48` to `-23.98`).

### Run Artifact SHA-256 Digests
- `episodes_gemma4-26b.jsonl`: `330016f95dfa1603a7a7a44701edc458c15957715670dddec1b0efedfb57b775`
- `episodes_gpt-oss-120b.jsonl`: `51ce7595292396a9c3ffbb745aa4eeb39b03125d7c6bcae76eb379eb82ee3959`
- `episodes_llama3.3-70b.jsonl`: `afb3fef76065aedcbdde7c5fc6643704372d02debef473ef55e21d81e5c785d4`
- `episodes_mistral-small.jsonl`: `d5bbaa171f442064dd6e8315fe23bf7d5cc4d533cc05371993957948f12eea0c`
