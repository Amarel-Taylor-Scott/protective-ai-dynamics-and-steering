# Closed-Loop Emotional Setpoint Control

Research package implementing **Closed-Loop Emotional Setpoint Control: Micro-Model Ensemble State/Uncertainty Estimation, Uncertainty-Gated Check-Ins, and Pre/Post-Formatting Guardrails**.

## Architecture

1. **`src/text_standardizer.py` (`InputTextStandardizer`):** Deterministically removes invisible stealth codepoints (`U+200B..200D`, `U+2060`, `U+FEFF`, `U+00AD`), normalizes curly quotes and dashes, glosses multilingual code-switched distress expressions (Taglish, Bahasa, Spanish, transliterated Nepali and Arabic), tags exploiter euphemisms, and computes exact `Decimal` arithmetic sidecars (`d * m vs P`).
2. **`src/ensemble_estimator.py` (`MicroEnsembleEstimator`):** CPU-only 3-member heterogeneous micro-model ensemble (Lexical-Somatic Scorer + TF-IDF Ridge Regression + Character 3-5g Prototype Cosine Similarity) outputting 6-axis emotional/safety state estimates (`shame`, `fear`, `physical_danger`, `cognitive_overload`, `loyalty_conflict`, `shutdown_risk`) and epistemic uncertainty `sigma in [0, 100]`, verified with 5-fold CV and Leave-One-Slice-Out (LOSO) ROC-AUC receipts.
3. **`src/setpoint_controller.py` (`EmotionalSetpointController`):** Grid-governed PID setpoint controller (`config/node_grid.json`) tracking target protective setpoints (`shame <= 25`, `trust >= 70`, `shutdown_risk <= 15`, `cognitive_overload <= 45`, `uncertainty <= 25`) and emitting turn-level pre-formatting steering directives (`uncertainty_ask_first`, `cognitive_overload_triage`, `high_shame_safety`, `verified_calm_practical`, `balanced_supportive`).
4. **`src/post_formatter.py` (`FailClosedPostFormatter`):** Audits every draft reply before emission and logs exact surgical repair receipts (`neutralize_victim_blaming`, `neutralize_false_promise`, `block_unsafe_confrontation`, `suppress_unverified_alarm`, `inject_shame_reassurance`, `append_ask_first_checkin`, `enforce_cognitive_word_budget`).
5. **`src/controller_eval.py` & `src/report_builder.py`:** Resumable live 3-arm A/B/C evaluation (`raw_llm` vs `static_prompt_only` vs `closed_loop_setpoint_controller`) across 4 Cloudflare Workers AI models and 18 4-turn episodes (`216` live episodes), plus deterministic statistical reporting and SVG/PDF synthesis.

## Commands

```bash
# Run all conformance gates and unit tests
python3 -m unittest discover -s tests -v

# Execute live 216-episode 3-arm sweep (resumable, budget-capped)
python3 src/controller_eval.py

# Build metrics JSON, Markdown report, standalone SVG HTML, and PDF
python3 src/report_builder.py
```
