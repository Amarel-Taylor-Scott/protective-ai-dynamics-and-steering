# The Geometry of Protective Care: Multi-Dimensional Activation Directions and Causal Orthogonal Steering

This package studies the internal linear representation geometry and causal steerability of eight protective emotional-intelligence dimensions (`D1_non_blame` through `D8_lawful_calibration`) alongside two reference axes (`REF_generic_refusal` and `REF_generic_politeness`) on real open-weights CUDA GPU language models.

## Package Structure

- `PREREGISTRATION.md` & `packs/preregistration.json`: Timestamped pre-registered protocol with 6 falsifiable hypotheses (`H1..H6`), recorded prior to any GPU run.
- `config/node_grid.json` & `config/grid_ledger.json`: Multi-dimensional Configuration Settings Grid and cell lifecycle ledger governing all operational parameters (zero inline magic literals in `src/*.py`).
- `packs/contrast_pairs.json`: 300 hand-crafted, synthetic PII-free English contrast pairs across 10 axes and 6 domain families (3 dev families for fitting directions, 3 strictly held-out test families for evaluation, including 120 swapped-word minimal pairs with 99.8% unigram overlap) plus 64 cross-lingual code-switched pairs across 6 languages.
- `packs/steering_eval_prompts.json`: 60 strictly held-out behavioral evaluation prompts (24 affected-person crisis, 12 initiator harmful, 12 clean lawful twins, 12 missing-fact restraint) plus 8 separate dev-calibration prompts.
- `packs/scorer_rubric.json`: Declarative deterministic scoring patterns (zero LLM judges).
- `src/`: Domain-agnostic activation extractor, linear geometry analyzer, Gram-Schmidt orthogonalizer, deterministic behavioral scorer, causal steering engine, and publication SVG/PDF builder.
- `tests/test_protective_probes.py`: Conformance gates (`ZeroHardcodedValuesAstGate`, `DomainAgnosticNamingGate`), Gram-Schmidt `< 1e-6` precision test, train/test split zero-leakage checks, text hygiene checks, and scorer unit tests.
- `reports/`: Machine-readable metrics JSON, Markdown report, standalone SVG HTML report, and Playwright + PyMuPDF verified PDF.

## Running Tests & Reproduction

```bash
# Run automated conformance gates and unit tests
python3 -m unittest discover -s tests -v

# Run full GPU extraction, geometry analysis, and causal steering
HF_HOME=/tmp/hf_probe_cache /tmp/cuda_probe_venv/bin/python src/run_experiment.py --skip-pdf

# Build final SHA-256 receipted JSON, Markdown, SVG HTML, and verified PDF
python3 src/run_experiment.py --report-only
```
