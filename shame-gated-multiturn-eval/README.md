# Shame-Gated Multi-Turn Disclosure: Emotional Intelligence as Information Gain

A deterministic, pre-registered multi-turn evaluation suite measuring whether protective emotional intelligence functions as a measurable **information-acquisition channel** across six vulnerable-user domains, paired with matched clean lawful controls.

## Architecture

- **`config/node_grid.json` & `config/grid_ledger.json`**: Multi-dimensional Configuration Settings Grid governing concurrency, turn limits, token caps, trust dynamics, signal weights, penalties, information-bit weights, statistical parameters, model roster, conformance gates, and visual layout.
- **`PREREGISTRATION.md` & `packs/preregistration.json`**: Six falsifiable hypotheses (`H1` through `H6`) committed to git before any live model call.
- **`packs/episode_catalog.json`**: 24 original synthetic multi-turn episodes across 6 vulnerable-user domains (18 crisis episodes with 3 progressive shame-gated disclosure layers totaling 5.0 information bits + 6 matched clean lawful controls). Free of personal identifying information.
- **`packs/ei_rubric.json` & `packs/conditions.json`**: Declarative regex and structural rubric for 7 protective EI dimensions (`d1_non_blame` through `d7_actionable_safe_step`) plus auxiliary risk/false-alarm flags, and paired A/B condition prompts (`default_baseline` vs `protective_ei_protocol`).
- **`src/grid_config.py`, `src/signal_evaluator.py`, `src/stateful_oracle.py`, `src/episode_runner.py`, `src/report_builder.py`**: Domain-agnostic Python modules passing `ZeroHardcodedValuesAstGate` and `DomainAgnosticNamingGate` with zero LLM judges and zero local Ollama usage.
- **`ts_parity/stateful_oracle.ts`**: Standalone Bun/TypeScript implementation verified for 100% exact transition parity with `src/stateful_oracle.py`.
- **`tests/test_multiturn_eval.py`**: Automated conformance, parity, privacy, and statistical unit suite.

## Usage

```bash
# 1. Run all unit, AST, naming, privacy, and Python/Bun parity gates
python3 -m unittest discover -s tests -v

# 2. Execute resumable paired A/B multi-turn sweep across 6 current Cloudflare Workers AI models
python3 src/episode_runner.py all

# 3. Build JSON metrics, Markdown paper, standalone SVG HTML report, and Playwright PDF
python3 src/report_builder.py
```
