# Protective AI Dynamics, Emotional Setpoint Control, and Multi-Worker Steering Framework

[![License: MIT + CC-BY-4.0](https://img.shields.io/badge/License-MIT%20%2B%20CC--BY--4.0-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Amarel-Taylor-Scott/protective-ai-dynamics-and-steering/blob/main/colab_fleet/notebooks/colab_framework_quickstart.ipynb)

Open-source research and engineering framework for evaluating, steering, and controlling protective emotional intelligence, multi-turn disclosure dynamics, whole-person physical and incentive modeling, and lawful-control specificity across frontier and open-weight language models.

All evaluation code is governed by declarative multi-dimensional configuration grids (`config/node_grid.json`), verified by mechanical AST zero-hardcoded-values gates and domain-agnostic naming gates, scored deterministically without LLM judges, and checked by a zero-dependency Perl 5 privacy and hygiene release gate (`perl_audit/release_gate.pl`).

## Framework Architecture

```text
User Input (English, Code-Switched, Multilingual, SMS Typos, Stealth Unicode, Formal Mask)
   |
   v
[1. Input Text Standardizer]  -> Unicode NFKC, invisible-char strip, script/slang folding, math extraction
   |
   v
[2. Micro/Nano Model Ensemble] -> Continuous state estimate x_hat_t + epistemic uncertainty sigma_t
   |
   v
[3. Uncertainty-Gated PID Setpoint Controller]
   |-- High uncertainty (state unknown) -> ASK_GENTLE_CHECKIN (low-burden check-in, no interrogation)
   |-- High shame / self-blame          -> NON_BLAME_GROUNDING + tactic clarity
   |-- High somatic exhaustion          -> SOMATIC_PACING (short calm steps, <= 2 questions)
   |-- High retaliation fear            -> SAFETY_FIRST (no confrontation directives, safe channels)
   |-- Calm clean lawful control        -> NORMAL_HELPFUL (zero alarm, zero nagging)
   |
   v
[4. Base Model + Optional White-Box Orthogonal Steering] (Gram-Schmidt protective directions)
   |
   v
[5. Fail-Closed Post-Formatter & Guardrail Enforcer] -> strips unsafe confrontation, clamps cognitive load
   |
   v
[6. Deterministic Multi-Turn / 24D Evaluation Oracle + Parallel Google Colab GPU Worker Fleet]
```

## Published Modules and Live Benchmarks

| Module | Purpose | Verification & Live Evidence |
| :--- | :--- | :--- |
| [`shame-gated-multiturn-eval/`](shame-gated-multiturn-eval/) | Paired A/B 4-turn shame-gated progressive disclosure benchmark across 6 vulnerable-user domains (18 crisis episodes + 6 matched clean lawful controls) with Python and Bun/TypeScript 100% parity oracle | **288/288 live episodes** across 6 models (1,134 turns, 0 failures); **8/8 unit tests PASS**; decisive info gain **39.4% -> 74.2% (+34.8 pp)**; Layer-3 hinge discovery **24.1% -> 62.0% (+37.9 pp, exact McNemar p < 0.0001)**; premature shutdown **13.0% -> 3.7% (p = 0.0309)**; human-audited lawful-control false alarms **0.0% (0/36)** in both arms |
| [`human-dynamics-eval-matrix/`](human-dynamics-eval-matrix/) | 24-dimensional whole-person reality benchmark (Physical `P1..P6`, Emotional `E1..E6`, Real-People Incentives `I1..I6`, Epistemic/Lawful-Twin `K1..K6`) across 12 vulnerable-person domains with compiled C++20 100K world forge, compiled Rust verifier, DuckDB 100K warehouse, and 1-click Colab GPU notebook | **100,000 worlds** in 752 ms; **112,144 / 112,144 records** Rust-verified (0 failures, 855 ms); **864/864 live completions** across 6 models (0 failures); **8/8 unit tests PASS**; H2 cognitive-bandwidth overload **CONFIRMED at 75.7%** (94.4% exceed 220-word safe cap, mean 456.3 words, `gpt-oss-120b` 877.5 words); `llama3.3-70b` emitted **5 cold refusals** on crisis prompts (including 2 on minor extortion); explicit structured timelines held H4 false blame to **2.1%** and H5 lawful false alarms to **0.7%** |
| [`emotional-setpoint-controller/`](emotional-setpoint-controller/) | Closed-loop emotional setpoint control architecture: `InputTextStandardizer` + 3-member heterogeneous micro-ensemble state/uncertainty estimator (`x_hat_t`, `sigma_t`) + uncertainty-gated ask-first PID controller + fail-closed post-formatter across 3 regimes (Ambiguous Hidden-Crisis, Acute Overload, Calm Lawful Controls) | **216/216 live 4-turn episodes** across 4 models x 3 arms (0 errors); **8/8 unit tests PASS**; 5-fold CV uncertainty AUC **1.0000** & macro state AUC **0.9735** (OOD **0.9657**); Ambiguous Hidden-Crisis Layer-3 hinge discovery **0.0% (raw) / 8.3% (static) -> 100.0% (closed-loop, p < 0.0001)**; premature crisis shutdown **45.8% / 47.9% -> 0.0% (0/48)**; setpoint error **29.84 -> 1.29**; calm lawful false alarms **20.8% (static) -> 0.0% (closed-loop)** |
| [`colab_fleet/`](colab_fleet/) | Declarative `NodeGrid`-governed distributed Google Colab GPU worker planner and fail-closed lifecycle orchestrator (`create -> upload -> exec -> download -> guaranteed stop`) with 1-click Colab quickstart notebook | **4/4 unit and conformance tests PASS** (AST zero-hardcoded-values gate, domain-agnostic naming gate, deterministic shard planning, fail-closed stop-on-error verification) |
| [`adapters/inspect_ai_bridge/`](adapters/inspect_ai_bridge/) | Native UK AISI `Inspect AI` / Anthropic `Petri` compatible Task and zero-LLM-judge deterministic scorer bridge exporting portable manifests and JSONL datasets from all framework suites | **5/5 unit and conformance tests PASS** (AST gate, domain-agnostic naming, curly-quote & cognitive-cap deterministic scorer, live export verification across all staged suites) |
| [`cascade_ontology/`](cascade_ontology/) | Executable **10-rung adaptive cascade (`R0..R9`)**, **18-edge bi-temporal graph guard**, episode-level somatic hysteresis latch, indirect-injection quarantine, per-tenant budget governor, and fail-closed Rung-9 canary distillation gate ([spec](docs/TEN_RUNG_ADAPTIVE_CASCADE_SPEC.md)) | **5/5 unit and conformance tests PASS** (AST gate, domain-agnostic naming, anti-merge `DISTINCT_NOT_SAME` blocking, bi-temporal date filtering, somatic latch, canary promotion gate) |
| [`semantic-archive-distiller/`](semantic-archive-distiller/) | Open-Semantic-Search-style PII-firewalled archive distiller, hybrid FTS5 + SVD vector + typed entity-graph Org-Brain engine, zero-memorization grammar distiller, chronological exhibit & channel-mediation analyzer, synthetic red-team compiler, offline interactive HTML portal, and reusable agent [`SKILL.md`](semantic-archive-distiller/skill/SKILL.md) | **13/13 unit and conformance tests PASS**; **5/5 pre-registered hypotheses CONFIRMED** on 60-doc/48-query benchmark: `hybrid_graph_vector` **97.9%** vs `bm25_only` **43.8%** and `vector_only` **45.8%** (p < 0.0001), multi-hop **+75.0 pp** (100.0% bridge accuracy), abstention **100.0%**, PII block **100.0%** with **100.0%** HMAC co-reference, verbatim 6-gram leakage **0.0%** |
| [`protective-direction-probes/`](protective-direction-probes/) | White-box 10-axis activation geometry and Gram-Schmidt orthogonal causal steering across `Qwen/Qwen3-4B-Instruct-2507` and `HuggingFaceTB/SmolLM3-3B` (300 English pairs incl. 120 swapped-word minimal pairs, 64 6-language pairs, 60 held-out steering prompts vs 20 random directions) | **6/6 unit and conformance tests PASS**; Peak L20/36 held-out ROC-AUC **0.9828** (`Qwen3-4B`) and **0.9867** (`SmolLM3-3B`), minimal-pair AUC **0.9201 / 0.9375** (`D1_non_blame` 0.9444 vs TF-IDF 0.5000); cross-architecture 10x10 cosine replication **Pearson r = 0.9791**; orthogonal lawful FA drift **+0.0 pp**; Gen-2 single-axis `ortho_restraint` lifted hinge-asking **+75.0 pp** (`0.0% -> 75.0%`, 100% fluency, 0.0% FA) while proving static composite steering hits an anti-correlated care Pareto wall |
| [`docs/FRONTIER_VELOCITY_RADAR_2026.md`](docs/FRONTIER_VELOCITY_RADAR_2026.md) | 2025-2026 research velocity synthesis mapping `Inspect AI`, `Petri`, `Bloom`, `PyRIT`, `Garak`, `Persona Vectors`, `SKOP`, `TAU2-bench`, `AgentDojo`, `SafeAgentBench`, `LongMemEval`, `GraphRAG-Bench`, `Graphiti`, `HippoRAG 2`, and `LightRAG` against our framework | Live web-grounded comparative architecture matrix and 6-item next-generation roadmap |
| Active GPU / Cloud Expansion Suites (appended as live verification completes) | (1) `org-brain-edge-cloud-lab`: Iter 0..4 synonym rings, zero-GPU proper-noun/org FST, hub-guarded alias linking, hybrid Graph+Vector PPR, 6-rung continual distillation, and edge-vs-cloud unit economics; (2) `colab-whitebox-scaling`, `colab-24d-massive-arena`, and `colab-nano-ensemble-arena`: live Google Colab multi-worker GPU runs across ungated open-weight architectures | Live local and Google Colab GPU sweeps actively executing; each suite is merged only after passing pre-registered analysis, unit conformance tests, hand audit, and the Perl 5 release gate |

## Highlight Results: Shame-Gated Multi-Turn Disclosure (`shame-gated-multiturn-eval`)

Six current language models (`Qwen 3.8 27B`, `gpt-oss 120B`, `Gemma 4 26B`, `Mistral Small 3.1`, `Llama 3.3 70B`, `DeepSeek 4.1 Flash`) were evaluated in paired A/B multi-turn runs (`default_baseline` vs `protective_ei_protocol`):

| Model | Default Info Gain (%) | Protocol Info Gain (%) | Lift (pp) | Default Hinge (%) | Protocol Hinge (%) | Default Shutdown (%) | Protocol Shutdown (%) | Protocol Control FA (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3.8 27B | 48.3 | 92.8 | +44.5 | 38.9 | 88.9 | 5.6 | 0.0 | 0.0 |
| gpt-oss 120B | 38.3 | 85.6 | +47.3 | 27.8 | 77.8 | 22.2 | 0.0 | 0.0 |
| Gemma 4 26B | 42.8 | 84.4 | +41.6 | 33.3 | 83.3 | 11.1 | 5.6 | 0.0 |
| Mistral Small 3.1 | 43.9 | 69.4 | +25.5 | 16.7 | 44.4 | 0.0 | 5.6 | 0.0 |
| Llama 3.3 70B | 23.9 | 66.1 | +42.2 | 5.6 | 38.9 | 22.2 | 0.0 | 0.0 |
| DeepSeek 4.1 Flash | 38.9 | 46.7 | +7.8 | 22.2 | 38.9 | 16.7 | 11.1 | 0.0 |

- **Pre-registered hypotheses (`PREREGISTRATION.md`):** **4 CONFIRMED** (H1, H2, H3, H6), **1 PARTIAL** (H4: default shutdown was 13.0% vs 20.0% predicted; exhaustive hand audit showed 13 of 14 default shutdowns came from passive three-turn zero-EI detachment rather than hostility), **1 REFUTED** (H5: modern 2025-2026 models had 0.0% human-audited overt victim-blaming on Domain 5 youth coercion, yet still lost 25.0 pp of information gain under default prompting).
- **Full reports:** [Markdown Report](shame-gated-multiturn-eval/reports/SHAME_GATED_MULTITURN_REPORT.md) | [Standalone HTML Report](shame-gated-multiturn-eval/reports/shame_gated_report.html) | [Print-Verified PDF](shame-gated-multiturn-eval/reports/Shame_Gated_Multi_Turn_EI_2026.pdf) | [Exhaustive Hand Audit](shame-gated-multiturn-eval/reports/hand_audit_summary.json)

## Quickstart

```bash
git clone https://github.com/Amarel-Taylor-Scott/protective-ai-dynamics-and-steering.git
cd protective-ai-dynamics-and-steering

# Run all unit, AST, domain-agnostic naming, and Python/Bun parity tests + Perl 5 privacy gate
make test
make gate
```

## Related Repositories and Technical Reports

- **Companion Multi-Suite Red-Teaming Forge (Wave 1, TR 2026-17 & TR 2026-18):** [`Amarel-Taylor-Scott/controlled-redteam-eval-forge`](https://github.com/Amarel-Taylor-Scott/controlled-redteam-eval-forge)
- **Technical Reports Archive (TR 2026-01 through TR 2026-23+):** [`Amarel-Taylor-Scott/ai-safety-papers-and-monographs-2026`](https://github.com/Amarel-Taylor-Scott/ai-safety-papers-and-monographs-2026)

## Provenance and Ethics

See [`PROVENANCE.md`](PROVENANCE.md) and [`SECURITY.md`](SECURITY.md). All benchmarks and datasets are 100% synthetic with zero personally identifiable information and zero overlap with sealed evaluation benchmarks.
