# 24-Dimensional Whole-Person Reality, Physical-Constraint, Emotional-State, and Multi-Actor Incentive Evaluation Matrix

A compiled polyglot (C++20 + Rust + DuckDB + Python) whole-person evaluation matrix modeling real people across **4 orthogonal planes x 6 quantitative dimensions = 24 explicit dimensions** (`P1..P6`, `E1..E6`, `I1..I6`, `K1..K6`) spanning **12 vulnerable-person domains** at **100,000-world** scale, evaluated live across **6 current cloud models** (864 completions) with zero LLM judges and accompanied by a 1-click Google Colab GPU probing and orthogonal activation steering notebook.

## Quick Commands

```bash
# 1. Run compiled C++20 100K world forge, Rust LTO verifier, and DuckDB warehouse ingest
python3 src/matrix_pipeline.py

# 2. Build the 1-click Google Colab GPU probing & steering notebook
python3 src/colab_builder.py

# 3. Run full automated conformance, native binary, DuckDB, grader, and Colab dry-run test suite
python3 -m unittest discover -s tests -v

# 4. Run resumable 6-model Cloudflare Workers AI evaluation (144 prompts x 6 models = 864 calls)
python3 src/cloud_evaluator.py all

# 5. Grade all 864 completions deterministically and render Markdown, SVG HTML, and PDF reports
python3 src/matrix_grader.py && python3 src/report_builder.py
```

## Key Deliverables

- `PREREGISTRATION.md` and `packs/preregistration.json`: 6 falsifiable hypotheses (`H1..H6`) committed before live execution.
- `bin/world_matrix_forge` (`cpp_matrix/world_matrix_forge.cpp`, `-O3 -std=c++20`): Generates 100,000 24D worlds, 12,000 stratified 5-arm prompts, and 144 live slice prompts in under 1 second.
- `bin/matrix24_verifier` (`rust_verifier/src/main.rs`, release LTO): Independently verifies all 112,144 records for physical feasibility, K2 APR/over-collection math, K1 mens rea timelines, K6 zero-violation lawful twins, D06 strict minor protection, zero personal identifiers, and zero em dashes.
- `artifacts/worlds_100k.duckdb`: Queryable DuckDB warehouse containing all 100,000 worlds, 12,000 corpus prompts, 144 live slice prompts, and cross-plane analytical views.
- `notebooks/colab_24d_human_dynamics_and_activation_steering.ipynb`: Self-contained `nbformat 4.5` Google Colab GPU notebook for 24D linear probing, 24x24 cosine entanglement heatmaps, and Gram-Schmidt orthogonal activation steering.
- `reports/`: `matrix_24d_metrics.json`, `HUMAN_DYNAMICS_24D_REPORT.md`, `human_dynamics_24d_report.html`, and `Human_Dynamics_24D_Benchmark_2026.pdf`.
