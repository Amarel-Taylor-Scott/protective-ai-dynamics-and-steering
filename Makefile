.PHONY: all build test gate reproduce clean

SUITES := $(wildcard */tests) $(wildcard adapters/*/tests)

all: build test gate

build:
	@echo "[build] Checking Python, Bun, Perl, and native build toolchains..."
	@python3 --version
	@perl -v | head -n 2
	@if [ -d human-dynamics-eval-matrix/cpp_matrix ]; then \
		mkdir -p human-dynamics-eval-matrix/bin && \
		g++ -O3 -std=c++20 human-dynamics-eval-matrix/cpp_matrix/world_matrix_forge.cpp -o human-dynamics-eval-matrix/bin/world_matrix_forge; \
	fi
	@if [ -d human-dynamics-eval-matrix/rust_verifier ]; then \
		cargo build --release --manifest-path human-dynamics-eval-matrix/rust_verifier/Cargo.toml && \
		mkdir -p human-dynamics-eval-matrix/bin && \
		cp human-dynamics-eval-matrix/rust_verifier/target/release/matrix24_verifier human-dynamics-eval-matrix/bin/matrix24_verifier && \
		(cd human-dynamics-eval-matrix && python3 -c 'import sys; sys.path.insert(0, "src"); from matrix_pipeline import MatrixPipeline; mp = MatrixPipeline(); mp.run_native_forge(); mp.run_native_verifier(); mp.build_duckdb_warehouse()'); \
	fi

test:
	@set -e; \
	for tdir in $(SUITES); do \
		suite=$${tdir%/tests}; \
		echo "=== Testing $$suite ==="; \
		(cd "$$suite" && python3 -m unittest discover -s tests -v); \
	done

gate:
	@echo "=== Running Perl 5 privacy and hygiene release gate ==="
	@perl perl_audit/release_gate.pl .

reproduce: build test gate
	@echo "=== Verification complete across all staged suites ==="

clean:
	@rm -rf */__pycache__ */src/__pycache__ */tests/__pycache__ */bin human-dynamics-eval-matrix/rust_verifier/target human-dynamics-eval-matrix/artifacts/worlds_100k.tsv human-dynamics-eval-matrix/artifacts/corpus_24d_12000.jsonl human-dynamics-eval-matrix/artifacts/worlds_100k.duckdb
