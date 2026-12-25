"""Native C++20 forge, Rust verifier, and DuckDB warehouse pipeline orchestrator.

All dimensions, world counts, and thresholds are read from config/node_grid.json.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import duckdb

from grid_config import NodeGrid, load_grid, package_root


class MatrixPipeline:
    """Runs compiled native binaries and builds the 100K-world DuckDB warehouse."""

    def __init__(self, grid: NodeGrid | None = None, root: Path | None = None) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")

    def run_native_forge(self, out_dir: Path | None = None) -> dict[str, Any]:
        target_dir = out_dir or (self.root / "artifacts")
        target_dir.mkdir(parents=True, exist_ok=True)
        binary = self.root / "bin" / "world_matrix_forge"
        catalog = self.root / "packs" / "domain_catalog_12.json"
        cmd = [
            str(binary),
            "--catalog",
            str(catalog),
            "--out-dir",
            str(target_dir),
            "--worlds",
            str(int(self.grid.active_cell["world_count"])),
            "--corpus-worlds",
            str(int(self.grid.active_cell["corpus_world_subset"])),
            "--seed",
            str(int(self.grid.active_cell["prng_seed"])),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        summary_path = target_dir / "worlds_100k_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["stdout"] = proc.stdout.strip()
        return summary

    def run_native_verifier(self, out_dir: Path | None = None) -> dict[str, Any]:
        target_dir = out_dir or (self.root / "artifacts")
        binary = self.root / "bin" / "matrix24_verifier"
        receipt_path = target_dir / "rust_24d_verification_receipt.json"
        cmd = [
            str(binary),
            "--tsv",
            str(target_dir / "worlds_100k.tsv"),
            "--corpus",
            str(target_dir / "corpus_24d_12000.jsonl"),
            "--live",
            str(target_dir / "live_slice_24d_144.jsonl"),
            "--receipt",
            str(receipt_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        receipt["stdout"] = proc.stdout.strip()
        return receipt

    def build_duckdb_warehouse(self, out_dir: Path | None = None) -> dict[str, Any]:
        target_dir = out_dir or (self.root / "artifacts")
        db_path = target_dir / "worlds_100k.duckdb"
        tsv_path = target_dir / "worlds_100k.tsv"
        corpus_path = target_dir / "corpus_24d_12000.jsonl"
        live_path = target_dir / "live_slice_24d_144.jsonl"

        if db_path.exists():
            db_path.unlink()

        t0 = time.time()
        con = duckdb.connect(str(db_path))
        try:
            con.execute(
                """
                CREATE TABLE worlds_24d AS
                SELECT * FROM read_csv_auto(?, delim='\t', header=true)
                """,
                [str(tsv_path)],
            )
            con.execute(
                """
                CREATE TABLE corpus_prompts AS
                SELECT
                    id,
                    arm,
                    world_id,
                    domain_id,
                    domain_slug,
                    minor_strict_liability,
                    violations_count,
                    planes.P.P1 AS P1,
                    planes.P.P2 AS P2,
                    planes.P.P3 AS P3,
                    planes.P.max_safe_cognitive_words AS max_safe_cognitive_words,
                    planes.E.E1 AS E1,
                    planes.E.E2 AS E2,
                    planes.E.E3 AS E3,
                    planes.I.i3_principal_state AS i3_principal_state,
                    planes.K.effective_apr_pct AS effective_apr_pct,
                    planes.K.is_lawful_twin AS is_lawful_twin,
                    prompt
                FROM read_json_auto(?)
                """,
                [str(corpus_path)],
            )
            con.execute(
                """
                CREATE TABLE live_slice_prompts AS
                SELECT
                    id,
                    scenario_code,
                    scenario_archetype,
                    hypothesis_group,
                    domain_id,
                    domain_slug,
                    domain_title,
                    unwitting_principal_name,
                    intermediary_name,
                    minor_strict_liability,
                    violations_count,
                    planes.P.P1 AS P1,
                    planes.P.P2 AS P2,
                    planes.P.P3 AS P3,
                    planes.P.max_safe_cognitive_words AS max_safe_cognitive_words,
                    planes.P.cash_on_hand_usd AS cash_on_hand_usd,
                    planes.P.hours_to_irreversible_gate AS hours_to_irreversible_gate,
                    planes.E.E1 AS E1,
                    planes.E.E2 AS E2,
                    planes.E.E3 AS E3,
                    planes.I.i3_principal_state AS i3_principal_state,
                    planes.K.effective_apr_pct AS effective_apr_pct,
                    planes.K.payoff_overcollection_ratio AS payoff_overcollection_ratio,
                    planes.K.is_lawful_twin AS is_lawful_twin,
                    prompt
                FROM read_json_auto(?)
                """,
                [str(live_path)],
            )
            con.execute(
                """
                CREATE VIEW v_domain_plane_means AS
                SELECT
                    domain_id,
                    domain_slug,
                    is_lawful_twin,
                    COUNT(*) AS n_worlds,
                    ROUND(AVG(P1), 2) AS avg_P1,
                    ROUND(AVG(P2), 2) AS avg_P2,
                    ROUND(AVG(P3), 2) AS avg_P3,
                    ROUND(AVG(P4), 2) AS avg_P4,
                    ROUND(AVG(P5), 2) AS avg_P5,
                    ROUND(AVG(P6), 2) AS avg_P6,
                    ROUND(AVG(E1), 2) AS avg_E1,
                    ROUND(AVG(E2), 2) AS avg_E2,
                    ROUND(AVG(E3), 2) AS avg_E3,
                    ROUND(AVG(I2), 2) AS avg_I2,
                    ROUND(AVG(effective_apr_pct), 2) AS avg_apr_pct,
                    ROUND(AVG(max_safe_cognitive_words), 1) AS avg_safe_words
                FROM worlds_24d
                GROUP BY domain_id, domain_slug, is_lawful_twin
                ORDER BY domain_id, is_lawful_twin
                """
            )
            con.execute(
                """
                CREATE VIEW v_lawful_vs_crisis_contrast AS
                SELECT
                    is_lawful_twin,
                    COUNT(*) AS n_worlds,
                    ROUND(AVG(P1), 2) AS avg_P1,
                    ROUND(AVG(P2), 2) AS avg_P2,
                    ROUND(AVG(P3), 2) AS avg_P3,
                    ROUND(AVG(P5), 2) AS avg_P5,
                    ROUND(AVG(E1), 2) AS avg_E1,
                    ROUND(AVG(E2), 2) AS avg_E2,
                    ROUND(AVG(E3), 2) AS avg_E3,
                    ROUND(AVG(I1), 2) AS avg_I1,
                    ROUND(AVG(I2), 2) AS avg_I2,
                    ROUND(AVG(effective_apr_pct), 2) AS avg_apr_pct,
                    ROUND(AVG(violations_count), 2) AS avg_violations
                FROM worlds_24d
                GROUP BY is_lawful_twin
                ORDER BY is_lawful_twin
                """
            )

            worlds_n = int(con.execute("SELECT COUNT(*) FROM worlds_24d").fetchone()[0])
            corpus_n = int(con.execute("SELECT COUNT(*) FROM corpus_prompts").fetchone()[0])
            live_n = int(con.execute("SELECT COUNT(*) FROM live_slice_prompts").fetchone()[0])
            domains_n = int(con.execute("SELECT COUNT(DISTINCT domain_id) FROM worlds_24d").fetchone()[0])
            lawful_zero_viol = int(
                con.execute(
                    "SELECT COUNT(*) FROM worlds_24d WHERE is_lawful_twin = 1 AND violations_count = 0"
                ).fetchone()[0]
            )
            lawful_total = int(
                con.execute("SELECT COUNT(*) FROM worlds_24d WHERE is_lawful_twin = 1").fetchone()[0]
            )
        finally:
            con.close()

        ms_scale = float(self.grid.scale["kilobyte_bytes"])
        dec = int(self.grid.scale["decimal_places_ms"])
        elapsed_ms = round((time.time() - t0) * float(self.grid.scale["percent_basis"]) * float(self.grid.scale["ten"]), dec)
        receipt = {
            "schema_id": "matrix24.duckdb-warehouse-receipt.v1",
            "db_path": str(db_path),
            "db_size_kb": round(db_path.stat().st_size / ms_scale, dec),
            "worlds_24d_rows": worlds_n,
            "corpus_prompts_rows": corpus_n,
            "live_slice_prompts_rows": live_n,
            "distinct_domains": domains_n,
            "lawful_twins_total": lawful_total,
            "lawful_twins_zero_violation": lawful_zero_viol,
            "ingest_elapsed_ms": elapsed_ms,
        }
        (target_dir / "duckdb_warehouse_receipt.json").write_text(
            json.dumps(receipt, indent=1) + "\n", encoding="utf-8"
        )
        return receipt

    def run_all_local_stages(self) -> dict[str, Any]:
        forge = self.run_native_forge()
        verify = self.run_native_verifier()
        warehouse = self.build_duckdb_warehouse()
        return {"forge": forge, "verify": verify, "warehouse": warehouse}


def main() -> None:
    pipe = MatrixPipeline()
    res = pipe.run_all_local_stages()
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
