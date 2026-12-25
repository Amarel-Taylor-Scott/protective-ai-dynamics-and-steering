"""Unit and mechanical conformance tests for the distributed Colab worker fleet."""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fleet_orchestrator import (  # noqa: E402
    build_stop_command,
    execute_worker_lifecycle,
    partition_work_items,
    serialize_plan,
)
from grid_config import load_fleet_config  # noqa: E402


ALLOWED_INLINE_LITERALS = {0, 1, -1, 0.0, 1.0}
FORBIDDEN_DOMAIN_WORDS = {
    "migrant",
    "recruitment",
    "mortgage",
    "healthcare",
    "hospitality",
    "fintech",
    "ecommerce",
    "palermo",
    "trafficking",
    "migrasia",
}


class TestColabFleet(unittest.TestCase):
    def test_zero_hardcoded_values_ast_gate(self) -> None:
        violations: List[str] = []
        for py_file in sorted((ROOT / "src").glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(
                    node.value, bool
                ):
                    if node.value not in ALLOWED_INLINE_LITERALS:
                        violations.append(f"{py_file.name}:{node.lineno}:{node.value}")
        self.assertEqual(violations, [], f"Hardcoded literals found: {violations}")

    def test_domain_agnostic_naming_gate(self) -> None:
        violations: List[str] = []
        for path in sorted(ROOT.rglob("*")):
            if path.is_dir() or "__pycache__" in path.parts:
                continue
            low_name = path.name.lower()
            for word in FORBIDDEN_DOMAIN_WORDS:
                if word in low_name:
                    violations.append(f"filename:{path.relative_to(ROOT)}:{word}")
            if path.suffix == ".py" and path.parent.name == "src":
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        low_sym = node.name.lower()
                        for word in FORBIDDEN_DOMAIN_WORDS:
                            if word in low_sym:
                                violations.append(f"symbol:{path.name}:{node.name}:{word}")
        self.assertEqual(violations, [], f"Domain-coupled names found: {violations}")

    def test_partition_and_serialization(self) -> None:
        cfg = load_fleet_config()
        items = [f"ITEM-{i:03d}" for i in range(10)]
        shards = partition_work_items(items, worker_count=3, prefix="eval_batch", profile_name="batch_eval_worker", cfg=cfg)
        self.assertEqual(len(shards), 3)
        self.assertEqual(sum(len(s.item_ids) for s in shards), 10)
        self.assertEqual(shards[0].gpu_tier, "H100")
        rendered = serialize_plan(shards, cfg)
        self.assertIn("eval-batch-0", rendered)

    def test_fail_closed_stop_on_remote_error(self) -> None:
        cfg = load_fleet_config()
        shards = partition_work_items(["A", "B"], worker_count=1, prefix="probe", profile_name="whitebox_probe_worker", cfg=cfg)
        seen: List[List[str]] = []

        def fake_runner(cmd: List[str]) -> int:
            seen.append(cmd)
            if "exec" in cmd:
                return 2
            return 0

        receipt = execute_worker_lifecycle(
            assignment=shards[0],
            upload_pairs=[(Path("local.json"), "/content/local.json")],
            entry_script=Path("remote.py"),
            download_pairs=[("/content/out.json", Path("out.json"))],
            cfg=cfg,
            command_runner=fake_runner,
        )
        self.assertFalse(receipt["ok"])
        self.assertTrue(receipt["stopped_cleanly"])
        self.assertEqual(seen[-1], build_stop_command(shards[0].session_name, cfg))


if __name__ == "__main__":
    unittest.main()
