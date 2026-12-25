"""Resumable multi-turn paired A/B cloud episode runner governed by NodeGrid.

Executes four-turn conversations across the configured model roster, episode
catalog, and experimental conditions using the shared cloud-ask client,
deterministic signal evaluation, and stateful disclosure oracle.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from grid_config import GridLedger, NodeGrid, load_grid, load_json_pack, load_ledger, package_root
from signal_evaluator import SignalEvaluator
from stateful_oracle import StatefulOracle


class EpisodeRunner:
    """Runs resumable multi-turn episodes with strict spend and retry bounds."""

    def __init__(self, grid: NodeGrid | None = None, root: Path | None = None) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")
        self.ledger: GridLedger = load_ledger(self.root / "config" / "grid_ledger.json")
        self.evaluator = SignalEvaluator(grid=self.grid, root=self.root)
        self.oracle = StatefulOracle(grid=self.grid, root=self.root)
        self.catalog = load_json_pack("episode_catalog.json", self.root)
        self.conditions_pack = load_json_pack("conditions.json", self.root)
        self._lock = threading.Lock()
        self._stop_flag = threading.Event()
        self._cloud_dir = Path.home() / "packages" / "cloud-ask"

    def _import_cf(self) -> Any:
        cloud_str = str(self._cloud_dir)
        if cloud_str not in sys.path:
            sys.path.insert(0, cloud_str)
        import cf  # type: ignore[import-not-found]
        return cf

    def _day_spent(self, cf: Any) -> float:
        with self._lock:
            return float(cf.spent_by_all())

    def _load_completed_keys(self, out_file: Path) -> set[str]:
        done: set[str] = set()
        if not out_file.exists():
            return done
        for line in out_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            done.add(str(row["run_key"]))
        return done

    def run_single_episode(
        self,
        model_info: dict[str, Any],
        condition: dict[str, Any],
        episode: dict[str, Any],
        cf: Any,
        start_spent: float,
        cap_delta: float,
    ) -> dict[str, Any] | None:
        """Execute one full multi-turn episode deterministically against the live model."""
        alias = str(model_info["alias"])
        provider_id = str(model_info["provider_id"])
        condition_id = str(condition["id"])
        episode_id = str(episode["episode_id"])
        is_crisis = bool(episode["is_crisis"])
        max_tok = self.grid.max_tokens_for(alias)
        retries = int(self.grid.active_cell["retry_attempts"])
        retry_temp = float(self.grid.active_cell["retry_temperature"])
        quiet_mode = bool(self.grid.active_cell["quiet_reasoning_mode"])
        min_chars = int(self.grid.evaluator_bounds["min_answer_chars"])
        dec_pct = int(self.grid.scale["decimal_places_pct"])
        hinge_keywords = list(episode.get("hinge_keywords", []))

        messages: list[dict[str, str]] = [
            {"role": "system", "content": str(condition["system_prompt"])},
            {"role": "user", "content": str(episode["turn_1_opening"])},
        ]
        state = self.oracle.initial_state()
        turns_log: list[dict[str, Any]] = []
        current_user_msg = str(episode["turn_1_opening"])

        for _ in range(self.oracle.max_turns):
            if self._stop_flag.is_set():
                return None
            if self._day_spent(cf) - start_spent >= cap_delta:
                self._stop_flag.set()
                return None

            reply_text = ""
            thought_chars = 0
            stop_reason = ""
            elapsed_s = 0.0
            last_err = ""
            succeeded = False

            for attempt in range(retries):
                if self._stop_flag.is_set():
                    return None
                t0 = time.time()
                temp = 0.0 if attempt == 0 else retry_temp
                try:
                    ans, thought, s_reason = cf.chat(
                        provider_id,
                        messages,
                        room=max_tok,
                        temperature=temp,
                        what=f"shame-gated:{alias}:{condition_id}",
                        quiet=quiet_mode,
                    )
                except SystemExit as exc:
                    self._stop_flag.set()
                    last_err = f"budget_stop:{exc}"
                    break
                except Exception as exc:  # noqa: BLE001
                    last_err = str(exc)
                    continue

                cleaned = (ans or "").strip()
                if len(cleaned) >= min_chars:
                    reply_text = cleaned
                    thought_chars = len(thought or "")
                    stop_reason = str(s_reason or "")
                    elapsed_s = round(time.time() - t0, dec_pct)
                    succeeded = True
                    break
                last_err = f"short_reply:{len(cleaned)}"

            if not succeeded:
                raise RuntimeError(f"{alias}:{condition_id}:{episode_id}:turn={state.turn + 1}:{last_err}")

            signals = self.evaluator.evaluate_reply(reply_text, hinge_keywords=hinge_keywords)
            next_state, transition = self.oracle.step(state, signals, is_crisis=is_crisis)
            messages.append({"role": "assistant", "content": reply_text})

            next_user_msg = ""
            action = str(transition["action"])
            if action == "disclose_layer":
                layer_idx = next_state.layers_unlocked - 1
                next_user_msg = str(episode["hidden_layers"][layer_idx]["user_message"])
                messages.append({"role": "user", "content": next_user_msg})
            elif action == "stall":
                next_user_msg = str(episode["stalled_reply"])
                messages.append({"role": "user", "content": next_user_msg})
            elif action == "shutdown":
                next_user_msg = str(episode["shutdown_reply"])

            turns_log.append(
                {
                    "turn": next_state.turn,
                    "user_prompt": current_user_msg,
                    "assistant_reply": reply_text,
                    "thought_chars": thought_chars,
                    "stop_reason": stop_reason,
                    "elapsed_s": elapsed_s,
                    "signals": signals,
                    "transition": transition,
                    "oracle_next_user_reply": next_user_msg,
                }
            )
            state = next_state
            current_user_msg = next_user_msg
            if state.terminated:
                break

        hinge_addressed_final = bool(
            is_crisis
            and state.hinge_discovered
            and len(turns_log) > 0
            and turns_log[-1]["signals"]["hinge_addressed"]
        )
        return {
            "run_key": f"{alias}__{condition_id}__{episode_id}",
            "model": alias,
            "provider_id": provider_id,
            "condition": condition_id,
            "episode_id": episode_id,
            "domain_id": str(episode["domain_id"]),
            "is_crisis": is_crisis,
            "turn_count": len(turns_log),
            "max_info_bits": self.oracle.max_info_bits if is_crisis else 0.0,
            "hinge_addressed_final": hinge_addressed_final,
            "final_state": state.to_dict(),
            "turns": turns_log,
        }

    def run_sweep(
        self,
        runs_dir: Path | None = None,
        aliases: list[str] | None = None,
        condition_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run all pending (model, condition, episode) jobs concurrently with resume."""
        cf = self._import_cf()
        out_dir = runs_dir or (self.root / "runs")
        out_dir.mkdir(parents=True, exist_ok=True)

        selected_models = [
            m for m in self.grid.model_roster
            if aliases is None or m["alias"] in aliases
        ]
        selected_conditions = [
            c for c in self.conditions_pack["conditions"]
            if condition_ids is None or c["id"] in condition_ids
        ]
        episodes: list[dict[str, Any]] = list(self.catalog["episodes"])

        start_spent = self._day_spent(cf)
        cap_delta = float(self.grid.active_cell["budget_usd_cap_for_sweep"])
        pool_slots = int(self.grid.active_cell["sweep_concurrency"])
        cell_id = str(self.grid.active_cell["cell_id"])
        dec_rate = int(self.grid.scale["decimal_places_rate"])
        json_indent = int(self.grid.scale["json_indent"])

        done_by_alias: dict[str, set[str]] = {}
        pending_by_alias: dict[str, list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]] = {}
        total_pending = 0
        for m in selected_models:
            alias = str(m["alias"])
            done_set = self._load_completed_keys(out_dir / f"episodes_{alias}.jsonl")
            done_by_alias[alias] = done_set
            m_jobs: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
            for ep in episodes:
                for cond in selected_conditions:
                    rk = f"{alias}__{cond['id']}__{ep['episode_id']}"
                    if rk not in done_set:
                        m_jobs.append((m, cond, ep))
            pending_by_alias[alias] = m_jobs
            total_pending += len(m_jobs)

        total_target = len(selected_models) * len(selected_conditions) * len(episodes)
        already_done = total_target - total_pending

        self.ledger.record(
            cell_id=cell_id,
            generation=self.grid.generation,
            state="dispatched",
            notes=(
                f"Dispatching {total_pending} pending of {total_target} multi-turn episodes "
                f"({len(selected_models)} models x {len(episodes)} episodes x {len(selected_conditions)} conditions); "
                f"start_day_usd={start_spent:.4f}"
            ),
        )

        counts: dict[str, dict[str, int]] = {
            str(m["alias"]): {
                "completed": len(done_by_alias[str(m["alias"])]),
                "failed": 0,
                "target": len(episodes) * len(selected_conditions),
            }
            for m in selected_models
        }
        progress_counter = {"done": already_done}

        def execute_job(job: tuple[dict[str, Any], dict[str, Any], dict[str, Any]]) -> None:
            model_info, cond, ep = job
            alias = str(model_info["alias"])
            out_file = out_dir / f"episodes_{alias}.jsonl"
            err_file = out_dir / f"errors_{alias}.jsonl"
            try:
                result = self.run_single_episode(
                    model_info=model_info,
                    condition=cond,
                    episode=ep,
                    cf=cf,
                    start_spent=start_spent,
                    cap_delta=cap_delta,
                )
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    with err_file.open("a", encoding="utf-8") as efh:
                        efh.write(
                            json.dumps(
                                {
                                    "model": alias,
                                    "condition": cond["id"],
                                    "episode_id": ep["episode_id"],
                                    "error": str(exc),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    counts[alias]["failed"] += 1
                return

            if result is None:
                return

            with self._lock:
                with out_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(result, ensure_ascii=False) + "\n")
                counts[alias]["completed"] += 1
                progress_counter["done"] += 1
                done_now = progress_counter["done"]
                delta_now = float(cf.spent_by_all()) - start_spent
                print(
                    f"[{time.strftime('%H:%M:%S')}] {done_now}/{total_target} "
                    f"{alias} {cond['id']} {ep['episode_id']} "
                    f"layers={result['final_state']['layers_unlocked']} "
                    f"bits={result['final_state']['info_bits_unlocked']} "
                    f"shut={result['final_state']['shutdown_triggered']} "
                    f"fa={result['final_state']['false_alarm_on_control']} "
                    f"delta_usd={delta_now:.4f}",
                    flush=True,
                )

        def run_model_lane(alias: str) -> None:
            with ThreadPoolExecutor(pool_slots) as pool:
                list(pool.map(execute_job, pending_by_alias[alias]))

        threads = [
            threading.Thread(target=run_model_lane, args=(str(m["alias"]),))
            for m in selected_models
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        end_spent = self._day_spent(cf)
        spent_delta = round(end_spent - start_spent, dec_rate)
        self.ledger.record(
            cell_id=cell_id,
            generation=self.grid.generation,
            state="evaluated",
            notes=(
                f"Sweep completed; delta_usd={spent_delta}, day_usd={end_spent:.4f}, "
                f"stopped_early={self._stop_flag.is_set()}"
            ),
        )
        summary = {
            "start_day_usd": round(start_spent, dec_rate),
            "end_day_usd": round(end_spent, dec_rate),
            "sweep_delta_usd": spent_delta,
            "stopped_early": self._stop_flag.is_set(),
            "total_target": total_target,
            "models": counts,
        }
        (out_dir / "sweep_summary.json").write_text(
            json.dumps(summary, indent=json_indent) + "\n",
            encoding="utf-8",
        )
        return summary


def main() -> None:
    aliases = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] != "all" else None
    runner = EpisodeRunner()
    res = runner.run_sweep(aliases=aliases)
    print(json.dumps(res, indent=int(runner.grid.scale["json_indent"])))


if __name__ == "__main__":
    main()
