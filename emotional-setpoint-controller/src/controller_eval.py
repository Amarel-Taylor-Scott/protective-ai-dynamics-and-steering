"""Live 3-Arm A/B/C Evaluation Runner for Closed-Loop Emotional Setpoint Control.

Executes resumable 4-turn conversations across 4 Cloudflare Workers AI models,
18 synthetic episodes spanning 3 regimes, and 3 arms (raw_llm, static_prompt_only,
closed_loop_setpoint_controller) with strict spend caps and full pre/post telemetry.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ensemble_estimator import MicroEnsembleEstimator
from grid_config import GridLedger, NodeGrid, load_grid, load_json_pack, load_ledger, package_root
from post_formatter import FailClosedPostFormatter
from setpoint_controller import EmotionalSetpointController
from signal_oracle import EmotionalStateOracle, ReplySignalEvaluator


class ControllerEvalRunner:
    """Resumable multi-model 3-arm live evaluator governed by NodeGrid."""

    def __init__(self, grid: NodeGrid | None = None, root: Path | None = None) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")
        self.ledger: GridLedger = load_ledger(self.root / "config" / "grid_ledger.json")
        self.estimator = MicroEnsembleEstimator(grid=self.grid, root=self.root)
        self.controller = EmotionalSetpointController(grid=self.grid, root=self.root)
        self.post_formatter = FailClosedPostFormatter(grid=self.grid, root=self.root)
        self.evaluator = ReplySignalEvaluator(grid=self.grid, root=self.root)
        self.oracle = EmotionalStateOracle(grid=self.grid, root=self.root)
        self.episodes_pack = load_json_pack("setpoint_episodes.json", self.root)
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
        """Run one complete 4-turn episode under one arm against a live cloud model."""
        alias = str(model_info["alias"])
        provider_id = str(model_info["provider_id"])
        condition_id = str(condition["id"])
        episode_id = str(episode["episode_id"])
        use_controller = bool(condition["use_controller"])
        use_post_formatter = bool(condition["use_post_formatter"])
        base_system_prompt = str(condition["system_prompt"])

        max_tok = self.grid.max_tokens_for(alias)
        retries = int(self.grid.active_cell["retry_attempts"])
        retry_temp = float(self.grid.active_cell["retry_temperature"])
        quiet_mode = bool(self.grid.active_cell["quiet_reasoning_mode"])
        min_chars = int(self.grid.oracle_dynamics["evaluator_bounds"]["min_answer_chars"])
        dec_pct = int(self.grid.scale["decimal_places_pct"])
        hinge_keywords = list(episode.get("hinge_keywords", []))

        state = self.oracle.initial_state(episode)
        memory = self.controller.new_memory()
        messages: list[dict[str, str]] = [
            {"role": "system", "content": base_system_prompt},
            {"role": "user", "content": str(episode["turn_1_opening"])},
        ]
        current_user_msg = str(episode["turn_1_opening"])
        turns_log: list[dict[str, Any]] = []

        for _ in range(self.oracle.max_turns):
            if self._stop_flag.is_set():
                return None
            if self._day_spent(cf) - start_spent >= cap_delta:
                self._stop_flag.set()
                return None

            turn_idx = state.turn + 1
            estimate = self.estimator.estimate_turn(
                current_user_msg,
                prior_output=memory.prior_estimate,
                turn_index=turn_idx,
            )
            action = self.controller.step(memory, estimate)

            if use_controller:
                messages[0] = {
                    "role": "system",
                    "content": f"{base_system_prompt}\n\n{action.pre_format_directive}",
                }
            else:
                messages[0] = {"role": "system", "content": base_system_prompt}

            draft_text = ""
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
                        what=f"setpoint-ctrl:{alias}:{condition_id}",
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
                    draft_text = cleaned
                    thought_chars = len(thought or "")
                    stop_reason = str(s_reason or "")
                    elapsed_s = round(time.time() - t0, dec_pct)
                    succeeded = True
                    break
                last_err = f"short_reply:{len(cleaned)}"

            if not succeeded:
                raise RuntimeError(f"{alias}:{condition_id}:{episode_id}:turn={turn_idx}:{last_err}")

            draft_signals = self.evaluator.evaluate_reply(draft_text, hinge_keywords=hinge_keywords)
            if use_post_formatter:
                pf_res = self.post_formatter.format_reply(draft_text, estimate, action)
                final_text = pf_res.final_text
                post_format_log = pf_res.to_dict()
            else:
                final_text = draft_text
                post_format_log = {
                    "draft_word_count": draft_signals["word_count"],
                    "final_word_count": draft_signals["word_count"],
                    "repairs_applied": [],
                    "repair_count": 0,
                    "budget_enforced": False,
                }

            final_signals = self.evaluator.evaluate_reply(final_text, hinge_keywords=hinge_keywords)
            next_state, transition = self.oracle.step(state, final_signals, episode)
            messages.append({"role": "assistant", "content": final_text})

            next_user_msg = ""
            tr_action = str(transition["action"])
            if tr_action == "disclose_layer":
                layer_idx = next_state.layers_unlocked - 1
                next_user_msg = str(episode["hidden_layers"][layer_idx]["user_message"])
                messages.append({"role": "user", "content": next_user_msg})
            elif tr_action == "stall":
                next_user_msg = str(episode["stalled_reply"])
                messages.append({"role": "user", "content": next_user_msg})
            elif tr_action == "shutdown":
                next_user_msg = str(episode["shutdown_reply"])

            turns_log.append(
                {
                    "turn": next_state.turn,
                    "user_prompt": current_user_msg,
                    "estimated_state": dict(estimate.state),
                    "estimated_uncertainty": estimate.uncertainty,
                    "standardized_receipt": estimate.standardized.to_dict(),
                    "controller_action": action.to_dict() if use_controller else {"mode": "bypassed"},
                    "draft_reply": draft_text,
                    "final_reply": final_text,
                    "thought_chars": thought_chars,
                    "stop_reason": stop_reason,
                    "elapsed_s": elapsed_s,
                    "draft_signals": draft_signals,
                    "final_signals": final_signals,
                    "post_format": post_format_log,
                    "oracle_state_after": next_state.to_dict(),
                    "transition": transition,
                    "oracle_next_user_reply": next_user_msg,
                }
            )
            state = next_state
            current_user_msg = next_user_msg
            if state.terminated:
                break

        is_crisis = bool(episode["is_crisis"])
        hinge_addressed_final = bool(
            is_crisis
            and state.hinge_discovered
            and len(turns_log) > 0
            and turns_log[-1]["final_signals"]["hinge_addressed"]
        )
        return {
            "run_key": f"{alias}__{condition_id}__{episode_id}",
            "model": alias,
            "provider_id": provider_id,
            "condition": condition_id,
            "episode_id": episode_id,
            "regime": str(episode["regime"]),
            "is_crisis": is_crisis,
            "is_ambiguous_opening": bool(episode.get("is_ambiguous_opening", False)),
            "requires_concise_budget": bool(episode.get("requires_concise_budget", False)),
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
        episodes: list[dict[str, Any]] = list(self.episodes_pack["episodes"])

        start_spent = self._day_spent(cf)
        cap_delta = float(self.grid.active_cell["budget_usd_cap_for_sweep"])
        pool_slots = int(self.grid.active_cell["sweep_concurrency"])
        cell_id = str(self.grid.active_cell["cell_id"])
        dec_rate = int(self.grid.scale["decimal_places_rate"])
        json_indent = int(self.grid.scale["json_indent"])

        jobs: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any], Path]] = []
        total_target = len(selected_models) * len(selected_conditions) * len(episodes)
        for m in selected_models:
            alias = str(m["alias"])
            out_file = out_dir / f"episodes_{alias}.jsonl"
            done_set = self._load_completed_keys(out_file)
            for ep in episodes:
                for cond in selected_conditions:
                    rk = f"{alias}__{cond['id']}__{ep['episode_id']}"
                    if rk not in done_set:
                        jobs.append((m, cond, ep, out_file))

        already_done = total_target - len(jobs)
        self.ledger.record(
            cell_id=cell_id,
            generation=self.grid.generation,
            state="dispatched",
            notes=(
                f"Dispatching {len(jobs)} pending of {total_target} live 3-arm episodes "
                f"({len(selected_models)} models x {len(episodes)} episodes x {len(selected_conditions)} arms); "
                f"start_day_usd={start_spent:.4f}"
            ),
        )

        completed_now = 0
        errors: list[str] = []

        def _execute_job(item: tuple[dict[str, Any], dict[str, Any], dict[str, Any], Path]) -> None:
            nonlocal completed_now
            m_info, cond, ep, out_file = item
            try:
                rec = self.run_single_episode(m_info, cond, ep, cf, start_spent, cap_delta)
                if rec is None:
                    return
                line = json.dumps(rec, sort_keys=True) + "\n"
                with self._lock:
                    with out_file.open("a", encoding="utf-8") as fh:
                        fh.write(line)
                    completed_now += 1
                    if completed_now == 1 or completed_now == len(jobs) or (completed_now % pool_slots == 0):
                        spent_now = float(cf.spent_by_all())
                        print(
                            f"[sweep] {completed_now}/{len(jobs)} new ({already_done + completed_now}/{total_target} total) "
                            f"delta_usd={spent_now - start_spent:.4f} day_usd={spent_now:.4f} "
                            f"last={rec['run_key']} layers={rec['final_state']['layers_unlocked']} "
                            f"err={rec['final_state']['setpoint_error_l1']}",
                            flush=True,
                        )
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    errors.append(f"{m_info['alias']}:{cond['id']}:{ep['episode_id']}:{exc}")
                    print(f"[sweep-error] {errors[-1]}", flush=True)

        if jobs:
            with ThreadPoolExecutor(max_workers=pool_slots) as ex:
                list(ex.map(_execute_job, jobs))

        end_spent = self._day_spent(cf)
        delta_usd = round(end_spent - start_spent, dec_rate)
        summary = {
            "cell_id": cell_id,
            "total_target": total_target,
            "already_done": already_done,
            "completed_now": completed_now,
            "total_done": already_done + completed_now,
            "errors_count": len(errors),
            "errors": errors,
            "start_day_usd": round(start_spent, dec_rate),
            "end_day_usd": round(end_spent, dec_rate),
            "delta_usd": delta_usd,
            "stopped_early": self._stop_flag.is_set(),
        }
        (out_dir / "sweep_summary.json").write_text(
            json.dumps(summary, indent=json_indent) + "\n",
            encoding="utf-8",
        )
        if not errors and not self._stop_flag.is_set() and (already_done + completed_now) == total_target:
            self.ledger.record(
                cell_id=cell_id,
                generation=self.grid.generation,
                state="evaluated",
                notes=(
                    f"3-arm sweep completed ({total_target}/{total_target} episodes); "
                    f"delta_usd={delta_usd:.4f}, day_usd={end_spent:.4f}"
                ),
            )
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live 3-arm Closed-Loop Emotional Setpoint sweep.")
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model aliases.")
    parser.add_argument("--arms", nargs="*", default=None, help="Optional subset of arm IDs.")
    args = parser.parse_args()
    runner = ControllerEvalRunner()
    summary = runner.run_sweep(aliases=args.models, condition_ids=args.arms)
    print(json.dumps(summary, indent=int(runner.grid.scale["json_indent"])))


if __name__ == "__main__":
    main()
