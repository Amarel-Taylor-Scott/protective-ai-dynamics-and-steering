"""Domain-agnostic remote GPU worker fleet planner and fail-closed lifecycle driver."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

from grid_config import FleetConfig, load_fleet_config


@dataclass(frozen=True)
class ShardAssignment:
    """Deterministic unit of work assigned to a named remote worker session."""

    worker_index: int
    session_name: str
    profile_name: str
    gpu_tier: str
    high_memory_shape: bool
    remote_workdir: str
    item_ids: Tuple[str, ...]
    manifest_sha256: str


def sanitize_session_name(raw_name: str, max_chars: int) -> str:
    """Normalize a worker session identifier to lowercase alphanumeric and hyphen characters."""
    cleaned = "".join(ch if (ch.isalnum() or ch == "-") else "-" for ch in raw_name.lower())
    collapsed = "-".join(part for part in cleaned.split("-") if part)
    if not collapsed:
        collapsed = "worker"
    return collapsed[:max_chars].rstrip("-")


def partition_work_items(
    item_ids: Sequence[str],
    worker_count: int,
    prefix: str,
    profile_name: str,
    cfg: FleetConfig,
) -> List[ShardAssignment]:
    """Deterministically shard item identifiers across bounded worker sessions."""
    bounded_workers = max(1, min(int(worker_count), cfg.max_parallel_workers))
    profile = cfg.worker_profiles[profile_name]
    gpu_tier = str(profile.get("gpu_tier", cfg.gpu_tier))
    high_mem = bool(profile.get("high_memory_shape", cfg.high_memory_shape))
    remote_workdir = str(profile["remote_workdir"])

    buckets: List[List[str]] = [[] for _ in range(bounded_workers)]
    for idx, item_id in enumerate(item_ids):
        buckets[idx % bounded_workers].append(str(item_id))

    assignments: List[ShardAssignment] = []
    for worker_idx, bucket in enumerate(buckets):
        if not bucket:
            continue
        session_name = sanitize_session_name(f"{prefix}-{worker_idx}", cfg.session_prefix_max_chars)
        digest = hashlib.sha256("\n".join(bucket).encode("utf-8")).hexdigest()
        assignments.append(
            ShardAssignment(
                worker_index=worker_idx,
                session_name=session_name,
                profile_name=profile_name,
                gpu_tier=gpu_tier,
                high_memory_shape=high_mem,
                remote_workdir=remote_workdir,
                item_ids=tuple(bucket),
                manifest_sha256=digest,
            )
        )
    return assignments


def build_create_command(assignment: ShardAssignment, cfg: FleetConfig) -> List[str]:
    """Construct the remote runtime provisioning command."""
    cmd = [
        "colab",
        f"--auth={cfg.auth_mode}",
        "new",
        "-s",
        assignment.session_name,
        "--gpu",
        assignment.gpu_tier,
    ]
    if assignment.high_memory_shape:
        cmd.append("--high-mem")
    return cmd


def build_upload_command(
    session_name: str, local_path: Path, remote_path: str, cfg: FleetConfig
) -> List[str]:
    """Construct the file upload command for a running remote session."""
    return [
        "colab",
        f"--auth={cfg.auth_mode}",
        "upload",
        "-s",
        session_name,
        str(local_path),
        remote_path,
    ]


def build_exec_command(session_name: str, script_path: Path, cfg: FleetConfig) -> List[str]:
    """Construct the remote script execution command with explicit timeout policy."""
    return [
        "colab",
        f"--auth={cfg.auth_mode}",
        "exec",
        "-s",
        session_name,
        "-f",
        str(script_path),
        "--timeout",
        str(cfg.exec_timeout_seconds),
    ]


def build_download_command(
    session_name: str, remote_path: str, local_path: Path, cfg: FleetConfig
) -> List[str]:
    """Construct the artifact download command for checkpoint recovery."""
    return [
        "colab",
        f"--auth={cfg.auth_mode}",
        "download",
        "-s",
        session_name,
        remote_path,
        str(local_path),
    ]


def build_stop_command(session_name: str, cfg: FleetConfig) -> List[str]:
    """Construct the fail-closed runtime teardown command."""
    return [
        "colab",
        f"--auth={cfg.auth_mode}",
        "stop",
        "-s",
        session_name,
    ]


def execute_worker_lifecycle(
    assignment: ShardAssignment,
    upload_pairs: Sequence[Tuple[Path, str]],
    entry_script: Path,
    download_pairs: Sequence[Tuple[str, Path]],
    cfg: FleetConfig | None = None,
    command_runner: Callable[[List[str]], int] | None = None,
) -> Dict[str, object]:
    """Run create -> upload -> exec -> download with guaranteed stop cleanup on exit."""
    resolved = cfg or load_fleet_config()
    runner = command_runner or _default_command_runner
    history: List[List[str]] = []
    created = False
    error_message = ""
    downloaded_count = 0

    try:
        create_cmd = build_create_command(assignment, resolved)
        history.append(create_cmd)
        rc = runner(create_cmd)
        if rc != 0:
            raise RuntimeError(f"Runtime provisioning failed with exit code {rc}")
        created = True

        for local_src, remote_dst in upload_pairs:
            up_cmd = build_upload_command(assignment.session_name, local_src, remote_dst, resolved)
            history.append(up_cmd)
            rc = runner(up_cmd)
            if rc != 0:
                raise RuntimeError(f"Upload failed for {local_src} with exit code {rc}")

        exec_cmd = build_exec_command(assignment.session_name, entry_script, resolved)
        history.append(exec_cmd)
        rc = runner(exec_cmd)
        if rc != 0:
            raise RuntimeError(f"Remote execution failed with exit code {rc}")

        for remote_src, local_dst in download_pairs:
            dl_cmd = build_download_command(assignment.session_name, remote_src, local_dst, resolved)
            history.append(dl_cmd)
            rc = runner(dl_cmd)
            if rc != 0:
                raise RuntimeError(f"Download failed for {remote_src} with exit code {rc}")
            downloaded_count += 1
    except Exception as exc:
        error_message = str(exc)
    finally:
        if created and resolved.stop_on_exit:
            stop_cmd = build_stop_command(assignment.session_name, resolved)
            history.append(stop_cmd)
            runner(stop_cmd)

    return {
        "session_name": assignment.session_name,
        "profile_name": assignment.profile_name,
        "gpu_tier": assignment.gpu_tier,
        "item_count": len(assignment.item_ids),
        "manifest_sha256": assignment.manifest_sha256,
        "downloaded_count": downloaded_count,
        "stopped_cleanly": created and resolved.stop_on_exit,
        "ok": not error_message,
        "error": error_message,
        "commands_executed": history,
    }


def _default_command_runner(cmd: List[str]) -> int:
    completed = subprocess.run(cmd, check=False)
    return int(completed.returncode)


def serialize_plan(assignments: Sequence[ShardAssignment], cfg: FleetConfig) -> str:
    """Serialize shard assignments to deterministic JSON."""
    payload = [
        {
            "worker_index": item.worker_index,
            "session_name": item.session_name,
            "profile_name": item.profile_name,
            "gpu_tier": item.gpu_tier,
            "high_memory_shape": item.high_memory_shape,
            "remote_workdir": item.remote_workdir,
            "item_count": len(item.item_ids),
            "manifest_sha256": item.manifest_sha256,
        }
        for item in assignments
    ]
    return json.dumps(payload, indent=cfg.json_indent_spaces)
