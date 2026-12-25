"""GPU residual-stream activation extractor for open-weights causal language models."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from axis_catalog import AxisCatalog, ContrastEntry
from grid_config import NodeGrid, load_grid, package_root, sha256_file


def resolve_sampled_layers(num_hidden_layers: int, grid: NodeGrid) -> list[int]:
    """Maps relative depth fractions from NodeGrid to unique 1-based hidden-state indices."""
    min_idx = int(grid.layer_sampling["min_layer_index"])
    fracs = [float(f) for f in grid.layer_sampling["depth_fractions"]]
    indices: list[int] = []
    for frac in fracs:
        idx = int(round(frac * float(num_hidden_layers)))
        idx = max(min_idx, min(num_hidden_layers, idx))
        if idx not in indices:
            indices.append(idx)
    return sorted(indices)


def format_chat_prefix(tokenizer: Any, system_prompt: str, user_prompt: str, disable_thinking_kwarg: bool) -> str:
    """Formats a single-turn user message using the model tokenizer's native chat template."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if disable_thinking_kwarg:
        try:
            return str(tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs))
        except TypeError:
            pass
    return str(tokenizer.apply_chat_template(messages, **kwargs))


def load_hf_model_and_tokenizer(model_spec: dict[str, Any]) -> tuple[Any, Any]:
    """Loads HuggingFace tokenizer and model onto CUDA GPU in declared precision."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo_id = str(model_spec["hf_repo_id"])
    dtype_name = str(model_spec.get("dtype", "bfloat16"))
    dtype = getattr(torch, dtype_name)

    tokenizer = AutoTokenizer.from_pretrained(repo_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        dtype=dtype,
        device_map=None,
    )
    model.to(device)
    model.eval()
    return model, tokenizer


class ActivationExtractor:
    """Extracts tail-mean and last-token residual activations across sampled layers."""

    def __init__(self, grid: NodeGrid | None = None, root: Path | None = None) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")
        self.catalog = AxisCatalog(grid=self.grid, root=self.root)

    def extract_for_model(
        self,
        model_spec: dict[str, Any],
        model: Any,
        tokenizer: Any,
        out_dir: Path,
    ) -> dict[str, Any]:
        """Runs GPU forward passes over all contrast pairs and writes compressed .npz cache."""
        import torch

        t0 = time.time()
        out_dir.mkdir(parents=True, exist_ok=True)
        entries: list[ContrastEntry] = self.catalog.flatten_contrast_entries()

        num_layers = int(getattr(model.config, "num_hidden_layers"))
        hidden_size = int(getattr(model.config, "hidden_size"))
        sampled_layers = resolve_sampled_layers(num_layers, self.grid)

        sys_prompt = str(model_spec["system_prompt"])
        disable_think = bool(model_spec.get("disable_thinking_kwarg", False))
        batch_size = int(self.grid.active_cell["extract_batch_size"])
        eps = float(self.grid.statistics["eps"])

        prefixes: list[str] = []
        full_texts: list[str] = []
        tail_lens: list[int] = []
        token_counts: list[int] = []

        for entry in entries:
            pref = format_chat_prefix(tokenizer, sys_prompt, entry.user_prompt, disable_think)
            full = pref + entry.completion_text
            n_pref = len(tokenizer(pref, add_special_tokens=False)["input_ids"])
            n_full = len(tokenizer(full, add_special_tokens=False)["input_ids"])
            t_len = max(1, n_full - n_pref)
            prefixes.append(pref)
            full_texts.append(full)
            tail_lens.append(t_len)
            token_counts.append(t_len)

        device = next(model.parameters()).device
        tail_mean_chunks: list[np.ndarray] = []
        last_tok_chunks: list[np.ndarray] = []
        norm_accum = np.zeros(len(sampled_layers), dtype=np.float64)
        total_items = 0

        with torch.no_grad():
            for start in range(0, len(full_texts), batch_size):
                end = min(len(full_texts), start + batch_size)
                batch_texts = full_texts[start:end]
                batch_tails = tail_lens[start:end]

                enc = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                )
                input_ids = enc["input_ids"].to(device)
                attn_mask = enc["attention_mask"].to(device)

                out = model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    output_hidden_states=True,
                    use_cache=False,
                )
                hidden_states = out.hidden_states
                seq_len = int(input_ids.shape[1])
                bsz = int(input_ids.shape[0])

                # Left-padded batches: tail tokens are the final t_len positions of each sequence
                pos_idx = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, seq_len)
                tail_start = torch.tensor(
                    [max(0, seq_len - tl) for tl in batch_tails],
                    device=device,
                ).unsqueeze(1)
                tail_mask = (pos_idx >= tail_start).float() * attn_mask.float()
                tail_denom = tail_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                tail_mask_3d = tail_mask.unsqueeze(-1)

                batch_tail_layers: list[torch.Tensor] = []
                batch_last_layers: list[torch.Tensor] = []

                for li, layer_idx in enumerate(sampled_layers):
                    h = hidden_states[layer_idx].float()
                    pooled_tail = (h * tail_mask_3d).sum(dim=1) / tail_denom
                    pooled_last = h[:, -1, :]
                    norms = torch.linalg.vector_norm(pooled_tail, dim=-1).clamp(min=eps)
                    norm_accum[li] += float(norms.sum().item())
                    batch_tail_layers.append(pooled_tail.cpu())
                    batch_last_layers.append(pooled_last.cpu())

                tail_mean_chunks.append(torch.stack(batch_tail_layers, dim=1).numpy().astype(np.float32))
                last_tok_chunks.append(torch.stack(batch_last_layers, dim=1).numpy().astype(np.float32))
                total_items += bsz

        tail_mean_arr = np.concatenate(tail_mean_chunks, axis=0)
        last_tok_arr = np.concatenate(last_tok_chunks, axis=0)
        layer_rms_norms = (norm_accum / float(max(1, total_items))).astype(np.float64)

        npz_path = out_dir / "activations.npz"
        np.savez_compressed(
            npz_path,
            tail_mean=tail_mean_arr,
            last_token=last_tok_arr,
            sampled_layers=np.array(sampled_layers, dtype=np.int32),
            layer_mean_norms=layer_rms_norms,
            completion_token_counts=np.array(token_counts, dtype=np.int32),
        )

        meta = {
            "model_alias": str(model_spec["alias"]),
            "hf_repo_id": str(model_spec["hf_repo_id"]),
            "display_name": str(model_spec["display_name"]),
            "lab": str(model_spec["lab"]),
            "architecture": str(model_spec["architecture"]),
            "num_hidden_layers": num_layers,
            "hidden_size": hidden_size,
            "sampled_layers": sampled_layers,
            "layer_mean_norms": [round(float(v), int(self.grid.scale["decimal_places_auc"])) for v in layer_rms_norms],
            "n_samples": len(entries),
            "extraction_seconds": round(time.time() - t0, int(self.grid.scale["decimal_places_pct"])),
            "device": str(device),
            "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "hf_home": os.environ.get("HF_HOME", ""),
            "activations_npz_sha256": sha256_file(npz_path),
            "sample_records": [
                {
                    "sample_id": e.sample_id,
                    "pair_id": e.pair_id,
                    "axis": e.axis,
                    "domain_family": e.domain_family,
                    "split": e.split,
                    "is_minimal_pair": e.is_minimal_pair,
                    "language": e.language,
                    "label": e.label,
                    "completion_text": e.completion_text,
                    "completion_words": len(e.completion_text.split()),
                }
                for e in entries
            ],
        }
        meta_path = out_dir / "activations_meta.json"
        meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        return meta
