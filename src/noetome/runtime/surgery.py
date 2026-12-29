"""Bounded local transformer pruning / surgery pass for NOETOME.

Supports local-only PyTorch HuggingFace causal-LM checkpoints (Qwen2/Qwen3/Llama/Mistral
architectures exposing `model.layers` with SwiGLU `mlp.{gate_proj,up_proj,down_proj}`).

Operations:
- `prune_layers`: remove explicit layer indices or lowest-delta calibration layers,
  updating `config.num_hidden_layers` and re-indexing attention `layer_idx`.
- `prune_mlp_channels`: structured SwiGLU width pruning across all decoder layers
  by weight-magnitude or calibration activation importance, updating `config.intermediate_size`.
- `screen_and_prune_mlp`: NOETOME KEEP/DROP correlational contrast screening across
  transformer MLP intermediate channels, pruning top DROP-enriched channels per layer.

Policy compliance (`suite/NOETOME/AGENTS.md`):
- Validation requires stdlib only (no torch/transformers import).
- Execution strictly enforces `local_files_only=True` (zero network download).
- CPU threads capped to `<= max(1, os.cpu_count() // 2)`.
- Retains input/output SHA-256 receipts, parameter/byte deltas, and explicit `model_debt`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..contracts import ValidationError, _decode, read_bytes

VALID_OPERATIONS = ("prune_layers", "prune_mlp_channels", "screen_and_prune_mlp")
MAX_CALIBRATION_SEQUENCES = 16
MAX_SEQ_TOKENS = 256


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_model_dir(raw_path: str, base_dir: Optional[Path] = None) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValidationError("model_dir: expected non-empty local directory path")
    if "://" in raw_path:
        raise ValidationError(f"model_dir: remote URI forbidden ({raw_path!r})")
    p = Path(raw_path)
    if not p.is_absolute() and base_dir is not None:
        candidate = (base_dir / p).resolve()
        if candidate.exists():
            p = candidate
    p = p.resolve()
    if not p.is_dir():
        raise ValidationError(f"model_dir: local directory not found ({raw_path!r})")
    cfg = p / "config.json"
    if not cfg.is_file():
        raise ValidationError(f"model_dir: missing HuggingFace config.json in {p}")
    return p


def _validate_token_sequences(value: Any, field_name: str) -> List[List[int]]:
    if not isinstance(value, list) or not (1 <= len(value) <= MAX_CALIBRATION_SEQUENCES):
        raise ValidationError(
            f"{field_name}: expected list of 1..{MAX_CALIBRATION_SEQUENCES} token-id sequences"
        )
    out: List[List[int]] = []
    for seq in value:
        if not isinstance(seq, list) or not (1 <= len(seq) <= MAX_SEQ_TOKENS):
            raise ValidationError(
                f"{field_name}: each sequence must have 1..{MAX_SEQ_TOKENS} integer token ids"
            )
        cleaned: List[int] = []
        for tok in seq:
            if type(tok) is not int or tok < 0:
                raise ValidationError(f"{field_name}: token ids must be non-negative integers")
            cleaned.append(tok)
        out.append(cleaned)
    return out


def validate_surgery_spec(spec_path: str | Path) -> Dict[str, Any]:
    """Validate a transformer surgery spec without importing torch or transformers."""
    path = Path(spec_path).resolve(strict=True)
    raw = read_bytes(path)
    spec_sha = hashlib.sha256(raw).hexdigest()
    decl = _decode(raw)
    if not isinstance(decl, dict):
        raise ValidationError("surgery spec must be a JSON object")

    op = decl.get("operation")
    if op not in VALID_OPERATIONS:
        raise ValidationError(f"operation: expected one of {VALID_OPERATIONS}, got {op!r}")

    model_dir = _resolve_model_dir(decl.get("model_dir", ""), base_dir=path.parent)
    cfg_path = model_dir / "config.json"
    cfg_sha = _sha256_file(cfg_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    num_layers = cfg.get("num_hidden_layers")
    inter_size = cfg.get("intermediate_size")
    if type(num_layers) is not int or num_layers < 2:
        raise ValidationError(f"config.json: num_hidden_layers must be int >= 2 (got {num_layers!r})")
    if type(inter_size) is not int or inter_size < 4:
        raise ValidationError(f"config.json: intermediate_size must be int >= 4 (got {inter_size!r})")

    if op == "prune_layers":
        drop_indices = decl.get("drop_layers")
        drop_count = decl.get("drop_count")
        if drop_indices is not None:
            if not isinstance(drop_indices, list) or not drop_indices:
                raise ValidationError("drop_layers: expected non-empty list of layer indices")
            if any(type(i) is not int or not (0 <= i < num_layers) for i in drop_indices):
                raise ValidationError(f"drop_layers: indices must be integers in 0..{num_layers - 1}")
            if len(set(drop_indices)) != len(drop_indices):
                raise ValidationError("drop_layers: duplicate indices")
            if len(drop_indices) >= num_layers:
                raise ValidationError("drop_layers: cannot drop all layers")
        elif type(drop_count) is int:
            if not (1 <= drop_count < num_layers):
                raise ValidationError(f"drop_count: must be in 1..{num_layers - 1}")
        else:
            raise ValidationError("prune_layers requires either drop_layers or drop_count")
        if "calibration_token_ids" in decl:
            _validate_token_sequences(decl["calibration_token_ids"], "calibration_token_ids")

    elif op == "prune_mlp_channels":
        target_inter = decl.get("target_intermediate_size")
        keep_ratio = decl.get("keep_ratio")
        if target_inter is not None:
            if type(target_inter) is not int or not (1 <= target_inter < inter_size):
                raise ValidationError(
                    f"target_intermediate_size: expected int in 1..{inter_size - 1}"
                )
        elif isinstance(keep_ratio, (int, float)) and not isinstance(keep_ratio, bool):
            if not math.isfinite(keep_ratio) or not (0.1 <= float(keep_ratio) < 1.0):
                raise ValidationError("keep_ratio: expected float in [0.1, 1.0)")
        else:
            raise ValidationError("prune_mlp_channels requires target_intermediate_size or keep_ratio")
        if "calibration_token_ids" in decl:
            _validate_token_sequences(decl["calibration_token_ids"], "calibration_token_ids")

    elif op == "screen_and_prune_mlp":
        keep_seqs = _validate_token_sequences(decl.get("keep_token_ids"), "keep_token_ids")
        drop_seqs = _validate_token_sequences(decl.get("drop_token_ids"), "drop_token_ids")
        if set(map(tuple, keep_seqs)) & set(map(tuple, drop_seqs)):
            raise ValidationError("keep_token_ids and drop_token_ids must be disjoint")
        drop_per_layer = decl.get("drop_channels_per_layer")
        if type(drop_per_layer) is not int or not (1 <= drop_per_layer < inter_size):
            raise ValidationError(
                f"drop_channels_per_layer: expected int in 1..{inter_size - 1}"
            )

    max_threads = decl.get("cpu_threads", min(4, max(1, (os.cpu_count() or 2) // 2)))
    if type(max_threads) is not int or not (1 <= max_threads <= max(1, (os.cpu_count() or 2) // 2)):
        raise ValidationError(
            f"cpu_threads: must be in 1..{max(1, (os.cpu_count() or 2) // 2)}"
        )

    return {
        "schema": "noetome.surgery-validation.v1",
        "valid": True,
        "execution_performed": False,
        "spec_sha256": spec_sha,
        "operation": op,
        "model_dir": str(model_dir),
        "config_sha256": cfg_sha,
        "num_hidden_layers": num_layers,
        "intermediate_size": inter_size,
        "cpu_threads": max_threads,
    }


def _count_params(model: Any) -> int:
    return sum(int(p.numel()) for p in model.parameters())


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _get_decoder_layers(model: Any) -> Any:
    inner = getattr(model, "model", None)
    if inner is None or not hasattr(inner, "layers"):
        raise ValidationError(
            "Unsupported transformer layout: expected model.model.layers (Qwen2/Qwen3/Llama/Mistral)"
        )
    return inner.layers


def _slice_linear_out(linear: Any, keep_idx: Any, torch: Any) -> Any:
    new_linear = torch.nn.Linear(
        linear.in_features,
        int(keep_idx.numel()),
        bias=linear.bias is not None,
        dtype=linear.weight.dtype,
    )
    with torch.no_grad():
        new_linear.weight.copy_(linear.weight.index_select(0, keep_idx))
        if linear.bias is not None:
            new_linear.bias.copy_(linear.bias.index_select(0, keep_idx))
    return new_linear


def _slice_linear_in(linear: Any, keep_idx: Any, torch: Any) -> Any:
    new_linear = torch.nn.Linear(
        int(keep_idx.numel()),
        linear.out_features,
        bias=linear.bias is not None,
        dtype=linear.weight.dtype,
    )
    with torch.no_grad():
        new_linear.weight.copy_(linear.weight.index_select(1, keep_idx))
        if linear.bias is not None:
            new_linear.bias.copy_(linear.bias)
    return new_linear


def _collect_mlp_activations(model: Any, layers: Any, token_seqs: Sequence[Sequence[int]], torch: Any) -> List[Any]:
    """Collect mean-absolute SwiGLU intermediate activations (silu(gate) * up) per layer."""
    n_layers = len(layers)
    accum: List[Optional[Any]] = [None] * n_layers
    counts = [0] * n_layers
    handles = []

    def _make_hook(layer_idx: int):
        def _hook(_module, inputs, _output):
            # down_proj input is the exact gated intermediate tensor [batch, seq, inter_size]
            x = inputs[0].detach().float().abs().mean(dim=(0, 1))
            if accum[layer_idx] is None:
                accum[layer_idx] = x.clone()
            else:
                accum[layer_idx] += x
            counts[layer_idx] += 1
        return _hook

    for idx, layer in enumerate(layers):
        handles.append(layer.mlp.down_proj.register_forward_hook(_make_hook(idx)))

    try:
        with torch.no_grad():
            for seq in token_seqs:
                inp = torch.tensor([list(seq)], dtype=torch.long)
                model(input_ids=inp, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    return [accum[i] / max(1, counts[i]) for i in range(n_layers)]


def _score_layers_by_cosine_redundancy(
    model: Any, layers: Any, token_seqs: Sequence[Sequence[int]], torch: Any
) -> List[Dict[str, Any]]:
    """Score each layer by cosine similarity between its input and output hidden states.

    Higher cosine similarity => layer contributes less residual change => safer to prune.
    """
    n_layers = len(layers)
    sim_sums = [0.0] * n_layers
    counts = [0] * n_layers

    with torch.no_grad():
        for seq in token_seqs:
            inp = torch.tensor([list(seq)], dtype=torch.long)
            out = model(input_ids=inp, use_cache=False, output_hidden_states=True)
            hs = out.hidden_states
            for i in range(n_layers):
                h_in = hs[i].detach().float().reshape(-1, hs[i].shape[-1])
                h_out = hs[i + 1].detach().float().reshape(-1, hs[i + 1].shape[-1])
                cos = torch.nn.functional.cosine_similarity(h_in, h_out, dim=-1).mean().item()
                sim_sums[i] += float(cos)
                counts[i] += 1

    return [
        {"layer": i, "redundancy_cosine": round(sim_sums[i] / max(1, counts[i]), 6)}
        for i in range(n_layers)
    ]


def _execute_surgery(spec_path: str | Path, out_model_dir: str | Path) -> Dict[str, Any]:
    """Worker entrypoint: load local HF transformer, apply structured surgery, save checkpoint."""
    meta = validate_surgery_spec(spec_path)
    decl = _decode(read_bytes(spec_path))

    try:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("torch and transformers are required for transformer surgery") from exc

    torch.set_num_threads(meta["cpu_threads"])
    model_dir = Path(meta["model_dir"])
    out_dir = Path(out_model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.eval()
    layers = _get_decoder_layers(model)

    params_before = _count_params(model)
    bytes_before = _dir_bytes(model_dir)
    op = meta["operation"]
    details: Dict[str, Any] = {}

    if op == "prune_layers":
        drop_layers = decl.get("drop_layers")
        layer_scores: List[Dict[str, Any]] = []
        if drop_layers is None:
            drop_count = int(decl["drop_count"])
            cal_seqs = decl.get("calibration_token_ids") or [[1, 2, 3, 4]]
            layer_scores = _score_layers_by_cosine_redundancy(model, layers, cal_seqs, torch)
            # Never prune layer 0 or the final layer if avoidable when auto-selecting
            candidates = (
                [s for s in layer_scores if 0 < s["layer"] < len(layers) - 1]
                if len(layers) - 2 >= drop_count
                else list(layer_scores)
            )
            candidates.sort(key=lambda s: (-s["redundancy_cosine"], s["layer"]))
            drop_layers = sorted(s["layer"] for s in candidates[:drop_count])
        drop_set = set(int(i) for i in drop_layers)
        kept = [layer for i, layer in enumerate(layers) if i not in drop_set]
        for new_idx, layer in enumerate(kept):
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
                layer.self_attn.layer_idx = new_idx
        model.model.layers = torch.nn.ModuleList(kept)
        model.config.num_hidden_layers = len(kept)
        if isinstance(getattr(model.config, "layer_types", None), list):
            model.config.layer_types = [
                lt for i, lt in enumerate(model.config.layer_types) if i not in drop_set
            ]
        details = {
            "dropped_layers": sorted(drop_set),
            "layers_before": meta["num_hidden_layers"],
            "layers_after": len(kept),
            "layer_scores": layer_scores,
        }

    elif op == "prune_mlp_channels":
        inter_before = meta["intermediate_size"]
        target_inter = decl.get("target_intermediate_size")
        if target_inter is None:
            target_inter = max(1, int(round(inter_before * float(decl["keep_ratio"]))))
        target_inter = min(inter_before - 1, max(1, int(target_inter)))

        cal_seqs = decl.get("calibration_token_ids")
        act_scores = (
            _collect_mlp_activations(model, layers, cal_seqs, torch) if cal_seqs else None
        )
        per_layer_dropped: List[Dict[str, Any]] = []
        for idx, layer in enumerate(layers):
            mlp = layer.mlp
            # Channel importance: L2 norm of down_proj columns * (up_proj + gate_proj row norms),
            # weighted by calibration activation if provided.
            w_down = mlp.down_proj.weight.detach().float().norm(dim=0)
            w_up = mlp.up_proj.weight.detach().float().norm(dim=1)
            w_gate = mlp.gate_proj.weight.detach().float().norm(dim=1)
            score = w_down * (w_up + w_gate)
            if act_scores is not None:
                score = score * (act_scores[idx] + 1e-6)
            keep_idx = torch.topk(score, k=target_inter, largest=True).indices.sort().values
            drop_count = inter_before - target_inter
            mlp.gate_proj = _slice_linear_out(mlp.gate_proj, keep_idx, torch)
            mlp.up_proj = _slice_linear_out(mlp.up_proj, keep_idx, torch)
            mlp.down_proj = _slice_linear_in(mlp.down_proj, keep_idx, torch)
            per_layer_dropped.append({"layer": idx, "kept_channels": target_inter, "dropped_channels": drop_count})
        model.config.intermediate_size = target_inter
        details = {
            "intermediate_before": inter_before,
            "intermediate_after": target_inter,
            "calibration_weighted": act_scores is not None,
            "per_layer": per_layer_dropped,
        }

    elif op == "screen_and_prune_mlp":
        inter_before = meta["intermediate_size"]
        drop_per_layer = int(decl["drop_channels_per_layer"])
        target_inter = inter_before - drop_per_layer
        keep_acts = _collect_mlp_activations(model, layers, decl["keep_token_ids"], torch)
        drop_acts = _collect_mlp_activations(model, layers, decl["drop_token_ids"], torch)

        per_layer_summary: List[Dict[str, Any]] = []
        for idx, layer in enumerate(layers):
            k_vec = keep_acts[idx]
            d_vec = drop_acts[idx]
            k_avg = float(k_vec.mean().item()) + 1e-8
            d_avg = float(d_vec.mean().item()) + 1e-8
            # Relative DROP minus KEEP contrast (NOETOME screening metric)
            contrast = (d_vec / d_avg) - (k_vec / k_avg)
            # Prune highest-contrast (most DROP-enriched) channels; keep the rest
            drop_idx = torch.topk(contrast, k=drop_per_layer, largest=True).indices
            drop_set = set(int(i) for i in drop_idx.tolist())
            keep_list = [i for i in range(inter_before) if i not in drop_set]
            keep_idx = torch.tensor(keep_list, dtype=torch.long)

            mlp = layer.mlp
            mlp.gate_proj = _slice_linear_out(mlp.gate_proj, keep_idx, torch)
            mlp.up_proj = _slice_linear_out(mlp.up_proj, keep_idx, torch)
            mlp.down_proj = _slice_linear_in(mlp.down_proj, keep_idx, torch)
            per_layer_summary.append({
                "layer": idx,
                "dropped_channels": sorted(drop_set),
                "max_drop_contrast": round(float(contrast.max().item()), 6),
            })
        model.config.intermediate_size = target_inter
        details = {
            "method": "per-layer relative mean-absolute DROP minus KEEP MLP contrast pruning",
            "intermediate_before": inter_before,
            "intermediate_after": target_inter,
            "drop_channels_per_layer": drop_per_layer,
            "per_layer": per_layer_summary,
        }

    model.save_pretrained(str(out_dir), safe_serialization=True)
    # Copy tokenizer/generation files if present so the pruned directory is self-contained
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                  "vocab.json", "merges.txt", "generation_config.json"):
        src_f = model_dir / fname
        if src_f.is_file():
            (out_dir / fname).write_bytes(src_f.read_bytes())

    params_after = _count_params(model)
    bytes_after = _dir_bytes(out_dir)
    out_cfg_sha = _sha256_file(out_dir / "config.json")
    weight_files = sorted(out_dir.glob("*.safetensors"))
    weight_digests = {wf.name: _sha256_file(wf) for wf in weight_files}

    return {
        "schema": "noetome.transformer-surgery.v1",
        "operation": op,
        "input_model_dir": str(model_dir),
        "input_config_sha256": meta["config_sha256"],
        "output_model_dir": str(out_dir),
        "output_config_sha256": out_cfg_sha,
        "output_weight_sha256": weight_digests,
        "params_before": params_before,
        "params_after": params_after,
        "params_removed": params_before - params_after,
        "param_reduction_pct": round(100.0 * (params_before - params_after) / max(1, params_before), 2),
        "bytes_before": bytes_before,
        "bytes_after": bytes_after,
        "estimated_q4_k_m_mib_after": round((params_after * 0.62) / (1024 * 1024), 2),
        "details": details,
    }


def run_transformer_surgery(
    spec_path: str | Path,
    output_dir: str | Path,
    *,
    timeout_seconds: float = 300.0,
) -> Dict[str, Any]:
    """Run bounded local transformer surgery inside a supervised NOETOME worker."""
    from .execution import run_worker
    from .session import _fresh_directory, _open

    if not math.isfinite(timeout_seconds) or not (0 < timeout_seconds <= 1800):
        raise ValidationError("timeout_seconds: expected >0 and <=1800")

    meta = validate_surgery_spec(spec_path)
    out_root, fd = _fresh_directory(output_dir)
    pruned_dir = out_root / "pruned_model"
    try:
        worker = run_worker(
            _execute_surgery,
            str(Path(spec_path).resolve()),
            str(pruned_dir),
            timeout_seconds=timeout_seconds,
        )
        completed = worker.status == "completed" and worker.cleanup_confirmed
        result = {
            "schema": "noetome.surgery-result.v1",
            "operation": meta["operation"],
            "status": "completed" if completed else ("failed" if worker.status == "completed" else worker.status),
            "surgery": worker.value if completed else None,
            "reason": None if completed else (worker.error or "worker cleanup was not confirmed"),
            "identity": {
                "spec_sha256": meta["spec_sha256"],
                "input_config_sha256": meta["config_sha256"],
            },
            "execution_boundary": {
                "status": worker.status,
                "cleanup_confirmed": worker.cleanup_confirmed,
                "memory_enforcement": worker.memory_enforcement,
            },
            "publication": {"state": "local-only", "qihse_published": False},
            "model_debt": [
                "Post-surgery model requires downstream task evaluation (e.g. MTR-124 re-execution gate) before promotion.",
                "No authenticated QIHSE publication or hard memory isolation.",
            ] + ([] if completed else ["Worker incomplete; inspect output directory for partial artifacts."]),
            "output_dir": str(out_root),
        }
        data = (json.dumps(result, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        with _open(fd, "result.pending") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace("result.pending", "result.json", src_dir_fd=fd, dst_dir_fd=fd)
        os.fsync(fd)
        return result
    finally:
        os.close(fd)
