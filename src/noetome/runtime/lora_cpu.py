"""Bounded, dependency-free W2 adaptation on a pinned tiny ReLU MLP."""
from __future__ import annotations

import math
import os
from pathlib import Path

from ..contracts import (ValidationError, _bound_bytes, _decode, _fields, _integer,
                         _model_bundle, read_bytes, validate_inputs)
from .execution import run_worker
from .lora import _sha256, _write_artifact
from .lora_artifact import LORA_ADAPTER_SCHEMA, encode_lora_adapter, load_lora_adapter
from .lora_eval import evaluate_pair
from .offline_receipts import _sha256 as _require_digest
from .session import _fresh_directory, _json

# shortcut: tiny dense numeric regression only; larger workloads need separate admission.
_MEMORY_LIMIT = 128 * 1024 * 1024


def _positive(value, maximum, field):
    if type(value) not in (int, float) or not 0 < value <= maximum:
        raise ValidationError(f"{field}: expected a number in (0, {maximum}]")
    return value


def _load_spec(path, expected):
    _require_digest(expected, "expected fit specification SHA-256")
    raw = read_bytes(path, max_bytes=65_536)
    if _sha256(raw) != expected:
        raise ValidationError("fit specification SHA-256 mismatch")
    spec = _decode(raw)
    _fields(spec, {"schema", "model", "train", "held_out", "epochs", "learning_rate",
                   "min_relative_reduction", "budgets"}, "CPU LoRA spec")
    if spec["schema"] != "noetome.lora-cpu.v1":
        raise ValidationError("unsupported CPU LoRA schema")
    model_path, model_raw = _bound_bytes(path, spec["model"])
    model, weights = _model_bundle(model_path, model_raw)
    dims = model["geometry"]
    for option, ceiling in (("learning_rate", 1), ("min_relative_reduction", 1)):
        _positive(spec[option], ceiling, option)
    _integer(spec["epochs"], 1, 256, "epochs")
    splits = {}
    for name, cap in (("train", 64), ("held_out", 16)):
        rows = spec[name]
        if type(rows) is not list or not 1 <= len(rows) <= cap:
            raise ValidationError(f"{name}: expected 1 to {cap} rows")
        pairs = []
        for row in rows:
            _fields(row, {"input", "target"}, name)
            x = tuple(validate_inputs(row["input"], dims["input_size"]))
            y = tuple(validate_inputs(row["target"], dims["output_size"]))
            pairs.append((x, y))
        splits[name] = pairs
    if {x for x, _ in splits["train"]} & {x for x, _ in splits["held_out"]}:
        raise ValidationError("train and held_out inputs must be disjoint")
    budgets = spec["budgets"]
    _fields(budgets, {"max_forwards", "max_output_bytes", "timeout_seconds"}, "CPU LoRA budgets")
    _integer(budgets["max_forwards"], 1, 4160, "max_forwards")
    _integer(budgets["max_output_bytes"], 2048, 32_768, "max_output_bytes")
    _positive(budgets["timeout_seconds"], 30, "timeout_seconds")
    if dims["output_size"] * len(splits["held_out"]) > 256:
        raise ValidationError("held-out output geometry exceeds reply bound")
    return spec, model, weights, splits


def _hidden(weights, x):
    return tuple(max(0, math.fsum(w * v for w, v in zip(row, x)) + bias)
                 for row, bias in zip(weights["w1"], weights["b1"]))


def _predict(weights, hidden, a=None, b=None):
    base = tuple(math.fsum(w * v for w, v in zip(row, hidden)) + bias
                 for row, bias in zip(weights["w2"], weights["b2"]))
    if a is None:
        return base
    projection = math.fsum(w * v for w, v in zip(a, hidden))
    return tuple(y + v * projection for y, v in zip(base, b))


def _work(spec, weights, splits, checkpoint, adapter):
    h, o = len(weights["w1"]), len(weights["w2"])
    if adapter is None:
        a, b = [0.125] * h, [0.0] * o
        step = 2 * spec["learning_rate"] / (len(splits["train"]) * o)
        for _ in range(spec["epochs"]):
            ga, gb = [0.0] * h, [0.0] * o
            for x, target in splits["train"]:
                hidden = _hidden(weights, x)
                error = [p - y for p, y in zip(_predict(weights, hidden, a, b), target)]
                projected_input = math.fsum(w * v for w, v in zip(a, hidden))
                projected_error = math.fsum(w * v for w, v in zip(b, error))
                for j, v in enumerate(hidden):
                    ga[j] += v * projected_error
                for j, v in enumerate(error):
                    gb[j] += v * projected_input
            a = [p - step * g for p, g in zip(a, ga)]
            b = [p - step * g for p, g in zip(b, gb)]
            if not all(math.isfinite(v) for v in (*a, *b)):
                raise ValidationError("nonfinite adapter factors during fit")
        adapter = {"schema": LORA_ADAPTER_SCHEMA, "rank": 1, "scale": 1,
                   "base_sha256": checkpoint, "a": [a], "b": [[v] for v in b]}
        encode_lora_adapter(adapter)
    else:
        a, b = adapter["a"][0], [row[0] for row in adapter["b"]]

    def base(x):
        return _predict(weights, _hidden(weights, x))

    evaluation = evaluate_pair(
        splits["held_out"], baseline=base, restore=base,
        candidate=lambda x: _predict(weights, _hidden(weights, x), a, b),
        sham=lambda x: _predict(weights, _hidden(weights, x), a, [0.0] * o),
        min_relative_reduction=spec["min_relative_reduction"],
    )
    return {"adapter": adapter, "evaluation": evaluation}


def run_cpu_lora(spec_path, output_dir, *, expected_spec_sha256, adapter_path=None,
                 expected_adapter_sha256=None):
    """Fit or independently reload an unmerged adapter; retain only bounded local evidence."""
    if (adapter_path is None) != (expected_adapter_sha256 is None):
        raise ValidationError("adapter path and digest must be supplied together")
    spec, model, weights, splits = _load_spec(spec_path, expected_spec_sha256)
    budgets = spec["budgets"]
    checkpoint = model["checkpoint"]["sha256"]
    adapter = None
    if adapter_path is not None:
        dims = model["geometry"]
        adapter = load_lora_adapter(adapter_path, expected_sha256=expected_adapter_sha256,
                                    base_sha256=checkpoint, input_dim=dims["hidden_size"],
                                    output_dim=dims["output_size"])
    train = spec["epochs"] * len(splits["train"]) if adapter is None else 0
    held_out = 4 * len(splits["held_out"])
    if train + held_out > budgets["max_forwards"]:
        raise ValidationError("forward budget insufficient for fit and controls")
    if len(_json(str(Path(output_dir).resolve()))) > 512:
        raise ValidationError("output directory path exceeds receipt size limit")
    output, fd = _fresh_directory(output_dir)
    try:
        worker = run_worker(_work, spec, weights, splits, checkpoint, adapter,
                            timeout_seconds=budgets["timeout_seconds"], memory_bytes=_MEMORY_LIMIT)
        result = {"schema": "noetome.lora-cpu-result.v1", "output_dir": str(output),
                  "status": worker.status, "reason": worker.error,
                  "execution_boundary": {"cleanup_confirmed": worker.cleanup_confirmed,
                                         "memory_enforcement": worker.memory_enforcement},
                  "budgets": {**budgets, "worker_address_space_bytes": _MEMORY_LIMIT},
                  "forwards": {"train": None, "held_out": None},
                  "identity": {"sha256_spec": expected_spec_sha256, "sha256_model": spec["model"]["sha256"],
                               "sha256_checkpoint": checkpoint, "sha256_input_adapter": expected_adapter_sha256},
                  "backend": {"device": "cpu", "threads": 1, "implementation": "stdlib"},
                  "model_debt": ["Tiny JSON ReLU MLP and unmerged rank-one W2 adapter only.",
                                 "No GPU, Transformer, or general-model validity claim."],
                  "publication": {"state": "local-only", "qihse_published": False}, "artifacts": []}
        adapter_raw = None
        if worker.status == "completed":
            result["forwards"] = {"train": train, "held_out": held_out}
            try:
                _load_spec(spec_path, expected_spec_sha256)
                if adapter is not None:
                    load_lora_adapter(adapter_path, expected_sha256=expected_adapter_sha256,
                                      base_sha256=checkpoint, input_dim=dims["hidden_size"],
                                      output_dim=dims["output_size"])
            except (ValidationError, OSError) as exc:
                result.update(status="failed", reason=f"input integrity changed: {str(exc)[:200]}")
            else:
                result["evaluation"] = worker.value["evaluation"]
                if not result["evaluation"]["quality_passed"]:
                    result.update(status="failed", reason="held-out quality or reset control did not pass")
                elif adapter is None:
                    adapter_raw = encode_lora_adapter(worker.value["adapter"])
                    result["artifacts"].append({"path": "adapter.json", "bytes": len(adapter_raw),
                                                "sha256": _sha256(adapter_raw)})
        terminal = _json(result)
        if len(terminal) + len(adapter_raw or b"") > budgets["max_output_bytes"]:
            result.update(status="partial", reason="output byte budget exceeded", artifacts=[])
            result.pop("evaluation", None)
            adapter_raw, terminal = None, _json(result)
        if len(terminal) > budgets["max_output_bytes"]:
            raise ValidationError("terminal receipt exceeds output byte budget")
        if adapter_raw is not None:
            _write_artifact(fd, "adapter.json", adapter_raw)
        _write_artifact(fd, "result.pending", terminal)
        os.replace("result.pending", "result.json", src_dir_fd=fd, dst_dir_fd=fd)
        os.fsync(fd)
        return result
    finally:
        os.close(fd)
