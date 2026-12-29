"""Bounded, independent contracts for the local tiny-MLP fixture backend."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from pathlib import Path, PureWindowsPath

MAX_JSON_BYTES = 1_048_576
MAX_DIMENSION = 64
MAX_PARAMETERS = 16_384
MAX_ABS_VALUE = 1_000_000
BACKEND = "torch-tiny-mlp-v1"


class ValidationError(ValueError):
    """Invalid, unsupported, or unbound local artifact."""


def _fields(value, fields, where):
    if type(value) is not dict or set(value) != set(fields):
        raise ValidationError(f"{where}: expected exactly {', '.join(sorted(fields))}")


def _integer(value, low, high, where):
    if type(value) is not int or not low <= value <= high:
        raise ValidationError(f"{where}: expected integer in [{low}, {high}]")
    return value


def _number(value, where):
    if type(value) not in (int, float) or abs(value) > MAX_ABS_VALUE or not math.isfinite(value):
        raise ValidationError(f"{where}: expected finite number with magnitude <= {MAX_ABS_VALUE}")
    return value


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValidationError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _constant(value):
    raise ValidationError(f"nonfinite JSON constant: {value}")


def read_bytes(path, max_bytes=MAX_JSON_BYTES):
    """Read only a bounded regular file; never block on a FIFO or device."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > max_bytes:
                raise ValidationError("artifact must be a bounded regular file")
            raw = stream.read(max_bytes + 1)
    except (OSError, ValueError) as exc:
        if isinstance(exc, ValidationError):
            raise
        raise ValidationError(f"cannot read artifact: {exc}") from exc
    if len(raw) > max_bytes:
        raise ValidationError("artifact exceeds byte limit")
    return raw


def _decode(raw):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_constant)
    except (UnicodeError, ValueError, RecursionError, OverflowError) as exc:
        raise ValidationError(f"invalid JSON: {exc}") from exc


def resolve_artifact(manifest_path, relative_path):
    """Resolve a portable child artifact; reject absolute paths and escapes."""
    if (type(relative_path) is not str or not relative_path or len(relative_path) > 512
            or "\\" in relative_path or "\x00" in relative_path
            or PureWindowsPath(relative_path).drive):
        raise ValidationError("artifact path must be a bounded relative POSIX path")
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValidationError("artifact path must not escape its manifest directory")
    try:
        root = Path(manifest_path).resolve().parent
        target = (root / relative).resolve()
        target.relative_to(root)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValidationError("artifact path escapes its manifest directory") from exc
    return target


def _bound_bytes(manifest_path, binding):
    _fields(binding, {"path", "sha256"}, "artifact binding")
    digest = binding["sha256"]
    if type(digest) is not str or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValidationError("sha256: expected 64 lowercase hexadecimal characters")
    path = resolve_artifact(manifest_path, binding["path"])
    raw = read_bytes(path)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValidationError("artifact SHA-256 mismatch")
    return path, raw


def validate_inputs(inputs, size):
    if type(inputs) is not list or len(inputs) != size:
        raise ValidationError(f"inputs: expected vector of length {size}")
    for value in inputs:
        _number(value, "inputs")
    return inputs


def validate_intervention(intervention, hidden_size):
    _fields(intervention, {"site", "operation", "index", "value"}, "intervention")
    if intervention["site"] != "hidden" or intervention["operation"] != "scale":
        raise ValidationError("only hidden activation scaling is supported")
    _integer(intervention["index"], 0, hidden_size - 1, "intervention.index")
    _number(intervention["value"], "intervention.value")
    return intervention


def _vector(value, size, name):
    if type(value) is not list or len(value) != size:
        raise ValidationError(f"{name}: declared shape mismatch")
    for item in value:
        _number(item, name)


def _matrix(value, rows, cols, name):
    if type(value) is not list or len(value) != rows:
        raise ValidationError(f"{name}: declared shape mismatch")
    for row in value:
        _vector(row, cols, name)


def _model_bundle(path, raw):
    model = _decode(raw)
    _fields(model, {"schema", "backend", "checkpoint", "geometry"}, "model")
    if model["schema"] != "noetome.model.v1":
        raise ValidationError("unsupported model schema")
    if model["backend"] != BACKEND:
        raise ValidationError("unsupported backend")
    geometry = model["geometry"]
    _fields(geometry, {"input_size", "hidden_size", "output_size"}, "geometry")
    i, h, o = [_integer(geometry[key], 1, MAX_DIMENSION, key)
               for key in ("input_size", "hidden_size", "output_size")]
    if i * h + h + h * o + o > MAX_PARAMETERS:
        raise ValidationError("parameter budget exceeded")
    _, weights_raw = _bound_bytes(path, model["checkpoint"])
    weights = _decode(weights_raw)
    _fields(weights, {"schema", "w1", "b1", "w2", "b2"}, "checkpoint")
    if weights["schema"] != "noetome.checkpoint.v1":
        raise ValidationError("unsupported checkpoint schema")
    _matrix(weights["w1"], h, i, "w1")
    _vector(weights["b1"], h, "b1")
    _matrix(weights["w2"], o, h, "w2")
    _vector(weights["b2"], o, "b2")
    return model, weights


def load_model_bundle(path, *, expected_model_sha256=None):
    """Return model and validated JSON weights from the same bounded byte snapshot."""
    raw = read_bytes(path)
    if expected_model_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_model_sha256:
        raise ValidationError("model manifest SHA-256 mismatch")
    return _model_bundle(path, raw)


def load_model(path):
    return load_model_bundle(path)[0]


def load_experiment(path, *, expected_spec_sha256=None):
    raw = read_bytes(path)
    if expected_spec_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_spec_sha256:
        raise ValidationError("experiment manifest SHA-256 mismatch")
    spec = _decode(raw)
    _fields(spec, {"schema", "model", "inputs", "intervention", "budgets", "repetitions"}, "experiment")
    if spec["schema"] != "noetome.experiment.v1":
        raise ValidationError("unsupported experiment schema")
    model_path, model_raw = _bound_bytes(path, spec["model"])
    model, _ = _model_bundle(model_path, model_raw)
    validate_inputs(spec["inputs"], model["geometry"]["input_size"])
    validate_intervention(spec["intervention"], model["geometry"]["hidden_size"])
    _integer(spec["repetitions"], 1, 3, "repetitions")
    budgets = spec["budgets"]
    _fields(budgets, {"max_forwards", "max_trace_bytes", "timeout_seconds"}, "budgets")
    _integer(budgets["max_forwards"], 1, 9, "max_forwards")
    _integer(budgets["max_trace_bytes"], 1, 1_048_576, "max_trace_bytes")
    _number(budgets["timeout_seconds"], "timeout_seconds")
    if not 0 < budgets["timeout_seconds"] <= 300:
        raise ValidationError("timeout_seconds: expected >0 and <=300")
    return spec
