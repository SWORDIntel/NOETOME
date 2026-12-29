"""Bounded, local-only hidden-activation checkpoint for the tiny CPU MLP."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import uuid

from ..adapters.torch_backend import continue_hidden, debug_state_binding, pause_hidden
from ..contracts import (
    BACKEND,
    MAX_DIMENSION,
    MAX_PARAMETERS,
    ValidationError,
    _decode,
    _fields,
    _integer,
    load_model_bundle,
    read_bytes,
)
from .session import _fresh_directory, _open

SCHEMA = "noetome.debug-state.v2"
_RUNTIME_FIELDS = {"torch_version", "device", "dtype", "continuation"}
MAX_STATE_BYTES = 8192


def _json(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _digest(value):
    return hashlib.sha256(_json(value)).hexdigest()


def _hex(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _validate_runtime_binding(binding):
    _fields(binding, _RUNTIME_FIELDS, "debugger runtime binding")
    if any(type(value) is not str or not re.fullmatch(r"[A-Za-z0-9.+_-]{1,128}", value)
           for value in binding.values()):
        raise ValidationError("invalid debugger runtime binding value")


def _model(model_path, expected_model_sha256):
    raw = read_bytes(model_path)
    digest = hashlib.sha256(raw).hexdigest()
    if expected_model_sha256 is not None and expected_model_sha256 != digest:
        raise ValidationError("model manifest SHA-256 mismatch")
    model, _ = load_model_bundle(model_path, expected_model_sha256=digest)
    return model, digest


def _save(output_dir, state):
    state = {**state, "state_sha256": _digest(state)}
    raw = _json(state)
    if len(raw) > MAX_STATE_BYTES:
        raise ValidationError("debugger state exceeds byte limit")
    output, fd = _fresh_directory(output_dir)
    try:
        with _open(fd, "state.json") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.fsync(fd)
    finally:
        os.close(fd)
    return {"schema": SCHEMA, "status": "paused", "state_path": str(output / "state.json"),
            "state_sha256": state["state_sha256"], "run_id": state["run_id"],
            "runtime_binding": state["runtime_binding"],
            "integrity": "unkeyed-sha256-not-authenticated", "hidden": state["hidden"]}


def load_state(state_path, *, expected_state_sha256=None):
    """Validate bounded state; an external digest pin detects rehashed modifications."""
    state = _decode(read_bytes(state_path, max_bytes=MAX_STATE_BYTES))
    if type(state) is dict and state.get("schema") == "noetome.debug-state.v1":
        raise ValidationError("debugger v1 state lacks a runtime binding; pause again")
    _fields(state, {"schema", "backend", "model_sha256", "checkpoint_sha256", "geometry",
                    "input_sha256", "stage", "hidden", "run_id", "parent_state_sha256",
                    "runtime_binding", "state_sha256"}, "debugger state")
    if state["schema"] != SCHEMA or state["backend"] != BACKEND or state["stage"] != "after-relu":
        raise ValidationError("unsupported debugger state schema/backend/stage")
    _validate_runtime_binding(state["runtime_binding"])
    for key in ("model_sha256", "checkpoint_sha256", "input_sha256", "state_sha256"):
        if not _hex(state[key]):
            raise ValidationError(f"invalid debugger state {key}")
    if state["parent_state_sha256"] is not None and not _hex(state["parent_state_sha256"]):
        raise ValidationError("invalid debugger parent identity")
    geometry = state["geometry"]
    _fields(geometry, {"input_size", "hidden_size", "output_size"}, "debugger geometry")
    i, h, o = (_integer(geometry[key], 1, MAX_DIMENSION, key)
               for key in ("input_size", "hidden_size", "output_size"))
    if i * h + h + h * o + o > MAX_PARAMETERS:
        raise ValidationError("debugger parameter budget exceeded")
    ceiling = i * 1_000_000 ** 2 + 1_000_000
    if (type(state["hidden"]) is not list or len(state["hidden"]) != h or
            any(type(value) not in (int, float) or abs(value) > ceiling or
                not math.isfinite(value) for value in state["hidden"])):
        raise ValidationError("invalid debugger hidden activation")
    try:
        if str(uuid.UUID(state["run_id"], version=4)) != state["run_id"]:
            raise ValueError("noncanonical run id")
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValidationError("invalid debugger run identity") from exc
    if not _hex(state["state_sha256"]) or state["state_sha256"] != _digest(
            {key: value for key, value in state.items() if key != "state_sha256"}):
        raise ValidationError("debugger state SHA-256 mismatch")
    if expected_state_sha256 is not None and (
            not _hex(expected_state_sha256) or state["state_sha256"] != expected_state_sha256):
        raise ValidationError("debugger state external SHA-256 pin mismatch")
    return state


def pause_hidden_state(model_path, inputs, output_dir, *, expected_model_sha256=None):
    """Execute only through ReLU, then durably save its immutable JSON activation."""
    model, digest = _model(model_path, expected_model_sha256)
    binding = debug_state_binding()
    _validate_runtime_binding(binding)
    hidden = pause_hidden(model_path, inputs, expected_model_sha256=digest)
    # Refuse publication if the checkpoint changed while computing the hidden layer.
    updated, current = _model(model_path, digest)
    if current != digest or updated != model:
        raise ValidationError("model changed during debugger pause")
    return _save(output_dir, {
        "schema": SCHEMA, "backend": BACKEND, "model_sha256": digest,
        "checkpoint_sha256": model["checkpoint"]["sha256"],
        "geometry": model["geometry"], "input_sha256": _digest(inputs),
        "stage": "after-relu", "hidden": hidden, "run_id": str(uuid.uuid4()),
        "parent_state_sha256": None, "runtime_binding": binding,
    })


def resume_hidden_state(model_path, state_path, intervention=None, *,
                        expected_model_sha256=None, expected_state_sha256=None):
    """Continue W2 only from persisted hidden; never replay W1 or ReLU."""
    state = load_state(state_path, expected_state_sha256=expected_state_sha256)
    model, digest = _model(model_path, expected_model_sha256)
    if (digest != state["model_sha256"] or model["checkpoint"]["sha256"] != state["checkpoint_sha256"]
            or model["geometry"] != state["geometry"]):
        raise ValidationError("debugger state model/checkpoint/geometry mismatch")
    if state["runtime_binding"] != debug_state_binding():
        raise ValidationError("debugger runtime binding mismatch; pause again on this runtime")
    observation = continue_hidden(model_path, state["hidden"], intervention,
                                  expected_model_sha256=digest)
    updated, current = _model(model_path, digest)
    if current != digest or updated != model:
        raise ValidationError("model changed during debugger continuation")
    return {"schema": "noetome.debug-result.v1", "status": "completed",
            "execution": "continued-from-hidden", "run_id": state["run_id"],
            "state_sha256": state["state_sha256"], "runtime_binding": state["runtime_binding"],
            "observation": observation,
            "integrity": "unkeyed-sha256-not-authenticated"}


def fork_hidden_state(state_path, output_dir, *, expected_state_sha256=None):
    """Copy a validated paused activation into a distinct child; parent stays intact."""
    state = load_state(state_path, expected_state_sha256=expected_state_sha256)
    child = {key: value for key, value in state.items() if key != "state_sha256"}
    child["run_id"] = str(uuid.uuid4())
    child["parent_state_sha256"] = state["state_sha256"]
    return _save(output_dir, child)
