"""Optional real CPU execution, scoped strictly to the tiny JSON fixture format."""
from __future__ import annotations

import importlib.util
import math
import threading

from noetome.contracts import (
    BACKEND,
    ValidationError,
    load_model_bundle,
    validate_inputs,
    validate_intervention,
)

_LOCK = threading.RLock()
_DTYPE, _DEVICE = "float64", "cpu"
# Bump when hidden layout or continuation/intervention semantics change.
_DEBUG_CONTINUATION = "after-relu-hidden-vector-scale.v1"


class BackendUnavailable(RuntimeError):
    """The optional local torch runtime cannot be loaded."""


def capabilities():
    """Discover installation without importing torch or probing GPUs."""
    try:
        present = importlib.util.find_spec("torch") is not None
    except (ImportError, ValueError):
        present = False
    return {
        "backend": BACKEND,
        "available": present,
        "status": "installed-unverified" if present else "unavailable",
        "reason": "runtime execution not probed" if present else "optional torch is not installed",
        "device": _DEVICE,
        "dtype": _DTYPE,
        "operations": ["forward", "hidden-scale", "pause-hidden", "continue-hidden"],
        "scope": "local-tiny-mlp-fixture-only",
        "gpu": False,
        "resume": True,
        "resume_scope": "hidden-activation-only",
    }


def _import_torch():
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise BackendUnavailable(f"optional CPU torch unavailable: {exc}") from exc
    return torch


def debug_state_binding():
    """Compatibility metadata for the fixture, not a binary/build attestation."""
    return {"torch_version": str(_import_torch().__version__), "device": _DEVICE,
            "dtype": _DTYPE, "continuation": _DEBUG_CONTINUATION}


def run_forward(model_path, inputs, intervention=None, *, expected_model_sha256=None):
    """Compute the existing uninterrupted tiny-MLP path."""
    return _run(model_path, inputs, intervention, expected_model_sha256, "forward")


def pause_hidden(model_path, inputs, *, expected_model_sha256=None):
    """Stop after ReLU; no output-layer multiplication is performed."""
    return _run(model_path, inputs, None, expected_model_sha256, "pause")


def continue_hidden(model_path, hidden, intervention=None, *, expected_model_sha256=None):
    """Consume a saved ReLU activation; never execute the input layer."""
    return _run(model_path, hidden, intervention, expected_model_sha256, "continue")


def _run(model_path, values, intervention, expected_model_sha256, stage):
    model, weights = load_model_bundle(model_path, expected_model_sha256=expected_model_sha256)
    geometry = model["geometry"]
    if stage == "continue":
        # Each hidden element is bounded by input_size * (max weight * max input)
        # plus the maximal bias. This permits all valid fixture models.
        ceiling = geometry["input_size"] * 1_000_000 ** 2 + 1_000_000
        if (type(values) is not list or len(values) != geometry["hidden_size"] or
                any(type(x) not in (int, float) or abs(x) > ceiling or
                    not math.isfinite(x) for x in values)):
            raise ValidationError("hidden: invalid bounded activation")
    else:
        validate_inputs(values, geometry["input_size"])
    if intervention is not None:
        validate_intervention(intervention, geometry["hidden_size"])
    torch = _import_torch()
    with _LOCK:
        prior_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with torch.inference_mode():
                def tensor(value):
                    return torch.tensor(value, dtype=getattr(torch, _DTYPE), device=_DEVICE)

                if stage == "continue":
                    hidden = tensor(values)
                else:
                    hidden = torch.relu(tensor(weights["w1"]) @ tensor(values) + tensor(weights["b1"]))
                if not torch.isfinite(hidden).all().item():
                    raise RuntimeError("nonfinite hidden activation")
                if stage == "pause":
                    return hidden.tolist()
                if intervention is not None:
                    hidden[intervention["index"]] *= intervention["value"]
                output = tensor(weights["w2"]) @ hidden + tensor(weights["b2"])
                if not torch.isfinite(hidden).all().item() or not torch.isfinite(output).all().item():
                    raise RuntimeError("nonfinite backend result")
                return {"output": output.tolist(), "hidden": hidden.tolist()}
        finally:
            torch.set_num_threads(prior_threads)
