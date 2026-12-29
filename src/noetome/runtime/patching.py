"""Bounded paired hidden-channel patching for the local CPU tiny MLP.

Method provenance: operator-owned Ablation at 8c61855e, stage4c_causal.py
ActivationPatcher;
this native fixture adaptation uses only NOETOME's pause/continue boundary.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

from ..adapters.torch_backend import continue_hidden, pause_hidden
from ..contracts import (
    ValidationError,
    _fields,
    _integer,
    load_model_bundle,
    read_bytes,
    resolve_artifact,
    validate_inputs,
)
from .execution import _MAX_REPLY

SCHEMA = "noetome.hidden-patching.v1"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def run_hidden_patching(model_path, spec):
    """Return paired observations and scalar restoration ratios, never a causal verdict.

    spec requires schema, model_sha256, clean_inputs, corrupted_inputs,
    channel, control_channel, output_index, max_forwards. One to eight pairs;
    eight bounded backend calls per pair (two pauses, six continuations).
    """
    _fields(spec, {"schema", "model_sha256", "clean_inputs", "corrupted_inputs",
                   "channel", "control_channel", "output_index", "max_forwards"}, "patching spec")
    if spec["schema"] != SCHEMA:
        raise ValidationError("unsupported patching schema")
    model_sha = spec["model_sha256"]
    if type(model_sha) is not str or re.fullmatch(r"[0-9a-f]{64}", model_sha) is None:
        raise ValidationError("model_sha256: expected lowercase SHA-256")
    model, _ = load_model_bundle(model_path, expected_model_sha256=model_sha)
    geometry = model["geometry"]
    checkpoint_path = resolve_artifact(model_path, model["checkpoint"]["path"])
    checkpoint_sha = model["checkpoint"]["sha256"]
    _integer(spec["channel"], 0, geometry["hidden_size"] - 1, "channel")
    _integer(spec["control_channel"], 0, geometry["hidden_size"] - 1, "control_channel")
    if spec["channel"] == spec["control_channel"]:
        raise ValidationError("control_channel must differ from channel")
    ix = _integer(spec["output_index"], 0, geometry["output_size"] - 1, "output_index")
    clean, corrupted = spec["clean_inputs"], spec["corrupted_inputs"]
    if (type(clean) is not list or type(corrupted) is not list or
            not 1 <= len(clean) == len(corrupted) <= 8):
        raise ValidationError("expected 1..8 paired clean/corrupted vectors")
    seen = set()
    for vector in clean + corrupted:
        validate_inputs(vector, geometry["input_size"])
        key = tuple(float(value) for value in vector)
        if key in seen:
            raise ValidationError("paired clean/corrupted inputs must be disjoint")
        seen.add(key)
    forwards = 8 * len(clean)
    _integer(spec["max_forwards"], 1, 64, "max_forwards")
    if forwards > spec["max_forwards"]:
        raise ValidationError("insufficient forward budget for all pairs")
    # shortcut: conservative 65 KiB worker reply ceiling; enlarge protocol before lifting this bound.
    hidden, output = geometry["hidden_size"], geometry["output_size"]
    if len(clean) * ((8 * hidden + 6 * output) * 40 + 2048) + 4096 > _MAX_REPLY:
        raise ValidationError("patching observations exceed supervised worker reply byte budget")

    def checked(call, values):
        if (hashlib.sha256(read_bytes(model_path)).hexdigest() != model_sha or
                hashlib.sha256(read_bytes(checkpoint_path)).hexdigest() != checkpoint_sha):
            raise ValidationError("model/checkpoint changed during patching")
        result = call(model_path, values, expected_model_sha256=model_sha)
        if (hashlib.sha256(read_bytes(model_path)).hexdigest() != model_sha or
                hashlib.sha256(read_bytes(checkpoint_path)).hexdigest() != checkpoint_sha):
            raise ValidationError("model/checkpoint changed during patching")
        return result

    rows = []
    for clean_input, corrupted_input in zip(clean, corrupted):
        clean_hidden = checked(pause_hidden, clean_input)
        corrupted_hidden = checked(pause_hidden, corrupted_input)
        patched = corrupted_hidden.copy()
        patched[spec["channel"]] = clean_hidden[spec["channel"]]
        control = corrupted_hidden.copy()
        control[spec["control_channel"]] = clean_hidden[spec["control_channel"]]
        observations = {
            "clean": checked(continue_hidden, clean_hidden),
            "corrupted": checked(continue_hidden, corrupted_hidden),
            "patched": checked(continue_hidden, patched),
            "sham": checked(continue_hidden, corrupted_hidden.copy()),
            "control": checked(continue_hidden, control),
            "restored": checked(continue_hidden, corrupted_hidden.copy()),
        }
        for name, observation in observations.items():
            expected_hidden = {"clean": clean_hidden, "corrupted": corrupted_hidden,
                               "patched": patched, "sham": corrupted_hidden,
                               "control": control, "restored": corrupted_hidden}[name]
            if type(observation) is not dict or set(observation) != {"output", "hidden"}:
                raise ValidationError("invalid patching observation")
            hidden, output = observation["hidden"], observation["output"]
            if (type(hidden) is not list or hidden != expected_hidden or
                    any(type(v) not in (int, float) or not math.isfinite(v) for v in hidden)):
                raise ValidationError("invalid or nonfinite patching hidden state")
            if (type(output) is not list or len(output) != geometry["output_size"] or
                    any(type(v) not in (int, float) or not math.isfinite(v) for v in output)):
                raise ValidationError("nonfinite or invalid patching output")
        c = observations["clean"]["output"][ix]
        b = observations["corrupted"]["output"][ix]
        p = observations["patched"]["output"][ix]
        control_delta = observations["control"]["output"][ix] - b
        contrast = c - b
        if observations["sham"] != observations["corrupted"] or observations["restored"] != observations["corrupted"]:
            abstention = "baseline-not-restored"
        elif patched == corrupted_hidden:
            abstention = "patch-not-engaged"
        elif control == corrupted_hidden:
            abstention = "control-not-engaged"
        elif control_delta != 0:
            abstention = "control-output-changed"
        elif abs(contrast) <= 1e-12:
            abstention = "no-contrast-denominator"
        else:
            abstention = None
        ratio = None if abstention else (p - b) / contrast
        if ratio is not None and not math.isfinite(ratio):
            raise ValidationError("nonfinite restoration metric")
        rows.append({"clean_input_sha256": _digest(clean_input),
                     "corrupted_input_sha256": _digest(corrupted_input),
                     "clean_hidden": clean_hidden, "corrupted_hidden": corrupted_hidden,
                     "observations": observations, "contrast": contrast,
                     "control_delta": control_delta, "restoration_ratio": ratio,
                     "abstention": abstention})
    return {"schema": SCHEMA, "identity": {"model_sha256": model_sha,
            "checkpoint_sha256": checkpoint_sha}, "geometry": geometry,
            "metric": "signed-output-restoration-ratio", "output_index": ix,
            "channel": spec["channel"], "control_channel": spec["control_channel"],
            "forwards": forwards, "rows": rows,
            "scope": "local finite CPU tiny-MLP pairs only; no general causal claim"}
