"""Correlational hidden-channel screening for the pinned tiny CPU MLP.

Method provenance: operator-owned Ablation at 8c61855e,
src/aegis_lab/editing/neurosurgery/neuron_ranking.py, rank_steering_candidates.
This is a native, one-layer adaptation, not a causal intervention or steering dose.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

from ..adapters import torch_backend
from ..contracts import ValidationError, _fields, load_model_bundle, validate_inputs

MAX_INPUTS_PER_GROUP = 8


def validate_screening(model_path, declaration):
    """Validate pinned model, checkpoint, and disjoint KEEP/DROP inputs without torch."""
    _fields(declaration, {"model_sha256", "checkpoint_sha256", "keep_inputs", "drop_inputs"},
            "screening declaration")
    for name in ("model_sha256", "checkpoint_sha256"):
        if type(declaration[name]) is not str or re.fullmatch(r"[0-9a-f]{64}", declaration[name]) is None:
            raise ValidationError(f"{name}: expected lowercase SHA-256")
    model, _ = load_model_bundle(model_path, expected_model_sha256=declaration["model_sha256"])
    if model["checkpoint"]["sha256"] != declaration["checkpoint_sha256"]:
        raise ValidationError("checkpoint SHA-256 pin mismatch")
    seen = set()
    for group in ("keep_inputs", "drop_inputs"):
        vectors = declaration[group]
        if type(vectors) is not list or not 1 <= len(vectors) <= MAX_INPUTS_PER_GROUP:
            raise ValidationError(f"{group}: expected 1..{MAX_INPUTS_PER_GROUP} vectors")
        for vector in vectors:
            validate_inputs(vector, model["geometry"]["input_size"])
            identity = tuple(float(value) for value in vector)
            if identity in seen:
                raise ValidationError("KEEP/DROP vectors must be distinct, including within groups")
            seen.add(identity)
    inputs = {key: declaration[key] for key in ("keep_inputs", "drop_inputs")}
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False).encode("utf-8")).hexdigest()
    return {"model_sha256": declaration["model_sha256"],
            "checkpoint_sha256": declaration["checkpoint_sha256"],
            "input_declarations_sha256": digest, "geometry": dict(model["geometry"]),
            "keep_count": len(declaration["keep_inputs"]),
            "drop_count": len(declaration["drop_inputs"])}


def screen_hidden(model_path, declaration, *, top_k=None):
    """Rank positive relative DROP/KEEP contrasts; never infer causal effects."""
    metadata = validate_screening(model_path, declaration)
    width = metadata["geometry"]["hidden_size"]
    if top_k is None:
        top_k = min(25, width)
    if type(top_k) is not int or not 1 <= top_k <= width:
        raise ValidationError(f"top_k: expected integer in [1, {width}]")

    def mean_abs(group):
        sums = [[] for _ in range(width)]
        for vector in declaration[group]:
            hidden = torch_backend.pause_hidden(
                model_path, vector, expected_model_sha256=metadata["model_sha256"])
            if type(hidden) is not list or len(hidden) != width:
                raise ValidationError("hidden activation width mismatch")
            for index, value in enumerate(hidden):
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValidationError("nonfinite hidden activation")
                sums[index].append(abs(value))
        means = [math.fsum(channel) / len(channel) for channel in sums]
        if any(not math.isfinite(value) for value in means):
            raise ValidationError("nonfinite per-channel mean absolute activation")
        return means

    keep = mean_abs("keep_inputs")
    drop = mean_abs("drop_inputs")
    keep_average = math.fsum(keep) / width
    drop_average = math.fsum(drop) / width
    if (not math.isfinite(keep_average) or not math.isfinite(drop_average) or
            keep_average <= 0 or drop_average <= 0):
        raise ValidationError("zero or nonfinite layer mean absolute activation")
    target = []
    controls = []
    for index in range(width):
        relative_keep = keep[index] / keep_average
        relative_drop = drop[index] / drop_average
        contrast = relative_drop - relative_keep
        if not all(map(math.isfinite, (relative_keep, relative_drop, contrast))):
            raise ValidationError("nonfinite relative activation contrast")
        if contrast > 0:
            target.append({"layer": 0, "channel": index, "contrast_score": contrast,
                           "relative_keep_activity": relative_keep,
                           "relative_drop_activity": relative_drop})
        elif contrast < 0:
            controls.append({"layer": 0, "channel": index, "contrast_score": -contrast,
                             "relative_keep_activity": relative_keep,
                             "relative_drop_activity": relative_drop})

    def ranked(items):
        return sorted(items, key=lambda item: (-item["contrast_score"], item["channel"]))[:top_k]

    validate_screening(model_path, declaration)
    return {**metadata, "schema": "noetome.hidden-screening.v1", "screening_only": True,
            "method": "per-layer relative mean-absolute DROP minus KEEP activation",
            "interpretation": "Correlational only; no causal effect, signed steering dose, "
                              "statistical significance, or generalization established.",
            "target_enriched": ranked(target), "keep_enriched_controls": ranked(controls)}
