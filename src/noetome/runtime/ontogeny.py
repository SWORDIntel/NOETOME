"""Offline integrity inspection of a three-snapshot tiny-MLP lineage."""
from __future__ import annotations

import hashlib
import re

from ..contracts import (
    MAX_JSON_BYTES,
    ValidationError,
    _bound_bytes,
    _decode,
    _fields,
    _integer,
    _model_bundle,
    read_bytes,
)

# shortcut: three snapshots, extend only when a longer chain is qualified.
SNAPSHOT_COUNT = 3
MAX_SPEC_BYTES = 16 * 1024
MAX_STEP = (1 << 53) - 1  # Exact integer representation in JSON consumers.


def validate_ontogeny(path, *, expected_spec_sha256):
    """Validate a caller-pinned spec and every link, without loading a backend."""
    if (type(expected_spec_sha256) is not str
            or re.fullmatch(r"[0-9a-f]{64}", expected_spec_sha256) is None):
        raise ValidationError("expected spec SHA-256 must be 64 lowercase hexadecimal characters")
    raw = read_bytes(path, MAX_SPEC_BYTES)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_spec_sha256:
        raise ValidationError("ONTOGENY spec SHA-256 mismatch")
    spec = _decode(raw)
    _fields(spec, {"schema", "snapshots"}, "ontogeny spec")
    if spec["schema"] != "noetome.ontogeny.v1":
        raise ValidationError("unsupported ontogeny schema")
    snapshots = spec["snapshots"]
    if type(snapshots) is not list or len(snapshots) != SNAPSHOT_COUNT:
        raise ValidationError(f"snapshots: expected exactly {SNAPSHOT_COUNT} bindings")

    prev_sha256, prev_step = None, -1
    records = []
    for index, binding in enumerate(snapshots):
        try:
            record = _validate_snapshot(path, binding, prev_sha256, prev_step)
        except ValidationError as exc:
            raise ValidationError(f"snapshots[{index}]: {exc}") from exc
        records.append(record)
        prev_sha256, prev_step = record["snapshot_sha256"], record["step"]

    return {"schema": "noetome.ontogeny-validation.v1", "valid": True,
            "spec_sha256": digest, "execution_performed": False, "scope": "local-only",
            "bounds": {"max_snapshots": SNAPSHOT_COUNT, "max_spec_bytes": MAX_SPEC_BYTES,
                       "max_bytes_per_artifact": MAX_JSON_BYTES},
            "snapshots": records,
            "model_debt": ["Data bindings verify bytes, not actual data use or producer claims.",
                           "No forwards, training effects, or mechanism history were assessed."]}


def _validate_snapshot(path, binding, prev_sha256, prev_step):
    snapshot_path, raw = _bound_bytes(path, binding)
    snapshot = _decode(raw)
    _fields(snapshot, {"schema", "step", "parent_sha256", "model", "data"}, "snapshot")
    if snapshot["schema"] != "noetome.ontogeny-snapshot.v1":
        raise ValidationError("unsupported ontogeny snapshot schema")
    step = _integer(snapshot["step"], 0, MAX_STEP, "step")
    if step <= prev_step:
        raise ValidationError("steps must be strictly increasing in manifest order")
    if snapshot["parent_sha256"] != prev_sha256:
        raise ValidationError("parent_sha256 must match the previous snapshot digest (null for the first)")

    try:
        model_path, model_raw = _bound_bytes(snapshot_path, snapshot["model"])
        model, _ = _model_bundle(model_path, model_raw)
    except ValidationError as exc:
        raise ValidationError(f"model bundle: {exc}") from exc
    try:
        _, data_raw = _bound_bytes(snapshot_path, snapshot["data"])
        if not data_raw:
            raise ValidationError("data artifact must be nonempty")
    except ValidationError as exc:
        raise ValidationError(f"data lineage: {exc}") from exc

    return {"step": step, "snapshot_sha256": binding["sha256"], "parent_sha256": prev_sha256,
            "model_sha256": snapshot["model"]["sha256"],
            "checkpoint_sha256": model["checkpoint"]["sha256"],
            "data_sha256": snapshot["data"]["sha256"]}
