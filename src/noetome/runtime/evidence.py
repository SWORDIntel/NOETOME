"""Read-only byte verification for local v1 experiment evidence."""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from ..contracts import MAX_JSON_BYTES, ValidationError, _decode, _fields, _integer
from .session import _read_run_file

_REQUIRED = {"trace.jsonl", "journal.jsonl"}
_ALLOWED = _REQUIRED | {name + ".interrupted" for name in _REQUIRED}
_TERMINAL = ("completed", "partial", "cancelled", "failed", "unsupported")


def _open_run_directory(path):
    path = Path(path).absolute()
    if ".." in path.parts:
        raise ValidationError("run directory must not contain '..'")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path.anchor, flags)
    try:
        for part in path.parts[1:]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        return os.dup(fd)
    finally:
        os.close(fd)


def _digest(value, field):
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValidationError(f"{field}: expected 64 lowercase hexadecimal characters")


def _verified_bytes(fd, name):
    raw = _read_run_file(fd, name)
    if raw is None:
        raise ValidationError(f"missing experiment evidence: {name}")
    return raw


def verify_experiment_evidence(output_dir, *, expected_result_sha256=None):
    """Verify retained bytes, not experiment behavior or authenticated provenance."""
    if expected_result_sha256 is not None:
        _digest(expected_result_sha256, "expected result SHA-256")
    fd = _open_run_directory(output_dir)
    try:
        raw = _verified_bytes(fd, "result.json")
        result_sha256 = hashlib.sha256(raw).hexdigest()
        if expected_result_sha256 is not None and result_sha256 != expected_result_sha256:
            raise ValidationError("result.json SHA-256 mismatch")
        result = _decode(raw)
        if type(result) is not dict or result.get("schema") != "noetome.result.v1":
            raise ValidationError("expected a noetome.result.v1 experiment result")
        status = result.get("status")
        if status not in _TERMINAL:
            raise ValidationError("experiment result must report a terminal status")
        artifacts = result.get("artifacts")
        if type(artifacts) is not list or not len(_REQUIRED) <= len(artifacts) <= len(_ALLOWED):
            raise ValidationError("expected trace and journal with optional interrupted sidecars")
        names = set()
        for artifact in artifacts:
            _fields(artifact, {"path", "bytes", "sha256"}, "experiment artifact")
            name = artifact["path"]
            if type(name) is not str or name not in _ALLOWED or name in names:
                raise ValidationError("unexpected or duplicate experiment artifact path")
            names.add(name)
            _integer(artifact["bytes"], 0, MAX_JSON_BYTES, "artifact bytes")
            _digest(artifact["sha256"], "artifact SHA-256")
        if not _REQUIRED <= names:
            raise ValidationError("experiment result must declare trace and journal")
        for artifact in artifacts:
            name = artifact["path"]
            raw = _verified_bytes(fd, name)
            if len(raw) != artifact["bytes"]:
                raise ValidationError(f"{name} byte length mismatch")
            if hashlib.sha256(raw).hexdigest() != artifact["sha256"]:
                raise ValidationError(f"{name} SHA-256 mismatch")
    finally:
        os.close(fd)
    return {"schema": "noetome.experiment-verification.v1", "verified": True,
            "scope": "local-only", "algorithm": "sha256", "result_sha256": result_sha256,
            "result_digest_pinned": expected_result_sha256 is not None,
            "experiment_status": status, "artifacts": artifacts, "execution_performed": False}
