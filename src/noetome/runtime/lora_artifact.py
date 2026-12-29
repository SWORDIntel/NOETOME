"""Local JSON interchange for rank-one factors on the tiny MLP output weight."""
from __future__ import annotations

import hashlib
from pathlib import Path

from ..contracts import MAX_DIMENSION, ValidationError, _decode, _fields, _integer, _number
from .offline_receipts import _read, _root, _sha256
from .session import _json

LORA_ADAPTER_SCHEMA = "noetome.lora-adapter.v1"
MAX_LORA_ADAPTER_BYTES = 8192


def _validate(value):
    _fields(value, {"schema", "base_sha256", "rank", "scale", "a", "b"}, "adapter")
    if value["schema"] != LORA_ADAPTER_SCHEMA:
        raise ValidationError("unsupported LoRA adapter schema")
    _sha256(value["base_sha256"], "adapter.base_sha256")
    # shortcut: v1 binds W2, rank one and unit scale; other layers and ranks need a new contract.
    _integer(value["rank"], 1, 1, "adapter.rank")
    if _number(value["scale"], "adapter.scale") != 1:
        raise ValidationError("adapter.scale: expected unit scale")
    a, b = value["a"], value["b"]
    if (type(a) not in (list, tuple) or len(a) != 1
            or type(a[0]) not in (list, tuple) or not 1 <= len(a[0]) <= MAX_DIMENSION
            or type(b) not in (list, tuple) or not 1 <= len(b) <= MAX_DIMENSION
            or any(type(row) not in (list, tuple) or len(row) != 1 for row in b)):
        raise ValidationError("adapter factors: expected bounded rank-one geometry")
    for entry in a[0]:
        _number(entry, "adapter.a")
    for row in b:
        _number(row[0], "adapter.b")
    return len(a[0]), len(b)


def encode_lora_adapter(value):
    """Validate and encode local rank-one factors as deterministic UTF-8 JSON."""
    _validate(value)
    raw = _json(value)
    if len(raw) > MAX_LORA_ADAPTER_BYTES:
        raise ValidationError("adapter exceeds byte limit")
    return raw


def decode_lora_adapter(raw, *, expected_sha256, base_sha256, input_dim, output_dim):
    """Verify and decode one bounded snapshot against the selected checkpoint and W2."""
    _sha256(expected_sha256, "expected adapter SHA-256")
    _sha256(base_sha256, "expected checkpoint SHA-256")
    _integer(input_dim, 1, MAX_DIMENSION, "adapter input_dim")
    _integer(output_dim, 1, MAX_DIMENSION, "adapter output_dim")
    if type(raw) is not bytes or len(raw) > MAX_LORA_ADAPTER_BYTES:
        raise ValidationError("adapter must be bounded bytes")
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValidationError("adapter SHA-256 mismatch")
    value = _decode(raw)
    if _validate(value) != (input_dim, output_dim):
        raise ValidationError("adapter factor geometry does not match the selected output weight")
    if value["base_sha256"] != base_sha256:
        raise ValidationError("adapter base checkpoint SHA-256 mismatch")
    return value


def load_lora_adapter(path, *, expected_sha256, base_sha256, input_dim, output_dim):
    """Load an explicitly selected regular local file; deny symlink traversal."""
    path = Path(path)
    with _root(path.parent) as fd:
        raw = _read(fd, path.name, MAX_LORA_ADAPTER_BYTES)
    return decode_lora_adapter(raw, expected_sha256=expected_sha256, base_sha256=base_sha256,
                               input_dim=input_dim, output_dim=output_dim)
