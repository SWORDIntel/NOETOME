"""Focused stdlib adapter artifact qualification, no model framework required."""
import hashlib
import json
import os

import pytest

from noetome.contracts import MAX_DIMENSION, ValidationError
from noetome.runtime.lora_artifact import (
    LORA_ADAPTER_SCHEMA,
    MAX_LORA_ADAPTER_BYTES,
    decode_lora_adapter,
    encode_lora_adapter,
    load_lora_adapter,
)

_BASE = hashlib.sha256(b"synthetic checkpoint identity").hexdigest()
_PINS = {"base_sha256": _BASE, "input_dim": 3, "output_dim": 2}


def _adapter():
    return {"schema": LORA_ADAPTER_SCHEMA, "base_sha256": _BASE, "rank": 1,
            "scale": 1.0, "a": [[0.25, -0.5, 2.0]], "b": [[-0.125], [0.75]]}


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _decode(raw, **overrides):
    pins = {"expected_sha256": _digest(raw), **_PINS, **overrides}
    return decode_lora_adapter(raw, **pins)


def test_adapter_json_roundtrip_and_path_readback(tmp_path):
    value = _adapter()
    raw = encode_lora_adapter(value)
    assert raw == encode_lora_adapter(dict(reversed(list(value.items()))))
    assert raw.endswith(b"\n")
    path = tmp_path / "adapter.json"
    path.write_bytes(raw)
    assert load_lora_adapter(path, expected_sha256=_digest(raw), **_PINS) == value
    assert encode_lora_adapter(_decode(raw)) == raw


def test_maximum_dimensions_and_tuple_factors():
    value = dict(_adapter(), a=((0.12345678901234568,) * MAX_DIMENSION,),
                 b=((-0.9876543210987654,),) * MAX_DIMENSION)
    raw = encode_lora_adapter(value)
    assert len(raw) < MAX_LORA_ADAPTER_BYTES
    assert _decode(raw, input_dim=MAX_DIMENSION, output_dim=MAX_DIMENSION) == json.loads(raw)


@pytest.mark.parametrize("overrides,message", [
    ({"expected_sha256": "f" * 64}, "adapter SHA-256 mismatch"),
    ({"base_sha256": "f" * 64}, "checkpoint SHA-256 mismatch"),
    ({"input_dim": 2}, "factor geometry does not match"),
    ({"output_dim": 3}, "factor geometry does not match"),
    ({"input_dim": True}, "input_dim"),
    ({"expected_sha256": "A" * 64}, "expected adapter SHA-256"),
])
def test_adapter_requires_intact_external_pins(overrides, message):
    with pytest.raises(ValidationError, match=message):
        _decode(encode_lora_adapter(_adapter()), **overrides)


@pytest.mark.parametrize("updates,message", [
    ({"backend": "other"}, "expected exactly"),
    ({"schema": "noetome.lora-fixture-adapter.v1"}, "unsupported LoRA adapter schema"),
    ({"base_sha256": "not-a-digest"}, "base_sha256"),
    ({"rank": True}, "adapter.rank"),
    ({"rank": 2}, "adapter.rank"),
    ({"scale": False}, "adapter.scale"),
    ({"scale": 0.5}, "unit scale"),
    ({"a": [[1.0] * (MAX_DIMENSION + 1)]}, "rank-one geometry"),
    ({"b": [[0.25], [0.25, 0.5]]}, "rank-one geometry"),
    ({"b": []}, "rank-one geometry"),
    ({"a": [[True, 0.0, 0.0]]}, "adapter.a"),
    ({"b": [[0.25], [float("inf")]]}, "adapter.b"),
    ({"b": [[0.25], [10**400]]}, "adapter.b"),
])
def test_malformed_factors_rejected_both_directions(updates, message):
    value = dict(_adapter(), **updates)
    with pytest.raises(ValidationError, match=message):
        encode_lora_adapter(value)
    unvalidated = json.dumps(value).encode().replace(b"Infinity", b"1e999")
    with pytest.raises(ValidationError, match=message):
        _decode(unvalidated)


@pytest.mark.parametrize("raw,message", [
    (b'{"rank":1,"rank":1}', "duplicate JSON field"),
    (b'{"scale":NaN}', "nonfinite JSON constant"),
    (b'\xff', "invalid JSON"),
    (b'[' * 2000 + b'}', "invalid JSON"),
    (b' ' * (MAX_LORA_ADAPTER_BYTES + 1), "bounded bytes"),
], ids=["duplicate", "nan", "utf8", "deep-malformed", "oversized"])
def test_hash_matched_malformed_json_still_rejected(raw, message):
    with pytest.raises(ValidationError, match=message):
        _decode(raw)


def test_path_reader_does_not_follow_symlinks_or_read_nonregular_files(tmp_path):
    raw = encode_lora_adapter(_adapter())
    source = tmp_path / "adapter.json"
    source.write_bytes(raw)
    leaf_link = tmp_path / "symlink.json"
    leaf_link.symlink_to(source)
    parent_link = tmp_path / "symlink-dir"
    parent_link.symlink_to(tmp_path, target_is_directory=True)
    fifo = tmp_path / "fifo.json"
    os.mkfifo(fifo)
    oversized = tmp_path / "oversized.json"
    oversized.write_bytes(b" " * (MAX_LORA_ADAPTER_BYTES + 1))
    for path, message in [(leaf_link, "cannot read artifact"),
                          (parent_link / source.name, "cannot access receipt root"),
                          (fifo, "expected a regular file"),
                          (oversized, "byte limit")]:
        with pytest.raises(ValidationError, match=message):
            load_lora_adapter(path, expected_sha256=_digest(raw), **_PINS)
