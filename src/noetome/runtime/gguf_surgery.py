"""Bounded local GGUF layer-pruning surgery for NOETOME.

Supports single-file local GGUF containers (v2/v3, little-endian) for
decoder-only architectures that expose `{arch}.block_count` metadata and
`blk.{i}.*` decoder-block tensors (Qwen2/Qwen3/Llama/Mistral/...).

Operation:
- `gguf_prune_layers`: drop whole decoder blocks (every `blk.{i}.*` tensor),
  renumber the remaining blocks and decrement `{arch}.block_count`. Tensor
  payloads are copied verbatim, so quantization (Q4_K_M, Q3_K_M, ...) is never
  re-encoded and per-tensor quant type/quality is preserved exactly. MLP width
  changes can require repacking shared quantization blocks and are outside
  this byte-preserving operation.

Policy compliance (`suite/NOETOME/AGENTS.md`):
- Validation requires stdlib only (no torch/transformers import); execution is
  local-only with zero network access and streaming chunked copies.
- Fail-closed container checks: magic/version, single non-split file, no
  external expert weights, no LoRA adapters, block-tensor coverage must equal
  `0..block_count-1`, every tensor type must be in the bounded ggml block-size
  table, and the tensor layout chain (aligned offsets, no gaps, bounded
  trailing bytes) must hold exactly.
- Retains input/output SHA-256 receipts, byte/element deltas, and explicit
  `model_debt`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..contracts import ValidationError, _decode, read_bytes
from .surgery import _sha256_file

VALID_GGUF_OPERATIONS = ("gguf_prune_layers",)
GGUF_MAGIC = b"GGUF"
GGUF_VERSIONS = (2, 3)
KV_STRING = 8
KV_ARRAY = 9
KV_SCALAR: Dict[int, Tuple[str, int]] = {
    0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4),
    5: ("i", 4), 6: ("f", 4), 7: ("?", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
}
# Classic ggml tensor-type ids -> (block_elements, block_bytes). Anything not
# listed fails closed with an explicit "unsupported ggml type" error; wrong
# entries cannot corrupt output because the layout chain is cross-checked.
GGML_BLOCKS: Dict[int, Tuple[int, int]] = {
    0: (1, 4),    # F32
    1: (1, 2),    # F16
    26: (1, 2),   # BF16
    2: (32, 20),  # Q4_0
    3: (32, 24),  # Q4_1
    6: (32, 22),  # Q5_0
    7: (32, 24),  # Q5_1
    8: (32, 34),  # Q8_0
    9: (32, 36),  # Q8_1
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),   # IQ2_XXS
    17: (256, 74),   # IQ2_XS
    18: (256, 98),   # IQ3_XXS
    19: (256, 50),   # IQ1_S
    20: (256, 144),  # IQ4_NL
    24: (256, 136),  # IQ4_XS
    25: (256, 56),   # IQ1_M
}
GGML_TYPE_NAMES: Dict[int, str] = {
    0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1", 8: "q8_0",
    9: "q8_1", 10: "q2_K", 11: "q3_K", 12: "q4_K", 13: "q5_K", 14: "q6_K",
    15: "q8_K", 16: "iq2_xxs", 17: "iq2_xs", 18: "iq3_xxs", 19: "iq1_s",
    20: "iq4_nl", 24: "iq4_xs", 25: "iq1_m", 26: "bf16",
}
DEFAULT_ALIGNMENT = 32
MAX_TENSORS = 1_000_000
MAX_KVS = 100_000
MAX_STRING_BYTES = 1 << 22
MAX_DIMS = 4
_COPY_CHUNK = 1 << 20
_WORKER_MEMORY_BYTES = 1 << 30


def _read_exact(f: Any, n: int, where: str) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise ValidationError(f"{where}: unexpected end of file ({len(data)} of {n} bytes)")
    return data


def _read_len(f: Any, version: int, where: str) -> int:
    if version <= 2:
        (n,) = struct.unpack("<I", _read_exact(f, 4, where))
    else:
        (n,) = struct.unpack("<Q", _read_exact(f, 8, where))
    if n > MAX_STRING_BYTES:
        raise ValidationError(f"{where}: string length {n} exceeds bound {MAX_STRING_BYTES}")
    return n


def _read_string(f: Any, version: int, where: str) -> bytes:
    n = _read_len(f, version, where)
    return _read_exact(f, n, where)


def _read_kv_value(f: Any, version: int, type_id: int, where: str) -> Any:
    if type_id == KV_STRING:
        return _read_string(f, version, where)
    if type_id == KV_ARRAY:
        (elem_type,) = struct.unpack("<I", _read_exact(f, 4, where))
        if elem_type == KV_ARRAY:
            raise ValidationError(f"{where}: nested arrays are not supported")
        if elem_type not in KV_SCALAR and elem_type != KV_STRING:
            raise ValidationError(f"{where}: unsupported array element type {elem_type}")
        count = _read_len(f, version, where)
        if count > MAX_STRING_BYTES:
            raise ValidationError(f"{where}: array length {count} exceeds bound")
        if elem_type == KV_STRING:
            elements = [_read_string(f, version, where) for _ in range(count)]
        else:
            fmt, size = KV_SCALAR[elem_type]
            elements = list(struct.unpack("<" + fmt * count, _read_exact(f, size * count, where)))
        return (elem_type, elements)
    if type_id not in KV_SCALAR:
        raise ValidationError(f"{where}: unsupported metadata value type {type_id}")
    fmt, size = KV_SCALAR[type_id]
    return struct.unpack("<" + fmt, _read_exact(f, size, where))[0]


def _tensor_nbytes(ne: List[int], type_id: int, name: str) -> int:
    if type_id not in GGML_BLOCKS:
        raise ValidationError(
            f"tensor {name}: unsupported ggml type {type_id} "
            f"({GGML_TYPE_NAMES.get(type_id, 'unknown')}); not in the bounded size table"
        )
    block_elems, block_bytes = GGML_BLOCKS[type_id]
    total = (ne[0] + block_elems - 1) // block_elems * block_bytes
    for dim in ne[1:]:
        total *= dim
    return total


def _parse_gguf(path: Path) -> Dict[str, Any]:
    """Parse and strictly validate a single-file GGUF container (stdlib only)."""
    file_size = path.stat().st_size
    if file_size < 24:
        raise ValidationError(f"{path.name}: file too small to be a GGUF container ({file_size} bytes)")
    with path.open("rb") as f:
        magic = _read_exact(f, 4, "header")
        if magic != GGUF_MAGIC:
            raise ValidationError(f"{path.name}: not a GGUF file (magic {magic!r})")
        (version,) = struct.unpack("<I", _read_exact(f, 4, "header"))
        if version not in GGUF_VERSIONS:
            raise ValidationError(f"{path.name}: unsupported GGUF version {version} (expected 2 or 3)")
        n_tensors, n_kv = struct.unpack("<QQ", _read_exact(f, 16, "header"))
        if not 1 <= n_tensors <= MAX_TENSORS:
            raise ValidationError(f"{path.name}: implausible tensor count {n_tensors}")
        if not 1 <= n_kv <= MAX_KVS:
            raise ValidationError(f"{path.name}: implausible metadata count {n_kv}")
        kvs: List[Tuple[str, int, Any]] = []
        for _ in range(n_kv):
            key = _read_string(f, version, "metadata").decode("utf-8")
            (type_id,) = struct.unpack("<I", _read_exact(f, 4, f"metadata {key}"))
            value = _read_kv_value(f, version, type_id, f"metadata {key}")
            kvs.append((key, type_id, value))
        tensors: List[Dict[str, Any]] = []
        for _ in range(n_tensors):
            name = _read_string(f, version, "tensor info").decode("utf-8")
            (n_dims,) = struct.unpack("<I", _read_exact(f, 4, f"tensor {name}"))
            if not 1 <= n_dims <= MAX_DIMS:
                raise ValidationError(f"tensor {name}: unsupported n_dims {n_dims}")
            ne = list(struct.unpack("<" + "Q" * n_dims, _read_exact(f, 8 * n_dims, f"tensor {name}")))
            if any(dim < 1 for dim in ne):
                raise ValidationError(f"tensor {name}: invalid shape {ne}")
            (type_id,) = struct.unpack("<I", _read_exact(f, 4, f"tensor {name}"))
            (offset,) = struct.unpack("<Q", _read_exact(f, 8, f"tensor {name}"))
            tensors.append({"name": name, "ne": ne, "type": type_id, "offset": offset})
        info_end = f.tell()
    kv_map = {key: (type_id, value) for key, type_id, value in kvs}

    for key in ("split.no", "split.count", "split.tensors"):
        if key in kv_map:
            raise ValidationError(f"{path.name}: split GGUF files are not supported ({key} present)")
    if "expert_weights_path" in kv_map:
        raise ValidationError(f"{path.name}: external expert weight files are not supported")
    if kv_map.get("general.type", (0, None))[1] == "adapter" or any(
        t["name"].startswith("adapter.") for t in tensors
    ):
        raise ValidationError(f"{path.name}: LoRA adapter GGUF files are not supported")

    arch_entry = kv_map.get("general.architecture")
    if arch_entry is None or arch_entry[0] != KV_STRING or not isinstance(arch_entry[1], (bytes, str)) or not arch_entry[1]:
        raise ValidationError(f"{path.name}: general.architecture (string) metadata key is required")
    arch = arch_entry[1].decode("utf-8") if isinstance(arch_entry[1], bytes) else arch_entry[1]
    block_entry = kv_map.get(f"{arch}.block_count")
    if block_entry is None or block_entry[0] not in (4, 10) or type(block_entry[1]) is not int:
        raise ValidationError(f"{path.name}: {arch}.block_count (u32/u64) metadata key is required")
    block_count = int(block_entry[1])
    if block_count < 2:
        raise ValidationError(f"{path.name}: {arch}.block_count must be >= 2 (got {block_count})")

    align_entry = kv_map.get("general.alignment", (4, DEFAULT_ALIGNMENT))
    alignment = align_entry[1]
    if type(alignment) is not int or not 1 <= alignment <= (1 << 20):
        raise ValidationError(f"{path.name}: general.alignment must be an int in 1..{1 << 20}")

    data_start = (info_end + alignment - 1) // alignment * alignment
    data_end = file_size - data_start
    if data_end <= 0:
        raise ValidationError(f"{path.name}: no tensor data section after metadata")

    present = set()
    for t in tensors:
        if not t["name"].startswith("blk."):
            continue
        parts = t["name"].split(".")
        if len(parts) < 3 or not parts[1].isdigit():
            raise ValidationError(f"{path.name}: malformed block tensor name {t['name']!r}")
        layer = int(parts[1])
        if not 0 <= layer < block_count:
            raise ValidationError(
                f"{path.name}: tensor {t['name']} layer index outside 0..{block_count - 1}"
            )
        present.add(layer)
    if present != set(range(block_count)):
        missing = sorted(set(range(block_count)) - present)
        raise ValidationError(
            f"{path.name}: block tensor coverage does not match {arch}.block_count "
            f"(missing layers {missing[:8]})"
        )

    ordered = sorted(tensors, key=lambda t: t["offset"])
    cursor = 0
    for t in ordered:
        t["nbytes"] = _tensor_nbytes(t["ne"], t["type"], t["name"])
        if t["offset"] != cursor:
            raise ValidationError(
                f"{path.name}: tensor {t['name']} breaks the layout chain "
                f"(offset {t['offset']} != expected {cursor})"
            )
        if t["offset"] + t["nbytes"] > data_end:
            raise ValidationError(f"{path.name}: tensor {t['name']} exceeds the data section")
        cursor = (t["offset"] + t["nbytes"] + alignment - 1) // alignment * alignment
    last = ordered[-1]
    trailing = data_end - (last["offset"] + last["nbytes"])
    if trailing < 0 or trailing >= alignment:
        raise ValidationError(
            f"{path.name}: unexpected trailing bytes after final tensor ({trailing})"
        )

    return {
        "version": version,
        "kvs": kvs,
        "tensors": tensors,
        "alignment": alignment,
        "data_start": data_start,
        "file_size": file_size,
        "architecture": arch,
        "block_count": block_count,
    }


def _resolve_gguf_file(raw: Any, base_dir: Optional[Path]) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ValidationError("model_gguf: expected non-empty local file path")
    if "://" in raw:
        raise ValidationError(f"model_gguf: remote URI forbidden ({raw!r})")
    p = Path(raw)
    if not p.is_absolute() and base_dir is not None:
        candidate = (base_dir / p).resolve()
        if candidate.exists():
            p = candidate
    p = p.resolve()
    if not p.is_file():
        raise ValidationError(f"model_gguf: local GGUF file not found ({raw!r})")
    return p


def _validate_drop_layers(decl: Dict[str, Any], block_count: int) -> List[int]:
    drop = decl.get("drop_layers")
    if not isinstance(drop, list) or not drop:
        raise ValidationError(
            "drop_layers: expected non-empty list of explicit layer indices "
            "(GGUF pruning has no calibration auto-selection)"
        )
    if any(type(i) is not int or not (0 <= i < block_count) for i in drop):
        raise ValidationError(f"drop_layers: indices must be integers in 0..{block_count - 1}")
    if len(set(drop)) != len(drop):
        raise ValidationError("drop_layers: duplicate indices")
    if len(drop) >= block_count:
        raise ValidationError("drop_layers: cannot drop all layers")
    return sorted(int(i) for i in drop)


def validate_gguf_surgery_spec(spec_path: str | Path) -> Dict[str, Any]:
    """Validate a GGUF surgery spec and container without importing torch."""
    path = Path(spec_path).resolve(strict=True)
    raw = read_bytes(path)
    spec_sha = hashlib.sha256(raw).hexdigest()
    decl = _decode(raw)
    if not isinstance(decl, dict):
        raise ValidationError("surgery spec must be a JSON object")

    op = decl.get("operation")
    if op not in VALID_GGUF_OPERATIONS:
        raise ValidationError(f"operation: expected one of {VALID_GGUF_OPERATIONS}, got {op!r}")

    model_path = _resolve_gguf_file(decl.get("model_gguf", ""), path.parent)
    parsed = _parse_gguf(model_path)
    drop = _validate_drop_layers(decl, parsed["block_count"])

    return {
        "schema": "noetome.gguf-surgery-validation.v1",
        "valid": True,
        "execution_performed": False,
        "spec_sha256": spec_sha,
        "operation": op,
        "model_gguf": str(model_path),
        "gguf_sha256": _sha256_file(model_path),
        "gguf_version": parsed["version"],
        "architecture": parsed["architecture"],
        "block_count": parsed["block_count"],
        "tensor_count": len(parsed["tensors"]),
        "drop_layers": drop,
        "layers_after": parsed["block_count"] - len(drop),
        "file_bytes": parsed["file_size"],
    }


def _append_len(buf: bytearray, version: int, n: int) -> None:
    if version <= 2:
        buf += struct.pack("<I", n)
    else:
        buf += struct.pack("<Q", n)


def _append_string(buf: bytearray, version: int, value: bytes) -> None:
    _append_len(buf, version, len(value))
    buf += value


def _append_kv(buf: bytearray, version: int, key: str, type_id: int, value: Any) -> None:
    _append_string(buf, version, key.encode("utf-8"))
    buf += struct.pack("<I", type_id)
    if type_id == KV_STRING:
        _append_string(buf, version, value)
    elif type_id == KV_ARRAY:
        elem_type, elements = value
        buf += struct.pack("<I", elem_type)
        _append_len(buf, version, len(elements))
        if elem_type == KV_STRING:
            for element in elements:
                _append_string(buf, version, element)
        else:
            fmt, _size = KV_SCALAR[elem_type]
            for element in elements:
                buf += struct.pack("<" + fmt, element)
    else:
        fmt, _size = KV_SCALAR[type_id]
        buf += struct.pack("<" + fmt, value)


def _write_pruned_gguf(src: Path, parsed: Dict[str, Any], drop: List[int], dest: Path) -> Dict[str, Any]:
    """Rewrite the container with whole blocks removed; tensor bytes are copied verbatim."""
    block_count = parsed["block_count"]
    drop_set = set(drop)
    kept_layers = [i for i in range(block_count) if i not in drop_set]
    remap = {old: new for new, old in enumerate(kept_layers)}
    arch = parsed["architecture"]
    version = parsed["version"]
    alignment = parsed["alignment"]

    kept: List[Dict[str, Any]] = []
    for t in parsed["tensors"]:
        name = t["name"]
        if name.startswith("blk."):
            parts = name.split(".")
            layer = int(parts[1])
            if layer in drop_set:
                continue
            name = f"blk.{remap[layer]}.{'.'.join(parts[2:])}"
        kept.append({"name": name, "ne": t["ne"], "type": t["type"],
                     "nbytes": t["nbytes"], "src_offset": t["offset"]})

    cursor = 0
    for t in kept:
        t["offset"] = cursor
        cursor = (cursor + t["nbytes"] + alignment - 1) // alignment * alignment

    out = bytearray()
    out += GGUF_MAGIC
    out += struct.pack("<I", version)
    out += struct.pack("<QQ", len(kept), len(parsed["kvs"]))
    for key, type_id, value in parsed["kvs"]:
        if key == f"{arch}.block_count":
            value = len(kept_layers)
        _append_kv(out, version, key, type_id, value)
    for t in kept:
        _append_string(out, version, t["name"].encode("utf-8"))
        out += struct.pack("<I", len(t["ne"]))
        out += struct.pack("<" + "Q" * len(t["ne"]), *t["ne"])
        out += struct.pack("<I", t["type"])
        out += struct.pack("<Q", t["offset"])
    while len(out) % alignment:
        out += b"\x00"

    bytes_before = parsed["file_size"]
    elements_before = 0
    for t in parsed["tensors"]:
        prod = 1
        for dim in t["ne"]:
            prod *= dim
        elements_before += prod
    elements_after = 0
    for t in kept:
        prod = 1
        for dim in t["ne"]:
            prod *= dim
        elements_after += prod

    with dest.open("wb") as w, src.open("rb") as r:
        w.write(out)
        position = len(out)
        for t in kept:
            if t["offset"] > position:
                w.write(b"\x00" * (t["offset"] - position))
                position = t["offset"]
            r.seek(parsed["data_start"] + t["src_offset"])
            remaining = t["nbytes"]
            while remaining > 0:
                chunk = r.read(min(_COPY_CHUNK, remaining))
                if not chunk:
                    raise ValidationError(
                        f"tensor {t['name']}: unexpected EOF copying tensor payload"
                    )
                w.write(chunk)
                remaining -= len(chunk)
            position = t["offset"] + t["nbytes"]
        w.flush()
        os.fsync(w.fileno())

    return {
        "layers_before": block_count,
        "layers_after": len(kept_layers),
        "dropped_layers": list(drop),
        "tensors_before": len(parsed["tensors"]),
        "tensors_after": len(kept),
        "tensor_elements_before": elements_before,
        "tensor_elements_after": elements_after,
        "bytes_before": bytes_before,
        "bytes_after": dest.stat().st_size,
        "bytes_removed": bytes_before - dest.stat().st_size,
    }


def _execute_gguf_surgery(spec_path: str | Path, out_gguf_path: str | Path) -> Dict[str, Any]:
    """Worker entrypoint: prune whole blocks from a local GGUF container."""
    meta = validate_gguf_surgery_spec(spec_path)
    src = Path(meta["model_gguf"])
    parsed = _parse_gguf(src)
    dest = Path(out_gguf_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    stats = _write_pruned_gguf(src, parsed, meta["drop_layers"], dest)
    return {
        "schema": "noetome.gguf-surgery.v1",
        "operation": meta["operation"],
        "input_gguf": str(src),
        "input_sha256": meta["gguf_sha256"],
        "output_gguf": str(dest),
        "output_sha256": _sha256_file(dest),
        "gguf_version": parsed["version"],
        "architecture": parsed["architecture"],
        "alignment": parsed["alignment"],
        "quantization_preserved": True,
        **stats,
    }


def run_gguf_surgery(
    spec_path: str | Path,
    output_dir: str | Path,
    *,
    timeout_seconds: float = 300.0,
) -> Dict[str, Any]:
    """Run bounded local GGUF layer surgery inside a supervised NOETOME worker."""
    from .execution import run_worker
    from .session import _fresh_directory, _open

    if not math.isfinite(timeout_seconds) or not (0 < timeout_seconds <= 300):
        raise ValidationError("timeout_seconds: expected >0 and <=300 (supervised worker bound)")

    meta = validate_gguf_surgery_spec(spec_path)
    out_root, fd = _fresh_directory(output_dir)
    out_gguf = out_root / "pruned_model" / f"{Path(meta['model_gguf']).stem}.pruned.gguf"
    try:
        worker = run_worker(
            _execute_gguf_surgery,
            str(Path(spec_path).resolve()),
            str(out_gguf),
            timeout_seconds=timeout_seconds,
            memory_bytes=_WORKER_MEMORY_BYTES,
        )
        completed = worker.status == "completed" and worker.cleanup_confirmed
        result = {
            "schema": "noetome.gguf-surgery-result.v1",
            "operation": meta["operation"],
            "status": "completed" if completed else ("failed" if worker.status == "completed" else worker.status),
            "surgery": worker.value if completed else None,
            "reason": None if completed else (worker.error or "worker cleanup was not confirmed"),
            "identity": {
                "spec_sha256": meta["spec_sha256"],
                "input_gguf_sha256": meta["gguf_sha256"],
            },
            "execution_boundary": {
                "status": worker.status,
                "cleanup_confirmed": worker.cleanup_confirmed,
                "memory_enforcement": worker.memory_enforcement,
            },
            "publication": {"state": "local-only", "qihse_published": False},
            "model_debt": [
                "Whole-layer removal changes model behavior; the pruned GGUF requires "
                "downstream task evaluation (e.g. MTR-124 re-execution naming gate) before promotion.",
                "No authenticated QIHSE publication or hard memory isolation.",
                "general.name / general.size_label metadata are copied verbatim and may no "
                "longer describe the pruned model size.",
            ] + ([] if completed else ["Worker incomplete; inspect output directory for partial artifacts."]),
            "output_dir": str(out_root),
        }
        data = (json.dumps(result, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        with _open(fd, "result.pending") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace("result.pending", "result.json", src_dir_fd=fd, dst_dir_fd=fd)
        os.fsync(fd)
        return result
    finally:
        os.close(fd)
