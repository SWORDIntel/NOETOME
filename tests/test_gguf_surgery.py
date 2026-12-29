"""Tests for NOETOME bounded local GGUF layer-pruning surgery.

The synthetic GGUF builder and verifier below are deliberately independent of
the runtime module's own parser/writer so container round-trip bugs cannot
cancel out.
"""
from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "bin" / "noetome.py"

# Classic ggml block sizes (elements, bytes) — mirrors ggml type_traits.
BLOCKS = {0: (1, 4), 1: (1, 2), 2: (32, 20), 3: (32, 24), 6: (32, 22), 7: (32, 24),
          8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
          13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
          18: (256, 98), 19: (256, 50), 20: (256, 144), 24: (256, 136), 25: (256, 56),
          26: (1, 2), 22: (256, 82)}  # 22 (iq2_s) only for the synthetic writer; runtime rejects it
KV_SCALAR = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4),
             5: ("i", 4), 6: ("f", 4), 7: ("?", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8)}
KV_STRING = 8
KV_ARRAY = 9


def _run_cli(*args: str) -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, str(LAUNCHER), *args],
        capture_output=True, text=True, timeout=60,
    )
    return proc.returncode, json.loads(proc.stdout)


def _payload(name: str, n: int) -> bytes:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return (digest * (n // 32 + 1))[:n]


def _layer_tensors(i: int) -> list[tuple[str, list[int], int]]:
    return [
        (f"blk.{i}.attn_norm.weight", [32], 1),        # f16
        (f"blk.{i}.attn_q.weight", [32, 32], 8),       # q8_0
        (f"blk.{i}.ffn_gate.weight", [256, 2], 12),    # q4_K
        (f"blk.{i}.ffn_down.weight", [256, 2], 14),    # q6_K
    ]


def _default_tensors(n_layers: int) -> list[tuple[str, list[int], int]]:
    tensors = [("token_embd.weight", [32, 16], 0), ("output.weight", [32, 16], 8)]
    for i in range(n_layers):
        tensors.extend(_layer_tensors(i))
    tensors.append(("output_norm.weight", [32], 1))
    return tensors


def _default_kvs(n_layers: int, arch: str = "qwen2") -> list[tuple[str, int, object]]:
    return [
        ("general.architecture", KV_STRING, b"qwen2"),
        ("general.type", KV_STRING, b"model"),
        ("general.name", KV_STRING, b"gguf-surgery-test"),
        ("general.file_type", 4, 15),
        ("general.alignment", 4, 32),
        (f"{arch}.block_count", 4, n_layers),
        ("tokenizer.ggml.tokens", KV_ARRAY, (KV_STRING, [b"<0x00>", b"hello"])),
        ("tokenizer.ggml.token_type", KV_ARRAY, (5, [1, 2])),
        ("test.float.meta", 6, 1.5),
        ("test.bool.meta", 7, True),
    ]


def _write_gguf(path: Path, *, n_layers: int = 4, version: int = 3,
                kvs: list[tuple[str, int, object]] | None = None,
                tensors: list[tuple[str, list[int], int]] | None = None,
                alignment: int = 32, offset_gap: int = 0,
                extra_kvs: list[tuple[str, int, object]] | None = None) -> None:
    kvs = _default_kvs(n_layers) if kvs is None else list(kvs)
    if extra_kvs:
        kvs.extend(extra_kvs)
    tensors = _default_tensors(n_layers) if tensors is None else list(tensors)

    def wlen(buf: bytearray, n: int) -> None:
        buf += struct.pack("<I" if version <= 2 else "<Q", n)

    def wstr(buf: bytearray, raw: bytes) -> None:
        wlen(buf, len(raw))
        buf += raw

    out = bytearray()
    out += b"GGUF" + struct.pack("<I", version) + struct.pack("<QQ", len(tensors), len(kvs))
    for key, type_id, value in kvs:
        wstr(out, key.encode("utf-8"))
        out += struct.pack("<I", type_id)
        if type_id == KV_STRING:
            wstr(out, value)
        elif type_id == KV_ARRAY:
            elem_type, elements = value
            out += struct.pack("<I", elem_type)
            wlen(out, len(elements))
            for element in elements:
                if elem_type == KV_STRING:
                    wstr(out, element)
                else:
                    out += struct.pack("<" + KV_SCALAR[elem_type][0], element)
        else:
            out += struct.pack("<" + KV_SCALAR[type_id][0], value)
    cursor = 0
    placements = []
    for name, ne, type_id in tensors:
        block_elems, block_bytes = BLOCKS[type_id]
        nbytes = (ne[0] + block_elems - 1) // block_elems * block_bytes
        for dim in ne[1:]:
            nbytes *= dim
        placements.append((name, ne, type_id, cursor, nbytes, _payload(name, nbytes)))
        cursor = (cursor + nbytes + alignment - 1) // alignment * alignment + offset_gap
    for name, ne, type_id, offset, _nbytes, _payload_bytes in placements:
        wstr(out, name.encode("utf-8"))
        out += struct.pack("<I", len(ne)) + struct.pack("<" + "Q" * len(ne), *ne)
        out += struct.pack("<I", type_id) + struct.pack("<Q", offset)
    while len(out) % alignment:
        out += b"\x00"
    with path.open("wb") as f:
        f.write(out)
        position = len(out)
        for _name, _ne, _type, offset, nbytes, payload in placements:
            if offset > position:
                f.write(b"\x00" * (offset - position))
                position = offset
            f.write(payload)
            position = offset + nbytes


def _parse_gguf(path: Path) -> dict:
    """Independent verifier: returns kvs, tensors (with payload bytes), layout."""
    data = path.open("rb").read()
    assert data[:4] == b"GGUF"
    version, = struct.unpack_from("<I", data, 4)
    n_tensors, n_kv = struct.unpack_from("<QQ", data, 8)
    pos = 24

    def rstr() -> bytes:
        nonlocal pos
        n = struct.unpack_from("<I" if version <= 2 else "<Q", data, pos)[0]
        pos += 4 if version <= 2 else 8
        raw = data[pos:pos + n]
        pos += n
        return raw

    kvs = {}
    for _ in range(n_kv):
        key = rstr().decode("utf-8")
        type_id, = struct.unpack_from("<I", data, pos); pos += 4
        if type_id == KV_STRING:
            value = rstr()
        elif type_id == KV_ARRAY:
            elem_type, = struct.unpack_from("<I", data, pos); pos += 4
            count = struct.unpack_from("<I" if version <= 2 else "<Q", data, pos)[0]
            pos += 4 if version <= 2 else 8
            if elem_type == KV_STRING:
                value = (elem_type, [rstr() for _ in range(count)])
            else:
                fmt, size = KV_SCALAR[elem_type]
                value = (elem_type, list(struct.unpack_from("<" + fmt * count, data, pos)))
                pos += size * count
        else:
            fmt, size = KV_SCALAR[type_id]
            value = struct.unpack_from("<" + fmt, data, pos)[0]
            pos += size
        kvs[key] = value
    tensors = []
    for _ in range(n_tensors):
        name = rstr().decode("utf-8")
        nd, = struct.unpack_from("<I", data, pos); pos += 4
        ne = list(struct.unpack_from("<" + "Q" * nd, data, pos)); pos += 8 * nd
        type_id, offset = struct.unpack_from("<IQ", data, pos); pos += 12
        tensors.append({"name": name, "ne": ne, "type": type_id, "offset": offset})
    alignment = kvs.get("general.alignment", 32)
    data_start = (pos + alignment - 1) // alignment * alignment
    for t in tensors:
        block_elems, block_bytes = BLOCKS[t["type"]]
        nbytes = (t["ne"][0] + block_elems - 1) // block_elems * block_bytes
        for dim in t["ne"][1:]:
            nbytes *= dim
        t["nbytes"] = nbytes
        t["bytes"] = data[data_start + t["offset"]: data_start + t["offset"] + nbytes]
        assert len(t["bytes"]) == nbytes
    return {"version": version, "kvs": kvs, "tensors": tensors,
            "alignment": alignment, "data_start": data_start, "file_size": len(data)}


def _spec(tmp_path: Path, model: Path, drop: object, op: str = "gguf_prune_layers") -> Path:
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"operation": op, "model_gguf": str(model), "drop_layers": drop}),
                    encoding="utf-8")
    return spec


def test_validate_rejects_remote_uri(tmp_path: Path):
    spec = tmp_path / "bad.json"
    spec.write_text(json.dumps({
        "operation": "gguf_prune_layers",
        "model_gguf": "https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF",
        "drop_layers": [1],
    }), encoding="utf-8")
    code, res = _run_cli("gguf-surgery", "validate", "--spec", str(spec))
    assert code == 2
    assert res["schema"] == "noetome.error.v1"
    assert "remote URI forbidden" in res["error"]["message"]


def test_validate_rejects_missing_file(tmp_path: Path):
    code, res = _run_cli("gguf-surgery", "validate", "--spec", str(_spec(tmp_path, tmp_path / "absent.gguf", [1])))
    assert code == 2
    assert "local GGUF file not found" in res["error"]["message"]


def test_validate_rejects_bad_magic(tmp_path: Path):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"JUNK" + b"\x00" * 64)
    code, res = _run_cli("gguf-surgery", "validate", "--spec", str(_spec(tmp_path, bad, [1])))
    assert code == 2
    assert "not a GGUF file" in res["error"]["message"]


def test_validate_rejects_split_gguf(tmp_path: Path):
    gguf = tmp_path / "split.gguf"
    _write_gguf(gguf, n_layers=4, extra_kvs=[("split.count", 4, 2)])
    code, res = _run_cli("gguf-surgery", "validate", "--spec", str(_spec(tmp_path, gguf, [1])))
    assert code == 2
    assert "split GGUF" in res["error"]["message"]


@pytest.mark.parametrize("drop", [[], [1, 1], [99], [0, 1, 2, 3], "1"])
def test_validate_rejects_bad_drop_layers(tmp_path: Path, drop):
    gguf = tmp_path / "model.gguf"
    _write_gguf(gguf, n_layers=4)
    code, res = _run_cli("gguf-surgery", "validate", "--spec", str(_spec(tmp_path, gguf, drop)))
    assert code == 2
    assert "drop_layers" in res["error"]["message"]


def test_validate_rejects_unknown_operation(tmp_path: Path):
    gguf = tmp_path / "model.gguf"
    _write_gguf(gguf, n_layers=4)
    code, res = _run_cli("gguf-surgery", "validate", "--spec", str(_spec(tmp_path, gguf, [1], op="gguf_prune_channels")))
    assert code == 2
    assert "operation" in res["error"]["message"]


def test_validate_envelope_fields(tmp_path: Path):
    gguf = tmp_path / "model.gguf"
    _write_gguf(gguf, n_layers=4)
    code, res = _run_cli("gguf-surgery", "validate", "--spec", str(_spec(tmp_path, gguf, [1, 3])))
    assert code == 0
    assert res["schema"] == "noetome.gguf-surgery-validation.v1"
    assert res["valid"] is True and res["execution_performed"] is False
    assert res["operation"] == "gguf_prune_layers"
    assert res["model_gguf"] == str(gguf.resolve())
    assert res["gguf_sha256"] == hashlib.sha256(gguf.read_bytes()).hexdigest()
    assert res["gguf_version"] == 3
    assert res["architecture"] == "qwen2"
    assert res["block_count"] == 4
    assert res["tensor_count"] == 2 + 4 * 4 + 1
    assert res["drop_layers"] == [1, 3]
    assert res["layers_after"] == 2
    assert res["file_bytes"] == gguf.stat().st_size


def test_run_prunes_layers_and_preserves_payload(tmp_path: Path):
    gguf = tmp_path / "model.gguf"
    _write_gguf(gguf, n_layers=4, version=3)
    input_sha = hashlib.sha256(gguf.read_bytes()).hexdigest()
    input_parsed = _parse_gguf(gguf)
    out_dir = tmp_path / "run-out"
    code, res = _run_cli("gguf-surgery", "run", "--spec", str(_spec(tmp_path, gguf, [1, 3])),
                         "--output-dir", str(out_dir))
    assert code == 0
    assert res["schema"] == "noetome.gguf-surgery-result.v1"
    assert res["status"] == "completed"
    assert res["surgery"]["schema"] == "noetome.gguf-surgery.v1"
    assert res["surgery"]["quantization_preserved"] is True
    assert res["surgery"]["input_sha256"] == input_sha
    assert res["identity"]["input_gguf_sha256"] == input_sha
    assert res["surgery"]["layers_before"] == 4
    assert res["surgery"]["layers_after"] == 2
    assert res["surgery"]["dropped_layers"] == [1, 3]
    assert res["surgery"]["tensors_before"] == 2 + 4 * 4 + 1
    assert res["surgery"]["tensors_after"] == 2 + 2 * 4 + 1
    assert res["surgery"]["bytes_removed"] > 0
    assert res["surgery"]["bytes_before"] == gguf.stat().st_size
    assert res["surgery"]["bytes_after"] == res["surgery"]["bytes_before"] - res["surgery"]["bytes_removed"]

    pruned = out_dir / "pruned_model" / "model.pruned.gguf"
    assert pruned.is_file()
    assert res["surgery"]["output_gguf"] == str(pruned)
    assert res["surgery"]["output_sha256"] == hashlib.sha256(pruned.read_bytes()).hexdigest()

    parsed = _parse_gguf(pruned)
    assert parsed["version"] == 3
    assert parsed["kvs"]["qwen2.block_count"] == 2
    assert parsed["kvs"]["general.architecture"] == b"qwen2"
    assert parsed["kvs"]["general.file_type"] == 15
    assert parsed["kvs"]["tokenizer.ggml.tokens"] == (KV_STRING, [b"<0x00>", b"hello"])
    assert parsed["kvs"]["tokenizer.ggml.token_type"] == (5, [1, 2])
    assert parsed["kvs"]["test.float.meta"] == pytest.approx(1.5)
    assert parsed["kvs"]["test.bool.meta"] is True

    names = sorted(t["name"] for t in parsed["tensors"])
    expected = sorted(["token_embd.weight", "output.weight", "output_norm.weight"] +
                      [f"blk.{new}.{suffix}" for old, new in ((0, 0), (2, 1))
                       for suffix in ("attn_norm.weight", "attn_q.weight", "ffn_gate.weight", "ffn_down.weight")])
    assert names == expected

    # Kept tensor payloads are byte-identical to the originals (renumbered names).
    out_by_name = {t["name"]: t for t in parsed["tensors"]}
    in_by_name = {t["name"]: t for t in input_parsed["tensors"]}
    for old, new in ((0, 0), (2, 1)):
        for suffix in ("attn_norm.weight", "attn_q.weight", "ffn_gate.weight", "ffn_down.weight"):
            assert out_by_name[f"blk.{new}.{suffix}"]["bytes"] == in_by_name[f"blk.{old}.{suffix}"]["bytes"]
    for name in ("token_embd.weight", "output.weight", "output_norm.weight"):
        assert out_by_name[name]["bytes"] == in_by_name[name]["bytes"]

    # Layout chain of the output is dense and aligned.
    cursor = 0
    for t in sorted(parsed["tensors"], key=lambda x: x["offset"]):
        assert t["offset"] == cursor
        cursor = (t["offset"] + t["nbytes"] + parsed["alignment"] - 1) // parsed["alignment"] * parsed["alignment"]

    # The original file and the receipt are untouched / published.
    assert hashlib.sha256(gguf.read_bytes()).hexdigest() == input_sha
    receipt = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert receipt == res
    assert res["publication"] == {"state": "local-only", "qihse_published": False}
    assert res["model_debt"] and all(isinstance(d, str) for d in res["model_debt"])


def test_run_preserves_gguf_version_2(tmp_path: Path):
    gguf = tmp_path / "v2.gguf"
    _write_gguf(gguf, n_layers=3, version=2)
    out_dir = tmp_path / "run-out"
    code, res = _run_cli("gguf-surgery", "run", "--spec", str(_spec(tmp_path, gguf, [1])),
                         "--output-dir", str(out_dir))
    assert code == 0
    assert res["status"] == "completed"
    pruned = out_dir / "pruned_model" / "v2.pruned.gguf"
    parsed = _parse_gguf(pruned)
    assert parsed["version"] == 2
    assert parsed["kvs"]["qwen2.block_count"] == 2
    assert parsed["kvs"]["tokenizer.ggml.tokens"] == (KV_STRING, [b"<0x00>", b"hello"])


def test_run_rejects_layout_gap(tmp_path: Path):
    gguf = tmp_path / "gap.gguf"
    _write_gguf(gguf, n_layers=3, offset_gap=64)
    out_dir = tmp_path / "run-out"
    code, res = _run_cli("gguf-surgery", "run", "--spec", str(_spec(tmp_path, gguf, [1])),
                         "--output-dir", str(out_dir))
    assert code == 2
    assert res["schema"] == "noetome.error.v1"
    assert "breaks the layout chain" in res["error"]["message"]


def test_run_rejects_unknown_ggml_type(tmp_path: Path):
    gguf = tmp_path / "exotic.gguf"
    tensors = _default_tensors(3)
    tensors.append(("blk.0.ffn_exotic.weight", [256, 2], 22))  # iq2_s: not in the bounded table
    _write_gguf(gguf, n_layers=3, tensors=tensors)
    code, res = _run_cli("gguf-surgery", "validate", "--spec", str(_spec(tmp_path, gguf, [1])))
    assert code == 2
    assert "unsupported ggml type" in res["error"]["message"]


def test_run_rejects_block_count_coverage_mismatch(tmp_path: Path):
    gguf = tmp_path / "mismatch.gguf"
    tensors = [t for t in _default_tensors(3) if not t[0].startswith("blk.2.")]  # block_count stays 3
    _write_gguf(gguf, n_layers=3, tensors=tensors)
    code, res = _run_cli("gguf-surgery", "validate", "--spec", str(_spec(tmp_path, gguf, [1])))
    assert code == 2
    assert "block tensor coverage" in res["error"]["message"]


def test_run_rejects_symlinked_output_directory(tmp_path: Path):
    gguf = tmp_path / "model.gguf"
    _write_gguf(gguf, n_layers=3)
    real = tmp_path / "real"; real.mkdir()
    alias = tmp_path / "alias"; alias.symlink_to(real, target_is_directory=True)
    code, res = _run_cli("gguf-surgery", "run", "--spec", str(_spec(tmp_path, gguf, [1])),
                         "--output-dir", str(alias / "out"))
    assert code == 2
    assert not (real / "out").exists()


def test_run_rejects_invalid_timeout(tmp_path: Path):
    gguf = tmp_path / "model.gguf"
    _write_gguf(gguf, n_layers=3)
    code, res = _run_cli("gguf-surgery", "run", "--spec", str(_spec(tmp_path, gguf, [1])),
                         "--output-dir", str(tmp_path / "out"), "--timeout-seconds", "999")
    assert code == 2
    assert "timeout_seconds" in res["error"]["message"]
