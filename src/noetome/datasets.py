"""Bounded local artifact validation; metadata is not scientific evidence."""

import hashlib
import json
import math
import os
import re
import stat
import unicodedata
from pathlib import Path

MAX_MANIFEST_BYTES = 64 * 1024
MAX_TOTAL_BYTES = 8 * 1024 * 1024
MAX_ROW_BYTES = 64 * 1024
MAX_ROWS = 10000
MAX_DEPTH = 16
SPLITS = ("train", "validation", "test")


class DatasetValidationError(ValueError):
    """The handoff fails the local artifact contract."""


def _require(condition, message):
    if not condition:
        raise DatasetValidationError(message)


def _object(value, keys, where):
    _require(type(value) is dict and set(value) == set(keys),
             f"{where}: expected exactly {', '.join(keys)}")


def _text(value, where):
    _require(type(value) is str and bool(value.strip()) and len(value) <= 4096,
             f"{where}: expected nonempty text of at most 4096 characters")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def _json(raw):
    try:
        text = raw.decode("utf-8")
        depth, quoted, escaped = 0, False, False
        for char in text:
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char in "[{":
                depth += 1
                _require(depth <= MAX_DEPTH, "JSON nesting limit exceeded")
            elif char in "]}":
                depth -= 1
        value = json.loads(text, object_pairs_hook=_pairs,
                           parse_constant=lambda _: _require(False, "nonfinite JSON"))
        pending = [value]
        while pending:
            item = pending.pop()
            if isinstance(item, float):
                _require(math.isfinite(item), "nonfinite JSON")
            elif isinstance(item, dict):
                pending.extend(item.values())
            elif isinstance(item, list):
                pending.extend(item)
        return value
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise DatasetValidationError(f"invalid JSON: {exc}") from exc


def _open_local(path):
    """Walk descriptors without following symlinks, including parent directories."""
    parts = Path(os.path.abspath(path)).parts
    directory = os.open(parts[0], os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts[1:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                            dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                     dir_fd=directory)
        try:
            _require(stat.S_ISREG(os.fstat(fd).st_mode), "expected regular local file")
            return os.fdopen(fd, "rb")
        except BaseException:
            os.close(fd)
            raise
    finally:
        os.close(directory)


def _read(path, limit):
    with _open_local(path) as stream:
        _require(os.fstat(stream.fileno()).st_size <= limit, "file byte limit exceeded")
        raw = stream.read(limit + 1)
    _require(len(raw) <= limit, "file byte limit exceeded")
    return raw


def _reference(value, where):
    _object(value, ("ref", "sha256"), where)
    _text(value["ref"], where + ".ref")
    _digest(value["sha256"])


def _digest(value):
    _require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
             "expected lowercase SHA-256 digest")


def validate_dataset(path):
    """Validate a frozen v1 manifest and return a bounded summary, never rows.

    Raises DatasetValidationError for malformed, inaccessible or unsafe artifacts.
    Review/validation references are declarations, not fetched or authenticated.
    """
    try:
        return _validate(Path(path))
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        if isinstance(exc, DatasetValidationError):
            raise
        raise DatasetValidationError(f"dataset validation failed: {exc}") from exc


def _validate(path):
    raw = _read(path, MAX_MANIFEST_BYTES)
    manifest = _json(raw)
    _object(manifest, ("schema", "producer", "provenance", "review", "validation",
                       "frozen", "splits"), "manifest")
    _require(manifest["schema"] == "noetome.dataset.v1", "unsupported dataset schema")
    _require(manifest["frozen"] is True, "splits must be frozen")
    _object(manifest["producer"], ("name", "revision"), "producer")
    for key, value in manifest["producer"].items():
        _text(value, "producer." + key)
    provenance = manifest["provenance"]
    _object(provenance, ("synthetic", "generation_ref", "lineage_ref", "license_ref"),
            "provenance")
    _require(provenance["synthetic"] is True, "v1 requires explicit synthetic provenance")
    for key in ("generation_ref", "lineage_ref", "license_ref"):
        _text(provenance[key], "provenance." + key)
    for key in ("review", "validation"):
        _reference(manifest[key], key)
    _object(manifest["splits"], SPLITS, "splits")
    total_bytes, total_rows = 0, 0
    ids, contents, paths = set(), set(), set()
    counts = {}
    for split in SPLITS:
        shard = manifest["splits"][split]
        _object(shard, ("path", "sha256", "rows"), split)
        _digest(shard["sha256"])
        name = shard["path"]
        _text(name, split + ".path")
        _require(not name.startswith("/") and "\\" not in name and
                 ":" not in name and all(p not in ("", ".", "..") for p in name.split("/")),
                 "shard path must be relative without escapes")
        _require(name not in paths, "duplicate shard path")
        paths.add(name)
        expected = shard["rows"]
        _require(type(expected) is int and 1 <= expected <= MAX_ROWS,
                 "split rows must be an integer in 1..10000")
        _require(total_rows + expected <= MAX_ROWS, "total row limit exceeded")
        data = _read(path.parent / name, MAX_TOTAL_BYTES - total_bytes)
        total_bytes += len(data)
        _require(hashlib.sha256(data).hexdigest() == shard["sha256"], "shard hash mismatch")
        # shortcut: 8 MiB total in memory; use streaming if the contract grows.
        count = 0
        lines = data.split(b"\n")
        if lines[-1] == b"":
            lines.pop()
        for line in lines:
            _require(len(line) <= MAX_ROW_BYTES, "row byte limit exceeded")
            count += 1
            _require(count <= expected, "shard row count exceeded")
            row = _json(line)
            _object(row, ("id", "input", "label"), "row")
            for key, value in row.items():
                _text(value, "row." + key)
            _require(row["id"] not in ids, "duplicate record id")
            ids.add(row["id"])
            normalized = " ".join(unicodedata.normalize("NFC", row["input"]).split())
            fingerprint = hashlib.sha256(normalized.encode("utf-8")).digest()
            _require(fingerprint not in contents, "duplicate input content / split leakage")
            contents.add(fingerprint)
        _require(count == expected, "shard row count mismatch")
        counts[split] = count
        total_rows += count
    return {"schema": "noetome.dataset-validation.v1", "status": "validated",
            "manifest_sha256": hashlib.sha256(raw).hexdigest(), "rows": total_rows,
            "split_rows": counts,
            "qualification": ["local integrity and schema only", "references not authenticated",
                              "label truth not established", "mechanisms not validated",
                              "semantic near-duplicate leakage not checked",
                              "frozen identity checked, filesystem immutability not enforced"]}
