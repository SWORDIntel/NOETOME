"""Hash and read back explicitly selected local workflow artifacts, not their claims."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
from contextlib import contextmanager
from pathlib import Path

from ..contracts import MAX_JSON_BYTES, ValidationError, _decode, _fields, _integer

_SCHEMA = "noetome.offline-receipt.v1"
_MAX_FILES = 32
_MAX_TOTAL = 8 * MAX_JSON_BYTES
_COMPONENT = re.compile(r"[A-Za-z0-9_.-]{1,128}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def _parts(name):
    if type(name) is not str or len(name) > 512:
        raise ValidationError("expected a bounded relative artifact path")
    parts = name.split("/")
    if any(part in {".", ".."} or not _COMPONENT.fullmatch(part) for part in parts):
        raise ValidationError("expected a canonical relative artifact path")
    return parts


@contextmanager
def _directory(root, parts):
    fd = os.open(root, _DIR_FLAGS) if type(root) is not int else os.dup(root)
    try:
        for part in parts:
            child = os.open(part, _DIR_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _root(path):
    path = Path(path).absolute()
    if ".." in path.parts:
        raise ValidationError("receipt root must not contain '..'")
    try:
        with _directory(path.anchor, path.parts[1:]) as fd:
            yield fd
    except OSError as exc:
        raise ValidationError(f"cannot access receipt root: {exc}") from exc


def _read(fd, name, limit):
    parts = _parts(name)
    try:
        with _directory(fd, parts[:-1]) as directory:
            artifact = os.open(parts[-1], os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW,
                               dir_fd=directory)
            with os.fdopen(artifact, "rb") as stream:
                before = os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode):
                    raise ValidationError(f"{name}: expected a regular file")
                if before.st_size > limit:
                    raise ValidationError(f"{name}: artifact exceeds allowed byte limit")
                raw = stream.read(limit + 1)
                after = os.fstat(stream.fileno())
                if (len(raw) != before.st_size or before.st_size != after.st_size
                        or before.st_mtime_ns != after.st_mtime_ns
                        or before.st_ctime_ns != after.st_ctime_ns):
                    raise ValidationError(f"{name}: artifact changed during read")
                return raw
    except OSError as exc:
        raise ValidationError(f"cannot read artifact {name}: {exc}") from exc


def _sha256(digest, where):
    if type(digest) is not str or not _SHA256.fullmatch(digest):
        raise ValidationError(f"{where}: expected 64 lowercase hexadecimal characters")


def _count(items):
    if not 1 <= len(items) <= _MAX_FILES:
        raise ValidationError(f"expected 1–{_MAX_FILES} artifacts")


def build_offline_receipt(root, paths):
    """Return a deterministic manifest for stable outputs; takes a list/tuple of strings."""
    if type(paths) not in (list, tuple):
        raise ValidationError("expected a list or tuple of artifact paths")
    paths = tuple(paths)
    _count(paths)
    for name in paths:
        _parts(name)
    if len(set(paths)) != len(paths):
        raise ValidationError("duplicate artifact path")
    total = 0
    artifacts = []
    with _root(root) as fd:
        for name in sorted(paths):
            raw = _read(fd, name, min(MAX_JSON_BYTES, _MAX_TOTAL - total))
            total += len(raw)
            artifacts.append({"path": name, "bytes": len(raw),
                              "sha256": hashlib.sha256(raw).hexdigest()})
    return {"schema": _SCHEMA, "scope": "local-only", "algorithm": "sha256",
            "artifacts": artifacts}


def _entries(receipt, receipt_path):
    _fields(receipt, {"schema", "scope", "algorithm", "artifacts"}, "receipt")
    if (receipt["schema"] != _SCHEMA or receipt["scope"] != "local-only"
            or receipt["algorithm"] != "sha256" or type(receipt["artifacts"]) is not list):
        raise ValidationError("expected a local-only v1 SHA-256 offline receipt")
    artifacts = receipt["artifacts"]
    _count(artifacts)
    seen = {receipt_path}
    total = 0
    for artifact in artifacts:
        _fields(artifact, {"path", "bytes", "sha256"}, "receipt artifact")
        name = artifact["path"]
        _parts(name)
        if name in seen:
            raise ValidationError("duplicate or self-referential artifact path")
        seen.add(name)
        total += _integer(artifact["bytes"], 0, MAX_JSON_BYTES, "artifact bytes")
        _sha256(artifact["sha256"], "artifact SHA-256")
    if total > _MAX_TOTAL:
        raise ValidationError("receipt exceeds aggregate byte limit")
    return artifacts


def verify_offline_receipt(root, receipt_path, *, expected_receipt_sha256=None):
    """Check declared file bytes only; pin the exact receipt bytes for identity."""
    if expected_receipt_sha256 is not None:
        _sha256(expected_receipt_sha256, "expected receipt SHA-256")
    with _root(root) as fd:
        raw = _read(fd, receipt_path, MAX_JSON_BYTES)
        digest = hashlib.sha256(raw).hexdigest()
        if expected_receipt_sha256 is not None and digest != expected_receipt_sha256:
            raise ValidationError("receipt SHA-256 mismatch")
        artifacts = _entries(_decode(raw), receipt_path)
        for artifact in artifacts:
            name, length = artifact["path"], artifact["bytes"]
            raw = _read(fd, name, length)
            if len(raw) != length:
                raise ValidationError(f"{name}: byte length mismatch")
            if hashlib.sha256(raw).hexdigest() != artifact["sha256"]:
                raise ValidationError(f"{name}: SHA-256 mismatch")
    return {"schema": "noetome.offline-receipt-verification.v1", "verified": True,
            "scope": "local-only", "algorithm": "sha256", "receipt_sha256": digest,
            "receipt_digest_pinned": expected_receipt_sha256 is not None,
            "artifacts": artifacts, "execution_performed": False,
            "model_debt": ["Verifies only the declared file bytes read; no snapshot, execution, "
                           "approval, or authenticated provenance is established."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    build = actions.add_parser("build", help="emit a manifest to stdout")
    build.add_argument("--root", required=True)
    build.add_argument("--artifact", action="append", required=True)
    verify = actions.add_parser("verify", help="read back a receipt and its declared bytes")
    verify.add_argument("--root", required=True)
    verify.add_argument("--receipt", required=True, help="canonical path relative to root")
    verify.add_argument("--expected-receipt-sha256")
    args = parser.parse_args(argv)
    try:
        if args.action == "build":
            result = build_offline_receipt(args.root, args.artifact)
        else:
            result = verify_offline_receipt(args.root, args.receipt,
                                            expected_receipt_sha256=args.expected_receipt_sha256)
    except ValidationError as exc:
        parser.exit(2, f"invalid offline receipt or artifact: {exc}\n")
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
