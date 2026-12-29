"""Exercise checkpoint lineage through the actual, stdlib-only CLI."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "ontogeny"
PIN = "cc419a8cb8a8d743236db62975f21c766583807bd4a3718f299f3bd387641acd"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def invoke(spec, pin=PIN):
    args = [sys.executable, "-B", "-S", str(ROOT / "bin" / "noetome.py"),
            "ontogeny", "validate", "--spec", str(spec)]
    if pin is not None:
        args += ["--expected-spec-sha256", pin]
    process = subprocess.run(args, cwd=spec.parent, capture_output=True, text=True,
                             env={**os.environ, "PYTHONPATH": "", "OMP_NUM_THREADS": "1",
                                  "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
                             timeout=10, check=False)
    assert process.stderr == "", process.stderr
    return process.returncode, json.loads(process.stdout)


def assert_invalid(spec, message, pin=PIN):
    code, result = invoke(spec, pin)
    assert code == 2, result
    assert result["schema"] == "noetome.error.v1"
    assert message in result["error"]["message"], result
    assert "snapshots" not in result and "valid" not in result


@pytest.fixture
def spec(tmp_path):
    return shutil.copytree(EXAMPLE, tmp_path / "example") / "lineage.json"


def test_inspect_three_pinned_snapshots(spec):
    code, result = invoke(spec)
    assert code == 0, result
    assert result["schema"] == "noetome.ontogeny-validation.v1"
    assert result["valid"] is True and result["execution_performed"] is False
    assert result["scope"] == "local-only" and result["spec_sha256"] == PIN
    records = result["snapshots"]
    assert [row["step"] for row in records] == [0, 4, 9]
    parent = None
    for step, row in zip((0, 4, 9), records):
        assert row["parent_sha256"] == parent
        for kind in ("snapshot", "model", "checkpoint"):
            assert row[f"{kind}_sha256"] == digest(spec.parent / f"step-{step}.{kind}.json")
        assert row["data_sha256"] == digest(spec.parent / "toy-data.txt")
        parent = row["snapshot_sha256"]


@pytest.mark.parametrize("name", ["step-4.snapshot.json", "step-4.model.json",
                                  "step-4.checkpoint.json", "toy-data.txt"])
@pytest.mark.parametrize("change", ["missing", "changed"])
def test_artifact_links_fail_closed(spec, name, change):
    file = spec.parent / name
    if change == "missing":
        file.unlink()
    else:
        file.write_bytes(file.read_bytes() + b"\n")
    message = "cannot read artifact" if change == "missing" else "artifact SHA-256 mismatch"
    assert_invalid(spec, message)


@pytest.mark.parametrize("pin", [None, "bad", "1" * 64])
def test_root_pin_is_required_and_checked(spec, pin):
    message = {None: "required", "bad": "64 lowercase"}.get(pin, "spec SHA-256 mismatch")
    assert_invalid(spec, message, pin)


def test_changed_root_bytes_with_original_pin(spec):
    spec.write_bytes(spec.read_bytes() + b"\n")
    assert_invalid(spec, "spec SHA-256 mismatch")


@pytest.mark.parametrize(("field", "value", "message"), [
    ("step", False, "expected integer"),
    ("step", 0, "strictly increasing"),
    ("parent_sha256", "0" * 64, "previous snapshot digest"),
    ("data", {"path": "../escape", "sha256": "0" * 64}, "must not escape"),
    ("data", None, "expected exactly"),
])
def test_invalid_pinned_snapshot_metadata(spec, field, value, message):
    manifest = json.loads(spec.read_bytes())
    link = manifest["snapshots"][1]
    path = spec.parent / link["path"]
    record = json.loads(path.read_bytes())
    record[field] = value
    path.write_text(json.dumps(record), encoding="utf-8")
    link["sha256"] = digest(path)
    spec.write_text(json.dumps(manifest), encoding="utf-8")
    assert_invalid(spec, message, digest(spec))


@pytest.mark.parametrize("change", ["reorder", "truncate", "duplicate"])
def test_chain_structure_not_repaired(spec, change):
    manifest = json.loads(spec.read_bytes())
    snapshots = manifest["snapshots"]
    if change == "reorder":
        snapshots[1], snapshots[2] = snapshots[2], snapshots[1]
        message = "previous snapshot digest"
    elif change == "truncate":
        snapshots.pop()
        message = "expected exactly 3"
    else:
        snapshots[2] = snapshots[1]
        message = "strictly increasing"
    spec.write_text(json.dumps(manifest), encoding="utf-8")
    assert_invalid(spec, message, digest(spec))
