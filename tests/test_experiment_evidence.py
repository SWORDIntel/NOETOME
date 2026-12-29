"""Read back v1 local experiment evidence without inference."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from noetome.adapters import torch_backend
from noetome.contracts import MAX_JSON_BYTES, ValidationError
from noetome.runtime.evidence import verify_experiment_evidence
from noetome.runtime.session import _run_experiment_local


def _binding(path):
    raw = path.read_bytes()
    return {"path": path.name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def _save(run, result):
    (run / "result.json").write_text(json.dumps(result), encoding="utf-8")


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    def observation(_model, _inputs, intervention, **_kwargs):
        return {"output": [3.0 if intervention else 5.0], "hidden": [2.0, 0.0, 0.0, 3.0]}

    monkeypatch.setattr(torch_backend, "run_forward", observation)
    run = tmp_path / "run"
    result = _run_experiment_local(ROOT / "examples/absolute_sum.experiment.json", run)
    assert result["status"] == "completed"
    return run, result


def test_cli_reads_matching_bundle_in_fresh_process(bundle):
    run, result = bundle
    pin = _binding(run / "result.json")["sha256"]
    args = [sys.executable, "-B", str(ROOT / "bin/noetome.py"), "experiment", "verify",
            "--output-dir", str(run), "--expected-result-sha256"]
    before = sorted(_binding(path)["sha256"] for path in run.iterdir())
    process = subprocess.run([*args, pin], capture_output=True, text=True, timeout=5)
    assert process.returncode == 0, process.stdout + process.stderr
    assert json.loads(process.stdout) == {
        "schema": "noetome.experiment-verification.v1", "verified": True,
        "scope": "local-only", "algorithm": "sha256", "result_sha256": pin,
        "result_digest_pinned": True, "experiment_status": "completed",
        "artifacts": result["artifacts"], "execution_performed": False,
    }
    assert sorted(_binding(path)["sha256"] for path in run.iterdir()) == before

    process = subprocess.run([*args, "0" * 64], capture_output=True, text=True, timeout=5)
    assert process.returncode == 2
    assert json.loads(process.stdout)["error"]["message"] == "result.json SHA-256 mismatch"


def test_cancelled_run_remains_cancelled(tmp_path):
    run = tmp_path / "cancelled"
    result = _run_experiment_local(ROOT / "examples/absolute_sum.experiment.json", run,
                                   cancel_check=lambda: True)
    receipt = verify_experiment_evidence(run)
    assert result["status"] == receipt["experiment_status"] == "cancelled"
    assert receipt["verified"] and not receipt["result_digest_pinned"]
    assert _binding(run / "trace.jsonl")["bytes"] == 0


def test_declared_interrupted_bytes_are_checked(bundle):
    run, result = bundle
    sidecar = run / "trace.jsonl.interrupted"
    sidecar.write_bytes(b'{"phase":')
    result.update(status="partial", artifacts=[*result["artifacts"], _binding(sidecar)])
    _save(run, result)
    assert verify_experiment_evidence(run)["experiment_status"] == "partial"
    sidecar.unlink()
    with pytest.raises(ValidationError, match="missing experiment evidence: trace.jsonl.interrupted"):
        verify_experiment_evidence(run)


def test_rehashed_edit_requires_independent_pin_to_detect_replacement(bundle):
    run, result = bundle
    trace = run / "trace.jsonl"
    pin = _binding(run / "result.json")["sha256"]
    trace.write_bytes(trace.read_bytes().replace(b'"A"', b'"B"', 1))
    with pytest.raises(ValidationError, match="trace.jsonl SHA-256 mismatch"):
        verify_experiment_evidence(run)
    result["artifacts"][0] = _binding(trace)
    _save(run, result)
    assert not verify_experiment_evidence(run)["result_digest_pinned"]
    with pytest.raises(ValidationError, match="result.json SHA-256 mismatch"):
        verify_experiment_evidence(run, expected_result_sha256=pin)


@pytest.mark.parametrize("bad,reason", [
    ({"path": "../trace.jsonl"}, "unexpected or duplicate"),
    ({"path": "journal.jsonl"}, "unexpected or duplicate"),
    ({"path": "trace.jsonl.interrupted"}, "must declare trace and journal"),
    ({"bytes": True}, "artifact bytes"),
    ({"bytes": 0}, "byte length mismatch"),
    ({"sha256": "not-a-digest"}, "artifact SHA-256"),
])
def test_manifest_rejects_bad_declarations(bundle, bad, reason):
    run, result = bundle
    result["artifacts"][0].update(bad)
    _save(run, result)
    with pytest.raises(ValidationError, match=reason):
        verify_experiment_evidence(run)


@pytest.mark.parametrize("kind", ["symlink", "fifo", "oversized"])
def test_nonregular_or_oversized_artifacts_fail_closed(bundle, kind):
    run, _ = bundle
    trace = run / "trace.jsonl"
    trace.unlink()
    if kind == "symlink":
        trace.symlink_to(run / "journal.jsonl")
    elif kind == "fifo":
        os.mkfifo(trace)
    else:
        with trace.open("wb") as stream:
            stream.truncate(MAX_JSON_BYTES + 1)
    with pytest.raises((OSError, ValidationError)):
        verify_experiment_evidence(run)


def test_directory_symlink_and_unpublished_manifest_rejected(bundle):
    run, _ = bundle
    alias = run.parent / "alias"
    alias.symlink_to(run, target_is_directory=True)
    with pytest.raises(OSError):
        verify_experiment_evidence(alias)
    (run / "result.json").rename(run / "result.pending")
    with pytest.raises(ValidationError, match="missing experiment evidence: result.json"):
        verify_experiment_evidence(run)
