import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

import pytest

from noetome.contracts import ValidationError
from noetome.runtime.gpu_job_plan import MAX_RECORD_BYTES, inspect_gpu_job_plan

NOW = datetime(2030, 1, 1, tzinfo=timezone.utc)


def _write(path, value):
    raw = json.dumps(value).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def records(tmp_path):
    # All identifiers and digests are fabricated; operator-capture tests only
    # exercise parsing a declared source label, not an actual inventory.
    plan = {
        "schema": "noetome.gpu-job-plan.v1",
        "kind": "adapter-fit",
        "gpu_uuid": "GPU-00000000-0000-0000-0000-000000000001",
        "inventory_kind": "operator-capture",
        "inventory_sha256": "a" * 64,
        "estimate_sha256": "b" * 64,
        "workload_sha256": "c" * 64,
        "budget": {"estimated_seconds": 10, "max_seconds": 30,
                   "estimated_usd_cents": 0, "max_usd_cents": 10},
    }
    plan_path = tmp_path / "plan.json"
    decision_path = tmp_path / "decision.json"
    decision = {"schema": "noetome.gpu-job-decision.v1", "decision": "approve",
                "plan_sha256": _write(plan_path, plan), "approval_ref": "review/123",
                "expires_utc": "2030-01-01T00:00:01Z"}
    _write(decision_path, decision)
    return plan_path, plan, decision_path, decision


def test_matching_record_does_not_grant_authority(records):
    plan_path, plan, decision_path, decision = records
    assert inspect_gpu_job_plan(plan_path)["status"] == "decision-missing"
    result = inspect_gpu_job_plan(plan_path, decision_path, now=NOW)
    assert result["status"] == "decision-record-matches"
    assert result["plan_sha256"] == decision["plan_sha256"]
    assert result["budget"] == plan["budget"]
    assert result["authority_verified"] is False
    assert result["referenced_artifacts_verified"] is False
    assert result["launch_authorized"] is False


@pytest.mark.parametrize(("field", "value", "status"), [
    ("decision", "deny", "decision-denied"),
    ("expires_utc", "2030-01-01T00:00:00Z", "decision-expired"),
    ("plan_sha256", "f" * 64, "decision-plan-mismatch"),
])
def test_nonmatching_decision(records, field, value, status):
    plan_path, _, decision_path, decision = records
    decision[field] = value
    _write(decision_path, decision)
    assert inspect_gpu_job_plan(plan_path, decision_path, now=NOW)["status"] == status


def test_synthetic_plan_and_exact_byte_binding(records):
    plan_path, plan, decision_path, decision = records
    plan["inventory_kind"] = "synthetic"
    decision["plan_sha256"] = _write(plan_path, plan)
    _write(decision_path, decision)
    assert inspect_gpu_job_plan(plan_path, decision_path, now=NOW)["status"] == "synthetic-plan-only"
    plan_path.write_bytes(plan_path.read_bytes() + b"\n")
    assert inspect_gpu_job_plan(plan_path, decision_path, now=NOW)["status"] == "decision-plan-mismatch"


@pytest.mark.parametrize(("field", "value"), [
    ("gpu_uuid", ["GPU-00000000-0000-0000-0000-000000000001"]),
    ("gpu_uuid", "0"),
    ("inventory_kind", "advertised"),
    ("estimate_sha256", "g" * 64),
    ("kind", "train-anything"),
    ("argv", ["ignored"]),
])
def test_rejects_invalid_plan_fields(records, field, value):
    plan_path, plan, _, _ = records
    plan[field] = value
    _write(plan_path, plan)
    with pytest.raises(ValidationError):
        inspect_gpu_job_plan(plan_path)


@pytest.mark.parametrize(("field", "value"), [
    ("estimated_seconds", True), ("max_seconds", 0), ("estimated_seconds", 31),
    ("estimated_usd_cents", 11), ("max_usd_cents", -1), ("estimated_usd_cents", 0.0),
])
def test_rejects_invalid_budgets(records, field, value):
    plan_path, plan, _, _ = records
    plan["budget"][field] = value
    _write(plan_path, plan)
    with pytest.raises(ValidationError, match=field):
        inspect_gpu_job_plan(plan_path)


@pytest.mark.parametrize(("field", "value"), [
    ("expires_utc", "2030-02-30T00:00:01Z"), ("expires_utc", "2030-01-01T00:00:01"),
    ("approval_ref", "review\n123"), ("decision", "pending"),
])
def test_rejects_malformed_decision(records, field, value):
    plan_path, _, decision_path, decision = records
    decision[field] = value
    _write(decision_path, decision)
    with pytest.raises(ValidationError):
        inspect_gpu_job_plan(plan_path, decision_path, now=NOW)


def test_bounded_inputs_and_duplicate_keys(records):
    plan_path, _, decision_path, _ = records
    decision_path.write_bytes(b'{"decision":"deny", "decision":"approve"}')
    with pytest.raises(ValidationError, match="duplicate JSON field"):
        inspect_gpu_job_plan(plan_path, decision_path, now=NOW)
    plan_path.write_bytes(b" " * (MAX_RECORD_BYTES + 1))
    with pytest.raises(ValidationError, match="bounded regular file"):
        inspect_gpu_job_plan(plan_path)


def test_fifo_not_read(records, tmp_path):
    if not hasattr(os, "mkfifo"):
        pytest.skip("POSIX FIFO unavailable")
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    with pytest.raises(ValidationError, match="bounded regular file"):
        inspect_gpu_job_plan(records[0], fifo, now=NOW)


def test_module_cli_exit_contract(records):
    plan_path, _, decision_path, decision = records
    decision["expires_utc"] = "9999-12-31T23:59:59Z"
    _write(decision_path, decision)
    cmd = [sys.executable, "-B", "-m", "noetome.runtime.gpu_job_plan", "--plan", str(plan_path)]
    complete = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
    assert complete.returncode == 1
    assert json.loads(complete.stdout)["status"] == "decision-missing"
    complete = subprocess.run(cmd + ["--decision", str(decision_path)], capture_output=True,
                              text=True, timeout=5)
    assert complete.returncode == 0
    assert json.loads(complete.stdout)["launch_authorized"] is False
    decision_path.write_text("null", encoding="utf-8")
    complete = subprocess.run(cmd + ["--decision", str(decision_path)], capture_output=True,
                              text=True, timeout=5)
    assert complete.returncode == 2
    assert not complete.stdout
    assert "invalid GPU plan/decision" in complete.stderr
