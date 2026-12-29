"""Independent acceptance checks for the POSIX worker and hidden-state debugger."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))
from noetome.runtime.execution import run_worker


@pytest.mark.parametrize(
    ("timeout", "cancel_check", "status"),
    [(0.15, None, "partial"), (5.0, lambda: True, "cancelled")],
)
def test_worker_deadline_and_cancellation_confirm_cleanup(timeout, cancel_check, status):
    def blocked():
        while True:
            time.sleep(0.02)

    result = run_worker(blocked, timeout_seconds=timeout, cancel_check=cancel_check)
    assert result.status == status
    assert result.cleanup_confirmed is True
    assert result.error
    assert result.memory_enforcement == "not-requested"


def test_worker_failure_is_explicit_and_cleanup_is_confirmed():
    def fail():
        raise RuntimeError("qualification failure")

    result = run_worker(fail, timeout_seconds=2)
    assert result.status == "failed"
    assert result.error == "RuntimeError: qualification failure"
    assert result.cleanup_confirmed is True


def test_worker_fresh_process_returns_json_value_without_importing_torch():
    def value():
        return {"pid": os.getpid(), "sequence": [1, 2, 3], "status": "fixture"}

    result = run_worker(value, timeout_seconds=2)
    assert result.status == "completed"
    assert result.value["sequence"] == [1, 2, 3]
    assert result.value["status"] == "fixture"
    assert result.value["pid"] != os.getpid()
    assert result.cleanup_confirmed is True


@pytest.mark.skipif(importlib.util.find_spec("torch") is None,
                    reason="optional torch absent; hidden-state execution qualification remains open")
def test_hidden_pause_resume_equivalence_and_fork_isolation(tmp_path):
    from noetome.adapters.torch_backend import run_forward
    from noetome.runtime.debugger import (
        fork_hidden_state,
        load_state,
        pause_hidden_state,
        resume_hidden_state,
    )

    model = PACKAGE / "examples/absolute_sum.model.json"
    paused = pause_hidden_state(model, [2, -3], tmp_path / "parent")
    parent_path = Path(paused["state_path"])
    parent_bytes = parent_path.read_bytes()
    parent_state = load_state(parent_path)
    intervention = {"site": "hidden", "operation": "scale", "index": 0, "value": 0}

    resumed = resume_hidden_state(model, parent_path, intervention)
    direct = run_forward(model, [2, -3], intervention)
    assert resumed["status"] == "completed"
    assert resumed["execution"] == "continued-from-hidden"
    assert resumed["observation"] == direct
    assert parent_path.read_bytes() == parent_bytes

    child = fork_hidden_state(parent_path, tmp_path / "child")
    child_path = Path(child["state_path"])
    child_state = load_state(child_path)
    assert child_state["run_id"] != parent_state["run_id"]
    assert child_state["parent_state_sha256"] == parent_state["state_sha256"]
    assert child_state["hidden"] == parent_state["hidden"]
    assert child_state["state_sha256"] != parent_state["state_sha256"]
    assert parent_path.read_bytes() == parent_bytes
    assert resume_hidden_state(model, child_path)["observation"] == run_forward(model, [2, -3])

    mutated = json.loads(child_path.read_text())
    mutated["hidden"][0] = 99.0
    child_path.write_text(json.dumps(mutated))
    from noetome.contracts import ValidationError
    with pytest.raises(ValidationError, match="SHA-256"):
        load_state(child_path)
