"""Operator-facing contracts for the bounded analysis commands."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from noetome import cli
from noetome.runtime.execution import ExecutionResult


def invoke(*arguments, no_site=False):
    command = [sys.executable, "-B"] + (["-S"] if no_site else [])
    process = subprocess.run(
        command + [str(ROOT / "bin" / "noetome.py"), *map(str, arguments)],
        cwd=ROOT, env={**os.environ, "PYTHONPATH": "", "OMP_NUM_THREADS": "1",
                       "OPENBLAS_NUM_THREADS": "1"},
        capture_output=True, text=True, timeout=45, check=False,
    )
    assert process.stderr == "", process.stderr
    return process.returncode, json.loads(process.stdout)


def test_metadata_lists_commands_without_torch():
    code, result = invoke("capabilities", no_site=True)
    assert code == 0
    assert {"debug", "diff", "causal"} <= set(result["commands"])
    assert result["debug_boundary"] == "tiny-mlp-after-relu"


@pytest.mark.parametrize("arguments", [
    ("debug", "resume", "--model", "missing", "--state", "missing", "--index", "0"),
    ("debug", "pause", "--model", "missing", "--inputs", "1", "--output-dir", "unused",
     "--timeout-seconds", "nan"),
    ("diff", "run"), ("causal", "validate"), ("debug", "validate", "--state", "missing"),
])
def test_invalid_commands_are_nonzero_json(arguments):
    code, result = invoke(*arguments, no_site=True)
    assert code != 0
    assert result["schema"] == "noetome.error.v1"


@pytest.mark.parametrize("tool", ["diff", "causal"])
def test_analysis_validation_is_torch_free(tool):
    code, result = invoke(tool, "validate", "--spec", ROOT / "examples" / f"absolute_sum.{tool}.json",
                          no_site=True)
    assert code == 0, result
    assert result["valid"] is True and result["execution_performed"] is False


@pytest.mark.parametrize("tool", ["diff", "causal"])
@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="optional torch unavailable")
def test_real_analysis_commands(tool):
    evidence = ROOT / ".qualification" / "analysis-cli"
    evidence.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=tool + "-", dir=evidence))
    code, result = invoke(tool, "run", "--spec", ROOT / "examples" / f"absolute_sum.{tool}.json",
                          "--output-dir", directory / "run")
    assert code == 0, result
    assert result["status"] == "completed"
    assert json.loads((directory / "run/result.json").read_text()) == result
    if tool == "diff":
        assert result["behavior"]["verdict"] == "equivalent-on-fixed-inputs"
    else:
        assert result["scientific_outcome"] == "supported-on-heldout"


def test_unconfirmed_cleanup_never_returns_success(monkeypatch, capsys):
    monkeypatch.setattr("noetome.runtime.execution.run_worker", lambda *a, **k:
                        ExecutionResult("completed", {"status": "paused"}, cleanup_confirmed=False))
    assert cli.main(["debug", "fork", "--state", "unused", "--output-dir", "unused"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "failed"
    assert result["execution_boundary"]["cleanup_confirmed"] is False


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="optional torch unavailable")
def test_real_debug_cli_resume_fork_and_validation():
    evidence = ROOT / ".qualification" / "analysis-cli"
    evidence.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="debug-", dir=evidence))
    model = ROOT / "examples" / "absolute_sum.model.json"
    code, paused = invoke("debug", "pause", "--model", model, "--inputs", "2", "-3",
                          "--output-dir", directory / "parent")
    assert code == 0, paused
    state = Path(paused["state_path"])
    original = state.read_bytes()
    code, validated = invoke("debug", "validate", "--state", state, no_site=True)
    assert code == 0 and validated["execution_performed"] is False
    code, resumed = invoke("debug", "resume", "--model", model, "--state", state)
    assert code == 0, resumed
    assert resumed["observation"]["output"] == [5.0]
    code, forked = invoke("debug", "fork", "--state", state,
                          "--output-dir", directory / "fork", no_site=True)
    assert code == 0, forked
    code, changed = invoke("debug", "resume", "--model", model,
                          "--state", forked["state_path"], "--index", "0", "--scale", "0")
    assert code == 0, changed
    assert changed["observation"]["output"] == [3.0]
    assert state.read_bytes() == original
    assert forked["run_id"] != paused["run_id"]
    (directory / "receipt.json").write_text(json.dumps({
        "pause": paused, "resume": resumed, "fork": forked, "changed": changed,
    }, indent=2) + "\n")
