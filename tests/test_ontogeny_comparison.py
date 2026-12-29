"""Bounded ONTOGENY fixture replay and fail-closed composition."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "ontogeny"


def _load_example():
    spec = importlib.util.spec_from_file_location("p4_compare_adjacent", EXAMPLE / "compare_adjacent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(raw):
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def example(tmp_path):
    return shutil.copytree(EXAMPLE, tmp_path / "example")


def test_real_cpu_replay_and_receipt_hashes(tmp_path):
    if importlib.util.find_spec("torch") is None:
        pytest.skip("local optional PyTorch unavailable")
    out = tmp_path / "out"
    proc = subprocess.run([sys.executable, "-B", str(EXAMPLE / "compare_adjacent.py"),
                           "--output-dir", str(out)], cwd=tmp_path, capture_output=True,
                          timeout=35, check=False)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    result = json.loads(proc.stdout)
    assert json.loads((out / "comparison.json").read_bytes()) == result
    assert result["status"] == "completed"
    assert result["consumed"]["actual_forward_attempts"] == 16
    assert result["consumed"]["elapsed_seconds"] <= result["budgets"]["timeout_seconds"]
    assert result["device"] == "cpu" and result["dtype"] == "float64"
    assert [e["steps"] for e in result["edges"]] == [[0, 4], [4, 9]]
    retained = 0
    for edge, candidate in zip(result["edges"], (3, 6)):
        assert edge["actual_forward_attempts"] == 8
        assert edge["behavior"]["verdict"] == "difference-on-frozen-inputs"
        assert [p["max_abs_delta"] for p in edge["behavior"]["comparisons"]] == [0, 0, 1, 3]
        path = out / edge["diff_receipt"]["path"]
        raw = path.read_bytes()
        assert _sha256(raw) == edge["diff_receipt"]["sha256"]
        diff = json.loads(raw)
        assert diff["identity"]["inputs"] == result["inputs_sha256"]
        for artifact in diff["artifacts"]:
            trace = (path.parent / artifact["path"]).read_bytes()
            assert len(trace) == artifact["bytes"]
            assert _sha256(trace) == artifact["sha256"]
            assert json.loads(trace.splitlines()[-1])["candidate_output"] == [candidate]
            retained += len(trace)
    assert retained == result["consumed"]["trace_bytes"] <= result["budgets"]["max_trace_bytes"]


@pytest.mark.parametrize("name", ["lineage.json", "toy-data.txt", "step-9.checkpoint.json",
                                  "frozen-inputs.json", "edge-4-9.diff.json"])
def test_mutated_preflight_refuses_entire_run(example, tmp_path, name):
    compare = _load_example()
    artifact = example / name
    artifact.write_bytes(artifact.read_bytes() + b"\n")
    with pytest.raises(compare.ValidationError, match="SHA-256 mismatch|pin"):
        compare.compare_adjacent(tmp_path / "out", root=example)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(("key", "cap"), [("max_forwards", 15), ("max_trace_bytes", 2047),
                                         ("timeout_seconds", 23)])
def test_checks_combined_reservations_before_running(example, tmp_path, monkeypatch, key, cap):
    compare = _load_example()
    monkeypatch.setitem(compare.BUDGETS, key, cap)
    with pytest.raises(compare.ValidationError, match="aggregate budget"):
        compare.compare_adjacent(tmp_path / "out", root=example)
    assert not (tmp_path / "out").exists()


def test_diff_runtime_checks_external_pin_before_admission(example, tmp_path):
    compare = _load_example()
    recipe = example / "edge-0-4.diff.json"
    recipe.write_bytes(recipe.read_bytes() + b"\n")
    with pytest.raises(compare.ValidationError, match="DIFF spec SHA-256 mismatch"):
        compare.run_behavioral_diff(recipe, tmp_path / "out",
                                    expected_spec_sha256=compare.EDGE_RECIPES[0][1])
    assert not (tmp_path / "out").exists()


def test_counts_actual_failed_attempt_and_stops(example, tmp_path, monkeypatch):
    compare = _load_example()
    from noetome.runtime import diff

    def fail(left, right, vector, left_pin, right_pin, record_attempt):
        record_attempt()
        raise RuntimeError("synthetic first-forward failure")

    monkeypatch.setattr(diff, "_paired_forward", fail)
    out = tmp_path / "out"
    result = compare.compare_adjacent(out, root=example)
    assert result["status"] == "failed"
    assert result["consumed"]["actual_forward_attempts"] == 1
    assert result["consumed"]["reserved_forward_attempts"] == 8
    assert [e["status"] for e in result["edges"]] == ["failed", "not-run"]
    assert (out / "edge-0-4" / "result.json").is_file()
    assert not (out / "edge-4-9").exists()


@pytest.mark.parametrize("change", ["lineage", "deadline"])
def test_stops_after_first_edge_and_keeps_receipt(example, tmp_path, monkeypatch, change):
    compare = _load_example()
    from noetome.runtime import diff

    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(compare, "time", SimpleNamespace(monotonic=lambda: clock.now))
    real_diff = compare.run_behavioral_diff

    def forwarding(left, right, vector, left_pin, right_pin, record_attempt):
        record_attempt()
        record_attempt()
        return {"baseline": [0], "candidate": vector}

    def run_then_change(*args, **kwargs):
        result = real_diff(*args, **kwargs)
        if change == "lineage":
            data = example / "toy-data.txt"
            data.write_bytes(data.read_bytes() + b"\n")
        else:
            clock.now = compare.BUDGETS["timeout_seconds"]
        return result

    monkeypatch.setattr(diff, "_paired_forward", forwarding)
    monkeypatch.setattr(compare, "run_behavioral_diff", run_then_change)
    out = tmp_path / "out"
    result = compare.compare_adjacent(out, root=example)
    assert result["status"] == ("rejected" if change == "lineage" else "partial")
    assert result["consumed"]["actual_forward_attempts"] == 8
    assert all("behavior" not in row for row in result["edges"])
    assert (out / result["edges"][0]["diff_receipt"]["path"]).is_file()
    assert result["edges"][1]["status"] == "not-run"
    assert not (out / "edge-4-9").exists()


def test_interrupted_worker_does_not_estimate_actual_attempts(example, tmp_path, monkeypatch):
    compare = _load_example()
    from noetome.runtime import diff
    from noetome.runtime.execution import ExecutionResult

    monkeypatch.setattr(diff, "run_worker", lambda *a, **kw: ExecutionResult("partial", error="deadline"))
    result = compare.compare_adjacent(tmp_path / "out", root=example)
    assert result["status"] == "partial"
    assert result["consumed"]["actual_forward_attempts"] is None
    assert result["consumed"]["known_forward_attempts"] == 0
    assert result["consumed"]["reserved_forward_attempts"] == 8
    assert result["edges"][1]["status"] == "not-run"
