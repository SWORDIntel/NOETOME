"""Behavioral diff checks: functional regression vs representation-only change."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from noetome.contracts import ValidationError
from noetome.runtime.diff import run_behavioral_diff

EXAMPLES = ROOT / "examples"


def _write_json(path, value):
    raw = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    path.write_bytes(raw)
    return raw


def _make_case(tmp_path, mutate_candidate=None, *, geometry=None):
    baseline = json.loads((EXAMPLES / "absolute_sum.model.json").read_text())
    baseline_weights = json.loads((EXAMPLES / "absolute_sum.checkpoint.json").read_text())
    candidate = copy.deepcopy(baseline)
    candidate_weights = copy.deepcopy(baseline_weights)
    if mutate_candidate:
        mutate_candidate(candidate, candidate_weights)
    if geometry is not None:
        candidate["geometry"] = geometry
        # Keep the candidate bundle internally valid for its declared input geometry.
        candidate_weights["w1"] = [row + [0.0] for row in candidate_weights["w1"]]
    for name, model, weights in (("baseline", baseline, baseline_weights),
                                 ("candidate", candidate, candidate_weights)):
        checkpoint_name = f"{name}.checkpoint.json"
        model_name = f"{name}.model.json"
        checkpoint_raw = _write_json(tmp_path / checkpoint_name, weights)
        model["checkpoint"] = {"path": checkpoint_name,
                               "sha256": hashlib.sha256(checkpoint_raw).hexdigest()}
        model_raw = _write_json(tmp_path / model_name, model)
        if name == "baseline":
            baseline_model_hash = hashlib.sha256(model_raw).hexdigest()
        else:
            candidate_model_hash = hashlib.sha256(model_raw).hexdigest()

    inputs_raw = _write_json(tmp_path / "inputs.json", {
        "schema": "noetome.diff-inputs.v1",
        "inputs": [[2, -3], [-2, 3], [0, 0], [0.5, -0.25]],
    })
    spec = {
        "schema": "noetome.diff.v1",
        "baseline": {"path": "baseline.model.json", "sha256": baseline_model_hash},
        "candidate": {"path": "candidate.model.json", "sha256": candidate_model_hash},
        "inputs": {"path": "inputs.json", "sha256": hashlib.sha256(inputs_raw).hexdigest()},
        "comparator": {"schema": "noetome.comparator.absolute_max.v1", "tolerance": 0.0},
        "budgets": {"max_forwards": 8, "timeout_seconds": 30, "max_trace_bytes": 65536},
        "provenance": {"case_id": "fixture-diff", "baseline_label": "before",
                       "candidate_label": "after"},
    }
    spec_path = tmp_path / "diff.json"
    _write_json(spec_path, spec)
    return spec_path


def test_planted_functional_regression_is_reported(tmp_path):
    pytest.importorskip("torch")

    def regress(_model, weights):
        weights["w2"][0][0] = 0

    spec = _make_case(tmp_path, regress)
    result = run_behavioral_diff(spec, tmp_path / "run")
    assert result["status"] == "completed"
    assert result["behavior"]["verdict"] == "behavior-changed"
    assert any(not row["within_tolerance"] for row in result["behavior"]["comparisons"])
    assert result["representation"]["parameters_equal"] is False
    assert result["consumed"]["forward_attempts"] == 8
    assert result["publication"] == {"state": "local-only", "qihse_published": False}
    artifact = result["artifacts"][0]
    raw = (tmp_path / "run" / artifact["path"]).read_bytes()
    assert len(raw) == artifact["bytes"]
    assert hashlib.sha256(raw).hexdigest() == artifact["sha256"]


def test_function_preserving_hidden_permutation_is_representation_only(tmp_path):
    pytest.importorskip("torch")

    def permute(_model, weights):
        order = [2, 0, 3, 1]
        weights["w1"] = [weights["w1"][index] for index in order]
        weights["b1"] = [weights["b1"][index] for index in order]
        weights["w2"] = [[row[index] for index in order] for row in weights["w2"]]

    spec = _make_case(tmp_path, permute)
    result = run_behavioral_diff(spec, tmp_path / "run")
    assert result["behavior"]["verdict"] == "equivalent-on-fixed-inputs"
    assert all(row["within_tolerance"] for row in result["behavior"]["comparisons"])
    assert result["representation"]["parameters_equal"] is False
    assert result["representation"]["checkpoint_bytes_equal"] is False


def test_incompatible_geometry_and_model_identity_are_rejected(tmp_path):
    candidate_geometry = {"input_size": 3, "hidden_size": 4, "output_size": 1}
    spec = _make_case(tmp_path, geometry=candidate_geometry)
    with pytest.raises(ValidationError, match="incompatible model dimensions"):
        run_behavioral_diff(spec, tmp_path / "unused")

    value = json.loads(spec.read_text())
    candidate_path = tmp_path / "candidate.model.json"
    candidate = json.loads(candidate_path.read_text())
    candidate["geometry"] = {"input_size": 2, "hidden_size": 4, "output_size": 1}
    original_weights = json.loads((EXAMPLES / "absolute_sum.checkpoint.json").read_text())
    checkpoint_raw = _write_json(tmp_path / "candidate.checkpoint.json", original_weights)
    candidate["checkpoint"]["sha256"] = hashlib.sha256(checkpoint_raw).hexdigest()
    candidate["backend"] = "different-backend"
    candidate_raw = _write_json(candidate_path, candidate)
    value["candidate"]["sha256"] = hashlib.sha256(candidate_raw).hexdigest()
    _write_json(spec, value)
    with pytest.raises(ValidationError, match="unsupported backend"):
        run_behavioral_diff(spec, tmp_path / "unused-identity")


def test_nonfinite_input_and_tolerance_are_rejected(tmp_path):
    spec = _make_case(tmp_path)
    inputs = json.loads((tmp_path / "inputs.json").read_text())
    inputs["inputs"][0][0] = float("nan")
    raw = json.dumps(inputs).encode()
    (tmp_path / "inputs.json").write_bytes(raw)
    value = json.loads(spec.read_text())
    value["inputs"]["sha256"] = hashlib.sha256(raw).hexdigest()
    spec.write_text(json.dumps(value))
    with pytest.raises(ValidationError, match="nonfinite JSON constant"):
        run_behavioral_diff(spec, tmp_path / "unused-nan-input")

    inputs["inputs"][0][0] = 2
    raw = _write_json(tmp_path / "inputs.json", inputs)
    value["inputs"]["sha256"] = hashlib.sha256(raw).hexdigest()
    value["comparator"]["tolerance"] = float("inf")
    spec.write_text(json.dumps(value))
    with pytest.raises(ValidationError, match="nonfinite JSON constant"):
        run_behavioral_diff(spec, tmp_path / "unused-infinite-tolerance")


@pytest.mark.parametrize("failing_side, expected_attempts", [("baseline", 3), ("candidate", 4)])
def test_failed_pair_counts_only_attempted_forwards(tmp_path, monkeypatch, failing_side,
                                                   expected_attempts):
    from noetome.adapters import torch_backend

    def fixture_forward(model_path, inputs, *, expected_model_sha256):
        if inputs == [-2, 3] and model_path.name == f"{failing_side}.model.json":
            raise RuntimeError("test forward failure")
        return {"output": [1.0]}

    monkeypatch.setattr(torch_backend, "run_forward", fixture_forward)
    spec = _make_case(tmp_path)
    result = run_behavioral_diff(spec, tmp_path / "run")
    assert result["status"] == "failed"
    assert result["reason"] == "RuntimeError: test forward failure"
    assert result["behavior"]["verdict"] == "incomplete"
    assert result["consumed"]["forward_attempts"] == expected_attempts
    assert result["consumed"]["pairs_completed"] == 1
    assert [row["input_index"] for row in result["behavior"]["comparisons"]] == [0]
    artifact = result["artifacts"][0]
    trace = (tmp_path / "run" / artifact["path"]).read_bytes()
    assert [json.loads(row)["input_index"] for row in trace.splitlines()] == [0]
    assert artifact["bytes"] == len(trace)
    assert artifact["sha256"] == hashlib.sha256(trace).hexdigest()


def test_equal_outputs_with_wrong_declared_width_are_not_evidence(tmp_path, monkeypatch):
    from noetome.adapters import torch_backend

    def wrong_width(*args, **kwargs):
        return {"output": [1.0, 1.0]}  # Both sides agree, but the fixture declares width 1.

    monkeypatch.setattr(torch_backend, "run_forward", wrong_width)
    spec = _make_case(tmp_path)
    result = run_behavioral_diff(spec, tmp_path / "run")
    assert result["status"] == "failed"
    assert "declared output size" in result["reason"]
    assert result["behavior"] == {"verdict": "not-tested", "comparisons": []}
    assert result["consumed"]["forward_attempts"] == 2
    assert result["consumed"]["pairs_completed"] == 0
    assert (tmp_path / "run/diff.jsonl").read_bytes() == b""
