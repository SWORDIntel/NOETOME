"""Focused local CPU hidden-channel restoration and control checks."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from noetome.adapters.torch_backend import capabilities
from noetome.cli import main
from noetome.contracts import ValidationError
from noetome.runtime import patching
from noetome.runtime.execution import ExecutionResult

pytestmark = pytest.mark.skipif(not capabilities()["available"], reason="optional CPU torch unavailable")


def fixture(tmp_path):
    weights = {"schema": "noetome.checkpoint.v1", "w1": [[1, 0], [0, 1]],
               "b1": [0, 0], "w2": [[1, 0]], "b2": [0]}
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(json.dumps(weights))
    model = {"schema": "noetome.model.v1", "backend": "torch-tiny-mlp-v1",
             "checkpoint": {"path": "checkpoint.json", "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()},
             "geometry": {"input_size": 2, "hidden_size": 2, "output_size": 1}}
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model))
    spec = {"schema": patching.SCHEMA, "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "clean_inputs": [[2, 3]], "corrupted_inputs": [[1, 4]], "channel": 0,
            "control_channel": 1, "output_index": 0, "max_forwards": 8}
    return path, checkpoint, spec


def test_relevant_irrelevant_and_restoration(tmp_path):
    path, _, spec = fixture(tmp_path)
    result = patching.run_hidden_patching(path, spec)
    row = result["rows"][0]
    assert row["observations"]["clean"]["output"] == [2]
    assert row["observations"]["corrupted"]["output"] == [1]
    assert row["observations"]["patched"]["output"] == [2]
    assert row["observations"]["control"]["hidden"] == [1, 3]
    assert row["observations"]["sham"] == row["observations"]["restored"] == row["observations"]["corrupted"]
    assert row["restoration_ratio"] == 1
    assert row["abstention"] is None
    assert result["forwards"] == 8
    assert result["identity"]["model_sha256"] == spec["model_sha256"]
    spec["channel"], spec["control_channel"] = 1, 0
    assert patching.run_hidden_patching(path, spec)["rows"][0]["abstention"] == "control-output-changed"


def test_tiny_nonzero_control_effect_abstains(tmp_path):
    path, _, spec = fixture(tmp_path)
    real = patching.continue_hidden

    def tiny_control_effect(model, hidden, **kwargs):
        result = real(model, hidden, **kwargs)
        if hidden == [1.0, 3.0]:
            result["output"][0] += 5e-10
        return result

    with patch.object(patching, "continue_hidden", side_effect=tiny_control_effect):
        row = patching.run_hidden_patching(path, spec)["rows"][0]
    assert 0 < row["control_delta"] < 1e-9
    assert row["abstention"] == "control-output-changed"
    assert row["restoration_ratio"] is None


def test_noop_zero_contrast_and_control_not_engaged(tmp_path):
    path, _, spec = fixture(tmp_path)
    spec["clean_inputs"] = [[1, 3]]
    assert patching.run_hidden_patching(path, spec)["rows"][0]["abstention"] == "patch-not-engaged"
    spec["clean_inputs"] = [[2, 4]]
    assert patching.run_hidden_patching(path, spec)["rows"][0]["abstention"] == "control-not-engaged"
    # Both channels differ, but the observed output has no clean/corrupted contrast.
    weights = json.loads((tmp_path / "checkpoint.json").read_text())
    weights["w2"] = [[0, 0]]
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(json.dumps(weights))
    model = json.loads(path.read_text())
    model["checkpoint"]["sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    path.write_text(json.dumps(model))
    spec["model_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    spec["clean_inputs"] = [[2, 3]]
    assert patching.run_hidden_patching(path, spec)["rows"][0]["abstention"] == "no-contrast-denominator"


def test_cli_patching_supervised_result_and_invalid_deadline(tmp_path, capsys):
    path, _, spec = fixture(tmp_path)
    spec_path = tmp_path / "patch.json"
    spec_path.write_text(json.dumps(spec))
    output = tmp_path / "patch-run"
    argv = ["causal", "patch", "--model", str(path), "--spec", str(spec_path),
            "--output-dir", str(output)]
    assert main(argv) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "completed"
    assert result["analysis"]["rows"][0]["restoration_ratio"] == 1
    assert result["execution_boundary"]["cleanup_confirmed"] is True
    assert json.loads((output / "result.json").read_text()) == result
    assert main(argv[:-2] + ["--output-dir", str(tmp_path / "bad"),
                              "--timeout-seconds", "0"]) == 2
    assert json.loads(capsys.readouterr().out)["schema"] == "noetome.error.v1"
    assert not (tmp_path / "bad").exists()


def test_interrupted_cli_keeps_failure_and_no_analysis(tmp_path, capsys):
    path, _, spec = fixture(tmp_path)
    spec_path = tmp_path / "patch.json"
    spec_path.write_text(json.dumps(spec))
    output = tmp_path / "interrupted"
    with patch("noetome.runtime.execution.run_worker",
               return_value=ExecutionResult("timeout", None, "deadline", False)):
        code = main(["causal", "patch", "--model", str(path), "--spec", str(spec_path),
                     "--output-dir", str(output)])
    result = json.loads(capsys.readouterr().out)
    assert code == 1
    assert result["status"] == "timeout"
    assert result["analysis"] is None
    assert any("Worker incomplete" in debt for debt in result["model_debt"])
    assert result["execution_boundary"]["cleanup_confirmed"] is False
    assert json.loads((output / "result.json").read_text()) == result


def test_shipped_example_patching(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples"
    spec = json.loads((root / "causal_control.patching.json").read_text())
    result = patching.run_hidden_patching(root / "causal_control.model.json", spec)
    assert result["rows"][0]["abstention"] is None
    assert result["rows"][0]["restoration_ratio"] == 1


def test_large_geometry_preflight_rejects_worker_reply_overflow(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    weights = {"schema": "noetome.checkpoint.v1", "w1": [[0, 0]] * 64,
               "b1": [0] * 64, "w2": [[0] * 64 for _ in range(64)], "b2": [0] * 64}
    checkpoint.write_text(json.dumps(weights))
    model = {"schema": "noetome.model.v1", "backend": "torch-tiny-mlp-v1",
             "checkpoint": {"path": "checkpoint.json",
                            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()},
             "geometry": {"input_size": 2, "hidden_size": 64, "output_size": 64}}
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model))
    spec = {"schema": patching.SCHEMA, "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "clean_inputs": [[i, 0] for i in range(8)],
            "corrupted_inputs": [[i + 8, 0] for i in range(8)], "channel": 0,
            "control_channel": 1, "output_index": 0, "max_forwards": 64}
    with pytest.raises(ValidationError, match="worker reply byte budget"):
        patching.run_hidden_patching(path, spec)


def test_schema_identity_bounds_and_nonfinite_fail_closed(tmp_path):
    path, checkpoint, spec = fixture(tmp_path)
    for key, value in (("channel", True), ("control_channel", 0), ("max_forwards", 7),
                       ("output_index", 1), ("clean_inputs", [[1, 4]]),
                       ("clean_inputs", [[float("nan"), 3]]), ("corrupted_inputs", [[1, 4], [3, 4]])):
        bad = {**spec, key: value}
        with pytest.raises(ValidationError):
            patching.run_hidden_patching(path, bad)
    with pytest.raises(ValidationError):
        patching.run_hidden_patching(path, {**spec, "extra": 1})
    with pytest.raises(ValidationError, match="manifest SHA-256 mismatch"):
        patching.run_hidden_patching(path, {**spec, "model_sha256": "0" * 64})
    original = patching.continue_hidden

    def swap(*args, **kwargs):
        result = original(*args, **kwargs)
        checkpoint.write_bytes(checkpoint.read_bytes() + b" ")
        return result

    with (patch.object(patching, "continue_hidden", side_effect=swap),
          pytest.raises(ValidationError, match="changed during patching")):
        patching.run_hidden_patching(path, spec)
    checkpoint.write_bytes(checkpoint.read_bytes()[:-1])
    with (patch.object(patching, "continue_hidden", return_value={"output": [float("nan")], "hidden": [1, 4]}),
          pytest.raises(ValidationError, match="nonfinite")):
        patching.run_hidden_patching(path, spec)
