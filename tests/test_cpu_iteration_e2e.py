"""Black-box acceptance for the local, single-threaded CPU adaptation CLI."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

_LAUNCHER = Path(__file__).resolve().parents[1] / "bin" / "noetome.py"


def _cli(cwd, *args):
    run = subprocess.run(
        [sys.executable, "-I", "-S", "-B", str(_LAUNCHER), "lora", *map(str, args)],
        cwd=cwd, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                          MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1"),
        capture_output=True, text=True, timeout=10, stdin=subprocess.DEVNULL, check=False,
    )
    assert run.stdout, (run.returncode, run.stderr)
    return run, json.loads(run.stdout)


def _pin(raw):
    return hashlib.sha256(raw).hexdigest()


def _write_json(directory, name, document):
    path = directory / name
    raw = (json.dumps(document, indent=2, allow_nan=False) + "\n").encode("utf-8")
    path.write_bytes(raw)
    path.chmod(0o444)
    return path, _pin(raw)


def _synthetic_model(directory):
    checkpoint, digest = _write_json(directory, "checkpoint.json", {
        "schema": "noetome.checkpoint.v1", "w1": [[0, 1], [1, 0]], "b1": [0, 0],
        "w2": [[1, 0], [0, 1]], "b2": [0.25, -0.5],
    })
    model, model_digest = _write_json(directory, "model.json", {
        "schema": "noetome.model.v1", "backend": "torch-tiny-mlp-v1",
        "checkpoint": {"path": checkpoint.name, "sha256": digest},
        "geometry": {"input_size": 2, "hidden_size": 2, "output_size": 2},
    })
    return checkpoint, digest, model, model_digest


def _result(path, result):
    assert json.loads((path / "result.json").read_bytes()) == result
    assert result["publication"] == {"state": "local-only", "qihse_published": False}
    receipts = result["artifacts"]
    for item in receipts:
        name = item["path"]
        assert Path(name).name == name
        raw = (path / name).read_bytes()
        assert (len(raw), _pin(raw)) == (item["bytes"], item["sha256"])
    return {item["path"]: item for item in receipts}


def test_builtin_fixture_cli_times_out_without_publishing_adapter(tmp_path):
    output = tmp_path / "deadline"
    run, result = _cli(tmp_path, "fixture", "--output-dir", output,
                       "--timeout-seconds", "0.000000000001")
    assert run.returncode != 0
    assert result["status"] == "partial"
    assert result["fixture_outcome"] == "not-tested"
    assert result["execution_boundary"]["cleanup_confirmed"] is True
    assert set(_result(output, result)) == {"fixture.json"}
    assert {p.name for p in output.iterdir()} == {"fixture.json", "result.json"}
    assert "evaluation" not in result


def _planted_rows(xs):
    result = []
    for x, y in xs:
        hx, hy = max(y, 0), max(x, 0)
        delta = hx + hy
        result.append({"input": [x, y], "target": [hx + 0.25 + 0.5 * delta,
                                                  hy - 0.5 - 0.25 * delta]})
    return result


@pytest.fixture
def adaptation(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    checkpoint, checkpoint_digest, model, model_digest = _synthetic_model(inputs)

    spec = {
        "schema": "noetome.lora-cpu.v1", "model": {"path": model.name, "sha256": model_digest},
        "train": _planted_rows([(1, 0), (0, 1), (1, 1), (0.5, 0.5)]),
        "held_out": _planted_rows([(0.25, 0.75), (0.75, 0.25), (0.5, -0.25)]),
        "epochs": 64, "learning_rate": 0.25, "min_relative_reduction": 0.9,
        "budgets": {"max_forwards": 268, "max_output_bytes": 16384, "timeout_seconds": 5},
    }
    return inputs, spec, {checkpoint: checkpoint_digest, model: model_digest}


def _adapt(cwd, action, spec, spec_digest, output, *args):
    return _cli(cwd, action, "--spec", spec, "--expected-spec-sha256", spec_digest,
                "--output-dir", output, *args)


def _fit(tmp_path, spec, spec_digest):
    output = tmp_path / "fit"
    command, result = _adapt(tmp_path, "fit", spec, spec_digest, output)
    assert (command.returncode, result["status"]) == (0, "completed"), result
    receipt = _result(output, result)["adapter.json"]
    assert sum(p.stat().st_size for p in output.iterdir()) <= result["budgets"]["max_output_bytes"]
    return output / receipt["path"], receipt["sha256"], result


def test_cli_fit_then_three_fresh_adapter_reloads(tmp_path, adaptation):
    inputs, document, original_pins = adaptation
    spec, spec_digest = _write_json(inputs, "spec.json", document)
    adapter, adapter_digest, fit = _fit(tmp_path, spec, spec_digest)
    adapter_doc = json.loads(adapter.read_bytes())
    assert adapter_doc["schema"] == "noetome.lora-adapter.v1"
    assert adapter_doc["rank"] == 1 and adapter_doc["scale"] == 1
    assert adapter_doc["base_sha256"] == original_pins[inputs / "checkpoint.json"]
    assert fit["forwards"] == {"train": 256, "held_out": 12}
    assert fit["execution_boundary"] == {"cleanup_confirmed": True, "memory_enforcement": "rlimit-as"}
    assert fit["budgets"]["worker_address_space_bytes"] == 128 * 1024 * 1024
    assert fit["identity"] == {
        "sha256_spec": spec_digest, "sha256_model": original_pins[inputs / "model.json"],
        "sha256_checkpoint": original_pins[inputs / "checkpoint.json"], "sha256_input_adapter": None,
    }
    for i in range(3):
        output = tmp_path / f"reload-{i}"
        run, result = _adapt(tmp_path, "evaluate", spec, spec_digest, output,
                             "--adapter", adapter, "--expected-adapter-sha256", adapter_digest)
        assert (run.returncode, result["status"]) == (0, "completed"), result
        assert _result(output, result) == {}
        assert result["forwards"] == {"train": 0, "held_out": 12}
        assert result["identity"] == dict(fit["identity"], sha256_input_adapter=adapter_digest)
        evaluated = result["evaluation"]
        assert evaluated == fit["evaluation"]
        assert evaluated["quality_passed"] is True
        assert evaluated["forwards"] == 12
        predictions = evaluated["outputs"]
        assert predictions["baseline"] == [[1.0, -0.25], [0.5, 0.25], [0.25, 0.0]]
        assert predictions["baseline"] == predictions["sham"] == predictions["restored"]
        assert predictions["candidate"] != predictions["baseline"]
        assert evaluated["mse"]["candidate"] < 0.1 * evaluated["mse"]["baseline"]
        assert sum(p.stat().st_size for p in output.iterdir()) <= document["budgets"]["max_output_bytes"]
    assert {path: _pin(path.read_bytes()) for path in original_pins} == original_pins
    assert _pin(spec.read_bytes()) == spec_digest
    assert _pin(adapter.read_bytes()) == adapter_digest


@pytest.mark.parametrize("fault,reason", [
    ("spec-pin", "sha-256"), ("model-pin", "sha-256"), ("checkpoint-pin", "sha-256"),
    ("work-budget", "forward"), ("output-budget", "output"), ("overlap", "disjoint"),
])
def test_cli_fit_rejects_input_or_admission_failure(tmp_path, adaptation, fault, reason):
    inputs, document, _ = adaptation
    if fault == "model-pin":
        document["model"]["sha256"] = "0" * 64
    elif fault == "checkpoint-pin":
        checkpoint = inputs / "checkpoint.json"
        checkpoint.chmod(0o644)
        checkpoint.write_bytes(checkpoint.read_bytes() + b"\n")  # Still valid JSON, but not those bytes.
    elif fault == "work-budget":
        document["budgets"]["max_forwards"] -= 1
    elif fault == "output-budget":
        document["budgets"]["max_output_bytes"] = 1
    elif fault == "overlap":
        document["held_out"][0] = document["train"][0]
    spec, spec_digest = _write_json(inputs, "spec.json", document)
    output = tmp_path / "rejected"
    run, result = _adapt(tmp_path, "fit", spec, "0" * 64 if fault == "spec-pin" else spec_digest, output)
    assert run.returncode != 0
    assert result.get("status") != "completed"
    assert reason in json.dumps(result).lower(), result
    assert not (output / "adapter.json").exists()


@pytest.mark.parametrize("fault", ["wrong-pin", "wrong-base"])
def test_cli_reload_rejects_wrong_adapter_binding(tmp_path, adaptation, fault):
    inputs, document, _ = adaptation
    spec, spec_digest = _write_json(inputs, "spec.json", document)
    adapter, adapter_digest, _ = _fit(tmp_path, spec, spec_digest)
    output = tmp_path / "rejected"
    if fault == "wrong-pin":
        checked_digest, reason = "0" * 64, "adapter sha-256"
    else:
        changed = json.loads(adapter.read_bytes())
        changed["base_sha256"] = "0" * 64
        adapter, checked_digest = _write_json(inputs, "wrong-base-adapter.json", changed)
        reason = "base checkpoint sha-256"
    assert checked_digest != adapter_digest
    run, result = _adapt(tmp_path, "evaluate", spec, spec_digest, output,
                         "--adapter", adapter, "--expected-adapter-sha256", checked_digest)
    assert run.returncode != 0
    assert result.get("status") != "completed"
    assert reason in json.dumps(result).lower(), result
    assert "evaluation" not in result


@pytest.mark.parametrize("limit,reason", [("timeout_seconds", "deadline"), ("max_output_bytes", "byte budget")])
def test_cli_fit_exhaustion_retains_only_partial_receipt(tmp_path, adaptation, limit, reason):
    inputs, document, _ = adaptation
    if limit == "timeout_seconds":
        document["budgets"][limit] = 1e-12
    else:
        document["budgets"][limit] = 2048
        # Valid admission with more held-out predictions than this byte budget can retain.
        document["budgets"]["max_forwards"] = 320
        document["held_out"] = _planted_rows((i / 32, 0.75) for i in range(1, 17))
    spec, spec_digest = _write_json(inputs, "spec.json", document)
    output = tmp_path / "partial"
    run, result = _adapt(tmp_path, "fit", spec, spec_digest, output)
    assert run.returncode != 0
    assert result["status"] == "partial"
    assert reason in result["reason"].lower()
    assert result["identity"]["sha256_spec"] == spec_digest
    assert result["execution_boundary"]["cleanup_confirmed"] is True
    assert _result(output, result) == {}
    assert "evaluation" not in result
    assert {p.name for p in output.iterdir()} == {"result.json"}
    assert (output / "result.json").stat().st_size <= document["budgets"]["max_output_bytes"]
