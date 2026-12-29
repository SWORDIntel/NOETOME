"""Local bridge contracts; no daemon, remote storage, downloads or model imports."""
import builtins
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[3]
if not (ROOT / "bridge" / "engine_bridge.py").is_file():
    pytest.skip("KP15 parent bridge is optional and absent in standalone checkout", allow_module_level=True)
sys.path.insert(0, str(ROOT))
from bridge.engine_bridge import (
    EngineExecutionError,
    Kp15SuiteBridge,
    NoetomeBridge,
    NoetomeExecutionError,
)

LAUNCHER = ROOT / "suite" / "NOETOME" / "bin" / "noetome.py"
CTL = ROOT / "bin" / "kp15ctl"


def result(status="completed"):
    return {
        "schema": "noetome.result.v1", "run_id": "test-run", "status": status,
        "scientific_outcome": "not-tested",
        "publication": {"state": "local-only", "qihse_published": False},
        "identity": {"algorithm": "sha256", "spec": "a" * 64,
                     "model": "b" * 64, "checkpoint": "c" * 64},
        "output_dir": "local-output",
        "budgets": {"max_forwards": 9, "max_trace_bytes": 4096, "timeout_seconds": 10},
        "consumed": {"forwards": 0, "trace_bytes": 0, "elapsed_seconds": 0.0},
        "comparisons": [], "artifacts": [], "model_debt": [],
    }


def invoke_mock(payload, code=0):
    return patch.object(NoetomeBridge, "_run_cmd", return_value=subprocess.CompletedProcess(
        [], code, json.dumps(payload), "retained diagnostic"))


def test_launcher_and_bridge_capabilities_from_other_cwd(tmp_path):
    raw = subprocess.run([sys.executable, str(LAUNCHER), "capabilities", "--format", "json"],
                         cwd=tmp_path, capture_output=True, text=True, timeout=15, check=True)
    data = json.loads(raw.stdout)
    assert data == NoetomeBridge().capabilities()
    assert data["schema"] == "noetome.capabilities.v1"
    cli = subprocess.run([str(CTL), "noetome", "capabilities", "--format", "json"],
                         cwd=tmp_path, capture_output=True, text=True, timeout=15, check=True)
    assert json.loads(cli.stdout) == data


def test_capabilities_legacy_and_bounded_extensions_are_strict():
    payload = NoetomeBridge().capabilities()
    legacy = {key: value for key, value in payload.items()
              if key not in {"resume_scope", "commands", "debug_boundary", "execution_scope"}}
    legacy.update(resume=False, operations=["forward", "hidden-scale"])
    NoetomeBridge._validate(legacy, "noetome.capabilities.v1")
    for key, value in (("resume", False), ("resume_scope", "arbitrary-model"),
                       ("execution_scope", "sandbox"), ("commands", ["shell"]),
                       ("debug_boundary", "anywhere"), ("unknown", True)):
        invalid = {**payload, key: value}
        with pytest.raises(ValueError):
            NoetomeBridge._validate(invalid, "noetome.capabilities.v1")


def test_actual_invalid_spec_preserves_error(tmp_path):
    with pytest.raises(NoetomeExecutionError) as caught:
        NoetomeBridge().validate(tmp_path / "missing ' spec.json")
    error = caught.value
    assert error.returncode != 0
    assert error.result["schema"] == "noetome.error.v1"
    assert error.result["error"]["message"]


def test_actual_inventory_validation_and_cpu_run(tmp_path):
    examples = LAUNCHER.parents[1] / "examples"
    bridge = NoetomeBridge()
    assert bridge.inventory(examples / "absolute_sum.model.json")["execution_performed"] is False
    spec = examples / "absolute_sum.experiment.json"
    assert bridge.validate(spec)["valid"] is True
    try:
        data = bridge.run(spec, tmp_path / "run")
    except NoetomeExecutionError as error:
        # Optional torch may be absent or installed but not loadable.
        assert error.status == "unsupported", error
        assert error.result["status"] == "unsupported"
        data = error.result
    else:
        assert data["status"] == "completed"
        assert data["consumed"]["forwards"] == 9
        assert all(c["baseline_restored"] for c in data["comparisons"])
    assert data == json.loads((tmp_path / "run" / "result.json").read_text())


def test_bridge_preserves_output_symlink_rejection(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    spec = LAUNCHER.parents[1] / "examples" / "absolute_sum.experiment.json"
    with pytest.raises(NoetomeExecutionError) as caught:
        NoetomeBridge().run(spec, alias / "run")
    assert caught.value.returncode != 0
    assert not (real / "run").exists()


def test_literal_cli_argv_and_exit_status(tmp_path):
    root = tmp_path / "checkout ' with spaces"
    (root / "bin").mkdir(parents=True)
    launcher = root / "suite" / "NOETOME" / "bin" / "noetome.py"
    launcher.parent.mkdir(parents=True)
    shutil.copy2(CTL, root / "bin" / "kp15ctl")
    launcher.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\nsys.exit(37)\n")
    args = ["experiment", "run", "--spec", "a ' \" $(touch INJECTED); file", "--output-dir", "out space", ""]
    completed = subprocess.run([str(root / "bin" / "kp15ctl"), "noetome", *args],
                               cwd=tmp_path, capture_output=True, text=True, timeout=15, check=False)
    assert completed.returncode == 37
    assert json.loads(completed.stdout) == args
    assert not (tmp_path / "INJECTED").exists()


def test_lazy_suite_no_optional_imports_or_launch(tmp_path):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "noetome"}:
            raise AssertionError(f"eager optional import: {name}")
        return original(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=guarded), \
            patch("bridge.qihse_bridge.QihseBridgeClient"), \
            patch("bridge.engine_bridge.subprocess.run") as spawn:
        suite = Kp15SuiteBridge(core_budget=2, analyst_state_dir=tmp_path / "analyst")
        assert "_noetome" not in suite.__dict__
        assert suite.noetome is suite.noetome
        assert isinstance(suite.noetome, NoetomeBridge)
        with pytest.raises(ValueError, match="Unknown engine"):
            suite.execute_native("noetome", "capabilities")
        spawn.assert_not_called()
        with patch.object(suite.methra, "decompile", return_value={"existing": True}) as method:
            assert suite.execute_native("methra", "decompile", target="fixture") == {"existing": True}
            method.assert_called_once_with(target="fixture")


@pytest.mark.parametrize("status", ["partial", "cancelled", "failed", "unsupported"])
@pytest.mark.parametrize("code", [0, 3])
def test_unsuccessful_result_is_never_promoted(status, code):
    payload = result(status)
    with invoke_mock(payload, code), pytest.raises(NoetomeExecutionError) as caught:
        NoetomeBridge().run("spec.json", "output")
    assert caught.value.status == status
    assert caught.value.returncode == code
    assert caught.value.result == payload
    assert caught.value.stderr == "retained diagnostic"


def test_error_envelope_with_zero_exit_is_not_success():
    payload = {"schema": "noetome.error.v1", "error": {"type": "ValidationError", "message": "bad spec"}}
    with invoke_mock(payload), pytest.raises(NoetomeExecutionError) as caught:
        NoetomeBridge().validate("spec.json")
    assert caught.value.returncode == 0
    assert caught.value.status == "failed"
    assert caught.value.result == payload


def test_model_inventory_requires_nested_description():
    payload = {"schema": "noetome.inventory.v1", "model": {"schema": "noetome.model.v1"},
               "model_sha256": "a" * 64, "execution_performed": False}
    with invoke_mock(payload), pytest.raises(NoetomeExecutionError) as caught:
        NoetomeBridge().inventory("model.json")
    assert caught.value.status == "invalid-output"


def test_unavailable_interpreter_preserves_cause():
    with patch("bridge.engine_bridge.subprocess.Popen", side_effect=FileNotFoundError("interpreter missing")), \
            pytest.raises(NoetomeExecutionError) as caught:
        NoetomeBridge().capabilities()
    assert caught.value.status == "unavailable"
    assert "interpreter missing" in str(caught.value)
    assert caught.value.__cause__ is not None


def test_completed_result_with_nonzero_exit_is_not_success():
    with invoke_mock(result(), 19), pytest.raises(NoetomeExecutionError) as caught:
        NoetomeBridge().run("spec.json", "output")
    assert caught.value.returncode == 19


@pytest.mark.parametrize("text", ["", "[]", "null", "not-json", '{"schema":"other"}',
    '{"schema":"noetome.validation.v1","valid":true,"valid":false}',
    '{"schema":"noetome.validation.v1","valid":true,"extra":NaN}',
    '{"schema":"noetome.validation.v1","valid":true,"extra":1e999}'])
def test_invalid_json_or_envelopes_fail_closed(text):
    with patch.object(NoetomeBridge, "_run_cmd", return_value=subprocess.CompletedProcess([], 0, text, "")), \
            pytest.raises(NoetomeExecutionError) as caught:
        NoetomeBridge().validate("spec.json")
    assert caught.value.status == "invalid-output"
    assert caught.value.stdout == text


@pytest.mark.parametrize("key,value", [("status", "running"), ("consumed", {"forwards": True}),
    ("publication", {"state": "published", "qihse_published": True}),
    ("artifacts", [{"path": "trace", "sha256": "bad", "bytes": 0}]),
    ("comparisons", {}), ("model_debt", [False]), ("unknown", True)])
def test_invalid_results_rejected(key, value):
    payload = result()
    payload[key] = value
    with invoke_mock(payload), pytest.raises(NoetomeExecutionError) as caught:
        NoetomeBridge().run("spec.json", "output")
    assert caught.value.status == "invalid-output"


def test_timeout_evidence_and_unavailable_launcher(tmp_path):
    def timeout(*_args, **_kwargs):
        raise EngineExecutionError("NOETOME command timed out") from subprocess.TimeoutExpired(
            ["noetome"], 0.25, output=b"partial stdout", stderr=b"partial stderr")

    with patch.object(NoetomeBridge, "_run_cmd", side_effect=timeout), \
            pytest.raises(NoetomeExecutionError) as caught:
        NoetomeBridge(timeout=0.25).capabilities()
    assert caught.value.status == "timeout"
    assert caught.value.timeout == 0.25
    assert caught.value.stdout == b"partial stdout"
    assert caught.value.returncode is None
    with pytest.raises(NoetomeExecutionError) as caught:
        NoetomeBridge(launcher=tmp_path / "absent.py").capabilities()
    assert caught.value.status == "unavailable"


def test_bridge_timeout_reaps_independent_worker_group(tmp_path):
    marker = tmp_path / "worker.pid"
    launcher = tmp_path / "worker_launcher.py"
    source = ROOT / "suite" / "NOETOME" / "src"
    launcher.write_text(
        "import os, signal, sys\n"
        f"sys.path.insert(0, {str(source)!r})\n"
        "from noetome.runtime.execution import run_worker\n"
        "from pathlib import Path\n"
        "def blocked():\n"
        f"    Path({str(marker)!r}).write_text(str(os.getpid()))\n"
        "    signal.pause()\n"
        "run_worker(blocked, timeout_seconds=30)\n")
    with pytest.raises(NoetomeExecutionError) as caught:
        NoetomeBridge(launcher=launcher, timeout=2).capabilities()
    assert caught.value.status == "timeout"
    assert marker.exists(), "worker did not start before the bridge deadline"
    pid = int(marker.read_text())
    try:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        try:
            if os.getpgid(pid) == pid:
                os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux process-group fallback")
def test_bridge_timeout_bounds_escaped_pipe_holder(tmp_path):
    marker = tmp_path / "escaped.pid"
    launcher = tmp_path / "ignored_interrupt.py"
    launcher.write_text(
        "import os, signal\n"
        "from pathlib import Path\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    os.setsid()\n"
        "    grandchild = os.fork()\n"
        "    if grandchild:\n"
        "        os._exit(0)\n"
        f"    Path({str(marker)!r}).write_text(str(os.getpid()))\n"
        "    signal.pause()\n"
        "os.waitpid(pid, 0)\n"
        "signal.pause()\n")
    started = time.monotonic()
    try:
        with pytest.raises(NoetomeExecutionError) as caught:
            NoetomeBridge(launcher=launcher, timeout=0.5).capabilities()
        assert caught.value.status == "timeout"
        assert "cleanup unconfirmed" in str(caught.value)
        assert time.monotonic() - started < 6
        assert marker.exists()
    finally:
        if marker.exists():
            pid = int(marker.read_text())
            try:
                if os.getpgid(pid) == pid:
                    os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.parametrize("timeout", [0, -1, True, float("nan"), float("inf")])
def test_invalid_timeout_rejected(timeout):
    with pytest.raises(ValueError, match="finite and positive"):
        NoetomeBridge(timeout=timeout)


def test_structured_argv_and_caller_relative_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec = "spec ' $(touch INJECTED).json"
    with invoke_mock(result()) as run:
        assert NoetomeBridge().run(spec, "output space") == result()
    run.assert_called_once_with([sys.executable, str(LAUNCHER), "experiment", "run", "--spec",
                                 str(tmp_path / spec), "--output-dir", str(tmp_path / "output space")])
    assert not (tmp_path / "INJECTED").exists()


def gguf_validation_payload(**overrides):
    payload = {
        "schema": "noetome.gguf-surgery-validation.v1", "valid": True,
        "execution_performed": False, "spec_sha256": "a" * 64,
        "operation": "gguf_prune_layers", "model_gguf": "/local/model.gguf",
        "gguf_sha256": "b" * 64, "gguf_version": 3, "architecture": "qwen2",
        "block_count": 24, "tensor_count": 291, "drop_layers": [4, 9, 14, 19],
        "layers_after": 20, "file_bytes": 491400064,
    }
    payload.update(overrides)
    return payload


def gguf_result_payload(status="completed", surgery_overrides=None, **overrides):
    surgery = {
        "schema": "noetome.gguf-surgery.v1", "operation": "gguf_prune_layers",
        "input_gguf": "/local/model.gguf", "input_sha256": "b" * 64,
        "output_gguf": "/local/out/model.pruned.gguf", "output_sha256": "c" * 64,
        "gguf_version": 3, "architecture": "qwen2", "alignment": 32,
        "quantization_preserved": True, "layers_before": 24, "layers_after": 20,
        "dropped_layers": [4, 9, 14, 19], "tensors_before": 291, "tensors_after": 243,
        "tensor_elements_before": 630167424, "tensor_elements_after": 525139200,
        "bytes_before": 491400064, "bytes_after": 409500480, "bytes_removed": 81899584,
    }
    surgery.update(surgery_overrides or {})
    payload = {
        "schema": "noetome.gguf-surgery-result.v1", "operation": "gguf_prune_layers",
        "status": status, "surgery": surgery, "reason": None,
        "identity": {"spec_sha256": "a" * 64, "input_gguf_sha256": "b" * 64},
        "execution_boundary": {"status": status, "cleanup_confirmed": True,
                               "memory_enforcement": "rlimit-as"},
        "publication": {"state": "local-only", "qihse_published": False},
        "model_debt": ["pruned GGUF requires downstream task evaluation"],
        "output_dir": "/local/out",
    }
    payload.update(overrides)
    payload["execution_boundary"]["status"] = payload["status"]
    return payload


def test_bridge_gguf_surgery_validate_roundtrip_and_argv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec = tmp_path / "gguf ' $(touch INJECTED).json"
    payload = gguf_validation_payload()
    with invoke_mock(payload) as run:
        assert NoetomeBridge().gguf_surgery_validate(spec) == payload
    run.assert_called_once_with([sys.executable, str(LAUNCHER), "gguf-surgery", "validate",
                                 "--spec", str(spec.resolve())])
    assert not (tmp_path / "INJECTED").exists()


@pytest.mark.parametrize("overrides", [
    {"valid": False},
    {"execution_performed": True},
    {"operation": "prune_layers"},
    {"gguf_sha256": "not-a-digest"},
    {"gguf_version": 1},
    {"block_count": 0},
    {"drop_layers": []},
    {"drop_layers": [4, 4]},
    {"drop_layers": [4, 99]},
    {"layers_after": 19},  # inconsistent with block_count - len(drop_layers)
    {"file_bytes": -1},
    {"model_gguf": ""},
    {"architecture": ""},
])
def test_bridge_gguf_surgery_validate_fails_closed(overrides):
    with invoke_mock(gguf_validation_payload(**overrides)):
        with pytest.raises(NoetomeExecutionError, match="Invalid NOETOME output"):
            NoetomeBridge().gguf_surgery_validate("spec.json")


def test_bridge_gguf_surgery_run_roundtrip_and_argv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec = tmp_path / "spec.json"
    payload = gguf_result_payload()
    with invoke_mock(payload) as run:
        assert NoetomeBridge().gguf_surgery_run(spec, "out gguf", timeout_seconds=120.0) == payload
    run.assert_called_once_with([sys.executable, str(LAUNCHER), "gguf-surgery", "run",
                                 "--spec", str(spec.resolve()),
                                 "--output-dir", str(tmp_path / "out gguf"),
                                 "--timeout-seconds", "120.0"])


@pytest.mark.parametrize("surgery_overrides", [
    {"schema": "noetome.transformer-surgery.v1"},
    {"operation": "prune_layers"},
    {"quantization_preserved": False},
    {"input_sha256": "short"},
    {"output_sha256": None},
    {"layers_after": 24},  # not strictly less than layers_before
    {"tensors_after": 291},
    {"tensor_elements_after": 630167424},
    {"bytes_removed": 0},
    {"dropped_layers": [4, 9]},
    {"alignment": 0},
    {"gguf_version": 4},
    {"output_gguf": ""},
])
def test_bridge_gguf_surgery_run_completed_fails_closed(surgery_overrides):
    with invoke_mock(gguf_result_payload(surgery_overrides=surgery_overrides)):
        with pytest.raises(NoetomeExecutionError, match="Invalid NOETOME output"):
            NoetomeBridge().gguf_surgery_run("spec.json", "out")


@pytest.mark.parametrize("overrides", [
    {"status": "failed", "reason": "worker exploded"},
    {"publication": {"state": "published", "qihse_published": True}},
    {"identity": {"spec_sha256": "a" * 64, "input_config_sha256": "b" * 64}},
    {"output_dir": ""},
])
def test_bridge_gguf_surgery_run_envelope_fails_closed(overrides):
    with invoke_mock(gguf_result_payload(**overrides)):
        with pytest.raises(NoetomeExecutionError):
            NoetomeBridge().gguf_surgery_run("spec.json", "out")
