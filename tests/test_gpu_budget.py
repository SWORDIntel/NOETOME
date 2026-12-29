from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from noetome.contracts import ValidationError
from noetome.runtime.gpu_budget import estimate_gpu_budget, main


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "gpu_budget.synthetic.json"


@pytest.fixture
def spec():
    return json.loads(EXAMPLE.read_bytes())


def _write(tmp_path, spec):
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def test_controlled_ablation_counts_every_arm_and_attempt():
    result = estimate_gpu_budget(EXAMPLE)
    assert result["spec_sha256"] == hashlib.sha256(EXAMPLE.read_bytes()).hexdigest()
    assert result["basis"] == "synthetic"
    assert [p["name"] for p in result["phases_per_attempt"]] == [
        "baseline", "sham", "candidate", "matched-control", "restored"]
    assert result["totals"] == {
        "forward_batches": 45, "backward_batches": 0, "optimizer_steps": 0,
        "padded_token_slots": 2880, "wall_millis": 2160, "artifact_bytes": 15300,
        "peak_device_bytes": 512 * 1024**2,
    }
    assert result["estimated_peak_device_bytes"] == 512 * 1024**2
    assert result["status"] == "within-estimate-caps"
    assert result["exceeded"] == []
    assert result["execution_performed"] is result["admission_granted"] is False
    assert result["operator_approval_required"] is True


def test_adapter_counts_epoch_tails_and_uses_max_phase_device_bytes(tmp_path, spec):
    spec.update(kind="adapter-fit-eval", fit={
        "examples": 9, "microbatch": 2, "padded_sequence_tokens": 32,
        "millis_per_batch": 65, "additional_device_bytes": 256 * 1024**2,
        "artifact_bytes_per_batch": 35, "epochs": 2, "gradient_accumulation": 2,
    })
    result = estimate_gpu_budget(_write(tmp_path, spec))
    assert [p["name"] for p in result["phases_per_attempt"]] == ["fit", "base-eval", "adapter-eval"]
    assert result["totals"] == {
        "forward_batches": 48, "backward_batches": 30, "optimizer_steps": 18,
        "padded_token_slots": 3072, "wall_millis": 3030, "artifact_bytes": 8250,
        "peak_device_bytes": 576 * 1024**2,
    }
    assert {r["field"] for r in result["exceeded"]} == set(spec["caps"]) - {"artifact_bytes"}
    for row in result["exceeded"]:
        assert row == {"field": row["field"], "estimate": result["totals"][row["field"]],
                       "cap": spec["caps"][row["field"]]}


def test_cli_reports_each_overage_and_never_grants_admission(tmp_path, spec, capsys):
    for key in spec["caps"]:
        if key != "optimizer_steps":
            spec["caps"][key] -= 1
    assert main(["--spec", str(_write(tmp_path, spec))]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "exceeds-estimate-caps"
    assert [r["field"] for r in report["exceeded"]] == sorted(set(spec["caps"]) - {"optimizer_steps"})
    assert report["admission_granted"] is False


@pytest.mark.parametrize(("field", "value", "error"), [
    ("schema", "noetome.gpu-budget-spec.v2", "schema"),
    ("kind", [], "kind"),
    ("basis", "measured", "basis"),
    ("attempts", True, "attempts"),
    ("attempts", 33, "attempts"),
    ("reserve_device_bytes", 0, "reserve_device_bytes"),
    ("resident_device_bytes", (1 << 53) - 1, "exact JSON integer range"),
    ("fit", {}, "must be null"),
    ("observations", {}, "observations"),
    ("caps", {}, "caps"),
])
def test_invalid_specs_fail_closed(tmp_path, spec, field, value, error):
    spec[field] = value
    with pytest.raises(ValidationError, match=error):
        estimate_gpu_budget(_write(tmp_path, spec))


def test_rejects_missing_fit_and_invalid_numeric_block(tmp_path, spec):
    spec["kind"] = "adapter-fit-eval"
    with pytest.raises(ValidationError, match="fit: expected exactly"):
        estimate_gpu_budget(_write(tmp_path, spec))
    spec["observations"]["microbatch"] = 0
    with pytest.raises(ValidationError, match=r"observations\.microbatch"):
        estimate_gpu_budget(_write(tmp_path, spec))


@pytest.mark.parametrize("source", [b'{"schema":1,"schema":2}', b'{"hours":NaN}', b" " * 16385])
def test_cli_rejects_duplicate_nonfinite_and_oversized_specs(tmp_path, source, capsys):
    path = tmp_path / "invalid.json"
    path.write_bytes(source)
    assert main(["--spec", str(path)]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "invalid-spec"
    assert report["admission_granted"] is False


def test_module_entrypoint_runs_without_runtime_import_probe_or_network():
    script = """
import runpy
import sys

class RejectRuntimeImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition('.')[0] in {'torch', 'transformers', 'peft', 'pynvml', 'socket', 'subprocess'}:
            raise AssertionError('unexpected import: ' + fullname)

sys.meta_path.insert(0, RejectRuntimeImports())
sys.argv[1:1] = ['--spec']
runpy.run_module('noetome.runtime.gpu_budget', run_name='__main__')
"""
    result = subprocess.run([sys.executable, "-B", "-c", script, str(EXAMPLE)],
                            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                            text=True, capture_output=True, timeout=10, check=False)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "within-estimate-caps"
