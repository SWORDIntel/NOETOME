"""Independent behavioral-diff and causal-control acceptance contracts."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))
from noetome.runtime.causal import run_causal
from noetome.runtime.diff import run_behavioral_diff

EXAMPLES = PACKAGE / "examples"


@pytest.fixture
def evidence_dir():
    parent = (PACKAGE.parents[1] / "corpus/NOETOME-PLANNING/06_reports/analysis-qualification"
              if (PACKAGE.parents[1] / "bridge/engine_bridge.py").is_file()
              else PACKAGE / ".qualification/analysis-qualification")
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="case-", dir=parent))


def _json(path, value):
    raw = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    path.write_bytes(raw)
    return raw


def _model_files(root, label, transform=None, *, fixture="absolute_sum"):
    model = json.loads((EXAMPLES / f"{fixture}.model.json").read_text())
    weights = json.loads((EXAMPLES / f"{fixture}.checkpoint.json").read_text())
    if transform:
        transform(model, weights)
    checkpoint = _json(root / f"{label}.checkpoint.json", weights)
    model["checkpoint"] = {"path": f"{label}.checkpoint.json",
                           "sha256": hashlib.sha256(checkpoint).hexdigest()}
    raw = _json(root / f"{label}.model.json", model)
    return {"path": f"{label}.model.json", "sha256": hashlib.sha256(raw).hexdigest()}


def _diff_spec(root, transform, *, fixture="absolute_sum", vectors=None):
    if vectors is None:
        vectors = [[2, -3], [-2, 3], [0, 0], [4, -1]]
    baseline = _model_files(root, "baseline", fixture=fixture)
    candidate = _model_files(root, "candidate", transform, fixture=fixture)
    inputs = _json(root / "inputs.json", {"schema": "noetome.diff-inputs.v1", "inputs": vectors})
    value = {"schema": "noetome.diff.v1", "baseline": baseline, "candidate": candidate,
             "inputs": {"path": "inputs.json", "sha256": hashlib.sha256(inputs).hexdigest()},
             "comparator": {"schema": "noetome.comparator.absolute_max.v1", "tolerance": 0},
             "budgets": {"max_forwards": 2 * len(vectors), "timeout_seconds": 20, "max_trace_bytes": 65536},
             "provenance": {"case_id": "independent-qualification", "baseline_label": "A",
                            "candidate_label": "B"}}
    path = root / "diff.json"
    _json(path, value)
    return path


def _causal_spec(root):
    def neutral(_model, weights):
        weights["w2"][0][3] = 0
    model = _model_files(root, "causal", neutral)
    value = {"schema": "noetome.causal.v1", "model": model,
             "selection_inputs": [[2, -3]], "heldout_inputs": [[4, -1]],
             "hypotheses": [
                 {"id": "planted", "intervention": {"site": "hidden", "operation": "scale",
                   "index": 0, "value": 0}, "irrelevant": {"site": "hidden", "operation": "scale",
                   "index": 3, "value": 0}},
                 {"id": "wrong", "intervention": {"site": "hidden", "operation": "scale",
                   "index": 1, "value": 0}, "irrelevant": {"site": "hidden", "operation": "scale",
                   "index": 3, "value": 0}},
             ],
             "metric": {"kind": "absolute-output-delta", "output_index": 0,
                        "minimum_effect": 1, "maximum_control_delta": 0},
             "budgets": {"max_forwards": 20, "max_trace_bytes": 65536, "timeout_seconds": 20}}
    path = root / "causal.json"
    _json(path, value)
    return path


def test_independent_diff_distinguishes_hidden_permutation_from_changed_behavior(evidence_dir):
    pytest.importorskip("torch")

    def permute(_model, weights):
        order = [2, 0, 3, 1]
        weights["w1"] = [weights["w1"][index] for index in order]
        weights["b1"] = [weights["b1"][index] for index in order]
        weights["w2"] = [[row[index] for index in order] for row in weights["w2"]]

    equivalent = run_behavioral_diff(_diff_spec(evidence_dir, permute), evidence_dir / "permuted")
    assert equivalent["status"] == "completed"
    assert equivalent["behavior"]["verdict"] == "equivalent-on-fixed-inputs"
    assert equivalent["representation"]["parameters_equal"] is False

    changed_dir = evidence_dir / "changed-case"
    changed_dir.mkdir()
    def change(_model, weights):
        weights["w2"][0][0] = 0
    changed = run_behavioral_diff(_diff_spec(changed_dir, change), changed_dir / "changed")
    assert changed["status"] == "completed"
    assert changed["behavior"]["verdict"] == "behavior-changed"
    assert any(not row["within_tolerance"] for row in changed["behavior"]["comparisons"])


def test_rectified_mix_diff_distinguishes_second_output_change(evidence_dir):
    torch = pytest.importorskip("torch")
    if not hasattr(os, "geteuid") or os.geteuid() == 0:
        pytest.skip("fresh-process DIFF requires a verified unprivileged user")

    def regress(_model, weights):
        weights["w2"][1][1] = 0

    def permute(_model, weights):
        order = [2, 0, 1]
        weights["w1"] = [weights["w1"][i] for i in order]
        weights["b1"] = [weights["b1"][i] for i in order]
        weights["w2"] = [[row[i] for i in order] for row in weights["w2"]]

    vectors = [[2, -1, 3], [0, 0, 0], [-1, 2, 3], [0.5, -0.5, 0.5]]
    # Independent oracle: the regression subtracts max(0, y+z) only from output 1.
    baseline = [[7, -4], [3, -3], [-1, 9], [5, -4]]
    changed = [[7, -6], [3, -3], [-1, 4], [5, -4]]
    transforms = {"identity": None, "regressed": regress, "permuted": permute}
    specs, pinned = {}, {}
    for name, transform in transforms.items():
        root = evidence_dir / name
        root.mkdir()
        specs[name] = _diff_spec(root, transform, fixture="rectified_mix", vectors=vectors)
        for path in root.iterdir():
            pinned[path] = hashlib.sha256(path.read_bytes()).hexdigest()
            path.chmod(0o444)
    assert len({pinned[spec.parent / "inputs.json"] for spec in specs.values()}) == 1
    assert len({pinned[spec.parent / "baseline.checkpoint.json"] for spec in specs.values()}) == 1

    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    records = []
    for cycle in range(1, 4):
        for phase, name in (("A", "identity"), ("B", "regressed"), ("A-restored", "identity"),
                            ("permutation", "permuted")):
            spec = specs[name]
            out = evidence_dir / f"{cycle}-{phase}"
            completed = subprocess.run(
                [sys.executable, "-B", str(PACKAGE / "bin/noetome.py"), "diff", "run",
                 "--spec", str(spec), "--output-dir", str(out)],
                cwd=PACKAGE, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=45,
            )
            (evidence_dir / f"{out.name}.stdout.json").write_text(completed.stdout)
            (evidence_dir / f"{out.name}.stderr.txt").write_text(completed.stderr)
            assert completed.returncode == 0, (completed.stdout, completed.stderr)
            result = json.loads(completed.stdout)
            raw = (out / "result.json").read_bytes()
            assert json.loads(raw) == result and result["status"] == "completed"
            assert result["identity"] == {
                "algorithm": "sha256", "spec": pinned[spec], "inputs": pinned[spec.parent / "inputs.json"],
                "models": {side: pinned[spec.parent / f"{side}.model.json"] for side in ("baseline", "candidate")},
                "checkpoints": {side: pinned[spec.parent / f"{side}.checkpoint.json"]
                                for side in ("baseline", "candidate")},
            }
            assert result["geometry"] == {"input_size": 3, "hidden_size": 3, "output_size": 2}
            assert result["consumed"]["forward_attempts"] == 8
            assert result["consumed"]["pairs_completed"] == 4
            assert result["representation"]["parameters_equal"] == (name == "identity")
            assert result["representation"]["checkpoint_bytes_equal"] == (name == "identity")
            regression = name == "regressed"
            verdict = "behavior-changed" if regression else "equivalent-on-fixed-inputs"
            deltas = [2, 0, 5, 0] if regression else [0, 0, 0, 0]
            comparisons = [{"input_index": i, "max_abs_delta": delta, "within_tolerance": delta == 0}
                           for i, delta in enumerate(deltas)]
            assert result["behavior"] == {"verdict": verdict, "comparisons": comparisons}
            trace = (out / "diff.jsonl").read_bytes()
            assert result["artifacts"] == [{"path": "diff.jsonl", "bytes": len(trace),
                                            "sha256": hashlib.sha256(trace).hexdigest()}]
            expected = changed if regression else baseline
            assert [json.loads(line) for line in trace.splitlines()] == [
                {"schema": "noetome.diff-trace.v1", "baseline_output": baseline[i],
                 "candidate_output": expected[i], **comparison}
                for i, comparison in enumerate(comparisons)
            ]
            records.append({"cycle": cycle, "phase": phase, "verdict": verdict, "output_dir": out.name,
                            "run_id": result["run_id"], "result_sha256": hashlib.sha256(raw).hexdigest()})
    assert len({row["run_id"] for row in records}) == 12
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == sha for path, sha in pinned.items())
    _json(evidence_dir / "rectified-mix-diff-receipt.json", {
        "scope": "local CPU fixed-input comparison", "uid": os.geteuid(), "torch_version": torch.__version__,
        "fixture": "rectified_mix", "inputs": vectors, "baseline_outputs": baseline, "regressed_outputs": changed,
        "source_inputs": {str(path.relative_to(evidence_dir)): sha for path, sha in pinned.items()},
        "runs": records,
    })


def test_independent_causal_planted_effect_wrong_hypothesis_sham_and_restoration(evidence_dir):
    pytest.importorskip("torch")
    spec = _causal_spec(evidence_dir)
    result = run_causal(spec, evidence_dir / "causal-run")

    assert result["status"] == "completed"
    assert result["scientific_outcome"] == "supported-on-heldout"
    assert result["selected_hypothesis"] == "planted"
    states = {row["id"]: row for row in result["hypotheses"]}
    assert states["planted"]["selection"]["state"] == "supported-on-inputs"
    assert states["planted"]["heldout"]["state"] == "supported-on-inputs"
    assert states["wrong"]["selection"]["state"] == "rejected-on-inputs"
    assert states["wrong"]["heldout"]["state"] == "rejected-on-inputs"

    trace = [json.loads(line) for line in (evidence_dir / "causal-run" / "trace.jsonl").read_text().splitlines()]
    for split in ("selection", "heldout"):
        records = [item for item in trace if item["split"] == split and item["hypothesis"] == "planted"]
        assert [item["phase"] for item in records] == ["A", "sham", "B", "irrelevant", "A_restored"]
        by_phase = {item["phase"]: item for item in records}
        assert by_phase["sham"]["output"] == by_phase["A"]["output"]
        assert by_phase["irrelevant"]["output"] == by_phase["A"]["output"]
        assert by_phase["irrelevant"]["hidden"] != by_phase["A"]["hidden"]
        assert by_phase["A_restored"]["output"] == by_phase["A"]["output"]
        assert by_phase["B"]["output"] != by_phase["A"]["output"]
