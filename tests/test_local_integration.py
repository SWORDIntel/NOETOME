"""Actual local CPU qualification; retained evidence is not scientific replication."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))
ROOT = (PACKAGE.parents[1] if (PACKAGE.parents[1] / "bridge/engine_bridge.py").is_file()
        else PACKAGE)
EXAMPLES = PACKAGE / "examples"
MODEL = EXAMPLES / "absolute_sum.model.json"
SPEC = EXAMPLES / "absolute_sum.experiment.json"
LAUNCHER = PACKAGE / "bin" / "noetome.py"
STANDALONE_WHEEL = os.environ.get("NOETOME_TEST_WHEEL")
WHEEL = Path(STANDALONE_WHEEL).expanduser().resolve() if STANDALONE_WHEEL else None
WHEEL_ENTRY = "import sys; sys.path.insert(0, sys.argv.pop(1)); " \
              "from noetome.cli import main; raise SystemExit(main())"


@pytest.fixture
def evidence_dir():
    parent = (ROOT / "corpus/NOETOME-PLANNING/06_reports/local-integration" if ROOT != PACKAGE
              else PACKAGE / ".qualification/local-integration")
    parent.mkdir(parents=True, exist_ok=True)
    # Retain successes and failures, not just disposable pytest scratch.
    return Path(tempfile.mkdtemp(prefix="qualification-", dir=parent))


def cli(*arguments, no_site=False, wheel=None):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    command = ([sys.executable, "-E", "-c", WHEEL_ENTRY, str(wheel)] if wheel
               else [sys.executable, *(["-I", "-S"] if no_site else []), str(LAUNCHER)])
    completed = subprocess.run(
        [*command, *map(str, arguments)],
        cwd=ROOT if wheel is None else wheel.parent, env=env,
        capture_output=True, text=True, timeout=60,
        stdin=subprocess.DEVNULL, check=False,
    )
    return completed, json.loads(completed.stdout)


def fixture_copy(directory, stem="absolute_sum"):
    for source in EXAMPLES.glob(f"{stem}.*.json"):
        shutil.copyfile(source, directory / source.name)
    return directory / f"{stem}.experiment.json"


def verify_artifacts(directory, result):
    assert json.loads((directory / "result.json").read_text()) == result
    assert result["publication"] == {"state": "local-only", "qihse_published": False}
    assert result["scientific_outcome"] == "not-tested"
    assert result["model_debt"]
    assert {a["path"] for a in result["artifacts"]} == {"journal.jsonl", "trace.jsonl"}
    for artifact in result["artifacts"]:
        raw = (directory / artifact["path"]).read_bytes()
        assert len(raw) == artifact["bytes"]
        assert hashlib.sha256(raw).hexdigest() == artifact["sha256"]
    assert (directory / "trace.jsonl").stat().st_size == result["consumed"]["trace_bytes"]
    assert result["consumed"]["trace_bytes"] <= result["budgets"]["max_trace_bytes"]
    events = [json.loads(line) for line in (directory / "journal.jsonl").read_text().splitlines()]
    assert [e["sequence"] for e in events] == list(range(1, len(events) + 1))
    assert events[-1]["event"] == "terminal"
    assert events[-1]["status"] == result["status"]
    # Fixed geometry and <=9 forwards bound journal/result independently of trace.
    assert (directory / "journal.jsonl").stat().st_size < 32768
    assert (directory / "result.json").stat().st_size < 16384


@pytest.mark.parametrize("inputs", [[0, 0], [2, -3], [-2, 3], [-7, -11], [0.25, -0.5]])
def test_actual_torch_known_algorithm(inputs):
    pytest.importorskip("torch")
    from noetome.adapters.torch_backend import run_forward

    before = MODEL.read_bytes()
    checkpoint = EXAMPLES / "absolute_sum.checkpoint.json"
    weights = checkpoint.read_bytes()
    a = run_forward(MODEL, inputs)
    b = run_forward(MODEL, inputs, {"site": "hidden", "operation": "scale", "index": 0, "value": 0})
    restored = run_forward(MODEL, inputs)
    # Oracle is the mathematical algorithm, not backend helpers/weights.
    assert a["output"] == [abs(inputs[0]) + abs(inputs[1])]
    assert b["output"] == [abs(inputs[0]) + abs(inputs[1]) - max(inputs[0], 0)]
    assert restored == a
    assert MODEL.read_bytes() == before
    assert checkpoint.read_bytes() == weights


def test_actual_cli_validate_run_and_immutable_replay(evidence_dir):
    pytest.importorskip("torch")
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("unprivileged replay qualification must not run as root")
    completed, validation = cli("experiment", "validate", "--spec", SPEC)
    assert completed.returncode == 0, completed.stderr
    assert validation["valid"] is True
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in EXAMPLES.glob("absolute_sum.*.json")}
    output = evidence_dir / "run"
    completed, result = cli("experiment", "run", "--spec", SPEC, "--output-dir", output)
    (evidence_dir / "cli.stdout.json").write_text(completed.stdout)
    (evidence_dir / "cli.stderr.txt").write_text(completed.stderr)
    assert completed.returncode == 0, completed.stderr
    assert result["status"] == "completed"
    assert result["consumed"]["forwards"] == 9
    assert len(result["comparisons"]) == 3
    assert all(c["baseline_restored"] and c["intervention_output_changed"] for c in result["comparisons"])
    verify_artifacts(output, result)
    trace = [json.loads(line) for line in (output / "trace.jsonl").read_text().splitlines()]
    assert [row["phase"] for row in trace] == ["A", "B", "A_restored"] * 3
    assert [row["output"] for row in trace] == [[5.0], [3.0], [5.0]] * 3
    assert all("hidden" not in c for c in result["comparisons"])
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in EXAMPLES.glob("absolute_sum.*.json")} == before
    completed, error = cli("experiment", "run", "--spec", SPEC, "--output-dir", output)
    assert completed.returncode != 0
    assert error["schema"] == "noetome.error.v1"
    verify_artifacts(output, result)


@pytest.mark.parametrize("distribution", ["source", "wheel"])
def test_three_fresh_process_replays_and_noop_control(evidence_dir, distribution):
    torch = pytest.importorskip("torch")
    if not hasattr(os, "geteuid") or os.geteuid() == 0:
        pytest.skip("fresh-process replay requires a verified unprivileged user")
    wheel = None
    if distribution == "wheel":
        if WHEEL is None:
            pytest.skip("candidate wheel not explicitly selected by NOETOME_TEST_WHEEL")
        if not WHEEL.is_file():
            pytest.fail(f"requested wheel does not exist: {WHEEL}")
        wheel_sha256 = hashlib.sha256(WHEEL.read_bytes()).hexdigest()
        wheel = evidence_dir / "wheel-install"
        install = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
             "--no-compile", "--target", str(wheel), str(WHEEL)],
            cwd=evidence_dir, env=dict(os.environ, PYTHONPATH=""),
            capture_output=True, text=True, timeout=60, check=False,
        )
        (evidence_dir / "wheel-install.stdout.txt").write_text(install.stdout)
        (evidence_dir / "wheel-install.stderr.txt").write_text(install.stderr)
        assert install.returncode == 0, install.stderr
        probe = subprocess.run(
            [sys.executable, "-I", "-c",
             ("import importlib.metadata, json, sys; sys.path.insert(0, sys.argv[1]); "
             "import contextlib, io, noetome; from noetome.cli import main; "
             "out=io.StringIO(); "
             "exec(\"with contextlib.redirect_stdout(out):\\n result=main(['capabilities', '--format', 'json'])\"); "
             "print(json.dumps({'origin': noetome.__file__, 'version': "
             "importlib.metadata.version('aegis-lab'), 'torch_imported': 'torch' in sys.modules, "
              "'result': result, 'capabilities': json.loads(out.getvalue())}))"), str(wheel)],
            cwd=evidence_dir, env=dict(os.environ, PYTHONPATH=""),
            capture_output=True, text=True, timeout=20, check=True,
        )
        (evidence_dir / "wheel-import-origin.json").write_text(probe.stdout)
        import_record = json.loads(probe.stdout)
        assert Path(import_record["origin"]).resolve().is_relative_to(wheel.resolve()), probe.stdout
        assert import_record["version"] == "0.1.0", probe.stdout
        assert import_record["torch_imported"] is False, probe.stdout
        assert import_record["result"] == 0, probe.stdout
    fixtures = evidence_dir / "read-only-inputs"
    fixtures.mkdir()
    spec_path = fixture_copy(fixtures)
    inputs = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in fixtures.glob("absolute_sum.*.json")}
    for path in fixtures.glob("absolute_sum.*.json"):
        path.chmod(0o444)
    receipt = {"scope": f"local {distribution} CPU fixture; fresh processes, not OS resource isolation",
               "distribution": distribution,
               "wheel_sha256": wheel_sha256 if wheel else None,
               "uid": os.geteuid(), "torch_version": torch.__version__,
               "launcher_sha256": hashlib.sha256(LAUNCHER.read_bytes()).hexdigest(),
               "inputs": inputs, "intervention": json.loads(spec_path.read_text())["intervention"],
               "comparison": "exact-output-and-hidden", "device": "cpu", "dtype": "float64",
               "runs": []}
    for number in range(1, 4):
        output = evidence_dir / f"replay-{number}"
        completed, result = cli("experiment", "run", "--spec", spec_path,
                                "--output-dir", output, wheel=wheel)
        (evidence_dir / f"replay-{number}.stdout.json").write_text(completed.stdout)
        (evidence_dir / f"replay-{number}.stderr.txt").write_text(completed.stderr)
        assert completed.returncode == 0, completed.stderr
        assert result["status"] == "completed"
        assert result["consumed"]["forwards"] == 9
        assert len(result["comparisons"]) == 3
        assert all(c["baseline_restored"] and c["intervention_output_changed"]
                   for c in result["comparisons"])
        verify_artifacts(output, result)
        rows = [json.loads(line) for line in (output / "trace.jsonl").read_text().splitlines()]
        assert [row["phase"] for row in rows] == ["A", "B", "A_restored"] * 3
        assert [row["output"] for row in rows] == [[5.0], [3.0], [5.0]] * 3
        assert result["identity"]["spec"] == inputs[SPEC.name]
        assert result["identity"]["model"] == inputs[MODEL.name]
        assert result["identity"]["checkpoint"] == inputs["absolute_sum.checkpoint.json"]
        receipt["runs"].append({"run_id": result["run_id"], "output_dir": str(output),
                                "result_sha256": hashlib.sha256((output / "result.json").read_bytes()).hexdigest(),
                                "artifacts": result["artifacts"],
                                "budgets": result["budgets"], "consumed": result["consumed"]})
    assert len({run["run_id"] for run in receipt["runs"]}) == 3
    path = fixture_copy(evidence_dir)
    spec = json.loads(path.read_text())
    spec["intervention"]["value"] = 1
    path.write_text(json.dumps(spec))
    output = evidence_dir / "noop"
    completed, result = cli("experiment", "run", "--spec", path,
                            "--output-dir", output, wheel=wheel)
    (evidence_dir / "noop.stdout.json").write_text(completed.stdout)
    (evidence_dir / "noop.stderr.txt").write_text(completed.stderr)
    assert completed.returncode == 0, completed.stderr
    assert result["status"] == "completed"
    assert all(c["baseline_restored"] and not c["intervention_output_changed"]
               for c in result["comparisons"])
    verify_artifacts(output, result)
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in fixtures.glob("absolute_sum.*.json")} == inputs
    receipt["noop"] = {"run_id": result["run_id"], "output_dir": str(output),
                       "result_sha256": hashlib.sha256((output / "result.json").read_bytes()).hexdigest()}
    if wheel is not None and STANDALONE_WHEEL:
        # Explicit candidate-wheel qualification includes its new public command surface.
        analyses = {}
        for tool in ("diff", "causal"):
            completed, analysis = cli(tool, "run", "--spec", EXAMPLES / f"absolute_sum.{tool}.json",
                                      "--output-dir", evidence_dir / tool, wheel=wheel)
            assert completed.returncode == 0, (completed.stdout, completed.stderr)
            assert analysis["status"] == "completed"
            analyses[tool] = analysis
        for method, example in (("patch", "patching"), ("screen", "screening")):
            completed, analysis = cli(
                "causal", method, "--model", EXAMPLES / "causal_control.model.json",
                "--spec", EXAMPLES / f"causal_control.{example}.json",
                "--output-dir", evidence_dir / method, wheel=wheel)
            assert completed.returncode == 0, (completed.stdout, completed.stderr)
            assert analysis["status"] == "completed"
            analyses[method] = analysis
        completed, paused = cli("debug", "pause", "--model", MODEL, "--inputs", "2", "-3",
                                "--output-dir", evidence_dir / "debug", wheel=wheel)
        assert completed.returncode == 0, (completed.stdout, completed.stderr)
        completed, resumed = cli("debug", "resume", "--model", MODEL, "--state", paused["state_path"],
                                 "--expected-state-sha256", paused["state_sha256"], wheel=wheel)
        assert completed.returncode == 0, (completed.stdout, completed.stderr)
        assert resumed["observation"]["output"] == [5.0]
        assert analyses["diff"]["behavior"]["verdict"] == "equivalent-on-fixed-inputs"
        assert analyses["causal"]["scientific_outcome"] == "supported-on-heldout"
        receipt["analysis_smoke"] = {**analyses, "debug_pause": paused, "debug_resume": resumed}
    (evidence_dir / f"fresh-process-replay-{distribution}.json").write_text(
        json.dumps(receipt, indent=2) + "\n")


def test_rectified_mix_fresh_process_replays(evidence_dir):
    torch = pytest.importorskip("torch")
    if not hasattr(os, "geteuid") or os.geteuid() == 0:
        pytest.skip("fresh-process replay requires a verified unprivileged user")

    fixtures = evidence_dir / "read-only-inputs"
    fixtures.mkdir()
    spec_path = fixture_copy(fixtures, "rectified_mix")
    paths = {key: fixtures / f"rectified_mix.{key}.json" for key in ("model", "checkpoint")}
    paths["spec"] = spec_path
    identities = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    for path in paths.values():
        path.chmod(0o444)

    spec = json.loads(spec_path.read_text())
    # Calculate from the public fixture formula, independently of its checkpoint and runtime.
    phases = ["A", "B", "A_restored"]
    hidden = [[4, 2, 0], [4, 1, 0], [4, 2, 0]]
    output = [[7, -4], [8, -5], [7, -4]]
    receipt = {"scope": "local source CPU fixture", "fixture": "rectified_mix", "uid": os.geteuid(),
               "torch_version": torch.__version__, "device": "cpu", "dtype": "float64",
               "identity": {"algorithm": "sha256", **identities}, "inputs": spec["inputs"],
               "intervention": spec["intervention"], "oracle": {"hidden": hidden, "output": output},
               "runs": [], "controls": {}}

    def run_case(name, spec_file, expected_status, expected_phases, expected_hidden, expected_output):
        directory = evidence_dir / name
        completed, result = cli("experiment", "run", "--spec", spec_file, "--output-dir", directory)
        (evidence_dir / f"{name}.stdout.json").write_text(completed.stdout)
        (evidence_dir / f"{name}.stderr.txt").write_text(completed.stderr)
        assert (completed.returncode == 0) == (expected_status == "completed"), completed.stderr
        assert result["status"] == expected_status
        expected_identity = {**receipt["identity"], "spec": hashlib.sha256(spec_file.read_bytes()).hexdigest()}
        assert result["identity"] == expected_identity
        assert result["consumed"]["forwards"] == len(expected_phases)
        verify_artifacts(directory, result)
        rows = [json.loads(line) for line in (directory / "trace.jsonl").read_text().splitlines()]
        assert [row["phase"] for row in rows] == expected_phases
        assert [row["hidden"] for row in rows] == expected_hidden
        assert [row["output"] for row in rows] == expected_output
        result_digest = hashlib.sha256((directory / "result.json").read_bytes()).hexdigest()
        completed, verification = cli("experiment", "verify", "--output-dir", directory,
                                      "--expected-result-sha256", result_digest)
        assert completed.returncode == 0, completed.stderr
        assert verification["experiment_status"] == expected_status
        assert verification["result_sha256"] == result_digest and verification["result_digest_pinned"]
        assert verification["execution_performed"] is False
        (evidence_dir / f"{name}.verification.json").write_text(completed.stdout)
        summary = {key: result[key] for key in ("status", "run_id", "budgets", "consumed", "artifacts")}
        return result, {**summary, "output_dir": name, "result_sha256": result_digest}

    for number in range(1, 4):
        result, summary = run_case(f"rectified-mix-{number}", spec_path, "completed",
                                   phases * 3, hidden * 3, output * 3)
        assert len(result["comparisons"]) == 3
        assert all(c["baseline_restored"] and c["intervention_output_changed"] for c in result["comparisons"])
        receipt["runs"].append(summary)
    assert len({run["run_id"] for run in receipt["runs"]}) == 3

    noop_spec = fixtures / "noop.experiment.json"
    noop = {**spec, "intervention": {**spec["intervention"], "value": 1}}
    noop_spec.write_text(json.dumps(noop))
    noop_spec.chmod(0o444)
    result, receipt["controls"]["noop"] = run_case("noop", noop_spec, "completed", phases * 3,
                                                   [hidden[0]] * 9, [output[0]] * 9)
    assert len(result["comparisons"]) == 3
    assert all(c["baseline_restored"] and not c["intervention_output_changed"] for c in result["comparisons"])

    bounded_spec = fixtures / "bounded.experiment.json"
    bounded = {**spec, "budgets": {**spec["budgets"], "max_forwards": 2}}
    bounded_spec.write_text(json.dumps(bounded))
    bounded_spec.chmod(0o444)
    result, receipt["controls"]["bounded"] = run_case("bounded", bounded_spec, "partial", phases[:2],
                                                      hidden[:2], output[:2])
    assert result["reason"] == "forward budget exhausted"
    assert not result["comparisons"]  # Without A_restored there is no completed comparison.
    assert {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()} == identities
    (evidence_dir / "rectified-mix-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def test_stdlib_only_inventory_validation_and_unsupported_run(evidence_dir):
    # -I -S omits site-packages (including torch) without uninstalling anything.
    for arguments in [("capabilities", "--format", "json"),
                      ("inventory", "--model", MODEL),
                      ("experiment", "validate", "--spec", SPEC)]:
        completed, result = cli(*arguments, no_site=True)
        assert completed.returncode == 0, (completed.stdout, completed.stderr)
        assert result["schema"].startswith("noetome.")
        if arguments[0] == "capabilities":
            assert result["available"] is False
            assert result["status"] == "unavailable"
        else:
            assert result["execution_performed"] is False
    output = evidence_dir / "without-torch"
    completed, result = cli("experiment", "run", "--spec", SPEC, "--output-dir", output, no_site=True)
    assert completed.returncode != 0
    assert result["status"] == "unsupported"
    assert result["consumed"]["forwards"] <= 1
    verify_artifacts(output, result)


@pytest.mark.parametrize("budget,value", [("max_forwards", 2), ("max_trace_bytes", 1)])
def test_actual_cli_budget_partial_is_retained(evidence_dir, budget, value):
    pytest.importorskip("torch")
    path = fixture_copy(evidence_dir)
    spec = json.loads(path.read_text())
    spec["budgets"][budget] = value
    path.write_text(json.dumps(spec))
    output = evidence_dir / "bounded"
    completed, result = cli("experiment", "run", "--spec", path, "--output-dir", output)
    assert completed.returncode != 0
    assert result["status"] == "partial"
    assert result["consumed"]["forwards"] <= spec["budgets"]["max_forwards"]
    verify_artifacts(output, result)


def test_actual_noop_is_not_claimed_as_intervention_effect(evidence_dir):
    pytest.importorskip("torch")
    path = fixture_copy(evidence_dir)
    spec = json.loads(path.read_text())
    spec["intervention"]["value"] = 1
    path.write_text(json.dumps(spec))
    output = evidence_dir / "noop"
    completed, result = cli("experiment", "run", "--spec", path, "--output-dir", output)
    assert completed.returncode == 0
    assert result["status"] == "completed"
    assert all(c["baseline_restored"] for c in result["comparisons"])
    assert not any(c["intervention_output_changed"] for c in result["comparisons"])
    verify_artifacts(output, result)


def test_fresh_target_install_wheel_import_origin_and_torch_free_metadata(evidence_dir):
    if WHEEL is None:
        pytest.skip("candidate wheel not explicitly selected by NOETOME_TEST_WHEEL")
    if not WHEEL.is_file():
        pytest.fail(f"requested wheel does not exist: {WHEEL}")
    target = evidence_dir / "installed-wheel"
    install = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
         "--no-compile", "--target", str(target), str(WHEEL)],
        cwd=evidence_dir, env=dict(os.environ, PYTHONPATH=""),
        capture_output=True, text=True, timeout=60, check=False,
    )
    (evidence_dir / "wheel-install.stdout.txt").write_text(install.stdout)
    (evidence_dir / "wheel-install.stderr.txt").write_text(install.stderr)
    assert install.returncode == 0, install.stderr
    probe_code = (
        "import contextlib, importlib.metadata, io, json, sys; "
        "sys.path.insert(0, sys.argv[1]); import noetome; from noetome.cli import main; "
        "out=io.StringIO(); "
        "exec(\"with contextlib.redirect_stdout(out):\\n code=main(['capabilities', '--format', 'json'])\"); "
        "print(json.dumps({'origin': noetome.__file__, 'version': "
        "importlib.metadata.version('aegis-lab'), 'entry_points': "
        "[e.value for e in importlib.metadata.distribution('aegis-lab').entry_points "
        "if e.group == 'console_scripts' and e.name == 'noetome'], "
        "'torch_imported': 'torch' in sys.modules, 'code': code, "
        "'capabilities': json.loads(out.getvalue())}))"
    )
    probe = subprocess.run(
        [sys.executable, "-I", "-c", probe_code, str(target)], cwd=evidence_dir,
        env=dict(os.environ, PYTHONPATH=""), capture_output=True, text=True,
        timeout=20, check=False,
    )
    (evidence_dir / "wheel-metadata-probe.stdout.json").write_text(probe.stdout)
    (evidence_dir / "wheel-metadata-probe.stderr.txt").write_text(probe.stderr)
    assert probe.returncode == 0, probe.stderr
    record = json.loads(probe.stdout)
    assert Path(record["origin"]).resolve().is_relative_to(target.resolve()), record
    assert record["version"] == "0.1.0"
    assert record["entry_points"] == ["noetome.cli:main"]
    assert record["torch_imported"] is False
    assert record["code"] == 0
    assert record["capabilities"]["gpu"] is False
    assert record["capabilities"]["scope"] == "local-tiny-mlp-fixture-only"


def test_invalid_cli_spec_does_not_admit_run(evidence_dir):
    path = fixture_copy(evidence_dir)
    spec = json.loads(path.read_text())
    spec["repetitions"] = True
    path.write_text(json.dumps(spec))
    output = evidence_dir / "invalid"
    completed, result = cli("experiment", "run", "--spec", path, "--output-dir", output, no_site=True)
    assert completed.returncode != 0
    assert result["schema"] == "noetome.error.v1"
    assert not output.exists()


def test_input_mutation_after_admission_fails_with_evidence(evidence_dir):
    from noetome.runtime.session import run_experiment

    path = fixture_copy(evidence_dir)
    checkpoint = evidence_dir / "absolute_sum.checkpoint.json"
    original_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    def changed_input():
        checkpoint.write_bytes(b"{}")
        return False

    output = evidence_dir / "changed-input"
    result = run_experiment(path, output, cancel_check=changed_input)
    assert result["status"] == "failed"
    assert result["identity"]["checkpoint"] == original_hash
    assert result["consumed"]["forwards"] == 0
    verify_artifacts(output, result)


def test_optional_dataset_cli_without_torch_or_producers(evidence_dir):
    # Reuse the consumer test's handwritten artifact fixture, never a producer.
    fixture_spec = importlib.util.spec_from_file_location("dataset_fixture", PACKAGE / "tests/test_datasets.py")
    module = importlib.util.module_from_spec(fixture_spec)
    fixture_spec.loader.exec_module(module)
    path, _ = module.fixture(evidence_dir)
    completed, result = cli("dataset", "validate", "--manifest", path, no_site=True)
    assert completed.returncode == 0, (completed.stdout, completed.stderr)
    assert result["schema"] == "noetome.dataset-validation.v1"
    assert result["status"] == "validated"
    assert result["rows"] == 3
    assert "references not authenticated" in result["qualification"]
    assert "label truth not established" in result["qualification"]
