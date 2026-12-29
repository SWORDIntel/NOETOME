"""Single-threaded offline fixture test: controls, provenance, and failure paths."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from noetome.runtime.lora import run_lora_fixture


_ROOT = Path(__file__).resolve().parents[1]


def _artifact(path, receipt):
    data = (path / receipt["path"]).read_bytes()
    assert len(data) == receipt["bytes"]
    assert hashlib.sha256(data).hexdigest() == receipt["sha256"]
    return json.loads(data)


def test_three_fresh_cli_replays_match(tmp_path):
    previous = None
    for i in range(3):
        path = tmp_path / f"run-{i}"
        reply = subprocess.run(
            [sys.executable, "-B", str(_ROOT / "bin/noetome.py"), "lora", "fixture",
             "--output-dir", str(path)], check=True, capture_output=True, text=True, timeout=10,
        )
        result = json.loads(reply.stdout)
        assert json.loads((path / "result.json").read_bytes()) == result
        assert result["status"] == "completed"
        assert result["fixture_outcome"] == "planted-effect-observed"
        assert result["base_sha256_before"] == result["base_sha256_after"]
        assert result["forwards"] == {"held_out": 12, "train": 256}
        assert result["backend"]["cpu_threads"] == 1
        assert result["publication"]["state"] == "local-only"
        fixture, adapter = [_artifact(path, item) for item in result["artifacts"]]
        assert {tuple(x) for x, _ in fixture["train"]}.isdisjoint(
            tuple(x) for x, _ in fixture["held_out"])
        assert set(adapter) == {"schema", "base_sha256", "rank", "scale", "a", "b"}
        assert adapter["rank"] == 1 and adapter["base_sha256"] == result["base_sha256_before"]
        base_raw = (json.dumps(fixture["base"], separators=(",", ":")) + "\n").encode()
        assert hashlib.sha256(base_raw).hexdigest() == adapter["base_sha256"]
        outputs = result["evaluation"]["outputs"]
        assert outputs["baseline"] == outputs["sham"] == outputs["restored"]
        assert outputs["baseline"] != outputs["adapted"]
        for (x, _), baseline, adapted in zip(fixture["held_out"], outputs["baseline"], outputs["adapted"]):
            ax = sum(w * v for w, v in zip(adapter["a"][0], x))
            assert adapted == [p + b[0] * ax * adapter["scale"] for p, b in zip(baseline, adapter["b"])]
        scores = result["evaluation"]["mse"]
        assert scores["adapted"] < scores["baseline"] / 10
        assert scores["restored"] == scores["sham"] == scores["baseline"]
        assert sum(p.stat().st_size for p in path.iterdir()) <= result["budgets"]["max_output_bytes"]
        comparison = (result["artifacts"], result["evaluation"])
        if previous is not None:
            assert previous == comparison
        previous = comparison


def test_deadline_retains_input_but_no_adapter(tmp_path):
    path = tmp_path / "timeout"
    result = run_lora_fixture(path, timeout_seconds=1e-12)
    assert result["status"] == "partial"
    assert result["fixture_outcome"] == "not-tested"
    assert "evaluation" not in result
    assert {p.name for p in path.iterdir()} == {"fixture.json", "result.json"}
    assert _artifact(path, result["artifacts"][0])["schema"] == "noetome.lora-fixture.v1"


def test_invalid_budgets_and_preexisting_output_are_refused(tmp_path):
    path = tmp_path / "never-created"
    for bound in (False, 0, 6, 10 ** 1000, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="timeout_seconds"):
            run_lora_fixture(path, timeout_seconds=bound)
        assert not path.exists()
    with pytest.raises(FileExistsError):
        run_lora_fixture(tmp_path)
    assert not list(tmp_path.iterdir())
