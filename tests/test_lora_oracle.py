"""Independent numerical oracle for the built-in CPU adapter fixture."""
import hashlib
import json
import math

import pytest

from noetome.runtime.lora import run_lora_fixture


def _predict(base, x, a, b, scale):
    # Merge the outer product first; the fitter instead adds an activation delta.
    return [math.fsum((weight + scale * gain * factor) * entry
                      for weight, factor, entry in zip(row, a, x))
            for row, gain in zip(base, b)]


def _mse(predictions, rows):
    residuals = [(actual - expected) ** 2
                 for output, (_, target) in zip(predictions, rows, strict=True)
                 for actual, expected in zip(output, target, strict=True)]
    return math.fsum(residuals) / len(residuals)


def _numerical_fit(base, train, recipe):
    input_dim = len(recipe["a_init"])
    factors = recipe["a_init"] + recipe["b_init"]

    def loss(params):
        predictions = [_predict(base, x, params[:input_dim], params[input_dim:], recipe["scale"])
                       for x, _ in train]
        return _mse(predictions, train)

    for _ in range(recipe["epochs"]):
        derivatives = []
        for i in range(len(factors)):
            left, right = factors.copy(), factors.copy()
            left[i] -= 1e-5
            right[i] += 1e-5
            derivatives.append((loss(right) - loss(left)) / 2e-5)
        factors = [p - recipe["learning_rate"] * d for p, d in zip(factors, derivatives)]
    return factors[:input_dim], factors[input_dim:]


def test_persisted_fixture_fit_and_held_out_controls_match_independent_oracle(tmp_path):
    out = tmp_path / "fit"
    result = run_lora_fixture(out)
    assert result["status"] == "completed"
    artifacts = {}
    for receipt in result["artifacts"]:
        name = receipt["path"]
        raw = (out / name).read_bytes()
        assert len(raw) == receipt["bytes"]
        assert hashlib.sha256(raw).hexdigest() == receipt["sha256"]
        artifacts[name] = json.loads(raw)
    fixture, adapter = artifacts["fixture.json"], artifacts["adapter.json"]
    base, train, held_out, recipe = (fixture[k] for k in ("base", "train", "held_out", "recipe"))
    assert {tuple(x) for x, _ in train}.isdisjoint(tuple(x) for x, _ in held_out)

    a, b = _numerical_fit(base, train, recipe)
    assert adapter["a"][0] == pytest.approx(a, rel=0, abs=1e-8)
    assert [row[0] for row in adapter["b"]] == pytest.approx(b, rel=0, abs=1e-8)

    evaluation = result["evaluation"]
    outputs, scores = evaluation["outputs"], evaluation["mse"]
    assert outputs["baseline"] == outputs["sham"] == outputs["restored"]
    for actual, (x, _) in zip(outputs["baseline"], held_out, strict=True):
        assert actual == _predict(base, x, a, [0.0] * len(b), recipe["scale"])
    for actual, (x, _) in zip(outputs["adapted"], held_out, strict=True):
        assert actual == pytest.approx(_predict(base, x, a, b, recipe["scale"]), rel=0, abs=1e-8)
    for arm in ("baseline", "adapted", "sham", "restored"):
        assert scores[arm] == pytest.approx(_mse(outputs[arm], held_out), rel=1e-12, abs=1e-15)
    assert scores["baseline"] > 0
    assert scores["adapted"] <= scores["baseline"] * (
        1 - fixture["comparator"]["min_relative_reduction"])
