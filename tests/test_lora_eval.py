"""Unit checks for tiny CPU held-out quality and exact paired controls."""
import math

import pytest

from noetome.runtime.lora_eval import evaluate_pair


def _evaluate(rows, **overrides):
    kwargs = dict(baseline=lambda x: (0,), candidate=lambda x: x, sham=lambda x: (0,),
                  restore=lambda x: (0,), min_relative_reduction=0.5)
    return evaluate_pair(rows, **(kwargs | overrides))


def test_mse_is_paired_over_all_rows_and_output_coordinates():
    rows = [([1], [1, 2]), ([3], [3, 4])]
    calls = []

    def arm(name, prediction):
        def forward(x):
            calls.append((name, x))
            return prediction(x[0])
        return forward

    baseline = lambda x: (x + 1, x + 3)
    result = _evaluate(
        rows, baseline=arm("baseline", baseline), candidate=arm("candidate", lambda x: (x, x)),
        sham=arm("sham", baseline), restore=arm("restored", baseline),
        min_relative_reduction=0.6,
    )
    assert calls == [(name, (x,)) for name in ("baseline", "candidate", "sham", "restored")
                     for x in (1.0, 3.0)]
    assert result["forwards"] == 8 and result["rows"] == 2
    assert result["mse"] == {"baseline": 2.5, "candidate": 0.5, "sham": 2.5, "restored": 2.5}
    assert result["relative_reduction"] == pytest.approx(0.8)
    assert result["quality_passed"] is True
    assert rows == [([1], [1, 2]), ([3], [3, 4])]


def test_equal_mse_cannot_substitute_for_exact_sham_and_restoration():
    rows = [((1,), (1,)), ((2,), (2,))]
    result = _evaluate(rows, sham=lambda x: (2 * x[0],), restore=lambda x: (2 * x[0],))
    assert result["mse"] == {"baseline": 2.5, "candidate": 0.0, "sham": 2.5, "restored": 2.5}
    assert result["gates"] == {"sham_exact": False, "restore_exact": False,
                               "relative_reduction_met": True}
    assert result["quality_passed"] is False


def test_zero_baseline_and_insufficient_or_negative_reduction_do_not_pass():
    zero = _evaluate([((0,), (0,))])
    assert zero["relative_reduction"] is None and zero["quality_passed"] is False
    rows = [((1,), (1,))]
    insufficient = _evaluate(rows, candidate=lambda x: (0.25,))
    assert insufficient["relative_reduction"] == 0.4375
    assert insufficient["quality_passed"] is False
    worse = _evaluate(rows, candidate=lambda x: (3,))
    assert worse["relative_reduction"] == -3.0
    assert worse["quality_passed"] is False
    boundary = _evaluate(rows, min_relative_reduction=1)
    assert boundary["relative_reduction"] == 1 and boundary["quality_passed"] is True


@pytest.mark.parametrize("residual", [1e-10, 1e-200])
def test_complete_reduction_rejects_rounded_away_residual(residual):
    result = _evaluate([((0,), (0,))], baseline=lambda _: (1,), sham=lambda _: (1,),
                       restore=lambda _: (1,), candidate=lambda _: (residual,),
                       min_relative_reduction=1)
    assert result["relative_reduction"] == 1.0
    assert result["gates"]["relative_reduction_met"] is False
    assert result["quality_passed"] is False


@pytest.mark.parametrize("rows", [[], [((1,), (1,))] * 257, [((1,), ())],
                                   [((1,), (1,)), ((1, 2), (2,))],
                                   [((1,), (1,)), ((2,), (1, 2))],
                                   [((1,), (1,)), ((2,), (math.nan,))],
                                   [((True,), (0,))], [((10 ** 1000,), (0,))]])
def test_rejects_malformed_held_out_before_forward(rows):
    with pytest.raises(ValueError, match="held_out"):
        _evaluate(rows, baseline=lambda _: pytest.fail("forward on invalid rows"))


@pytest.mark.parametrize("result", [(1, 2), (), (math.inf,), (True,), ("1",)])
def test_rejects_invalid_arm_output(result):
    with pytest.raises(ValueError, match=r"candidate\[0\]"):
        _evaluate([((1,), (1,))], candidate=lambda x: result)


def test_nonfinite_mse_is_rejected_without_quality_receipt():
    with pytest.raises(ValueError, match="MSE overflowed"):
        _evaluate([((1,), (1,))], candidate=lambda _: (1e200,))


@pytest.mark.parametrize("threshold", [True, 0, -0.1, 1.01, math.nan, math.inf])
def test_rejects_invalid_comparator_threshold(threshold):
    with pytest.raises(ValueError, match="min_relative_reduction"):
        _evaluate([((1,), (1,))], min_relative_reduction=threshold)
