"""Paired held-out regression metrics for tiny synthetic CPU experiments."""
from __future__ import annotations

import math


# shortcut: tiny dense numeric splits only; larger splits need separate admission.
_MAX_ROWS = 256
_MAX_DIM = 64


def _vector(value, name, width=None):
    if (type(value) not in (tuple, list) or not 1 <= len(value) <= _MAX_DIM
            or (width is not None and len(value) != width)):
        raise ValueError(f"{name}: invalid vector shape")
    try:
        if all(type(item) in (int, float) and math.isfinite(item) for item in value):
            return tuple(float(item) for item in value)
    except OverflowError:
        pass
    raise ValueError(f"{name}: expected finite numeric values")


def _mse(outputs, targets):
    try:
        loss = math.fsum((p - y) ** 2 for prediction, target in zip(outputs, targets)
                         for p, y in zip(prediction, target)) / (len(targets) * len(targets[0]))
    except OverflowError as exc:
        raise ValueError("held-out MSE overflowed") from exc
    if not math.isfinite(loss):
        raise ValueError("held-out MSE overflowed")
    return loss


def evaluate_pair(held_out, *, baseline, candidate, sham, restore, min_relative_reduction):
    """Evaluate the same ordered (x, target) rows in four fresh forward passes.

    The caller binds train/test provenance, supplies the forward budget and controls
    experiment state. A failed control or zero baseline cannot pass quality.
    """
    threshold = min_relative_reduction
    if type(threshold) not in (int, float) or not 0 < threshold <= 1:
        raise ValueError("min_relative_reduction: expected a number in (0, 1]")
    if type(held_out) not in (tuple, list) or not 1 <= len(held_out) <= _MAX_ROWS:
        raise ValueError("held_out: invalid row count")
    inputs, targets = [], []
    for index, row in enumerate(held_out):
        if type(row) not in (tuple, list) or len(row) != 2:
            raise ValueError(f"held_out[{index}]: expected (input, target)")
        x, y = row
        inputs.append(_vector(x, f"held_out[{index}].input", len(inputs[0]) if inputs else None))
        targets.append(_vector(y, f"held_out[{index}].target", len(targets[0]) if targets else None))
    outputs = {
        arm: [_vector(forward(x), f"{arm}[{index}]", len(targets[index]))
              for index, x in enumerate(inputs)]
        for arm, forward in (("baseline", baseline), ("candidate", candidate),
                             ("sham", sham), ("restored", restore))
    }
    scores = {arm: _mse(predictions, targets) for arm, predictions in outputs.items()}
    before, after = scores["baseline"], scores["candidate"]
    relative = (before - after) / before if before > 0 else None
    if relative is not None and not math.isfinite(relative):
        relative = None
    # A rounded reduction of 1.0 is not evidence that residuals vanished.
    reduction_met = (before > 0 and outputs["candidate"] == targets if threshold == 1
                     else relative is not None and relative >= threshold)
    gates = {"sham_exact": outputs["baseline"] == outputs["sham"],
             "restore_exact": outputs["baseline"] == outputs["restored"],
             "relative_reduction_met": reduction_met}
    return {
        "metric": "mean-squared-error", "rows": len(inputs), "mse": scores,
        "outputs": outputs, "forwards": len(inputs) * len(outputs),
        "relative_reduction": relative, "min_relative_reduction": threshold,
        "gates": gates, "quality_passed": all(gates.values()),
    }
