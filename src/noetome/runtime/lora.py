"""Offline, dependency-free rank-one LoRA training and paired evaluation fixture."""
from __future__ import annotations

import hashlib
import os
import platform

from .execution import run_worker
from .session import _fresh_directory, _json, _open

_STEPS = 64
_LEARNING_RATE = 0.25
_MAX_OUTPUT_BYTES = 8192
_MAX_TIMEOUT_SECONDS = 5


def _fixture():
    # shortcut: fixed 2×2 synthetic regression only; arbitrary models need separate admission.
    return {
        "schema": "noetome.lora-fixture.v1",
        "base": ((1.0, 0.0), (0.0, 1.0)),
        "train": (((1.0, 0.0), (1.5, -0.25)), ((0.0, 1.0), (0.5, 0.75)),
                  ((1.0, 1.0), (2.0, 0.5)), ((0.5, 0.5), (1.0, 0.25))),
        "held_out": (((0.25, 0.75), (0.75, 0.5)), ((0.75, 0.25), (1.25, 0.0)),
                     ((0.5, 0.0), (0.75, -0.125))),
        "recipe": {"rank": 1, "scale": 1.0, "optimizer": "full-batch-gradient-descent",
                   "epochs": _STEPS, "learning_rate": _LEARNING_RATE,
                   "a_init": (0.125, 0.125), "b_init": (0.0, 0.0)},
        "comparator": {"metric": "mean-squared-error", "min_relative_reduction": 0.9,
                       "control": "exact-output-equality"},
    }


def _sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def _forward(base, x, a=None, b=None):
    out = tuple(sum(w * v for w, v in zip(row, x)) for row in base)
    if a is None:
        return out
    ax = sum(w * v for w, v in zip(a, x))
    return tuple(y + u * ax for y, u in zip(out, b))


def _train_and_evaluate(fixture):
    base, train, held_out = (fixture[key] for key in ("base", "train", "held_out"))
    recipe = fixture["recipe"]
    a, b = recipe["a_init"], recipe["b_init"]
    held_out_inputs = {x for x, _ in held_out}
    if held_out_inputs.intersection(x for x, _ in train):
        raise ValueError("fixture train and held-out inputs must be disjoint")
    base_sha = _sha256(_json(base))
    baseline = [_forward(base, x) for x, _ in held_out]
    for _ in range(recipe["epochs"]):
        ga, gb = [0.0, 0.0], [0.0, 0.0]
        for x, y in train:
            prediction = _forward(base, x, a, b)
            residual = tuple(value - target for value, target in zip(prediction, y))
            ax = sum(w * v for w, v in zip(a, x))
            br = sum(w * v for w, v in zip(b, residual))
            for i in range(2):
                ga[i] += br * x[i]
                gb[i] += residual[i] * ax
        # d/dprediction of MSE is 2 * residual / (batch size * output size).
        step = recipe["learning_rate"] / len(train)
        a = tuple(w - step * g for w, g in zip(a, ga))
        b = tuple(w - step * g for w, g in zip(b, gb))
    adapted = [_forward(base, x, a, b) for x, _ in held_out]
    restored = [_forward(base, x) for x, _ in held_out]
    sham = [_forward(base, x, a, recipe["b_init"]) for x, _ in held_out]
    base_after_sha = _sha256(_json(base))

    def mse(predictions):
        return sum((p - y) ** 2 for measured, (_, target) in zip(predictions, held_out)
                   for p, y in zip(measured, target)) / (2 * len(held_out))

    metrics = {"baseline": mse(baseline), "adapted": mse(adapted),
               "restored": mse(restored), "sham": mse(sham)}
    gates = {"base_unchanged": base_sha == base_after_sha,
             "restore_exact": baseline == restored, "sham_exact": baseline == sham,
             "planted_target": metrics["baseline"] > 0 and
             metrics["adapted"] / metrics["baseline"] <=
             1 - fixture["comparator"]["min_relative_reduction"]}
    return {
        "adapter": {"schema": "noetome.lora-fixture-adapter.v1", "base_sha256": base_sha,
                    "rank": recipe["rank"], "scale": recipe["scale"],
                    "a": (a,), "b": tuple((entry,) for entry in b)},
        "evaluation": {"mse": metrics, "gates": gates,
                       "outputs": {"baseline": baseline, "adapted": adapted,
                                   "restored": restored, "sham": sham}},
        "base_sha256_before": base_sha, "base_sha256_after": base_after_sha,
        "forwards": {"train": recipe["epochs"] * len(train), "held_out": 4 * len(held_out)},
    }


def _write_artifact(directory_fd, name, raw):
    with _open(directory_fd, name) as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return {"path": name, "bytes": len(raw), "sha256": _sha256(raw)}


def run_lora_fixture(output_dir, *, timeout_seconds=_MAX_TIMEOUT_SECONDS):
    """Train only on the built-in benign fixture, never on caller-supplied weights/data."""
    if (type(timeout_seconds) not in (float, int)
            or not 0 < timeout_seconds <= _MAX_TIMEOUT_SECONDS):
        raise ValueError(f"timeout_seconds: expected >0 and <={_MAX_TIMEOUT_SECONDS}")
    fixture = _fixture()
    raw = _json(fixture)
    if len(raw) >= _MAX_OUTPUT_BYTES:
        raise ValueError("fixture input receipt exhausts the output byte budget")
    output, fd = _fresh_directory(output_dir)
    try:
        artifacts = [_write_artifact(fd, "fixture.json", raw)]
        os.fsync(fd)
        worker = run_worker(_train_and_evaluate, fixture, timeout_seconds=timeout_seconds)
        completed = worker.status == "completed" and worker.cleanup_confirmed
        status = "completed" if completed else "failed" if worker.status == "completed" else worker.status
        result = {
            "schema": "noetome.lora-fixture-result.v1", "output_dir": str(output),
            "status": status, "fixture_outcome": "not-tested",
            "reason": None if completed else worker.error or "worker cleanup was not confirmed",
            "execution_boundary": {"cleanup_confirmed": worker.cleanup_confirmed,
                                   "memory_enforcement": worker.memory_enforcement},
            "backend": {"cpu_threads": 1, "device": "cpu", "implementation": "stdlib",
                        "python": platform.python_version()},
            "budgets": {"timeout_seconds": timeout_seconds, "max_output_bytes": _MAX_OUTPUT_BYTES,
                        "max_train_forwards": _STEPS * len(fixture["train"]),
                        "max_held_out_forwards": 4 * len(fixture["held_out"])},
            "artifacts": artifacts, "publication": {"state": "local-only", "qihse_published": False},
            "model_debt": ["Planted 2x2 regression only; no transformer, GPU, or external adapter format.",
                           "No hard memory admission or scientific replication; POSIX worker is not a sandbox."],
        }
        adapter_raw = None
        if completed:
            value = worker.value
            result.update({key: value[key] for key in ("evaluation", "base_sha256_before",
                                                       "base_sha256_after", "forwards")})
            if all(value["evaluation"]["gates"].values()):
                result["fixture_outcome"] = "planted-effect-observed"
                adapter_raw = _json(value["adapter"])
                artifacts.append({"path": "adapter.json", "bytes": len(adapter_raw),
                                  "sha256": _sha256(adapter_raw)})
            else:
                result["fixture_outcome"] = "fixture-gates-failed"
                result["status"] = "failed"
                result["reason"] = "held-out effect or exact restore/no-op control did not pass"
        terminal = _json(result)
        if sum(a["bytes"] for a in artifacts) + len(terminal) > _MAX_OUTPUT_BYTES:
            result["status"] = "partial"
            result["fixture_outcome"] = "not-tested"
            result["reason"] = "output byte budget exceeded; adapter and evaluation withheld"
            artifacts[1:] = []
            for key in ("evaluation", "base_sha256_before", "base_sha256_after", "forwards"):
                result.pop(key, None)
            adapter_raw = None
            terminal = _json(result)
        if len(raw) + len(terminal) + (len(adapter_raw) if adapter_raw else 0) > _MAX_OUTPUT_BYTES:
            raise ValueError("fixture terminal receipt exceeds output byte budget")
        if adapter_raw is not None:
            _write_artifact(fd, "adapter.json", adapter_raw)
        _write_artifact(fd, "result.pending", terminal)
        os.replace("result.pending", "result.json", src_dir_fd=fd, dst_dir_fd=fd)
        os.fsync(fd)
        return result
    finally:
        os.close(fd)
