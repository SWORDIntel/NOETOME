"""Paired functional comparison for compatible local tiny-MLP checkpoints."""
from __future__ import annotations

import hashlib
import math
import os
import time
import uuid
from pathlib import Path

from ..adapters.torch_backend import BackendUnavailable
from ..contracts import (
    BACKEND,
    ValidationError,
    _bound_bytes,
    _decode,
    _fields,
    _integer,
    _number,
    load_model_bundle,
    read_bytes,
    resolve_artifact,
)
from .execution import run_worker
from .session import _fresh_directory, _json, _open, _read_run_file, _recover_jsonl

MAX_DIFF_INPUTS = 128
MAX_DIFF_FORWARDS = 256


def _text(value, where):
    if type(value) is not str or not value or len(value) > 128 or "\x00" in value:
        raise ValidationError(f"{where}: expected nonempty string <=128 characters")
    return value


def _load_spec(path):
    raw = read_bytes(path)
    spec = _decode(raw)
    _fields(spec, {"schema", "baseline", "candidate", "inputs", "comparator", "budgets", "provenance"}, "diff")
    if spec["schema"] != "noetome.diff.v1":
        raise ValidationError("unsupported diff schema")
    for key in ("baseline", "candidate"):
        _fields(spec[key], {"path", "sha256"}, f"{key} model binding")
        if type(spec[key]["sha256"]) is not str or len(spec[key]["sha256"]) != 64:
            raise ValidationError(f"{key} model sha256: expected 64 lowercase hexadecimal characters")
        if any(c not in "0123456789abcdef" for c in spec[key]["sha256"]):
            raise ValidationError(f"{key} model sha256: expected 64 lowercase hexadecimal characters")
    _fields(spec["inputs"], {"path", "sha256"}, "inputs binding")
    comparator = spec["comparator"]
    _fields(comparator, {"schema", "tolerance"}, "comparator")
    if comparator["schema"] != "noetome.comparator.absolute_max.v1":
        raise ValidationError("unsupported comparator")
    tolerance = _number(comparator["tolerance"], "comparator.tolerance")
    if tolerance < 0:
        raise ValidationError("comparator.tolerance: expected nonnegative finite number")
    budgets = spec["budgets"]
    _fields(budgets, {"max_forwards", "timeout_seconds", "max_trace_bytes"}, "budgets")
    _integer(budgets["max_forwards"], 2, MAX_DIFF_FORWARDS, "max_forwards")
    timeout = _number(budgets["timeout_seconds"], "timeout_seconds")
    if not 0 < timeout <= 300:
        raise ValidationError("timeout_seconds: expected >0 and <=300")
    _integer(budgets["max_trace_bytes"], 1, 1_048_576, "max_trace_bytes")
    provenance = spec["provenance"]
    _fields(provenance, {"case_id", "baseline_label", "candidate_label"}, "provenance")
    for key, value in provenance.items():
        _text(value, f"provenance.{key}")
    return spec, raw


def _load_inputs(path, binding, input_size):
    _, raw = _bound_bytes(path, binding)
    payload = _decode(raw)
    _fields(payload, {"schema", "inputs"}, "diff inputs")
    if payload["schema"] != "noetome.diff-inputs.v1":
        raise ValidationError("unsupported diff inputs schema")
    inputs = payload["inputs"]
    if type(inputs) is not list or not 1 <= len(inputs) <= MAX_DIFF_INPUTS:
        raise ValidationError(f"inputs: expected 1..{MAX_DIFF_INPUTS} fixed vectors")
    for row in inputs:
        if type(row) is not list or len(row) != input_size:
            raise ValidationError("input vector: declared shape mismatch")
        for value in row:
            _number(value, "input")
    return inputs, raw


def _paired_forward(baseline_path, candidate_path, inputs,
                    baseline_sha256, candidate_sha256, record_attempt):
    """Run a paired observation in the isolated common worker boundary."""
    from ..adapters.torch_backend import run_forward
    record_attempt()
    baseline = run_forward(baseline_path, inputs,
                           expected_model_sha256=baseline_sha256)["output"]
    record_attempt()
    candidate = run_forward(candidate_path, inputs,
                            expected_model_sha256=candidate_sha256)["output"]
    return {"baseline": baseline, "candidate": candidate}


def _compare_outputs(baseline, candidate, tolerance, output_size):
    if (type(baseline) is not list or type(candidate) is not list
            or len(baseline) != output_size or len(candidate) != output_size):
        raise ValidationError("backend output vectors do not match declared output size")
    deltas = []
    for left, right in zip(baseline, candidate):
        if (type(left) not in (int, float) or type(right) not in (int, float)
                or not math.isfinite(left) or not math.isfinite(right)):
            raise ValidationError("backend returned nonfinite output")
        delta = abs(left - right)
        if not math.isfinite(delta):
            raise ValidationError("output delta is nonfinite")
        deltas.append(delta)
    maximum = max(deltas)
    return {"max_abs_delta": maximum, "within_tolerance": maximum <= tolerance}


def _load_job(spec_path):
    """Validate the full input closure without importing torch."""
    spec_path = Path(spec_path).resolve(strict=True)
    spec, spec_raw = _load_spec(spec_path)
    model_paths = {}
    models = {}
    weights = {}
    for side in ("baseline", "candidate"):
        binding = spec[side]
        model_paths[side] = resolve_artifact(spec_path, binding["path"])
        models[side], weights[side] = load_model_bundle(
            model_paths[side], expected_model_sha256=binding["sha256"])
    left, right = models["baseline"], models["candidate"]
    if left["backend"] != right["backend"] or left["backend"] != BACKEND:
        raise ValidationError("incompatible model identity/backend")
    if left["geometry"] != right["geometry"]:
        raise ValidationError("incompatible model dimensions")
    inputs, inputs_raw = _load_inputs(spec_path, spec["inputs"], left["geometry"]["input_size"])
    pair_count = len(inputs)
    if spec["budgets"]["max_forwards"] < pair_count * 2:
        raise ValidationError("max_forwards is smaller than the paired input set")
    return spec, spec_raw, model_paths, models, weights, inputs, inputs_raw


def validate_diff(spec_path):
    spec, raw, _, _, _, inputs, _ = _load_job(spec_path)
    return {"schema": "noetome.diff-validation.v1", "valid": True,
            "spec_sha256": hashlib.sha256(raw).hexdigest(), "input_count": len(inputs),
            "comparator": spec["comparator"], "execution_performed": False}


def _run_diff_local(spec_path, output, directory_fd, expected_spec_sha256):
    spec, spec_raw, model_paths, models, weights, inputs, inputs_raw = _load_job(spec_path)
    spec_hash = hashlib.sha256(spec_raw).hexdigest()
    if spec_hash != expected_spec_sha256:
        raise ValidationError("diff spec changed before worker admission")
    left = models["baseline"]
    pair_count = len(inputs)
    inputs_hash = hashlib.sha256(inputs_raw).hexdigest()
    checkpoint_hashes = {side: models[side]["checkpoint"]["sha256"]
                         for side in ("baseline", "candidate")}
    started = time.monotonic()
    budgets = dict(spec["budgets"])
    result = {
        "schema": "noetome.diff-result.v1", "run_id": str(uuid.uuid4()),
        "status": "running", "scientific_outcome": "not-tested",
        "publication": {"state": "local-only", "qihse_published": False},
        "identity": {"algorithm": "sha256", "spec": spec_hash,
                     "inputs": inputs_hash,
                     "models": {side: spec[side]["sha256"] for side in ("baseline", "candidate")},
                     "checkpoints": checkpoint_hashes},
        "provenance": dict(spec["provenance"]), "comparator": dict(spec["comparator"]),
        "geometry": dict(left["geometry"]), "output_dir": str(output),
        "budgets": budgets,
        "consumed": {"forward_attempts": 0, "pairs_completed": 0,
                     "trace_bytes": 0, "elapsed_seconds": 0.0},
        "behavior": {"verdict": "not-tested", "comparisons": []},
        "representation": {
            "baseline_checkpoint_sha256": checkpoint_hashes["baseline"],
            "candidate_checkpoint_sha256": checkpoint_hashes["candidate"],
            "checkpoint_bytes_equal": checkpoint_hashes["baseline"] == checkpoint_hashes["candidate"],
            "parameters_equal": weights["baseline"] == weights["candidate"],
            "geometry_equal": True,
        },
        "artifacts": [],
        "model_debt": ["Functional equality is established only on this fixed hashed input set.",
                       "This comparator does not align hidden units or infer causal mechanisms.",
                       "No QIHSE publication, GPU, or general-model qualification."],
    }
    consumed = result["consumed"]

    def record_attempt():
        consumed["forward_attempts"] += 1

    trace_digest = hashlib.sha256()
    trace_size = 0
    deadline = started + budgets["timeout_seconds"]
    try:
        with _open(directory_fd, "diff.jsonl") as trace:
            try:
                for index, vector in enumerate(inputs):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        result.update(status="partial", reason="monotonic deadline exhausted")
                        break
                    if consumed["forward_attempts"] + 2 > budgets["max_forwards"]:
                        result.update(status="partial", reason="forward budget exhausted")
                        break
                    observations = _paired_forward(
                        model_paths["baseline"], model_paths["candidate"], vector,
                        spec["baseline"]["sha256"], spec["candidate"]["sha256"], record_attempt)
                    if (type(observations) is not dict or
                            set(observations) != {"baseline", "candidate"}):
                        raise ValidationError("worker returned invalid paired observation")
                    comparison = _compare_outputs(observations["baseline"], observations["candidate"],
                                                  spec["comparator"]["tolerance"],
                                                  left["geometry"]["output_size"])
                    record = {"schema": "noetome.diff-trace.v1", "input_index": index,
                              "baseline_output": observations["baseline"],
                              "candidate_output": observations["candidate"], **comparison}
                    data = _json(record)
                    if len(data) > budgets["max_trace_bytes"] - trace_size:
                        result.update(status="partial", reason="trace byte budget exhausted")
                        break
                    trace.write(data)
                    trace.flush()
                    os.fsync(trace.fileno())
                    trace_digest.update(data)
                    trace_size += len(data)
                    consumed["trace_bytes"] = trace_size
                    consumed["pairs_completed"] += 1
                    result["behavior"]["comparisons"].append(
                        {"input_index": index, **comparison})
                else:
                    result["status"] = "completed"
                if result["status"] == "running":
                    result["status"] = "completed"
            except BackendUnavailable as exc:
                result.update(status="unsupported", reason=str(exc)[:512])
            except Exception as exc:  # noqa: BLE001 — retain admitted failures as explicit local evidence.
                result.update(status="failed", reason=f"{type(exc).__name__}: {exc}"[:512])
        comparisons = result["behavior"]["comparisons"]
        if result["status"] == "completed" and len(comparisons) == pair_count:
            result["behavior"]["verdict"] = (
                "equivalent-on-fixed-inputs" if all(c["within_tolerance"] for c in comparisons)
                else "behavior-changed")
        elif comparisons:
            result["behavior"]["verdict"] = "incomplete"
        result["consumed"]["elapsed_seconds"] = max(0.0, time.monotonic() - started)
        result["artifacts"] = [{"path": "diff.jsonl", "sha256": trace_digest.hexdigest(),
                                "bytes": trace_size}]
        with _open(directory_fd, "result.pending") as stream:
            stream.write(_json(result))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace("result.pending", "result.json", src_dir_fd=directory_fd,
                   dst_dir_fd=directory_fd)
        os.fsync(directory_fd)
        return result
    finally:
        os.close(directory_fd)


def run_behavioral_diff(spec_path, output_dir, *, cancel_check=None, expected_spec_sha256=None):
    """Supervise one whole diff; optionally bind admission to a pre-recorded spec pin."""
    spec_path = Path(spec_path).resolve(strict=True)
    spec, raw, _, _, _, _, _ = _load_job(spec_path)
    digest = hashlib.sha256(raw).hexdigest()
    if expected_spec_sha256 is not None and digest != expected_spec_sha256:
        raise ValidationError("DIFF spec SHA-256 mismatch")
    output, fd = _fresh_directory(output_dir)
    started = time.monotonic()
    try:
        worker = run_worker(_run_diff_local, spec_path, output, fd, digest,
                            timeout_seconds=spec["budgets"]["timeout_seconds"],
                            cancel_check=cancel_check)
        if worker.status == "completed" and worker.cleanup_confirmed:
            return worker.value
        _, torn = _recover_jsonl(fd, "diff.jsonl")
        artifacts = []
        for name in ("diff.jsonl", torn):
            if name is not None:
                trace = _read_run_file(fd, name)
                if trace is not None:
                    artifacts.append({"path": name, "bytes": len(trace),
                                      "sha256": hashlib.sha256(trace).hexdigest()})
        result = {"schema": "noetome.diff-result.v1", "run_id": str(uuid.uuid4()),
                  "status": "failed" if worker.status == "completed" else worker.status,
                  "scientific_outcome": "not-tested", "reason": worker.error,
                  "identity": {"algorithm": "sha256", "spec": digest,
                               "inputs": spec["inputs"]["sha256"],
                               "models": {side: spec[side]["sha256"] for side in ("baseline", "candidate")}},
                  "publication": {"state": "local-only", "qihse_published": False},
                  "output_dir": str(output), "budgets": spec["budgets"],
                  "consumed": {"forward_attempts": None,
                               "trace_bytes": next((a["bytes"] for a in artifacts if a["path"] == "diff.jsonl"), 0),
                               "elapsed_seconds": max(0, time.monotonic() - started)},
                  "behavior": {"verdict": "incomplete", "comparisons": []},
                  "artifacts": artifacts,
                  "model_debt": ["Interrupted child counters are unknown; retained trace is only a prefix.",
                                 "Incomplete comparisons establish neither equivalence nor a mechanism."]}
        with _open(fd, "result.supervisor.pending") as stream:
            stream.write(_json(result))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace("result.supervisor.pending", "result.json", src_dir_fd=fd, dst_dir_fd=fd)
        os.fsync(fd)
        return result
    finally:
        os.close(fd)
