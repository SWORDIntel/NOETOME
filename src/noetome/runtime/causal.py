"""Finite, local-only hidden-unit interventions on the tiny CPU MLP fixture."""
from __future__ import annotations

import copy
import hashlib
import math
import os
import re
import time
import uuid
from pathlib import Path

from ..adapters.torch_backend import BackendUnavailable
from ..contracts import (
    ValidationError,
    _bound_bytes,
    _decode,
    _fields,
    _integer,
    _model_bundle,
    _number,
    read_bytes,
    resolve_artifact,
    validate_inputs,
    validate_intervention,
)
from .session import (
    _fresh_directory,
    _hash,
    _json,
    _open,
    _read_run_file,
    _recover_jsonl,
)

_PHASES = ("A", "sham", "B", "irrelevant", "A_restored")


def load_causal(path, *, expected_spec_sha256=None):
    """Validate the complete preregistered fixture, including bound model bytes."""
    raw = read_bytes(path)
    if expected_spec_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_spec_sha256:
        raise ValidationError("causal spec SHA-256 mismatch")
    spec = _decode(raw)
    _fields(spec, {"schema", "model", "selection_inputs", "heldout_inputs",
                   "hypotheses", "metric", "budgets"}, "causal spec")
    if spec["schema"] != "noetome.causal.v1":
        raise ValidationError("unsupported causal schema")
    model_path, model_raw = _bound_bytes(path, spec["model"])
    model, _ = _model_bundle(model_path, model_raw)
    geometry = model["geometry"]
    seen_inputs = set()
    for split in ("selection_inputs", "heldout_inputs"):
        inputs = spec[split]
        if type(inputs) is not list or not 1 <= len(inputs) <= 8:
            raise ValidationError(f"{split}: expected 1..8 fixed input vectors")
        for vector in inputs:
            validate_inputs(vector, geometry["input_size"])
            identity = tuple(float(value) for value in vector)
            if identity in seen_inputs:
                raise ValidationError("selection and held-out input vectors must be distinct")
            seen_inputs.add(identity)
    hypotheses = spec["hypotheses"]
    if type(hypotheses) is not list or not 1 <= len(hypotheses) <= 8:
        raise ValidationError("hypotheses: expected 1..8 candidates")
    seen_ids = set()
    for hypothesis in hypotheses:
        _fields(hypothesis, {"id", "intervention", "irrelevant"}, "hypothesis")
        name = hypothesis["id"]
        if type(name) is not str or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) is None or name in seen_ids:
            raise ValidationError("hypothesis.id: expected distinct bounded identifier")
        seen_ids.add(name)
        for kind in ("intervention", "irrelevant"):
            validate_intervention(hypothesis[kind], geometry["hidden_size"])
        if hypothesis["intervention"]["index"] == hypothesis["irrelevant"]["index"]:
            raise ValidationError("irrelevant control must target another hidden unit")
        if hypothesis["intervention"]["value"] == 1 or hypothesis["irrelevant"]["value"] == 1:
            raise ValidationError("candidate and irrelevant interventions must not be no-ops")
        if hypothesis["intervention"]["value"] != hypothesis["irrelevant"]["value"]:
            raise ValidationError("irrelevant control must match the candidate scale factor")
    metric = spec["metric"]
    _fields(metric, {"kind", "output_index", "minimum_effect", "maximum_control_delta"}, "metric")
    if metric["kind"] != "absolute-output-delta":
        raise ValidationError("unsupported causal metric")
    _integer(metric["output_index"], 0, geometry["output_size"] - 1, "metric.output_index")
    for key in ("minimum_effect", "maximum_control_delta"):
        _number(metric[key], f"metric.{key}")
    if not 0 < metric["minimum_effect"] <= 1_000_000 or not 0 <= metric["maximum_control_delta"] < metric["minimum_effect"]:
        raise ValidationError("metric thresholds must be positive and distinguish effects from controls")
    budgets = spec["budgets"]
    _fields(budgets, {"max_forwards", "max_trace_bytes", "timeout_seconds"}, "budgets")
    _integer(budgets["max_forwards"], 1, 256, "max_forwards")
    _integer(budgets["max_trace_bytes"], 1, 1_048_576, "max_trace_bytes")
    _number(budgets["timeout_seconds"], "timeout_seconds")
    if not 0 < budgets["timeout_seconds"] <= 300:
        raise ValidationError("timeout_seconds: expected >0 and <=300")
    return spec


def compare_causal(spec, rows):
    """Evaluate frozen selection first; never use held-out rows to choose a candidate."""
    metric = spec["metric"]
    ix = metric["output_index"]
    assessments = []
    for hypothesis in spec["hypotheses"]:
        splits = {}
        for split in ("selection", "heldout"):
            records = [row for row in rows if row["hypothesis"] == hypothesis["id"] and row["split"] == split]
            checks = []
            for row in records:
                observations = row["observations"]
                a, sham, b, irrelevant, restored = (observations[phase] for phase in _PHASES)
                delta = abs(b["output"][ix] - a["output"][ix])
                control_delta = abs(irrelevant["output"][ix] - a["output"][ix])
                if not math.isfinite(delta) or not math.isfinite(control_delta):
                    raise ValidationError("causal output delta is nonfinite")
                controls_ok = (a == sham == restored and
                               irrelevant["hidden"] != a["hidden"] and
                               control_delta <= metric["maximum_control_delta"] and
                               (delta < metric["minimum_effect"] or b["hidden"] != a["hidden"]))
                checks.append({"input_index": row["input_index"], "effect": delta,
                               "irrelevant_effect": control_delta,
                               "irrelevant_engaged": irrelevant["hidden"] != a["hidden"],
                               "controls_passed": controls_ok,
                               "effect_passed": delta >= metric["minimum_effect"]})
            splits[split] = {
                "checks": checks,
                "state": ("inconclusive" if not checks or any(not c["controls_passed"] for c in checks)
                          else "supported-on-inputs" if all(c["effect_passed"] for c in checks)
                          else "rejected-on-inputs"),
            }
        assessments.append({"id": hypothesis["id"], "selection": splits["selection"],
                            "heldout": splits["heldout"]})
    selected = [item["id"] for item in assessments if item["selection"]["state"] == "supported-on-inputs"]
    selection_controls_failed = any(item["selection"]["state"] == "inconclusive" for item in assessments)
    if selection_controls_failed or len(selected) != 1:
        outcome = "inconclusive" if selection_controls_failed or len(selected) > 1 else "rejected"
        selected_id = None
    else:
        selected_id = selected[0]
        heldout = next(item["heldout"] for item in assessments if item["id"] == selected_id)
        other_heldout = [item["heldout"]["state"] for item in assessments
                         if item["id"] != selected_id]
        outcome = ("inconclusive" if heldout["state"] == "inconclusive" or
                   any(state != "rejected-on-inputs" for state in other_heldout)
                   else "supported-on-heldout" if heldout["state"] == "supported-on-inputs"
                   else "rejected-on-heldout")
    return {"scientific_outcome": outcome, "selected_hypothesis": selected_id,
            "hypotheses": assessments,
            "scope": "finite declared tiny-MLP inputs only; not a general mechanism claim"}


def _run_job(spec_path, output_dir, expected_spec_sha256, directory_fd):
    """Child job: all control forwards share one budget and one execution boundary."""
    from ..adapters.torch_backend import run_forward

    spec = load_causal(spec_path, expected_spec_sha256=expected_spec_sha256)
    model_path, model_raw = _bound_bytes(spec_path, spec["model"])
    model, _ = _model_bundle(model_path, model_raw)
    checkpoint = resolve_artifact(model_path, model["checkpoint"]["path"])
    identities = {"spec": expected_spec_sha256, "model": spec["model"]["sha256"],
                  "checkpoint": model["checkpoint"]["sha256"]}
    paths = {"spec": spec_path, "model": model_path, "checkpoint": checkpoint}
    budgets = spec["budgets"]
    result = {"schema": "noetome.causal-result.v1", "run_id": str(uuid.uuid4()),
              "status": "running", "scientific_outcome": "not-tested",
              "publication": {"state": "local-only", "qihse_published": False},
              "identity": {"algorithm": "sha256", **identities}, "output_dir": str(output_dir),
              "metric": copy.deepcopy(spec["metric"]), "budgets": copy.deepcopy(budgets),
              "consumed": {"forwards": 0, "trace_bytes": 0, "journal_bytes": 0, "elapsed_seconds": 0},
              "hypotheses": [], "selected_hypothesis": None, "artifacts": [],
              "model_debt": ["Finite tiny-MLP fixture comparisons cannot establish a general mechanism.",
                             "One local run is not three independent clean-room replays.",
                             "No memory cap requested; CPU isolation, GPU, producer and QIHSE publication unqualified."]}
    started = time.monotonic()
    fd = os.dup(directory_fd)
    digests = {name: hashlib.sha256() for name in ("trace.jsonl", "journal.jsonl")}
    sizes = dict.fromkeys(digests, 0)
    rows = []

    def append(stream, name, event):
        raw = _json(event)
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
        digests[name].update(raw)
        sizes[name] += len(raw)
        return len(raw)

    try:
        with _open(fd, "trace.jsonl") as trace, _open(fd, "journal.jsonl") as journal:
            append(journal, "journal.jsonl", {"event": "admitted", "identity": result["identity"]})
            try:
                stop = False
                for split, vectors in (("selection", spec["selection_inputs"]),
                                       ("heldout", spec["heldout_inputs"])):
                    for hypothesis in spec["hypotheses"]:
                        for input_index, vector in enumerate(vectors):
                            observations = {}
                            sham = {**hypothesis["intervention"], "value": 1}
                            interventions = {"A": None, "sham": sham,
                                             "B": hypothesis["intervention"],
                                             "irrelevant": hypothesis["irrelevant"],
                                             "A_restored": None}
                            for phase in _PHASES:
                                if result["consumed"]["forwards"] >= budgets["max_forwards"]:
                                    result.update(status="partial", reason="forward budget exhausted")
                                    stop = True
                                    break
                                if result["consumed"]["trace_bytes"] >= budgets["max_trace_bytes"]:
                                    result.update(status="partial", reason="trace byte budget exhausted")
                                    stop = True
                                    break
                                for name, path in paths.items():
                                    if _hash(path) != identities[name]:
                                        raise ValidationError(f"{name} changed during execution")
                                result["consumed"]["forwards"] += 1
                                append(journal, "journal.jsonl", {"event": "forward_started",
                                       "split": split, "hypothesis": hypothesis["id"],
                                       "input_index": input_index, "phase": phase,
                                       "forward": result["consumed"]["forwards"]})
                                obs = run_forward(model_path, copy.deepcopy(vector),
                                                  copy.deepcopy(interventions[phase]),
                                                  expected_model_sha256=identities["model"])
                                geometry = model["geometry"]
                                for name, size in (("output", geometry["output_size"]),
                                                   ("hidden", geometry["hidden_size"])):
                                    values = obs.get(name) if type(obs) is dict else None
                                    if (type(values) is not list or len(values) != size or
                                            any(type(x) not in (int, float) or
                                                not math.isfinite(x) for x in values)):
                                        raise ValueError("backend returned invalid/nonfinite observation")
                                if set(obs) != {"output", "hidden"}:
                                    raise ValueError("backend returned invalid observation fields")
                                row = {"schema": "noetome.causal-trace.v1", "split": split,
                                       "hypothesis": hypothesis["id"], "input_index": input_index,
                                       "phase": phase, "forward": result["consumed"]["forwards"],
                                       **obs}
                                size = len(_json(row))
                                if size > budgets["max_trace_bytes"] - result["consumed"]["trace_bytes"]:
                                    result.update(status="partial", reason="trace byte budget exhausted")
                                    append(journal, "journal.jsonl", {"event": "trace_rejected", "required_bytes": size})
                                    stop = True
                                    break
                                result["consumed"]["trace_bytes"] += append(trace, "trace.jsonl", row)
                                observations[phase] = copy.deepcopy(obs)
                                for name, path in paths.items():
                                    if _hash(path) != identities[name]:
                                        raise ValidationError(f"{name} changed during execution")
                            if len(observations) == len(_PHASES):
                                rows.append({"split": split, "hypothesis": hypothesis["id"],
                                             "input_index": input_index, "observations": observations})
                            if stop:
                                break
                        if stop:
                            break
                    if stop:
                        break
                if result["status"] == "running":
                    result.update(status="completed", **compare_causal(spec, rows))
            except BackendUnavailable as exc:
                result.update(status="unsupported", reason=str(exc)[:512])
            except Exception as exc:  # noqa: BLE001 — retain admitted failures and completed trace prefixes.
                result.update(status="failed", reason=f"{type(exc).__name__}: {exc}"[:512])
            result["consumed"]["elapsed_seconds"] = max(0, time.monotonic() - started)
            result["consumed"]["journal_bytes"] = sizes["journal.jsonl"]
            append(journal, "journal.jsonl", {"event": "terminal", "status": result["status"],
                   "consumed": {key: value for key, value in result["consumed"].items()
                                if key != "journal_bytes"}})
        result["consumed"]["journal_bytes"] = sizes["journal.jsonl"]
        result["artifacts"] = [{"path": name, "sha256": digest.hexdigest(), "bytes": sizes[name]}
                               for name, digest in digests.items()]
        with _open(fd, "result.pending") as stream:
            stream.write(_json(result))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace("result.pending", "result.json", src_dir_fd=fd, dst_dir_fd=fd)
        os.fsync(fd)
        return result
    finally:
        os.close(fd)


def run_causal(spec_path, output_dir, *, cancel_check=None):
    """Admit a frozen causal job; process termination is reported as incomplete."""
    spec_path = Path(spec_path).resolve(strict=True)
    digest = _hash(spec_path)
    spec = load_causal(spec_path, expected_spec_sha256=digest)
    output, directory_fd = _fresh_directory(output_dir)
    started = time.monotonic()
    try:
        from .execution import run_worker
        execution = run_worker(_run_job, spec_path, output, digest, directory_fd,
                               timeout_seconds=spec["budgets"]["timeout_seconds"],
                               cancel_check=cancel_check)
        if execution.status == "completed" and execution.cleanup_confirmed:
            return execution.value
        # A killed child cannot finalize its own result. Retain the prefix and honest boundary outcome.
        events, journal_suffix = _recover_jsonl(directory_fd, "journal.jsonl")
        _, trace_suffix = _recover_jsonl(directory_fd, "trace.jsonl")
        started_forwards = sum(event.get("event") == "forward_started" for event in events)
        artifacts = []
        for name in ("trace.jsonl", "journal.jsonl", trace_suffix, journal_suffix):
            if name is not None:
                raw = _read_run_file(directory_fd, name)
                if raw is not None:
                    artifacts.append({"path": name, "sha256": hashlib.sha256(raw).hexdigest(),
                                      "bytes": len(raw)})
        result = {"schema": "noetome.causal-result.v1",
                  "status": "failed" if execution.status == "completed" else execution.status,
                  "scientific_outcome": "not-tested", "selected_hypothesis": None,
                  "reason": str(execution.error)[:512], "publication": {"state": "local-only",
                  "qihse_published": False}, "output_dir": str(output),
                  "identity": {"algorithm": "sha256", "spec": digest,
                               "model": spec["model"]["sha256"]},
                  "budgets": copy.deepcopy(spec["budgets"]), "metric": copy.deepcopy(spec["metric"]),
                  "consumed": {"forwards": started_forwards,
                               "trace_bytes": next((a["bytes"] for a in artifacts if a["path"] == "trace.jsonl"), 0),
                               "journal_bytes": next((a["bytes"] for a in artifacts if a["path"] == "journal.jsonl"), 0),
                               "elapsed_seconds": max(0, time.monotonic() - started)}, "artifacts": artifacts,
                  "model_debt": ["Child terminated before finalized counters; forward attempts may exceed retained trace rows.",
                                 "No scientific inference from interrupted/incomplete controls."]}
        with _open(directory_fd, "result.recovered.pending") as stream:
            stream.write(_json(result))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace("result.recovered.pending", "result.json", src_dir_fd=directory_fd,
                   dst_dir_fd=directory_fd)
        os.fsync(directory_fd)
        return result
    finally:
        os.close(directory_fd)
