"""Local-only A-B-A runner with supervised wall deadline; not a security sandbox."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import stat
import time
import uuid
from pathlib import Path

from ..adapters.torch_backend import BackendUnavailable
from ..contracts import ValidationError, load_experiment, load_model_bundle, read_bytes
from .execution import run_worker


def _json(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def _hash(path):
    return hashlib.sha256(read_bytes(path)).hexdigest()


def _fresh_directory(path):
    """Traverse parents with dirfds: never follow an output-path symlink."""
    path = Path(path)
    if ".." in path.parts:
        raise ValueError("output directory must not contain '..'")
    path = path.absolute()
    if path == Path(path.anchor):
        raise ValueError("output directory must be a fresh child directory")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path.anchor, flags)
    try:
        for component in path.parts[1:-1]:
            child = os.open(component, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        os.mkdir(path.name, mode=0o700, dir_fd=fd)
        child = os.open(path.name, flags, dir_fd=fd)
        os.fsync(fd)
        return path, child
    finally:
        os.close(fd)


def _open(fd, name):
    return os.fdopen(os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL |
                            os.O_NOFOLLOW, 0o600, dir_fd=fd), "wb")


def _read_run_file(directory_fd, name):
    """Read a bounded regular artifact from the pinned output directory."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory_fd)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > 1_048_576:
            raise ValidationError("run artifact must be a bounded regular file")
        raw = stream.read(1_048_577)
        if len(raw) > 1_048_576:
            raise ValidationError("run artifact exceeds byte limit")
        return raw


def _vector(value, size):
    return (isinstance(value, list) and len(value) == size and
            all(type(x) in (int, float) and math.isfinite(x) for x in value))


def _run_experiment_local(spec_path, output_dir, *, cancel_check=None, _directory_fd=None,
                          _expected_spec_sha256=None):
    """Run the cooperative engine inside the supervised child; keep v1 artifacts."""
    spec_path = Path(spec_path).resolve(strict=True)
    spec_hash = _hash(spec_path)
    if _expected_spec_sha256 is not None and spec_hash != _expected_spec_sha256:
        raise ValidationError("experiment spec changed before worker admission")
    spec = load_experiment(spec_path, expected_spec_sha256=spec_hash)
    model_path = (spec_path.parent / spec["model"]["path"]).resolve(strict=True)
    model, _ = load_model_bundle(model_path, expected_model_sha256=spec["model"]["sha256"])
    checkpoint = (model_path.parent / model["checkpoint"]["path"]).resolve(strict=True)
    identities = {"spec": spec_hash, "model": spec["model"]["sha256"],
                  "checkpoint": model["checkpoint"]["sha256"]}
    if _hash(model_path) != identities["model"]:
        raise ValidationError("experiment model SHA-256 mismatch")
    if _hash(checkpoint) != identities["checkpoint"]:
        raise ValidationError("checkpoint SHA-256 mismatch")
    paths = {"spec": spec_path, "model": model_path, "checkpoint": checkpoint}
    budgets = spec["budgets"]
    if _directory_fd is None:
        output, directory_fd = _fresh_directory(output_dir)
    else:
        output, directory_fd = Path(output_dir).absolute(), _directory_fd
    started = time.monotonic()
    deadline = started + budgets["timeout_seconds"]
    result = {
        "schema": "noetome.result.v1", "run_id": str(uuid.uuid4()),
        "status": "running", "scientific_outcome": "not-tested",
        "publication": {"state": "local-only", "qihse_published": False},
        "identity": {"algorithm": "sha256", **identities},
        "output_dir": str(output), "budgets": copy.deepcopy(budgets),
        "consumed": {"forwards": 0, "trace_bytes": 0, "elapsed_seconds": 0},
        "comparisons": [], "artifacts": [],
        "model_debt": ["The supervisor can interrupt a backend call, but a timed-out observation is not recovered.",
                       "No OS memory/CPU isolation or cross-engine resource lease.",
                       "Exact local replay comparisons are not scientific replication.",
                       "No QIHSE publication, resume, GPU or general-model qualification."],
    }
    consumed = result["consumed"]
    digests = {name: hashlib.sha256() for name in ("trace.jsonl", "journal.jsonl")}
    sizes = dict.fromkeys(digests, 0)
    sequence = 0

    def append(stream, name, event):
        data = _json(event)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
        digests[name].update(data)
        sizes[name] += len(data)
        return len(data)

    def journal(stream, event, **fields):
        nonlocal sequence
        sequence += 1
        append(stream, "journal.jsonl", {"sequence": sequence, "event": event, **fields})

    def boundary():
        if cancel_check is not None and cancel_check():
            result.update(status="cancelled", reason="cooperative cancellation requested")
            return False
        if time.monotonic() >= deadline:
            result.update(status="partial", reason="monotonic deadline exhausted")
            return False
        return True

    def verify_inputs():
        for name, path in paths.items():
            if _hash(path) != identities[name]:
                raise ValidationError(f"{name} changed during execution")

    try:
        with _open(directory_fd, "trace.jsonl") as trace, _open(directory_fd, "journal.jsonl") as log:
            journal(log, "admitted", identity=result["identity"])
            try:
                # This module is stdlib-only; torch itself is imported by run_forward.
                from ..adapters.torch_backend import run_forward
                stop = False
                for repetition in range(1, spec["repetitions"] + 1):
                    observations = []
                    for phase in ("A", "B", "A_restored"):
                        if not boundary():
                            stop = True
                            break
                        if consumed["forwards"] >= budgets["max_forwards"]:
                            result.update(status="partial", reason="forward budget exhausted")
                            stop = True
                            break
                        if consumed["trace_bytes"] >= budgets["max_trace_bytes"]:
                            result.update(status="partial", reason="trace byte budget exhausted")
                            stop = True
                            break
                        verify_inputs()
                        if not boundary():
                            stop = True
                            break
                        consumed["forwards"] += 1
                        journal(log, "forward_started", repetition=repetition, phase=phase,
                                forward=consumed["forwards"])
                        observation = run_forward(
                            model_path, copy.deepcopy(spec["inputs"]),
                            copy.deepcopy(spec["intervention"]) if phase == "B" else None,
                            expected_model_sha256=identities["model"])
                        geometry = model["geometry"]
                        if (not isinstance(observation, dict) or
                                set(observation) != {"output", "hidden"} or
                                not _vector(observation["output"], geometry["output_size"]) or
                                not _vector(observation["hidden"], geometry["hidden_size"])):
                            raise ValueError("backend returned invalid/nonfinite observation")
                        record = {"schema": "noetome.trace.v1", "repetition": repetition,
                                  "phase": phase, "forward": consumed["forwards"],
                                  **observation}
                        data = _json(record)
                        if len(data) > budgets["max_trace_bytes"] - consumed["trace_bytes"]:
                            result.update(status="partial", reason="trace byte budget exhausted")
                            journal(log, "trace_rejected", required_bytes=len(data))
                            stop = True
                            break
                        consumed["trace_bytes"] += append(trace, "trace.jsonl", record)
                        observations.append(copy.deepcopy(observation))
                        journal(log, "forward_recorded", forward=consumed["forwards"])
                        verify_inputs()
                        if not boundary():
                            stop = True
                            break
                    if len(observations) == 3:
                        a, b, restored = observations
                        result["comparisons"].append({
                            "repetition": repetition, "comparison": "exact-output-and-hidden",
                            "baseline_restored": a == restored,
                            "intervention_output_changed": a["output"] != b["output"],
                        })
                    if stop:
                        break
                if result["status"] == "running":
                    result["status"] = "completed"
            except BackendUnavailable as exc:
                result.update(status="unsupported", reason=str(exc)[:512])
            except KeyboardInterrupt:
                result.update(status="cancelled", reason="keyboard interrupt at cooperative boundary")
            except Exception as exc:  # noqa: BLE001 — retain every admitted backend failure as failed evidence.
                result.update(status="failed", reason=f"{type(exc).__name__}: {exc}"[:512])
            consumed["elapsed_seconds"] = max(0.0, time.monotonic() - started)
            journal(log, "terminal", status=result["status"], consumed=consumed)
        result["artifacts"] = [
            {"path": name, "sha256": digest.hexdigest(), "bytes": sizes[name]}
            for name, digest in digests.items()
        ]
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


def _recover_jsonl(directory_fd, name):
    """Retain an invalid suffix durably before repairing a bounded interrupted JSONL file."""
    raw = _read_run_file(directory_fd, name)
    if raw is None:
        return [], None
    records = []
    valid_bytes = 0
    for line in raw.splitlines(keepends=True):
        if not line.endswith(b"\n"):
            break
        try:
            record = json.loads(line)
        except (ValueError, UnicodeError):
            break
        if type(record) is not dict:
            break
        records.append(record)
        valid_bytes += len(line)
    if valid_bytes == len(raw):
        return records, None
    torn = name + ".interrupted"
    with _open(directory_fd, torn) as stream:
        stream.write(raw[valid_bytes:])
        stream.flush()
        os.fsync(stream.fileno())
    os.fsync(directory_fd)
    descriptor = os.open(name, os.O_WRONLY | os.O_NOFOLLOW, dir_fd=directory_fd)
    try:
        os.ftruncate(descriptor, valid_bytes)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return records, torn


def _recover_interruption(directory_fd, output, spec, identities, worker, elapsed):
    """Publish only observed, fsynced evidence after supervisor terminates a worker."""
    for name in ("journal.jsonl", "trace.jsonl"):
        if _read_run_file(directory_fd, name) is None:
            with _open(directory_fd, name):
                pass
    events, journal_suffix = _recover_jsonl(directory_fd, "journal.jsonl")
    traces, trace_suffix = _recover_jsonl(directory_fd, "trace.jsonl")
    interrupted = [name for name in (journal_suffix, trace_suffix) if name is not None]
    trace_bytes = len(_read_run_file(directory_fd, "trace.jsonl"))
    comparisons = []
    for repetition in range(1, spec["repetitions"] + 1):
        observations = {r["phase"]: {key: r[key] for key in ("output", "hidden")}
                        for r in traces if r.get("repetition") == repetition and
                        r.get("phase") in ("A", "B", "A_restored")}
        if len(observations) == 3:
            a, b, restored = (observations[key] for key in ("A", "B", "A_restored"))
            comparisons.append({"repetition": repetition, "comparison": "exact-output-and-hidden",
                                "baseline_restored": a == restored,
                                "intervention_output_changed": a["output"] != b["output"]})
    consumed = {"forwards": sum(e.get("event") == "forward_started" for e in events),
                "trace_bytes": trace_bytes, "elapsed_seconds": elapsed}
    with os.fdopen(os.open("journal.jsonl", os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW,
                           dir_fd=directory_fd), "ab") as stream:
        stream.write(_json({"sequence": len(events) + 1, "event": "terminal", "origin": "supervisor",
                            "status": worker.status, "consumed": consumed,
                            "cleanup_confirmed": worker.cleanup_confirmed}))
        stream.flush()
        os.fsync(stream.fileno())
    artifacts = []
    for name in ("trace.jsonl", "journal.jsonl", *interrupted):
        raw = _read_run_file(directory_fd, name)
        artifacts.append({"path": name, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)})
    result = {"schema": "noetome.result.v1", "run_id": str(uuid.uuid4()),
              "status": worker.status, "scientific_outcome": "not-tested",
              "publication": {"state": "local-only", "qihse_published": False},
              "identity": {"algorithm": "sha256", **identities},
              "output_dir": str(output), "budgets": copy.deepcopy(spec["budgets"]),
              "consumed": consumed, "comparisons": comparisons, "artifacts": artifacts,
              "reason": (worker.error or "worker terminated without a result")[:512],
              "model_debt": ["Unfinished worker observations cannot be recovered after interruption.",
                             "Supervisor result reconstructed from fsynced trace/journal; replay not qualified.",
                             "No OS memory/CPU isolation or cross-engine resource lease.",
                             "No QIHSE publication, resume, GPU or general-model qualification."]}
    with _open(directory_fd, "result.supervisor.pending") as stream:
        stream.write(_json(result))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace("result.supervisor.pending", "result.json", src_dir_fd=directory_fd,
               dst_dir_fd=directory_fd)
    os.fsync(directory_fd)
    return result


def run_experiment(spec_path, output_dir, *, cancel_check=None):
    """Supervise a whole A-B-A run; publish partial evidence on hard interruption."""
    spec_path = Path(spec_path).resolve(strict=True)
    spec_hash = _hash(spec_path)
    spec = load_experiment(spec_path, expected_spec_sha256=spec_hash)
    model_path = (spec_path.parent / spec["model"]["path"]).resolve(strict=True)
    model, _ = load_model_bundle(model_path, expected_model_sha256=spec["model"]["sha256"])
    checkpoint = (model_path.parent / model["checkpoint"]["path"]).resolve(strict=True)
    identities = {"spec": spec_hash, "model": spec["model"]["sha256"],
                  "checkpoint": model["checkpoint"]["sha256"]}
    if _hash(model_path) != identities["model"] or _hash(checkpoint) != identities["checkpoint"]:
        raise ValidationError("experiment input SHA-256 mismatch")
    output, directory_fd = _fresh_directory(output_dir)
    started = time.monotonic()
    try:
        worker = run_worker(_run_experiment_local, spec_path, output,
                            _directory_fd=directory_fd, _expected_spec_sha256=spec_hash,
                            timeout_seconds=spec["budgets"]["timeout_seconds"],
                            cancel_check=cancel_check)
        if worker.status == "completed" and worker.cleanup_confirmed:
            return worker.value
        return _recover_interruption(directory_fd, output, spec, identities, worker,
                                     max(0.0, time.monotonic() - started))
    finally:
        os.close(directory_fd)
