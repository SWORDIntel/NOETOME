"""Integration regressions for the shared execution and artifact boundaries."""
from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from noetome.adapters.torch_backend import BackendUnavailable
from noetome.runtime import causal, diff, execution, session
from noetome.runtime.execution import ExecutionResult, memory_capability, run_worker
from noetome.runtime.session import _read_run_file


def test_interrupted_jsonl_preserves_torn_bytes_and_valid_rows(tmp_path, monkeypatch):
    directory_fd = None
    sync_count = 0
    truncate_count = 0
    original_sync, original_truncate = os.fsync, os.ftruncate

    def sync(fd):
        nonlocal sync_count
        if fd == directory_fd:
            sync_count += 1
        return original_sync(fd)

    def truncate(fd, size):
        nonlocal truncate_count
        assert sync_count > truncate_count, "sidecar filename must be durable before truncation"
        truncate_count += 1
        return original_truncate(fd, size)

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(os, "ftruncate", truncate)

    def interrupted(*args, **kwargs):
        nonlocal directory_fd
        fd = kwargs["_directory_fd"]
        directory_fd = fd
        for name, prefix in (("journal.jsonl", b'{"event":"forward_sta'),
                             ("trace.jsonl", b'{"phase":"A')):
            with os.fdopen(os.open(name, os.O_CREAT | os.O_WRONLY | os.O_EXCL,
                                   0o600, dir_fd=fd), "wb") as stream:
                stream.write(b'{"event":"forward_started"}\n' if name == "journal.jsonl" else
                             b'{"phase":"B"}\n')
                stream.write(prefix)
                stream.flush()
                os.fsync(stream.fileno())
        return ExecutionResult("partial", error="test interruption")

    monkeypatch.setattr(session, "run_worker", interrupted)
    result = session.run_experiment(ROOT / "examples/absolute_sum.experiment.json", tmp_path / "run")
    assert truncate_count == 2
    assert result["status"] == "partial"
    journal = (tmp_path / "run/journal.jsonl").read_bytes()
    trace = (tmp_path / "run/trace.jsonl").read_bytes()
    assert [json.loads(row) for row in journal.splitlines()][-1]["event"] == "terminal"
    assert next(json.loads(row) for row in trace.splitlines())["phase"] == "B"
    assert (tmp_path / "run/journal.jsonl.interrupted").read_bytes() == b'{"event":"forward_sta'
    assert (tmp_path / "run/trace.jsonl.interrupted").read_bytes() == b'{"phase":"A'
    assert {item["path"] for item in result["artifacts"]} == {
        "journal.jsonl", "trace.jsonl", "journal.jsonl.interrupted", "trace.jsonl.interrupted"}
    for item in result["artifacts"]:
        raw = (tmp_path / "run" / item["path"]).read_bytes()
        assert len(raw) == item["bytes"]


@pytest.mark.parametrize("kind, invalid, status", [
    ("diff", False, "partial"),
    ("diff", True, "completed"),
    ("causal", False, "partial"),
    ("causal", True, "completed"),
])
def test_interrupted_consumer_repairs_jsonl_before_hashing(tmp_path, monkeypatch,
                                                           kind, invalid, status):
    directory_fd = None
    operations = []
    original_sync, original_truncate = os.fsync, os.ftruncate
    names = ("diff.jsonl",) if kind == "diff" else ("trace.jsonl", "journal.jsonl")
    suffixes = {}

    def sync(fd):
        if directory_fd is not None:
            if fd == directory_fd:
                operations.append("directory")
            else:
                for name in names:
                    try:
                        sidecar = os.stat(name + ".interrupted", dir_fd=directory_fd)
                    except FileNotFoundError:
                        continue
                    if os.fstat(fd).st_ino == sidecar.st_ino:
                        operations.append("sidecar")
        return original_sync(fd)

    def truncate(fd, size):
        assert operations[-2:] == ["sidecar", "directory"], (
            "sidecar bytes and directory entry must be durable before truncation")
        operations.append("truncate")
        return original_truncate(fd, size)

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(os, "ftruncate", truncate)

    def interrupted(*args, **kwargs):
        nonlocal directory_fd
        directory_fd = args[3] if kind == "diff" else args[4]
        for name in names:
            prefix = (b'{"event":"forward_started"}\n' if name == "journal.jsonl" else
                      b'{"input_index":0}\n' if name == "diff.jsonl" else b'{"phase":"A"}\n')
            suffix = (b'{"event":\n{"event":"forward_started"}\n' if name == "journal.jsonl" else
                      b'[]\n{"phase":"B"}\n' if name == "trace.jsonl" else
                      b'{"input_index":\n{"input_index":1}\n') if invalid else b'{"unfinished":'
            suffixes[name] = suffix
            with os.fdopen(os.open(name, os.O_CREAT | os.O_WRONLY | os.O_EXCL,
                                   0o600, dir_fd=directory_fd), "wb") as stream:
                stream.write(prefix + suffix)
                stream.flush()
                os.fsync(stream.fileno())
        return ExecutionResult(status, error="test interruption", cleanup_confirmed=False)

    if kind == "diff":
        monkeypatch.setattr(diff, "run_worker", interrupted)
        result = diff.run_behavioral_diff(ROOT / "examples/absolute_sum.diff.json", tmp_path / "run")
        assert result["behavior"]["verdict"] == "incomplete"
        assert result["behavior"]["comparisons"] == []
    else:
        monkeypatch.setattr(execution, "run_worker", interrupted)
        result = causal.run_causal(ROOT / "examples/absolute_sum.causal.json", tmp_path / "run")
        assert result["selected_hypothesis"] is None
        assert result["consumed"]["forwards"] == 1
    assert result["status"] == ("failed" if status == "completed" else "partial")
    assert result["scientific_outcome"] == "not-tested"
    assert operations == ["sidecar", "directory", "truncate"] * len(names) + ["directory"]
    assert {item["path"] for item in result["artifacts"]} == {
        entry for name in names for entry in (name, name + ".interrupted")}
    for name in names:
        raw = (tmp_path / "run" / name).read_bytes()
        assert len(raw.splitlines()) == 1
        assert isinstance(json.loads(raw), dict)
        assert (tmp_path / "run" / (name + ".interrupted")).read_bytes() == suffixes[name]
    for item in result["artifacts"]:
        raw = (tmp_path / "run" / item["path"]).read_bytes()
        assert item["bytes"] == len(raw)
        assert item["sha256"] == hashlib.sha256(raw).hexdigest()
    assert json.loads((tmp_path / "run/result.json").read_text()) == result


def test_nonfinite_worker_reply_is_failed():
    result = run_worker(lambda: {"value": float("nan")}, timeout_seconds=5)
    assert result.status == "failed"
    assert result.cleanup_confirmed


def test_memory_cap_blocks_large_allocation():
    if memory_capability() != "rlimit-as":
        pytest.skip("RLIMIT_AS is unavailable; no memory enforcement claimed")
    result = run_worker(lambda: len(bytearray(64 * 1024 * 1024)),
                        timeout_seconds=5, memory_bytes=32 * 1024 * 1024)
    assert result.status == "failed"
    assert "MemoryError" in result.error
    assert result.memory_enforcement == "rlimit-as"
    assert result.cleanup_confirmed


def test_recovery_rejects_symlink_and_nonregular_file(tmp_path):
    outside = tmp_path / "outside"
    outside.write_bytes(b"private")
    (tmp_path / "link").symlink_to(outside)
    os.mkfifo(tmp_path / "pipe")
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(OSError):
            _read_run_file(fd, "link")
        with pytest.raises(ValueError, match="bounded regular"):
            _read_run_file(fd, "pipe")
        assert _read_run_file(fd, "missing") is None
        assert _read_run_file(fd, "outside") == b"private"
    finally:
        os.close(fd)


def test_diff_has_one_whole_job_worker(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    real_worker = diff.run_worker
    calls = []

    def wrapped(*args, **kwargs):
        calls.append(args[0].__name__)
        return real_worker(*args, **kwargs)

    monkeypatch.setattr(diff, "run_worker", wrapped)
    result = diff.run_behavioral_diff(ROOT / "examples/absolute_sum.diff.json", tmp_path / "run")
    assert calls == ["_run_diff_local"]
    assert result["status"] == "completed"
    assert result["consumed"]["forward_attempts"] == 8


def test_diff_killed_worker_retains_incomplete_result(tmp_path, monkeypatch):
    def blocked(*args):
        signal.pause()

    monkeypatch.setattr(diff, "_paired_forward", blocked)
    # Keep paths bound to the original fixture while reducing only the admitted deadline.
    load = diff._load_job

    def short(path):
        values = load(path)
        values[0]["budgets"]["timeout_seconds"] = 0.1
        return values

    monkeypatch.setattr(diff, "_load_job", short)
    result = diff.run_behavioral_diff(ROOT / "examples/absolute_sum.diff.json", tmp_path / "run")
    assert result["status"] == "partial"
    assert result["behavior"]["verdict"] == "incomplete"
    assert result["consumed"]["forward_attempts"] is None
    assert json.loads((tmp_path / "run/result.json").read_text()) == result


def test_diff_missing_backend_is_unsupported(tmp_path, monkeypatch):
    def absent(*args):
        raise BackendUnavailable("test missing backend")

    monkeypatch.setattr(diff, "_paired_forward", absent)
    result = diff.run_behavioral_diff(ROOT / "examples/absolute_sum.diff.json", tmp_path / "run")
    assert result["status"] == "unsupported"
    assert result["behavior"]["verdict"] != "equivalent-on-fixed-inputs"
