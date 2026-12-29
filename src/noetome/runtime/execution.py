"""Bounded local worker execution; process isolation here is not a security sandbox."""
from __future__ import annotations

import json
import multiprocessing
import os
import select
import signal
import socket
import time
from dataclasses import dataclass

_MAX_REPLY = 65_536


@dataclass(frozen=True)
class ExecutionResult:
    status: str
    value: object = None
    error: str | None = None
    cleanup_confirmed: bool = True
    memory_enforcement: str = "not-requested"


def memory_capability():
    """Report whether this OS exposes an address-space hard limit, not a memory sandbox."""
    try:
        import resource
        if os.name == "posix" and hasattr(resource, "RLIMIT_AS"):
            return "rlimit-as"
    except ImportError:
        pass
    return "unsupported"


def _child(sock, function, args, kwargs, memory_bytes):
    try:
        os.setsid()
        os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        sock.send(b"R")
        # Do not start work (or descendants) until the parent knows our group ID.
        if sock.recv(1) != b"G":
            return
        if memory_bytes is not None:
            try:
                import resource
                resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
            except (ImportError, AttributeError, OSError, ValueError) as exc:
                reply = {"status": "unsupported", "error": f"RLIMIT_AS unavailable: {exc}"}
            else:
                sock.send(b"M")
                reply = _invoke(function, args, kwargs)
        else:
            reply = _invoke(function, args, kwargs)
        data = json.dumps(reply, allow_nan=False, separators=(",", ":")).encode()
        if len(data) > _MAX_REPLY:
            data = b'{"status":"failed","error":"worker reply exceeds 65536 bytes"}'
        sock.send(data)
    except (OSError, ValueError, TypeError) as exc:
        try:
            sock.send(json.dumps({"status": "failed", "error": str(exc)[:512]}).encode())
        except OSError:
            # Parent detects missing reply after a broken channel; child still exits.
            return
    finally:
        sock.close()


def _invoke(function, args, kwargs):
    try:
        return {"status": "completed", "value": function(*args, **kwargs)}
    except BaseException as exc:  # noqa: BLE001 — terminal child boundary serializes failures, including SystemExit.
        from ..adapters.torch_backend import BackendUnavailable
        status = ("unsupported" if isinstance(exc, BackendUnavailable) else
                  "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed")
        return {"status": status, "error": f"{type(exc).__name__}: {exc}"[:512]}


def _cleanup(proc, ready):
    """Signal the whole worker group, reap its leader and verify group disappearance."""
    if ready:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    elif proc.is_alive():
        proc.terminate()
    proc.join(0.2)
    if ready:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif proc.is_alive():
        proc.kill()
    proc.join(1)
    if proc.is_alive():
        return False
    if ready:
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return True
        return False
    return True


def run_worker(function, *args, timeout_seconds, cancel_check=None,
               memory_bytes=None, **kwargs):
    """Run a callable in a fresh POSIX process; deadline and cancellation are parent-owned.

    The callable and its JSON-serializable result must be trusted; this is not a
    sandbox. No torch import occurs in the parent. A requested address-space cap
    is applied in the child before invoking the callable or reported unsupported.
    """
    if type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds <= 300:
        raise ValueError("timeout_seconds must be positive and <=300")
    if memory_bytes is not None and (type(memory_bytes) is not int or memory_bytes <= 0):
        raise ValueError("memory_bytes must be a positive integer")
    enforcement = "rlimit-as" if memory_bytes is not None else "not-requested"
    if memory_bytes is not None and memory_capability() != "rlimit-as":
        return ExecutionResult("unsupported", error="RLIMIT_AS unavailable", memory_enforcement="unsupported")
    try:
        context = multiprocessing.get_context("fork")
    except ValueError:
        return ExecutionResult("unsupported", error="POSIX fork worker unavailable",
                               memory_enforcement="unsupported" if memory_bytes is not None else enforcement)
    parent, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
    proc = context.Process(target=_child, args=(child, function, args, kwargs, memory_bytes))
    ready = False
    memory_applied = False
    reply = None
    started = time.monotonic()
    try:
        proc.start()
        child.close()
        while True:
            try:
                cancelled = cancel_check is not None and cancel_check()
            except Exception as exc:  # noqa: BLE001 — callback failure must still terminate and reap the child.
                reply = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:512]}
                break
            if cancelled:
                reply = {"status": "cancelled", "error": "cancellation requested during worker"}
                break
            remaining = started + timeout_seconds - time.monotonic()
            if remaining <= 0:
                reply = {"status": "partial", "error": "monotonic deadline exhausted during worker"}
                break
            if select.select([parent], [], [], min(remaining, 0.05))[0]:
                data = parent.recv(_MAX_REPLY + 1)
                if not data:
                    reply = {"status": "failed", "error": "worker exited without a reply"}
                    break
                if not ready and data == b"R":
                    ready = True
                    parent.send(b"G")
                    continue
                if ready and memory_bytes is not None and data == b"M":
                    memory_applied = True
                    continue
                if not ready or len(data) > _MAX_REPLY:
                    reply = {"status": "failed", "error": "invalid or oversized worker reply"}
                    break
                try:
                    reply = json.loads(data)
                    if type(reply) is not dict or reply.get("status") not in (
                            "completed", "failed", "cancelled", "unsupported"):
                        raise ValueError("invalid worker result")
                except (ValueError, UnicodeError):
                    reply = {"status": "failed", "error": "invalid worker reply"}
                if time.monotonic() > started + timeout_seconds:
                    reply = {"status": "partial", "error": "monotonic deadline exhausted during worker"}
                break
    except KeyboardInterrupt:
        reply = {"status": "cancelled", "error": "keyboard interrupt during worker"}
    finally:
        parent.close()
        child.close()
        if proc.pid is not None:
            cleaned = _cleanup(proc, ready)
        else:
            cleaned = True
    if reply is None:
        reply = {"status": "failed", "error": "worker could not start"}
    if not cleaned:
        reply = {"status": "failed", "error": "worker cleanup could not be confirmed"}
    if memory_bytes is not None:
        enforcement = ("rlimit-as" if memory_applied else
                       "unsupported" if reply["status"] == "unsupported" else "unknown")
    return ExecutionResult(reply["status"], reply.get("value"), reply.get("error"),
                           cleaned, enforcement)
