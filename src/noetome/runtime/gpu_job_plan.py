"""Inspect offline GPU plans and their external decision records. Never dispatch."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone

from ..contracts import ValidationError, _decode, _fields, _integer, read_bytes

PLAN_SCHEMA = "noetome.gpu-job-plan.v1"
DECISION_SCHEMA = "noetome.gpu-job-decision.v1"
MAX_RECORD_BYTES = 8_192
MAX_BOUND = (1 << 31) - 1
_HASH = r"[0-9a-f]{64}"
_GPU_UUID = r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
_UTC = r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z"


def _match(value, pattern, where):
    if type(value) is not str or re.fullmatch(pattern, value) is None:
        raise ValidationError(f"invalid {where}")


def _load(path):
    raw = read_bytes(path, MAX_RECORD_BYTES)
    return _decode(raw), hashlib.sha256(raw).hexdigest()


def _validate_plan(plan):
    bindings = {"inventory_sha256", "estimate_sha256", "workload_sha256"}
    _fields(plan, {"schema", "kind", "gpu_uuid", "inventory_kind", "budget"} | bindings, "plan")
    if plan["schema"] != PLAN_SCHEMA:
        raise ValidationError("unsupported GPU job plan schema")
    if plan["kind"] not in ("ablation", "adapter-fit", "paired-eval"):
        raise ValidationError("unsupported GPU job kind")
    if plan["inventory_kind"] not in ("operator-capture", "synthetic"):
        raise ValidationError("inventory_kind must be operator-capture or synthetic")
    _match(plan["gpu_uuid"], _GPU_UUID, "GPU UUID")
    for key in sorted(bindings):
        _match(plan[key], _HASH, key)
    budget = plan["budget"]
    _fields(budget, {"estimated_seconds", "max_seconds",
                     "estimated_usd_cents", "max_usd_cents"}, "budget")
    for estimate, limit, minimum in (("estimated_seconds", "max_seconds", 1),
                                     ("estimated_usd_cents", "max_usd_cents", 0)):
        _integer(budget[estimate], minimum, MAX_BOUND, estimate)
        _integer(budget[limit], minimum, MAX_BOUND, limit)
        if budget[estimate] > budget[limit]:
            raise ValidationError(f"{estimate} exceeds {limit}")


def _validate_decision(decision):
    _fields(decision, {"schema", "decision", "plan_sha256", "approval_ref", "expires_utc"},
            "decision record")
    if decision["schema"] != DECISION_SCHEMA:
        raise ValidationError("unsupported GPU job decision schema")
    if decision["decision"] not in ("approve", "deny"):
        raise ValidationError("decision must be approve or deny")
    _match(decision["plan_sha256"], _HASH, "decision plan_sha256")
    _match(decision["approval_ref"], r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}", "approval reference")
    stamp = decision["expires_utc"]
    _match(stamp, _UTC, "expiry timestamp (expected UTC seconds ending with Z)")
    try:
        return datetime.fromisoformat(stamp[:-1] + "+00:00")
    except ValueError as exc:
        raise ValidationError("invalid decision expiry date/time") from exc


def inspect_gpu_job_plan(plan_path, decision_path=None, *, now=None):
    """Report structural match only; paths are inert and referenced files aren't read."""
    plan, plan_sha256 = _load(plan_path)
    _validate_plan(plan)
    result = {
        "schema": "noetome.gpu-job-plan-check.v1",
        "plan_sha256": plan_sha256,
        "kind": plan["kind"],
        "declared_gpu_uuid": plan["gpu_uuid"],
        "declared_inventory_kind": plan["inventory_kind"],
        "budget": plan["budget"],
        "status": "decision-missing",
        "authority_verified": False,
        "referenced_artifacts_verified": False,
        "launch_authorized": False,
    }
    if decision_path is None:
        return result

    decision, decision_sha256 = _load(decision_path)
    expiry = _validate_decision(decision)
    if now is None:
        now = datetime.now(timezone.utc)
    if not isinstance(now, datetime) or now.utcoffset() is None:
        raise ValidationError("comparison time must be timezone-aware")
    if decision["plan_sha256"] != plan_sha256:
        status = "decision-plan-mismatch"
    elif decision["decision"] == "deny":
        status = "decision-denied"
    elif expiry <= now:
        status = "decision-expired"
    elif plan["inventory_kind"] == "synthetic":
        status = "synthetic-plan-only"
    else:
        status = "decision-record-matches"
    return {**result, "status": status, "decision_sha256": decision_sha256,
            "approval_ref": decision["approval_ref"], "expires_utc": decision["expires_utc"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--decision")
    args = parser.parse_args(argv)
    try:
        result = inspect_gpu_job_plan(args.plan, args.decision)
    except ValidationError as exc:
        parser.exit(2, f"invalid GPU plan/decision: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "decision-record-matches" else 1


if __name__ == "__main__":
    raise SystemExit(main())
