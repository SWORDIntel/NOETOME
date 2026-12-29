"""Offline arithmetic for one serial GPU job; not resource admission."""
from __future__ import annotations

import argparse
import hashlib
import json

from ..contracts import ValidationError, _decode, _fields, _integer, read_bytes

_SPEC = "noetome.gpu-budget-spec.v1"
_RESULT = "noetome.gpu-budget-estimate.v1"
_MAX_SPEC_BYTES = 16 * 1024
_MAX_JSON_INT = (1 << 53) - 1
_ARMS = {
    "controlled-ablation": ("baseline", "sham", "candidate", "matched-control", "restored"),
    "adapter-fit-eval": ("base-eval", "adapter-eval"),
}
_BATCH = {"examples", "microbatch", "padded_sequence_tokens", "millis_per_batch",
          "additional_device_bytes"}
_OBSERVE = _BATCH | {"artifact_bytes_per_example"}
_FIT = _BATCH | {"epochs", "gradient_accumulation", "artifact_bytes_per_batch"}
_CAPS = {"forward_batches", "optimizer_steps", "padded_token_slots", "wall_millis",
         "artifact_bytes", "peak_device_bytes"}


def _ints(value, fields, where, allow_zero=()):
    _fields(value, fields, where)
    for field in sorted(fields):
        _integer(value[field], 0 if field in allow_zero else 1, _MAX_JSON_INT,
                 f"{where}.{field}")


def _ceil_div(n, d):
    return (n + d - 1) // d


def _batches(block):
    return _ceil_div(block["examples"], block["microbatch"])


def estimate_gpu_budget(spec_path):
    """Return an exact-byte-bound estimate; read no model, dataset or inventory."""
    raw = read_bytes(spec_path, max_bytes=_MAX_SPEC_BYTES)
    spec = _decode(raw)
    _fields(spec, {"schema", "kind", "basis", "attempts", "setup_millis_per_attempt",
                   "fixed_artifact_bytes_per_attempt", "resident_device_bytes",
                   "reserve_device_bytes", "observations", "fit", "caps"}, "budget spec")
    if spec["schema"] != _SPEC:
        raise ValidationError(f"schema: expected {_SPEC}")
    kind, basis = spec["kind"], spec["basis"]
    if type(kind) is not str or kind not in _ARMS:
        raise ValidationError("kind: expected controlled-ablation or adapter-fit-eval")
    if basis not in ("synthetic", "operator-estimate"):
        raise ValidationError("basis: expected synthetic or operator-estimate")
    attempts = _integer(spec["attempts"], 1, 32, "attempts")
    for field in ("setup_millis_per_attempt", "fixed_artifact_bytes_per_attempt",
                  "resident_device_bytes", "reserve_device_bytes"):
        _integer(spec[field], 1, _MAX_JSON_INT, field)
    caps = spec["caps"]
    _ints(caps, _CAPS, "caps", allow_zero={"optimizer_steps"})
    observations, fit = spec["observations"], spec["fit"]
    _ints(observations, _OBSERVE, "observations")
    if kind == "adapter-fit-eval":
        _ints(fit, _FIT, "fit", allow_zero={"artifact_bytes_per_batch"})
    elif fit is not None:
        raise ValidationError("fit: must be null for controlled-ablation")

    resident_and_reserve = spec["resident_device_bytes"] + spec["reserve_device_bytes"]
    phases = []

    def add_phase(name, block, batches, steps, byte_count):
        phases.append({"name": name,
                       "forward_batches": batches,
                       "backward_batches": batches if name == "fit" else 0,
                       "optimizer_steps": steps,
                       "padded_token_slots": batches * block["microbatch"] * block["padded_sequence_tokens"],
                       "wall_millis": batches * block["millis_per_batch"],
                       "artifact_bytes": byte_count,
                       "peak_device_bytes": resident_and_reserve + block["additional_device_bytes"]})

    if fit is not None:
        per_epoch = _batches(fit)
        train_batches = per_epoch * fit["epochs"]
        steps = _ceil_div(per_epoch, fit["gradient_accumulation"]) * fit["epochs"]
        add_phase("fit", fit, train_batches, steps, train_batches * fit["artifact_bytes_per_batch"])
    for arm in _ARMS[kind]:
        add_phase(arm, observations, _batches(observations),
                  0, observations["examples"] * observations["artifact_bytes_per_example"])

    totals = {field: attempts * sum(p[field] for p in phases)
              for field in sorted((_CAPS - {"peak_device_bytes"}) | {"backward_batches"})}
    totals["wall_millis"] += attempts * spec["setup_millis_per_attempt"]
    totals["artifact_bytes"] += attempts * spec["fixed_artifact_bytes_per_attempt"]
    totals["peak_device_bytes"] = max(p["peak_device_bytes"] for p in phases)
    if any(value > _MAX_JSON_INT for value in totals.values()):
        raise ValidationError("estimate exceeds exact JSON integer range")
    exceeded = [{"field": field, "estimate": totals[field], "cap": caps[field]}
                for field in sorted(_CAPS) if totals[field] > caps[field]]
    return {
        "schema": _RESULT, "spec_sha256": hashlib.sha256(raw).hexdigest(),
        "kind": kind, "basis": basis, "attempts": attempts,
        "status": "exceeds-estimate-caps" if exceeded else "within-estimate-caps",
        "scope": "single-device-serial", "execution_performed": False,
        "admission_granted": False, "operator_approval_required": True,
        "publication": {"state": "local-only"},
        "caps": caps, "exceeded": exceeded, "phases_per_attempt": phases,
        "totals": totals, "estimated_peak_device_bytes": totals["peak_device_bytes"],
        "model_debt": [
            "Declared inputs, not measured timing, memory, disk usage or throughput; not enforced limits.",
            "No device selected or probed; no claim about fit, pooling, peer access or rank order.",
            "Review on the exact device and obtain operator approval and separate resource admission.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="bounded local JSON estimate specification")
    args = parser.parse_args(argv)
    try:
        result = estimate_gpu_budget(args.spec)
    except ValidationError as exc:
        print(json.dumps({"schema": _RESULT, "status": "invalid-spec", "error": str(exc),
                          "execution_performed": False, "admission_granted": False}, sort_keys=True))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 1 if result["exceeded"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
