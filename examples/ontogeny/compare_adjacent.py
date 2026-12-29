"""Replay the exact shipped three-snapshot ONTOGENY fixture on CPU."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from noetome.contracts import ValidationError  # noqa: E402
from noetome.runtime.diff import _load_job, run_behavioral_diff  # noqa: E402
from noetome.runtime.ontogeny import validate_ontogeny  # noqa: E402
from noetome.runtime.session import _fresh_directory, _json, _open  # noqa: E402

# shortcut: exactly this fixture and two complete adjacent edges; extend only with a qualified recipe.
LINEAGE_SHA256 = "cc419a8cb8a8d743236db62975f21c766583807bd4a3718f299f3bd387641acd"
INPUTS_SHA256 = "902120b2e0bf9f320585ee412ee3976aa0804cf4b3930c7a3541b53b3e575269"
EDGE_RECIPES = (
    ("edge-0-4", "442a6b84b97ded9dae03522db83b8e2260667c382d662e2eb48238c164891949"),
    ("edge-4-9", "0ead4fbf48e0f4731f480142475ba5ed894a6b98245c62424f1e41ca89e87128"),
)
BUDGETS = {"max_forwards": 16, "max_trace_bytes": 2048, "timeout_seconds": 25}


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _lineage(root):
    return validate_ontogeny(root / "lineage.json", expected_spec_sha256=LINEAGE_SHA256)


def _bound_sides(left, right, key):
    return {"baseline": left[key], "candidate": right[key]}


def _plan(root, snapshots):
    plans = []
    for (name, pin), left, right in zip(EDGE_RECIPES, snapshots, snapshots[1:]):
        path = root / (name + ".diff.json")
        spec, raw, _, models, _, inputs, inputs_raw = _load_job(path)
        model_digests = _bound_sides(left, right, "model_sha256")
        checkpoints = _bound_sides(left, right, "checkpoint_sha256")
        if (_digest(raw) != pin or _digest(inputs_raw) != INPUTS_SHA256
                or {side: spec[side]["sha256"] for side in models} != model_digests
                or {side: model["checkpoint"]["sha256"] for side, model in models.items()}
                != checkpoints):
            raise ValidationError("DIFF recipe/input pin or adjacent model binding mismatch")
        plans.append({"name": name, "path": path, "pin": pin, "budgets": spec["budgets"],
                      "steps": [left["step"], right["step"]], "input_count": len(inputs),
                      "models": model_digests, "checkpoints": checkpoints})
    if any(sum(p["budgets"][key] for p in plans) > limit for key, limit in BUDGETS.items()):
        raise ValidationError("adjacent DIFF reservations exceed an aggregate budget")
    return plans


def _edge_receipt(plan, report, row):
    identity = report["identity"]
    attempts = report["consumed"]["forward_attempts"]
    trace_bytes = sum(artifact["bytes"] for artifact in report["artifacts"])
    row.update(status=report["status"], actual_forward_attempts=attempts,
               retained_trace_bytes=trace_bytes,
               diff_receipt={"path": f"{plan['name']}/result.json", "sha256": _digest(_json(report))})
    if (identity["spec"] != plan["pin"] or identity["inputs"] != INPUTS_SHA256
            or identity["models"] != plan["models"]
            or report["budgets"] != plan["budgets"]
            or (attempts is not None and not 0 <= attempts <= plan["budgets"]["max_forwards"])
            or not 0 <= trace_bytes <= plan["budgets"]["max_trace_bytes"]):
        raise ValidationError("DIFF receipt failed its identity or budget check")
    if report["status"] != "completed":
        return None
    comparisons = report["behavior"]["comparisons"]
    count = plan["input_count"]
    if (attempts != 2 * count or identity.get("checkpoints") != plan["checkpoints"]
            or [item["input_index"] for item in comparisons] != list(range(count))
            or report["consumed"]["pairs_completed"] != count):
        raise ValidationError("completed DIFF receipt lacks the expected pairs or checkpoint digests")
    return {"verdict": ("matched-on-frozen-inputs" if all(x["within_tolerance"] for x in comparisons)
                        else "difference-on-frozen-inputs"),
            "comparisons": comparisons, "comparator": report["comparator"]}


def compare_adjacent(output_dir, *, root=HERE):
    started = time.monotonic()
    deadline = started + BUDGETS["timeout_seconds"]
    expired = lambda: time.monotonic() >= deadline
    lineage = _lineage(root)
    plans = _plan(root, lineage["snapshots"])
    rows = [{"steps": p["steps"], "status": "not-run", "actual_forward_attempts": 0,
             "retained_trace_bytes": 0, "diff_spec_sha256": p["pin"], "limits": p["budgets"]}
            for p in plans]
    result = {"schema": "noetome.ontogeny-fixture-comparison.v1", "scope": "local-only",
              "backend": "torch-tiny-mlp-v1", "device": "cpu", "dtype": "float64",
              "status": "partial", "lineage_sha256": LINEAGE_SHA256,
              "snapshots": lineage["snapshots"], "inputs_sha256": INPUTS_SHA256,
              "budgets": dict(BUDGETS), "edges": rows,
              "model_debt": ["Only the frozen synthetic inputs were compared; no general equivalence.",
                             "Data digests bind bytes, not producer claims, data use, training causality or mechanisms.",
                             "The admission deadline excludes unbounded OS I/O and may be followed by cleanup.",
                             "An interrupted DIFF worker may leave the actual attempt count unknown."]}
    output, fd = _fresh_directory(output_dir)
    observations = []
    reserved = 0
    try:
        try:
            for plan, row in zip(plans, rows):
                _lineage(root)
                if expired():
                    result["reason"] = "aggregate deadline exhausted before next edge"
                    break
                reserved += plan["budgets"]["max_forwards"]
                row.update(status="admitted", actual_forward_attempts=None)
                report = run_behavioral_diff(plan["path"], output / plan["name"],
                                             expected_spec_sha256=plan["pin"], cancel_check=expired)
                observation = _edge_receipt(plan, report, row)
                _lineage(root)
                if expired() or observation is None:
                    result["reason"] = ("aggregate deadline exhausted" if expired() else
                                        report.get("reason") or f"DIFF edge {report['status']}")
                    if report["status"] in {"failed", "unsupported", "cancelled"} and not expired():
                        result["status"] = report["status"]
                    break
                observations.append(observation)
            else:
                result["status"] = "completed"
        except (ValidationError, OSError) as exc:
            observations.clear()
            result.update(status="rejected", reason=str(exc)[:512])
        for row, observation in zip(rows, observations):
            row["behavior"] = observation
        attempts = [row["actual_forward_attempts"] for row in rows]
        result["consumed"] = {"actual_forward_attempts": None if None in attempts else sum(attempts),
                              "known_forward_attempts": sum(a for a in attempts if a is not None),
                              "reserved_forward_attempts": reserved,
                              "trace_bytes": sum(r["retained_trace_bytes"] for r in rows),
                              "elapsed_seconds": time.monotonic() - started}
        with _open(fd, "comparison.pending") as stream:
            stream.write(_json(result))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace("comparison.pending", "comparison.json", src_dir_fd=fd, dst_dir_fd=fd)
        os.fsync(fd)
        return result
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, help="fresh directory for local replay receipts")
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    try:
        result = compare_adjacent(args.output_dir)
    except (ValidationError, OSError, ValueError) as exc:
        result = {"schema": "noetome.error.v1", "status": "rejected", "reason": str(exc)[:512]}
    sys.stdout.buffer.write(_json(result))
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
