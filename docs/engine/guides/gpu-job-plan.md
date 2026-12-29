# Check an offline GPU job plan

This check never loads a model, contacts a host, probes a GPU or starts a job.
It compares two local JSON records. **Exit 0 means the decision record matches
structurally, not that the job is authorized or a device is reserved.** Never
chain the check to a launcher. NOETOME does not authenticate the approver,
check revocation, verify the referenced artifacts, or enforce any resource cap.

From an existing NOETOME installation (or prefix the command with
`PYTHONPATH=src` at the root of an uninstalled source checkout):

```text
python -B -m noetome.runtime.gpu_job_plan --plan PLAN.json [--decision DECISION.json]
```

The check prints JSON to stdout: `decision-record-matches` (exit 0), or one of
`decision-missing`, `decision-plan-mismatch`, `decision-denied`,
`decision-expired`, and `synthetic-plan-only` (exit 1). Malformed or unreadable
input is an error on stderr (exit 2). `authority_verified`,
`referenced_artifacts_verified`, and `launch_authorized` are always `false`.

## Freeze and review the plan

The input is a regular UTF-8 JSON file (max 8 KiB, exact fields, no duplicate
keys). Use these fields:

| Key | Meaning |
|---|---|
| `schema` | `noetome.gpu-job-plan.v1` |
| `kind` | `ablation`, `adapter-fit`, or `paired-eval` |
| `gpu_uuid` | One full physical `GPU-` UUID with lowercase hex and standard hyphens; never a device index or list |
| `inventory_kind` | `synthetic` for practice; `operator-capture` only for separately verified, host-bound operator evidence. The label is declared, not established by this tool. |
| `inventory_sha256` | SHA-256 of the exact inventory evidence bytes, including or independently bound to capture provenance (host, time, device). |
| `estimate_sha256` | SHA-256 of the exact single-device placement estimate and its assumptions. |
| `workload_sha256` | SHA-256 of a frozen workload manifest that identifies the target host, runner + revision, exact configuration, pinned model/data/eval inputs, output destination, and allowed operation. |
| `budget` | Object with `estimated_seconds`, `max_seconds`, `estimated_usd_cents`, and `max_usd_cents`. Integers; time positive, cost nonnegative, each estimate at most its limit. |

All three digests use 64 lowercase hex digits. The declaration does not prove
that the blobs exist, the estimate is accurate, or the inventory is current.
Do not fabricate a zero cost if unknown: document the cost basis (including
any confirmed zero incremental cost) in the estimate. Include setup, controls,
checkpoints, evaluation and any allowed retries in the time/cost basis.

## Record separate operator signoff

Use stdout `plan_sha256` from a plan-only check to identify the exact plan
bytes. A fresh decision is needed after any edit, including reformatting.
An authorized operator must review this exact hash and verify the named evidence
before explicitly approving. Keep that approval in a trusted operator channel
or record, and use a local decision JSON as its index, not as proof of origin:

| Key | Meaning |
|---|---|
| `schema` | `noetome.gpu-job-decision.v1` |
| `decision` | `approve` or `deny` |
| `plan_sha256` | Exact-byte plan digest (64 lowercase hex digits) |
| `approval_ref` | Identifier of the external record (1–128 ASCII characters; begins alphanumeric, then alphanumerics or `_.:/-`) |
| `expires_utc` | UTC timestamp with whole seconds, e.g. `2030-01-01T12:34:56Z`; stale at or after that instant |

The decision file has the same file/JSON bounds as the plan. The verifier
uses the local clock and does not consume the record: repeat runs do not
imply a new approval or authorize a retry. A declared synthetic plan never
produces `decision-record-matches`.

## Handoff before any future launch

1. Recompute the referenced artifact digests from the reviewed bytes. Confirm
   the intended action and input trust, target host, selected physical UUID,
   capture freshness, free memory margin, and time/cost ceiling. Do not combine
   device capacities or assume P2P, shared memory, or topology.
2. Validate explicit approval in the trusted operator record independently of
   the decision JSON. If the device, evidence, workload, or limits drift, stop
   and replan/reapprove. No recorded match is a standing approval.
3. Use the resource owner's separate admission/lease and enforcement boundary;
   verify exclusivity, cancellation, and budget limits there. Retain the plan,
   decision and checker JSON as local planning evidence. No launch is in scope
   for this checker.
