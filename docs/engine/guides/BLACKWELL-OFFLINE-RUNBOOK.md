# Offline runbook for the mixed 2+2 Blackwell host

**Status: CPU fixture and offline planning only; no GPU job is approved or admitted.**
The expected two-plus-two mix is a planning input, not an inventory observation.
This runbook has no launch, install, model-download, network or service step.
Run the CPU example from the NOETOME checkout with an already available trusted
PyTorch installation. If unavailable, record `unsupported` and keep the CPU
replay gate open. Use only synthetic or reviewed benign workloads.

## 1. Rehearse reversible ablation on CPU

```sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p .qualification/runs
run=$(mktemp -d .qualification/runs/bw-cpu.XXXXXXXX)
python3 -B bin/noetome.py causal validate --spec examples/absolute_sum.causal.json &&
python3 -B bin/noetome.py causal run --spec examples/absolute_sum.causal.json --output-dir "$run/causal"
```

The pinned fixture is `torch-tiny-mlp-v1`, CPU float64. Inspect `result.json`
and `trace.jsonl`: the selection and held-out inputs are distinct; each
candidate is compared with the same input's baseline, sham, matched-strength
irrelevant intervention and restored baseline. Expected: `completed`,
`supported-on-heldout`, hypothesis `positive-x`, 20 forwards, and unchanged
sham, irrelevant-control output and restored output. The irrelevant channel must
actually be perturbed. A failed control, partial run or reset mismatch is not
success. The result is evidence on this fixture, not a discovered mechanism or
a safety claim. Three fresh unprivileged A→B→A replays with sham and verified
reset are required before promoting candidate findings; one smoke run is not
that gate. See [bounded analysis](analysis.md) for the execution limits.

## 2. Rehearse adapter fit and paired evaluation on CPU

After step 1, use the same outer run directory with a new `lora` subdirectory:

```sh
python3 -B bin/noetome.py lora fixture --output-dir "$run/lora"
```

This built-in rank-one regression fixture accepts no external model or dataset.
Check for `completed` and `planted-effect-observed`, a lower held-out MSE for the
adapted arm, exact baseline parity for restored and sham arms, and equal base
hashes before and after fit. This fixture emits `adapter.json`; safetensors
interoperability, real model quality and GPU execution remain unqualified.

For a later workload, use a pinned, reviewed local base checkpoint, reviewed
local dataset bytes, and disjoint train/eval splits. Bind architecture, dtype,
seed, adapter rank/target, step cap, metric, acceptance threshold and input
digests before training. Keep the base read-only and verify the digest again afterward. Write
only an unmerged adapter in safetensors format to a new run directory. Do not
execute producer or model-repository code or load pickled weights. Missing,
unsupported or unverified inputs block the run; do not fetch replacements.

Evaluate the base and adapted model on the same pinned held-out examples, in
identical order with the same preprocessing and comparator. Retain baseline and
candidate scores, paired differences and per-example failures separately from
any pass/fail criterion. Do not make a gain claim from training loss, or mix
this evaluation with the ablation arms. Preserve result, trace, adapter,
budgets, runtime identity and status in caller-selected durable storage; verify
artifact lengths and SHA-256 against an independently retained receipt or pin.
A byte match is not a successful run, authenticated provenance, or QIHSE
publication. Keep interrupted results and their status; start any rerun in a
new directory.

On Linux/POSIX with directory-relative file-descriptor support, create a
receipt over the finalized CPU ablation files without clobbering an existing
receipt, then compare to the receipt digest retained
independently (`RECEIPT_SHA256`). Select actual artifact names for other runs.

```sh
(set -C; PYTHONPATH=src python3 -B -m noetome.runtime.offline_receipts build \
  --root "$run" --artifact causal/result.json --artifact causal/trace.jsonl \
  --artifact causal/journal.jsonl > "$run/causal-receipt.json")
PYTHONPATH=src python3 -B -m noetome.runtime.offline_receipts verify \
  --root "$run" --receipt causal-receipt.json --expected-receipt-sha256 "$RECEIPT_SHA256"
```

## 3. Prepare the four-card host without launching

1. **Inventory.** Start from an operator-provided, fresh, local snapshot of
   each GPU's UUID, PCI bus ID, exact reported name, total and free VRAM, and
   power limit. Retain its digest, capture time, host and driver/runtime
   context. Cross-check observed devices and the expected 2+2 mix. Do not infer
   model identity, capacity, P2P, PCIe bandwidth or interconnect from the family
   name or slot order. Missing/stale telemetry or inconsistent IDs stop placement
   review. This runbook does not obtain host telemetry itself.
2. **Estimate one job on one GPU.** Bind the estimate to the frozen workload and
   runtime, not just parameter count. Include resident base bytes by layout/dtype,
   adapter parameters and gradients, optimizer state, worst-case activations,
   temporary workspaces and allocator headroom; include cache if the workload
   uses one. Bound host RAM, disk, wall time, steps/forwards, power/thermal limits
   and concurrent work separately. Keep estimates, not measured peaks, labeled
   as such. Compare the full device estimate with free capacity on one UUID;
   do not sum VRAM or assume memory sharing, P2P, sharding or speedups. If one card
   cannot fit, reduce the scope and re-estimate, or defer. Do not retry on the
   other cards or silently offload to host memory.
3. **Review and stop.** Choose at most one candidate UUID; leave the other three
   idle for the first proposed pilot. Retain an offline approval packet binding
   host, GPU UUID, inputs, runtime, estimate, limits and output path to one job.
   Confirm cooling/power and that a separate admission mechanism can reserve
   the specified budget. A placement candidate, digest match or locally
   validated decision record is not approval, admission or a lease. Require
   explicit operator approval for that exact job and renewed review after any
   change or stale snapshot. Record absent/denied/expired decisions as **no-go**.
4. **Only a separate approved procedure may launch.** Before requesting even a
   single-device smoke, verify the exact backend/driver/architecture and safe
   local loader on the target via separately authorized qualification. Require
   a bounded runner and evidence of cancellation, cleanup and no base mutation;
   do not assume CPU supervisor behavior transfers to CUDA. Abort on unexpected
   allocation, device mismatch, failed reset, or integrity mismatch and retain
   partial evidence. The four-card host remains unqualified until measured;
   this plan does not establish concurrency, scaling, or a production schedule.

### Offline checks from this checkout

The inventory and placement commands read only a saved headerless CSV in
`csv,noheader,nounits` form, with columns
`uuid,pci.bus_id,name,memory.total,memory.free,power.limit`. The inventory
hash pin is separate from freshness: independently review the capture time and
host even when the pin matches. The [budget guide](gpu-budget.md) defines the
estimate specification; `examples/gpu_budget.synthetic.json` is for fake-data
rehearsal, not for a host approval packet.

```sh
# Set SNAPSHOT, SNAPSHOT_SHA256 and ESTIMATE_SPEC to reviewed local inputs.
python3 -B bin/noetome.py gpu inventory --snapshot "$SNAPSHOT" \
  --expected-snapshot-sha256 "$SNAPSHOT_SHA256"
PYTHONPATH=src python3 -B -m noetome.runtime.gpu_budget --spec "$ESTIMATE_SPEC"
# After estimate review, copy estimated_peak_device_bytes to PEAK_BYTES.
python3 -B bin/noetome.py gpu plan --snapshot "$SNAPSHOT" \
  --expected-snapshot-sha256 "$SNAPSHOT_SHA256" --estimated-peak-device-bytes "$PEAK_BYTES"
# Set PLAN and DECISION to local packet files per the GPU job plan guide.
PYTHONPATH=src python3 -B -m noetome.runtime.gpu_job_plan --plan "$PLAN" --decision "$DECISION"
```

See the [GPU job plan guide](gpu-job-plan.md) for packet fields. Omit
`--decision` to record `decision-missing` instead of supplying a placeholder.
An estimate outside the declared caps, an unknown/insufficient memory report,
or any no-go decision means stop. Even `decision-record-matches` only confirms
structural consistency against the exact plan bytes: decision authority and
referenced input contents must still be checked independently, and
`launch_authorized` is always false.
