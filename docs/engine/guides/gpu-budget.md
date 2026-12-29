# Estimate an offline, single-device job

```sh
python -B -m noetome.runtime.gpu_budget --spec examples/gpu_budget.synthetic.json
```

This is an offline calculator, not a launcher, hardware probe, throughput forecast,
placement decision, approval receipt or admission check. The example describes no
real device. Run from an environment with NOETOME available (`PYTHONPATH=src` for an
uninstalled checkout). Retain the JSON output in an operator-selected durable
folder if another step needs to bind it. The output identifies the **exact input
bytes** by SHA-256; it does not verify the assumptions, asset hashes, license or
identity of the operator. No model, tokenizer or dataset is loaded.

## Specification

Use the exact JSON fields in the [synthetic example](../../../examples/gpu_budget.synthetic.json).
`basis` is `synthetic` for fixtures or `operator-estimate` for reviewed assumptions.
Use integers (not floats, booleans, null, or byte/time strings). An `attempt` is a
full independent replay, including its controls; declare all intended attempts
(up to 32). No automatic retries are included. Estimate jobs individually; the
calculator does not schedule work across or within the four GPUs.

- `controlled-ablation` counts five passes per attempt over identical declared
  observation inputs: baseline, sham, candidate, matched control, restored.
  Set `fit` to `null`. These counts do not show that a real intervention was
  reversible or its controls were matched.
- `adapter-fit-eval` adds a `fit` block with `examples`, `microbatch`,
  `padded_sequence_tokens`, `millis_per_batch`, `additional_device_bytes`,
  `epochs`, `gradient_accumulation` and `artifact_bytes_per_batch`. It counts a
  from-scratch adapter fit per attempt, one backward per training microbatch,
  and base/adapter evaluation on the same declared held-out examples. The model
  assumes no dropped tails: batches round up, and each epoch flushes any partial
  optimizer group. `backward_batches` is reported and bounded by total forward
  batches; it is not an independent cap. Recomputations, repeated evaluations,
  generation/decode and overlapping work are not modeled.
- Padded token slots charge every batch at full microbatch and sequence length,
  including the final partial batch. `millis_per_batch` is caller-estimated
  elapsed time per full batch (include backward and optimizer work for fit);
  `setup_millis_per_attempt` covers non-batch work such as setup, resets, flush
  and teardown. No time estimate is derived from a product name or power limit.
- Disk bytes charge actual observation rows, fit artifacts per batch and fixed
  bytes per attempt. Budget journals, serialization, checkpoints and temporary
  files in these declared estimates; fit artifact bytes per batch may be zero.
- For device memory, enter shared *resident* bytes (e.g., the frozen base and
  persistent buffers), a positive reserve for uncertainty, and the **additional
  live bytes** per phase. Include the worst overlapping live allocations:
  activations, scratch/allocator overhead, intervention copies, adapter weights,
  gradients and optimizer state where present. If fit retains state while
  evaluating, charge that state under `observations` too. The peak is the max
  phase, never the sum of memory across attempts, phases or cards. Set the peak
  cap no higher than the reviewed allowance for one exact device, not advertised
  total VRAM or a sum of free memory.

An exit of `0` means all arithmetic estimates are within the declared `caps`
(equality is allowed); `1` reports every exceeded cap; `2` rejects invalid input.
None of these outcomes runs or admits work. If targeting the mixed full-power
and Max-Q host, reconcile this planning output separately with fresh per-device
inventory, asset/license review, cost and an operator-approved plan. Unknown
free memory, topology, or runtime/resource support stays unknown; passing fake
arithmetic does not waive any prerequisite or show model fit on either variant.
