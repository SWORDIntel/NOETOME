# Local CPU model iteration

Use this workflow to test a change on a reviewed, synthetic fixture before
considering any larger workload. Run from the NOETOME checkout on Linux as an
unprivileged user. The commands do not fetch inputs, use a remote service, or
publish evidence. Use a new output directory for each attempt; keep failed and
partial receipts rather than overwriting them.

```sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p .qualification/runs
run=$(mktemp -d .qualification/runs/cpu-iteration.XXXXXXXX)
```

## Controlled ablation

This separate tiny-MLP control requires an already installed, trusted PyTorch
CPU backend. If unavailable, mark this stage not run; do not substitute an
adapter-fit result. Run against these reviewed local inputs without changing
them between the digest check and execution:

```sh
sha256sum --check <<'SHA256' &&
378cf39afbf539db60fbe61f73516338482b7548633a7d35b01e8a561bc42239  examples/absolute_sum.causal.json
967bfa386941898001688f766f3218bf4ef9c8a102480e3a117abb96e252177b  examples/causal_control.model.json
79b641feefd4d511fca58eab99d5f95d22d50f3130893a620b890e72ece600a9  examples/causal_control.checkpoint.json
SHA256
python3 -B bin/noetome.py causal run --spec examples/absolute_sum.causal.json \
  --output-dir "$run/causal"
```

In `causal/result.json`, require `status: completed`, `scientific_outcome:
supported-on-heldout`, `selected_hypothesis: positive-x`, and 20 forwards.
For `positive-x` on the held-out input, require baseline `[4.0]`, candidate
ablation `[0.0]`, and sham, matched-strength irrelevant ablation, and restored
output all `[4.0]`. In `causal/trace.jsonl`, the irrelevant arm zeros hidden
channel 3 (from `1.0` to `0.0`) without affecting the output; unchanged output
alone is not sufficient evidence for that control. The wrong hypothesis has
no held-out effect. This ablation does not select a target for the separate
adapter fixture.

## Fit an adapter without changing the base

Use the reviewed synthetic plan, not arbitrary model or dataset files. The
plan pins the local model and checkpoint, the separate training and held-out
rows, the adapter recipe, the acceptance threshold, and the execution budgets.
For a different authorized plan, use a digest retained at review time, not one
computed from a plan of unknown provenance.

```sh
spec=examples/cpu_iteration.spec.json
spec_sha256=7c79454dd92eff26b8e7d08c45a5db52d7832f2df65c3f7992a4c70880f5a503
python3 -I -S -B bin/noetome.py lora fit --spec "$spec" \
  --expected-spec-sha256 "$spec_sha256" --output-dir "$run/fit"
```

Require a completed fit with a separate `fit/adapter.json`. Retain its SHA-256
from the adapter receipt in `fit/result.json`; do not re-pin a file after an
unexpected change. Fit uses only the training rows for optimization, then
checks the held-out gate before writing the adapter. Still run the separate
reload below: the fit does not verify that another process can load it.

## Reload and evaluate on pinned held-out rows

Use a separate CLI invocation with the same plan pin and the adapter digest
from the completed fit. This reads the digest from the fit receipt, not the
adapter file being verified:

```sh
adapter_sha256=$(python3 -I -S -B -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    receipt = json.load(stream)
if receipt["status"] != "completed":
    raise SystemExit("fit did not complete")
print(next(item["sha256"] for item in receipt["artifacts"] if item["path"] == "adapter.json"))
' "$run/fit/result.json") &&
python3 -I -S -B bin/noetome.py lora evaluate --spec "$spec" \
  --expected-spec-sha256 "$spec_sha256" --output-dir "$run/eval" \
  --adapter "$run/fit/adapter.json" --expected-adapter-sha256 "$adapter_sha256"
```

In `eval/result.json`, require `status: completed`, `evaluation.quality_passed:
true`, and `forwards: {"train": 0, "held_out": 12}`. The plan requires at least
80% relative MSE reduction and exact baseline/sham/restored prediction parity
on the same ordered held-out rows. Both stages recheck the model and checkpoint
pins before reporting completion. Neither merges the adapter or writes a new
checkpoint; use the unchanged base without the adapter for baseline behavior.

## Interpret and retain the evidence

A completed run is not necessarily a quality pass. Check the individual
controls and the preset held-out threshold; don't select a training recipe
using the held-out scores. A reset is supported when restored predictions
match the baseline and the pinned base checkpoint bytes still match. Keep
input pins, result and trace receipts, and the unmerged adapter separately.
On a mismatch, preserve the rejected or partial output and start over in a
fresh directory only after resolving the cause.

This exercise only measures the reviewed synthetic inputs under the reported
bounds. It does not qualify arbitrary models, safetensors interchange,
GPU execution, production admission, or published evidence. A fixture
result is not a general claim about model quality or a discovered mechanism.
