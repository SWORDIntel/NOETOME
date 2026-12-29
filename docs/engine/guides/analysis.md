# Bounded local analysis

These commands apply only to `torch-tiny-mlp-v1`: a CPU float64 two-layer ReLU
MLP described by bounded JSON. They are not general transformer instruments.
Run commands below from the NOETOME checkout with optional PyTorch installed.
Metadata and validation work without torch. All command responses are JSON;
invalid requests and incomplete/unsupported execution return nonzero status.

## Execution boundary

`experiment run`, `diff run`, `causal run`, `causal patch`, `causal screen`, and
debugger execution commands use
one fresh POSIX worker for the whole job. The parent enforces the declared wall
limit and terminates/reaps the worker group on deadline or cancellation. A small
cleanup grace period follows the deadline. Internal Python backend/debugger
functions remain cooperative; call the supervised API/CLI for bounded jobs.
Cancellation is available through the Python supervisor callback or interrupt,
not a persistent remote status/cancel service.

This is **not a security sandbox**. It uses POSIX fork, assumes a trusted local
caller, and is not qualified for arbitrary threaded embedding, hostile plugins,
Windows, GPU, remote workers or cross-engine resource admission. The optional
KP15 bridge first interrupts the supervisor on its own timeout and bounds its
pipe drain; an escaped detached descendant can leave cleanup unconfirmed, which
is reported rather than claimed as successful cleanup. CPU execution uses one
torch thread. The low-level `run_worker(..., memory_bytes=N)` can apply
`RLIMIT_AS` and reports its enforcement state; this is a virtual-address-space
limit, not an RSS/cgroup guarantee. CLI jobs do not request a memory cap.

Killed jobs can retain partial evidence. For experiment, diff and causal runs,
a torn JSONL suffix is preserved in a `.interrupted` sidecar, while the named
JSONL artifact retains only complete object records and a supervisor terminal
event. `result.json` for experiment/diff/causal runs reports incomplete outcomes
rather than scientific success. Patch/screen also retain a terminal `result.json`
with no successful analysis when the worker is interrupted. Diff counters
may be unknown when interrupted; never interpret an incomplete comparison as
equivalence. A killed debugger operation can leave a partial output directory;
use a new directory and validate any retained state before reuse.

## Verify retained experiment evidence

```sh
python3 bin/noetome.py experiment verify --output-dir .qualification/runs/experiment-1
```

Run verification on a finalized, quiescent experiment directory. It checks the
length and SHA-256 of the declared trace, journal and any declared `.interrupted`
sidecars against `result.json`, with a 1 MiB cap per file. It does not run the
model, require PyTorch, or change the bundle. Pass `--expected-result-sha256 DIGEST`
using a digest retained independently to check the exact result bytes too. Without
that pin the receipt reports only agreement with the local manifest; neither mode
establishes authenticated provenance or validates trace semantics.

A successful read-back can report `experiment_status: partial` (or another
incomplete outcome). Exit zero means the bytes match, not that the experiment
succeeded. The receipt is local-only, not a QIHSE publication.

## Hidden-boundary debugger

```sh
mkdir -p .qualification/runs
python3 bin/noetome.py debug pause --model examples/absolute_sum.model.json --inputs 2 -3 --output-dir .qualification/runs/pause-1
python3 bin/noetome.py debug validate --state .qualification/runs/pause-1/state.json
python3 bin/noetome.py debug resume --model examples/absolute_sum.model.json --state .qualification/runs/pause-1/state.json
python3 bin/noetome.py debug fork --state .qualification/runs/pause-1/state.json --output-dir .qualification/runs/fork-1
python3 bin/noetome.py debug resume --model examples/absolute_sum.model.json --state .qualification/runs/fork-1/state.json --index 0 --scale 0
```

Use the `state_path` returned by pause/fork as authoritative. Pause performs only
the input layer and ReLU; resume performs only the output layer from saved hidden
activations. The baseline returns `[5]`; the scaled fork returns `[3]`. The parent
state remains unchanged. Debugger operations default to 30 seconds; override
with `--timeout-seconds` in `(0, 300]`.

State v2 binds model/checkpoint/backend/geometry and input identity, plus the
reported PyTorch version, CPU float64 layout and continuation/intervention
revision. Resume requires an exact runtime binding match; fork copies the
producer binding without loading PyTorch. Unbound v1 states are unsupported;
run `debug pause` again in a new output directory. The binding does not attest
to the binary build or guarantee cross-host equivalence.

The state's canonical SHA-256 checksum is **not authenticated provenance**: an
editor can recompute it.
For validate/resume/fork, pass `--expected-state-sha256 DIGEST` using the digest
retained independently from the pause/fork receipt to detect replacement by a
self-consistent modified state. This does not create a signature or trusted key.

## Behavioral diff

```sh
python3 bin/noetome.py diff validate --spec examples/absolute_sum.diff.json
python3 bin/noetome.py diff run --spec examples/absolute_sum.diff.json --output-dir .qualification/runs/diff-1
```

The example compares the model with itself as a negative control. A spec binds
baseline and candidate model manifests and a fixed JSON input file by SHA-256,
requires compatible geometry/backend, and declares an absolute-max output
comparator with finite nonnegative tolerance. Change the candidate binding and
its digest to compare another compatible checkpoint. Tests include both a
planted regression and a function-preserving hidden-neuron permutation.

The report separates checkpoint/parameter differences from observed output
behavior. `equivalent-on-fixed-inputs` is limited to the declared inputs and
tolerance; it is not a proof of global equivalence or causal attribution.
At most 128 inputs and 256 forward allocations are accepted. Output artifacts
are `diff.jsonl` and `result.json`.

## Controlled causal workbench

```sh
python3 bin/noetome.py causal validate --spec examples/absolute_sum.causal.json
python3 bin/noetome.py causal run --spec examples/absolute_sum.causal.json --output-dir .qualification/runs/causal-1
```

The spec freezes distinct selection and held-out inputs, candidate/irrelevant
hidden-unit interventions, output metric, thresholds and budgets. Every input
runs baseline, sham, candidate, irrelevant control and restored baseline.
The candidate and irrelevant control must use the same non-no-op scale factor on
different hidden units; a weaker scale could make an output-relevant control look
neutral. Matching the scale factor does not imply equal activation magnitudes.
The causal example uses `causal_control.model.json`, whose fourth hidden channel
activates on both declared inputs but has zero output-layer weight: scaling it
changes the hidden state without changing the output. An inactive irrelevant
intervention is **not** an independent control and yields an inconclusive outcome.
Candidates are selected from selection observations; held-out observations
challenge the selection. All forwards, including controls, consume the budget.
At most eight hypotheses and eight inputs per split are accepted, with at most
256 forwards per job; insufficient budgets produce partial evidence.

The example's positive-x hypothesis is supported on its declared held-out input;
the negative-x hypothesis is rejected. Ambiguous selection, broken controls and
contradictions lead to inconclusive/rejected outcomes. Completed execution may
therefore legitimately return a negative scientific outcome and exit zero: inspect
`scientific_outcome`, not only `status`. This is a planted fixture result, not
independent discovery or general mechanistic validation. Artifacts are
`trace.jsonl`, `journal.jsonl` and `result.json`; negative results are retained.

## GGUF layer surgery

```sh
python3 bin/noetome.py gguf-surgery validate --spec prune.json
python3 bin/noetome.py gguf-surgery run --spec prune.json --output-dir .qualification/runs/gguf-prune-1
```

A spec names one operation, a local GGUF file and explicit layer indices:

```json
{
  "operation": "gguf_prune_layers",
  "model_gguf": "resources/models/mtr124/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf",
  "drop_layers": [4, 9, 14, 19]
}
```

`gguf_prune_layers` removes whole decoder blocks (every `blk.{i}.*` tensor),
renumbers the survivors and decrements `{arch}.block_count`. Tensor payloads
are copied verbatim, so quantization (Q4_K_M, Q3_K_M, ...) is never re-encoded
and per-tensor quant type/quality is preserved exactly. MLP width changes are
outside this byte-preserving command: channels can share quantization blocks,
so width changes may require repacking or requantization and loader checks.
The Hugging Face `surgery` command supports width pruning on floating-point checkpoints.

The container codec is stdlib-only and fails closed: single non-split local
files only, no external expert weights, no LoRA adapters, GGUF v2/v3, every
tensor type must be in the bounded ggml block-size table, block-tensor
coverage must equal `0..block_count-1`, and the tensor layout chain
(aligned offsets, no gaps, bounded trailing bytes) must hold exactly. Execution
runs in a supervised worker with an RLIMIT_AS bound and streams tensor data in
chunks. Receipts retain input/output SHA-256, byte/element/layer deltas and
explicit `model_debt`; the pruned file lands in
`<output-dir>/pruned_model/<stem>.pruned.gguf` beside `result.json`.
`general.name` / `general.size_label` metadata are copied verbatim and may no
longer describe the pruned size. Layer removal changes model behavior: a
pruned GGUF requires downstream task evaluation (for MTR-124, the re-execution
naming gate and updated SHA-256 pins in `config/mtr124_local_models.json`)
before promotion. The KP15 bridge exposes this as
`NoetomeBridge.gguf_surgery_validate` / `gguf_surgery_run`.

## Adapted Ablation methods (tiny-model subset)

The operator-owned [Ablation source](https://github.com/SWORDIntel/NOETOME)
provides the methods: `neuron_ranking.py`'s relative KEEP/DROP mean-absolute
activation screening and `stage4c_causal.py`'s clean/corrupted activation
patching. NOETOME has independent, fixture-specific implementations in
`runtime/screening.py` and `runtime/patching.py`; it does **not** import or
require `aegis_lab`. These are **not** transformer, tokenizer, SAE, or whole-model
path-patching adapters.

From the standalone checkout with optional PyTorch installed:

```sh
mkdir -p .qualification/runs
python3 bin/noetome.py causal screen --model examples/causal_control.model.json --spec examples/causal_control.screening.json --top-k 2 --output-dir .qualification/runs/screen-1
python3 bin/noetome.py causal patch --model examples/causal_control.model.json --spec examples/causal_control.patching.json --output-dir .qualification/runs/patch-1
```

Output directories must be fresh children of existing directories; `..` in the
output path is rejected. Both commands use the whole-job supervised worker and
atomically retain `result.json`, with `spec_sha256`, cleanup state,
`model_debt` and `publication.state=local-only`. `screen` uses 1–8 disjoint
KEEP vectors and 1–8 DROP vectors, a pinned model/checkpoint, and optional
`--top-k` (up to hidden width). Its two ranked lists are **correlational
screening** and KEEP-enriched negative-control candidates, not causal effects or steering doses. Dead ReLU
channels are valid; an entire zero-activity group is uninformative and rejected.
`patch` uses 1–8 disjoint clean/corrupted pairs, a pinned model, a relevant and
distinct control channel, an output coordinate, and a preflight forward budget
(8 backend calls per pair). Larger geometry/pair combinations fail preflight
when their conservative serialized result would exceed the 65 KiB worker reply
ceiling. Its signed restoration ratio is reported only if
the intervention and irrelevant control both engage, the control is
output-neutral, sham/restored outputs match corrupted baseline and the
clean/corrupted output contrast is nonzero; otherwise the row abstains. There
is no global causal verdict. The example's output-disconnected fourth channel
is engaged but output-neutral. Neither command downloads models or writes QIHSE.

## Integration and deferred work

`bin/kp15ctl noetome` forwards these commands in KP15. The typed Python
`NoetomeBridge` retains its existing experiment methods and accepts old and new
strict capability envelopes; it does not expose extra debugger/diff/causal methods.
No QIHSE publication, listener, website or training dependency is introduced.
Mobile Android/iOS documentation rendering remains a future private-site requirement.
