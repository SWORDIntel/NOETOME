# NOETOME architecture

Status: local CPU fixture implemented; broader architecture proposed.
The current slice supports only a two-layer ReLU MLP, hidden-channel scaling,
local bounded evidence and replay, one hidden-boundary pause/resume/fork, behavioral
diff and controlled causal trials. See [the implemented analysis slice](guides/analysis.md).
Advanced instruments, services, general-model resume/fork and neural leases remain design requirements.
Source observations and their limits are recorded in [SOURCES.md](SOURCES.md).

## 1. Ownership and reuse

NOETOME owns neural execution observations, experimental interventions, candidate
mechanisms and their validation. The `noetome` analysis package is a peer of
`aegis_lab`: its core does not import the surgery toolkit. `nebius` and
`VectorReVamp` remain external artifact producers. METHRA retains suite resource-policy
ownership; QIHSE retains authoritative storage; KEYSTONE retains derived
retrieval. NOETOME's EXPERIMENT chooses the next scientific experiment, not the
host's resource allocation or arbitrary shell commands. Its ATLAS manages
mechanism records, not a second database.

Current packaging: one `aegis-lab` distribution, both Python packages and all
four entry points. The first analysis adapter is `torch-tiny-mlp-v1`; broader P0 work selects
and pins model-execution backends on their actual
inspection, intervention and state-management capabilities. Reuse qualified
framework facilities and KP15 infrastructure before authoring missing analysis
logic; do not route through or copy the Ablation intervention implementation.
No existing backend is assumed to provide resumable debugging or decompilation.

The unified repository retains `aegis_lab` as the model surgery toolkit, not
as a required backend for the lightweight `noetome` core. KP15's separate
`training/` area contains optional infrastructure and synthetic data tools;
none is part of this distribution's execution path.

The handoff is artifact-only: immutable dataset/checkpoint manifests with source,
producer/version, seeds, hashes, split identities and validation receipts.
NOETOME validates and imports reviewed artifacts without executing producer code.
Its minimal fixtures and core tests must work without any training tool or
cloud access. Do not advertise optional producer capabilities as implemented
NOETOME capabilities.

## 2. Directory layout

The layout mixes implemented local components and **proposed** future components.
Present: package/CLI, contracts, `adapters/torch_backend.py`, `runtime/session.py`,
`runtime/execution.py`, `runtime/debugger.py`, `runtime/diff.py`, `runtime/causal.py`,
`datasets.py`, examples and tests. Other instrument, general state/resume, integrations
and ATLAS paths below remain proposed. Create them only with their implementation.

```text
NOETOME/                            # standalone root; suite/NOETOME when pinned
├── README.md                         # present: entry point and status
├── docs/engine/                      # present: analysis documentation
│   ├── ARCHITECTURE.md
│   ├── INTEGRATION.md
│   ├── ROADMAP.md
│   └── SOURCES.md
├── pyproject.toml                    # present: package and local CLI
├── dependency-lock.json              # future: qualified backend/dependency hashes
├── src/aegis_lab/                    # preserved model surgery toolkit
├── src/noetome/
│   ├── cli.py                        # headless typed requests; no web UI
│   ├── contracts.py                  # shared validation, not per-tool copies
│   ├── runtime/
│   │   ├── session.py                # lifecycle, cancellation, event journal
│   │   ├── state.py                  # snapshot/fork/resume compatibility
│   │   └── capabilities.py           # backend × operation qualification
│   ├── adapters/
│   │   └── torch_backend.py          # present: tiny ReLU MLP only
│   ├── instruments/
│   │   ├── trace.py
│   │   ├── debug.py
│   │   ├── tomograph.py
│   │   ├── circuit.py
│   │   ├── diff.py
│   │   ├── fault.py
│   │   ├── ontogeny.py
│   │   ├── graft.py
│   │   └── decompile.py
│   ├── experiment/
│   │   ├── controller.py             # bounded hypothesis competition
│   │   └── validation.py             # controls, holdouts, replication gates
│   ├── atlas.py                      # evidence records + derived index mapping
│   └── integrations/
│       ├── leases.py                 # METHRA-owned admission translation
│       ├── qihse.py                  # authenticated client, verified receipts
│       └── keystone.py               # rebuildable derived index
├── schemas/                          # future: versioned JSON Schema contracts
├── experiments/                      # future: declarative recipes, no weights
│   ├── contextual_hysteresis.json
│   └── model_organism.json
├── tests/                            # present: local contract and fixture qualification
└── tools/                            # future: fixture/export/qualification tools
```

No `models/`, giant tensors, run outputs or duplicated upstream source in this
package. At repository root:

- `corpus/NOETOME/<experiment-id>/`: local models/fixtures, bounded activation
  chunks, interventions, checkpoints and scientific reports; immutable inputs.
- `state/noetome/<run-id>/`: operational events, worker logs and resumable run
  records pointing to evidence by digest; no conflicting authoritative copy.
- `Samples/` plus authenticated QIHSE: promoted sample evidence where applicable.
- `state/campaigns/<target>/`: only work actually concerning a named external
  target; historical planning evidence belongs in `corpus/NOETOME-PLANNING/`.

## 3. Instruments and dependencies

This table describes the research roadmap, not shipped command names. Local
hidden-activation capture, scale and A→B→A are a narrow TRACE/FAULT precursor;
the richer operations and qualification gates below are not established.

| Instrument | Responsibility / main output | Reuse / new work | Qualification gate |
|---|---|---|---|
| TRACE | Token/layer/head/expert/feature observations; chunked tensor traces | Qualify framework capture hooks; implement bounded traces and stable coordinates | No-intervention output matches baseline; trace ceiling enforced |
| DEBUG | Logical breakpoints, inspect, fork, patch, continue | NOETOME intervention lifecycle and backend-specific resumable state | Unmodified resume matches uninterrupted execution; fork branches cannot contaminate each other |
| TOMOGRAPH | SAE/crosscoder/transcoder/probe representation maps | Qualify independent decomposition adapters and reconstruction measurement | Reconstruction error, context dependence and intervention effects measured on holdouts |
| CIRCUIT | Candidate neural causal graph, then challenged mechanism | Implement exact patching, controls, bounded search and scrubbing over the qualified backend | Gradient attribution is screening only; exact interventions and counterexamples required |
| DIFF | Functional differences between immutable checkpoints | Model-bound checkpoint manifests, paired evaluation and alignment maps | Separate tokenizer, architecture and quantization effects from mechanism change |
| FAULT | Perturbation response and compensation reports | Implement reversible scale/clamp/projection/replacement; qualify cache/router faults separately | A→B→A recovery, dose controls and bounded fault scope |
| ONTOGENY | Mechanism history across training snapshots | Compose DIFF/CIRCUIT over ordered checkpoints | Bind training step/order and dataset lineage; missing checkpoints remain gaps |
| GRAFT | Donor→recipient mechanism-transfer experiment | Compose DIFF alignment with separately validated preview/apply/rollback | Begin same architecture; dependency/compatibility checks and independent recipient tests |
| DECOMPILE | Executable mathematical/program approximation | New reconstruction research using validated circuits and known-algorithm organisms | Held-out intermediate/output equivalence within declared domain/tolerance; no whole-model equivalence claim |
| EXPERIMENT | Hypothesis registry, trial selection, budgeted execution | KP15 provenance plus NOETOME hypothesis, audit and resumable-decision logic | Frozen splits, counters surviving resume, negative outcomes retained |
| ATLAS | Mechanisms, dependencies, counterexamples, replication records | QIHSE record mapping + KEYSTONE derived search | Search hits never upgrade evidence status; index can be rebuilt from authoritative records |

Contextual hysteresis is a recipe using TRACE/DEBUG/DIFF/CIRCUIT, not a twelfth
engine. Counterbalance initial A/B histories, repetition, position, decisive
correction and previously generated tokens. Compare establishment and reversal
thresholds; use matched token-frequency/recency controls before attributing
persistence to internal representations.

## 4. Shared contracts (implemented subset and proposed extensions)

`contracts.py` is authoritative for current `noetome.model.v1`,
`noetome.checkpoint.v1` and `noetome.experiment.v1` fields. Model geometry is
`input_size/hidden_size/output_size`; checkpoints contain dense `w1/b1/w2/b2`.
Experiments bind a model by SHA-256, one finite input vector, hidden scale,
forward/trace/deadline budgets and 1..3 repetitions. Unknown fields fail closed.
The table below specifies broader future contracts, not additional accepted
fields in the current v1 schemas. Local results do not contain authenticated
tenant/storage receipts. Dataset validation is an optional artifact-only consumer.

Use JSON for small records and bounded, non-executable tensor chunks for arrays.
Do not inline activations in RPC, logs, prompts or KEYSTONE documents.

| Contract | Required information |
|---|---|
| `noetome.capabilities.v1` | Engine/dependency digests; backend and device; supported operations/coordinates/dtypes; qualification evidence; unsupported reasons |
| `noetome.model.v1` | Hashes of weight shards, config, tokenizer, adapter and preprocessing assets; architecture; geometry; dtype/quantization; license/origin |
| `noetome.experiment.v1` | Claim, competing hypotheses, dataset split digests, interventions, metrics/thresholds, controls, budgets and required capabilities |
| `noetome.trace.v1` | Model/runtime binding, run and branch IDs, token coordinates, hook identity, tensor shape/dtype/axes, ordered chunk references and bounds |
| `noetome.state.v1` | Complete resume state, parent/branch digest, safe execution boundary, backend compatibility, tensor references and state checksum |
| `noetome.intervention.v1` | Target identity, operation/units, calibration, scope, parent model/state, geometry checks, reversible delta and baseline reference |
| `noetome.circuit.v1` | Model-bound nodes/edges with evidence type, intervention references, effects/uncertainty, tested domain and counterexamples |
| `noetome.result.v1` | Request/run/attempt IDs, execution status, scientific outcome, metrics, consumed budgets, artifact manifest and `model_debt` |
| `noetome.mechanism.v1` | Claim plus compatible checkpoints, dependencies, disconfirming results, independent replication and explicit evidence status |

Common envelope: schema version, producer revision + dirty-tree/source digest,
principal/tenant, timestamps, input/parent digests, runtime identity, artifact
references and output limits. Unknown versions fail explicitly. Hash algorithm
is part of every identity; never label a SHA-256 digest as BLAKE3.

Bind neuronal coordinates to checkpoint, layer/module, tensor axis and semantic
site. A gated-MLP channel is not a residual-stream coordinate. A feature ID also
binds its decomposition model, training data and alignment. Circuit graph edges
have distinct types: observed association, attribution candidate, tested
intervention and replicated causal effect. None becomes a native CFG edge.

Separate three statuses:

- Execution: queued/running/paused/completed/partial/cancelled/failed/unsupported.
- Scientific outcome: supported/refuted/inconclusive/not-tested, with domain and
  thresholds; a completed run can refute its hypothesis.
- Publication: local-only/pending/published/failed; a local result does not imply
  durable QIHSE storage or independent validation.

Keep mechanism evidence stages separate: proposed → screened → intervention-
validated → independently replicated. Retractions and contradictory evidence
create linked revisions; do not overwrite old results. Budget exhaustion,
unsupported kernels and missing state produce explicit `model_debt`, never
success-by-default or a claim that a model is safe.

## 5. Debugger state and execution

Implemented backend: one eager CPU two-layer ReLU MLP model organism,
batch size one, inference-only; no transformer support. Capability discovery must not load model weights.
Compiled graphs, fused attention, distributed inference, speculative decoding,
quantized formats and architecture-specific MoE routing remain unsupported until
separately qualified. Format inventory is not runtime support.

No resumable snapshot is implemented. A future snapshot must bind or capture:

- Immutable weights/config/tokenizer/adapter and environment versions.
- Residual and necessary live intermediates at a named resumable boundary.
- KV cache, attention masks, positions/RoPE offsets and generated token history.
- CPU/device RNG states, sampling parameters and sampler state.
- Routing decisions and model-specific recurrent/expert state where applicable.
- Pending interventions, hook ordering, branch ancestry and consumed budgets.

A Python hook that captures an activation does not automatically make execution
resumable. Start at qualified token/layer boundaries with an explicit backend
continuation API; do not serialize Python stacks. Label rerun-from-start replay
as replay, not resume. Restore hooks and state on success, exception, cancellation
and timeout. Copy-on-write or isolated copies must prevent cross-branch aliasing.

Use an append-only run journal, monotonically increasing events and idempotency
keys. Distinguish experiment restart, worker restart and inference resume.
Validate all bindings before resuming; interrupted artifact publication remains
incomplete until manifest/chunk hashes verify. Cancel cooperatively at safe
boundaries, then terminate the owned worker after a bounded grace period;
retain partial evidence and invalidate any incomplete snapshot.

## 6. Experimental validity and resource policy

Freeze discovery/search/held-out splits before candidate selection. Record
pairing, seeds, sample count, uncertainty, metric definitions and multiple-search
selection effects. Use baseline, matched random/magnitude controls, reverse
intervention, preservation workloads and independent replication. Replaying
three times is a reproducibility gate, not statistical significance.

Before a candidate finding is promoted, meet KP15's 3/3 clean-room replay under
an unprivileged identity with verified A→B→A reset. A snapshot hash alone is not
proof that caches, RNG, hooks and mutable model state were restored. Preserve
negative, refuted, failed and inconclusive trials in ATLAS with appropriate status.

All passes count toward one persisted budget: calibration, screening, controls,
validation, replay and retries. Track forward and backward passes separately,
tokens, wall time, peak RAM/VRAM, trace bytes and output bytes. Check admission
before expensive work; no hidden retry resets. CPU worker and BLAS/torch thread
counts share the suite ceiling (at most half host cores). A budget field is not
OS enforcement: require process/cgroup/device admission and cancellation tests.
METHRA's native instruction budget is not a neural forward-pass budget.

Estimate trace memory before capture from tensor shape × dtype bytes × selected
sites × token count × branches; include activation/cache duplication and allocator
headroom. Stream selected chunks with backpressure. Do not capture every layer
and token by default. GPU leases need explicit device identity and VRAM capacity;
until qualified, stay CPU-only rather than claiming a working GPU scheduler.

## 7. Trust boundaries

Treat checkpoints, adapters, recipes, generated model text and retrieved records
as data. Disable arbitrary remote model code and executable deserialization by
default; bound archive expansion, tensor geometry, paths and output sizes. Use
reviewed local assets, non-executable tensor formats and an unprivileged worker.
Downloads and model/plugin execution are separate explicit operations.

Never let generated hypotheses change permissions, extend budgets, execute shell
commands, fetch arbitrary targets or publish a candidate checkpoint as deployed.
Keep original models immutable; use separate candidate outputs and refuse
implicit overwrite. The experimental controller is bounded local scientific
automation, not autonomous offensive orchestration.

No new listener is required. If a later headless service is justified, default to
loopback or explicitly scoped LAN, authenticate before dispatch, and keep principal
and storage authorization separate from the scientific claim. Training services
remain optional, outside the NOETOME runtime and appliance dependency set.
