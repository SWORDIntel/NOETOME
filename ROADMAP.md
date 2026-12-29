# NOETOME — Engineering and Research Roadmap

**Status:** proposed development programme; not a release manifest or experimental result. Existing capabilities are documented in [CAPABILITIES](docs/neurosurgery/CAPABILITIES.md), [QUALIFICATION](docs/neurosurgery/QUALIFICATION.md) and [OPERATIONS](docs/OPERATIONS.md). A phase is complete only when its acceptance evidence is committed or referenced by immutable artifact IDs. No dates or unmeasured speedup targets are assumed.

- [x] Assemble a local evolution candidate with peer `aegis_lab` and `noetome`
  packages, a unified offline-built wheel, the existing three toolkit entry
  points, and the new `noetome` entry point. See the [capability map](docs/engine/README.md).
- [x] Rehearse the combined tree in an isolated KP15 checkout with no separate
  Ablation checkout: 76 launcher/bridge tests and the pinned CPU replay and
  adapter reload passed.

## 1. Architectural contract

NOETOME starts as the existing all-in-one neural surgery kit and evolves towards a mechanistic reverse-engineering laboratory. Preserve the `aegis_lab` package, existing CLI commands, plan versions, adapter constraints and mandatory operator audits. New instrument names describe logical families, not installed commands. Keep PyTorch as the initial numerical reference. Do not replace working code merely to harmonise language choices with KP15.

```text
Local model + tokenizer + controlled workload
             |
     inventory / capability negotiation
             |
  typed tensor observation and intervention
             |
   TRACE / DEBUG / FAULT / TOMOGRAPH / CIRCUIT
             |
   DIFF / ONTOGENY / GRAFT / DECOMPILE
             |
   EXPERIMENT — budgets, competing hypotheses, controls
             |
   validated evidence envelope -> ATLAS
             |
   optional bridges: QIHSE | KEYSTONE | KP15 | METHRA
```

Observation, approximation and intervention must remain distinct. A trace is not a causal explanation; a causal effect is not a complete algorithm; a reconstructed algorithm is not universal equivalence. Preserve explicit unknowns, failed experiments and incompatible architectures. All edits occur on branches of experimental state or separate checkpoint outputs; the original is immutable.

### Shared contracts (proposed)

| Object | Required content |
| --- | --- |
| `noetome.model.v1` | Checkpoint/tree digest, tokenizer and config identity, architecture/adapter, runtime and dtype, original layer identities, supported operations |
| `noetome.site.v1` | Model ID, module/operation, layer, tensor role, shape, axes, position scope, hook timing, geometry revision |
| `noetome.trace.v1` | Ordered site observations, token and batch coordinates, tensor blob references, sampling/precision policy, truncation and unsupported sites |
| `noetome.state.v1` | Execution boundary, residual and cache references, positions/masks, RNG state where relevant, execution/config identity, replay class |
| `noetome.intervention.v1` | Typed operation, selectors, dose/units, source and target identities, order, reversible/structural flags, bounds, preconditions |
| `noetome.experiment.v1` | Hypotheses, competing explanations, input splits, controls, forward/token/time/memory budgets, stop rules, seed and metric specification |
| `noetome.result.v1` | Run and parent IDs, observed measurements, uncertainty, failures, artifact references, audit references, replay and qualification status |
| `noetome.mechanism.v1` | Candidate graph, operator semantics, supported domain, evidence per edge, counterexamples, unresolved obligations and replication records |

These names are new proposed envelopes, not existing schema versions. Canonicalize metadata deterministically; record tensor dtype, byte order, shape and exact byte digest. Do not reuse coordinates across edited checkpoints without a verified mapping. Large tensors stay in bounded, chunked data artifacts, not inline JSON. Raw prompts and activations are access-controlled; the public mechanism catalogue can expose redacted metadata only. A locally committed evidence manifest must work without external services. Reuse existing audited loaders, plan machinery and state interfaces where their contracts fit.

## 2. Delivery sequence

Dependencies are explicit; independent work may proceed in parallel. Research-grade capability is narrower than architecture-wide support. Every milestone below is planned unless separately evidenced.

| Phase | Work packages | Depends on | Exit gate |
| --- | --- | --- | --- |
| P0 | Baseline and qualification inventory | Existing toolkit | Frozen regression fixtures, audited existing workflows |
| P1 | Shared experiment substrate, TRACE | P0 | Reproducible bounded traces, no-op parity, verified input binding |
| P2 | DEBUG, FAULT, initial EXPERIMENT | P1 | Replay/fork parity, rollback and controlled fault evidence |
| P3 | TOMOGRAPH, CIRCUIT | P1–P2 | Held-out causal circuit and decomposition benchmarks |
| P4 | DIFF, ONTOGENY, contextual hysteresis | P2–P3 | Alignment controls, longitudinal and counterbalanced results |
| P5 | GRAFT, DECOMPILE | P3–P4 | Isolated transfer and executable reconstruction on known tasks |
| P6 | ATLAS, mature EXPERIMENT, KP15 bridges | P1 onward; full gate after P5 | Replayable evidence, authority separation, offline operation |
| P7 | Scale, hardware qualification and release | Qualified earlier slices | Measured scaling, regression budgets, reproducible release |

### P0 — Preserve and qualify the existing baseline

- P0.1 Inventory core and advanced CLI handlers, adapters, plan/selection versions, state backends, worker contracts and audit producers. Pin code, dependencies, tokenizer and model artifact identities.
- P0.2 Establish tiny deterministic fixtures for gated MLP, attention and supported MoE geometry; retain unsupported/fused architectures as explicit negative cases. Add at least one small local stock-HF checkpoint workflow when available.
- P0.3 Record baseline latency, peak RAM/VRAM, forward counts, task metrics, logit drift and reload behavior. Distinguish fixture tests from real-model qualification.
- P0.4 Reuse the existing KEEP/CHANGE/DROP and independent validation mechanisms. Prevent overlap across discovery/search/test splits and preserve existing plan compatibility.
- P0.5 Document the minimal install and reproducible local run; inventory optional service interfaces without requiring them.

**Gate:** existing test suite passes on the declared environment; repeat a no-edit baseline, preview/apply/reload an existing supported fixture, verify producer hashes, reject mismatched inputs and unsupported geometry. Store unresolved regressions; do not proceed with a broken baseline.

### P1 — Experimental substrate and TRACE

- P1.1 Add a typed site registry with adapter-specific capability discovery, stable original coordinates, alias detection and pre/post hook semantics. Start with eager dense decoder-only execution.
- P1.2 Implement bounded, selective observers for residuals, MLP intermediates, attention outputs and logits. Record exact token positions, batch dimensions, masks, dtype and execution mode; record unavailable sites.
- P1.3 Standardize reversible interventions over existing patch/steering facilities. Define composition order, shape checks, dose units, lifetime, rollback and explicit unsupported operations.
- P1.4 Add local experiment manifests, atomic writes, checksummed chunked tensor storage and resume validation; separate planned, running, completed, failed and cancelled states.
- P1.5 Define a minimal CLI/API façade for trace, plan, run, inspect and verify; these are proposed operations. Keep existing CLI dispatch intact.
- P1.6 Add streaming summaries, sample selection, memory limits and deterministic fixtures; avoid materialising every activation at every token by default.

**Gate:** observer-only and zero-dose outputs match the reference within preregistered tolerance (exact where promised); trace identities and tensor bounds survive reload; corrupted artifacts and stale selectors fail closed; cancellation removes hooks; measured instrumentation overhead is reported.

### P2 — Neural debugger, fault injection and first experimental controller

- P2.1 Establish explicit replay classes: full-prefix recomputation (reference), token-boundary restore, then model-specific intra-layer continuation. Never call recomputation native resume.
- P2.2 Implement checkpoint/fork semantics with model bindings, residual/cache state, masks, positions, RNG and routing state as applicable. Begin with greedy deterministic generation; add sampled and cached paths only after parity.
- P2.3 Implement breakpoints/watchpoints, step/continue, immutable original branch, branch-local edits and trajectory comparison. Start with token and layer observations; true partial forward continuation is an adapter-specific milestone.
- P2.4 Build fault operators (zero, mean replacement, controlled noise, projection, bounded perturbation) and clean/corrupt/restore sequences. Random and matched-site controls must be available.
- P2.5 Add a bounded experiment runner: queue explicit hypotheses, enforce resource budgets before dispatch, checkpoint completed trials, classify failures, retain nulls and stop on acceptance or exhaustion.
- P2.6 Characterise compensation, interaction and recovery with matched controls and time/token-dependent responses; distinguish runtime effects from irreversible parameter edits.

**Gate:** no-op restored branch matches original generation on supported deterministic paths; A→B→A restoration passes; deliberate synthetic fault is detected and localized; isolation is tested under cancellation and worker death. Cache/RNG mismatch, incomplete state and unsupported continuation cannot be silently accepted.

### P3 — Cognitive tomography and circuit discovery

- P3.1 Establish dataset construction, counterfactual pairs, discovery/search/held-out split hashing, negative/random features and nuisance-factor controls.
- P3.2 Import/train sparse autoencoders and subspace probes; report reconstruction error, explained variance, sparsity, dead features and out-of-distribution degradation. Add transcoders/crosscoders only with explicit compatibility.
- P3.3 Build a typed computation graph with sites, candidate edges, token scopes and provenance. Use cheap attribution for screening, never as proof.
- P3.4 Verify shortlisted edges by exact activation/path patching where supported; use matched ablations, reverse interventions, sufficiency/necessity tests and competing circuits.
- P3.5 Adapt bounded existing neuron-group optimization to dependency-aware graph search, with explicit forward budgets, beam caps and selective invalidation. Measure approximation error and selection bias.
- P3.6 Benchmark on synthetic model organisms with known mechanisms before interpreting large models. Record graph faithfulness, completeness, minimality, stability and cost.

**Gate:** recover a known mechanism on held-out cases, reject a planted distractor, show causal effects rather than just correlations, and reproduce the candidate graph with independent seeds or documented instability. Compare against full-model and matched random controls.

### P4 — Comparative and developmental cognition

- P4.1 Implement same-architecture checkpoint diff: tensor identity, structural inventory, behavioral delta and common-input activation alignment.
- P4.2 Add feature alignment across related models with explicit permutation/subspace matching; calibrate on unchanged and deliberately altered controls. Cross-architecture mapping is experimental, never automatic.
- P4.3 Test whether mapped differences explain observed behavior with reciprocal interventions and matched unaffected tasks.
- P4.4 Add checkpoint series manifests, training-step provenance, sample ordering and resource-aware longitudinal traces; begin on small open checkpoint series with verified revisions.
- P4.5 Define contextual hysteresis workloads: counterbalance initial interpretations, correction strengths, order, wording, position and generated history. Include fresh-context, teacher-forced, paraphrased and matched-evidence baselines.
- P4.6 Measure reversal curves, commitment/correction thresholds, logit margins and uncertainty across prompts; distinguish observable path dependence from claims about persistent internal state.

**Gate:** correctly classify known injected checkpoint changes; align independent unchanged controls; produce a held-out longitudinal result with missing checkpoints identified; demonstrate or reject hysteresis against preregistered competing explanations. Do not report an apparent effect as mechanism without intervention evidence.

### P5 — Functional transplantation and neural decompilation

- P5.1 Start with compatible donor/recipient checkpoints and reversible transplantation of a known local mechanism. Pin tokenizer, coordinate mapping, dtype and surrounding computation.
- P5.2 Test donor, recipient, transplant, sham/random transfer and reciprocal removal on target and unrelated tasks. Preserve source and isolate artifacts.
- P5.3 Evaluate learned alignment adapters only after same-architecture graft baselines. Train alignment on a separate split and track distortion; reject incompatible geometry.
- P5.4 Define a restricted neural mechanism IR: typed tensor algebra, finite-state rules, explicit branch conditions, shape/dtype and precision semantics, opaque operators and unresolved obligations.
- P5.5 Extract small candidate functions from known circuits; lower to a simple executable reference implementation. Compare intermediate values and final outputs on unseen and boundary inputs.
- P5.6 Delegate bounded exact symbolic subproblems only where semantics permit; use numerical differential tests and declared tolerances for floating-point/nonlinear behavior. Retain counterexamples and refine the candidate rather than claiming equivalence from sampling.

**Gate:** graft changes the intended known mechanism with measurable controls and acceptable preregistered preservation drift; independently implemented reconstruction reproduces the known model-organism function on held-out/boundary cases, with explicit domain and uncovered cases. General neural decompilation remains open research.

### P6 — Cumulative evidence and ecosystem integration

- P6.1 Build ATLAS locally first: immutable mechanism revisions, evidence DAG, compatibility matrix, counterexamples, obligations, independent replication and supersession links.
- P6.2 Add authenticated QIHSE persistence through an adapter; retain independent local operation. Verify returned content identity and DAG completeness; no authoritative writes via fallback or direct DB files.
- P6.3 Add KEYSTONE derived index for redacted metadata and authorized feature summaries, with source IDs and index rebuild/reconciliation. Search never establishes validity.
- P6.4 Introduce a KP15-facing evidence export and optional workbench bridge, using local research placement and host resource policies. Do not modify existing suite schemas or claim a registered submodule.
- P6.5 Add METHRA task adapter after verifying leases, immutable work packets and scheduling compatibility; use existing NOETOME workers for tensor work until an external executor passes differential tests.
- P6.6 Extend EXPERIMENT with explicit competing hypotheses, utility/information-gain ranking, predeclared search/validation boundaries, resource caps and negative-result retention. Agents may propose tests but may not certify their own conclusions.

**Gate:** offline run works without suite services; authenticated export/import round trip preserves exact IDs, ACLs and failure semantics; derived index deletion/rebuild cannot change authoritative results; stale leases and duplicate completions are rejected; a second operator can reproduce a mechanism from its evidence envelope without access to the original process.

### P7 — Scaling and qualification

- P7.1 Profile end-to-end costs: forward/token throughput, artifact I/O, GPU/CPU memory, storage, startup, data transfer and replay overhead; benchmark on real workloads and compare against scalar/eager or existing local reference.
- P7.2 Partition independent prompt, checkpoint, seed and intervention jobs; preserve deterministic IDs, lease ownership and atomic result commit. Do not attempt transparent distributed autograd or shared KV state until justified.
- P7.3 Qualify CPU/GPU/runtime variants individually. Report numerical drift, fallback, unsupported operations, wall clock and memory; hardware discovery alone is not qualification.
- P7.4 Add operator docs, threat model, migration/recovery instructions, compatibility matrix and reproducible release manifest. Release only the supported slices; experimental paths stay opt-in.
- P7.5 Require clean installation, local smoke tests, unit/integration/recovery suites, malformed inputs, crash recovery, authorization and resource exhaustion tests. Existing project tooling is the starting point; no new hosted CI is required.

**Gate:** reproducible release on declared environment, no regression beyond preregistered thresholds, complete evidence lineage and explicit supported/unsupported matrix. A failed external backend does not silently switch to an authoritative in-memory store.

## 3. KP15 ecosystem handoff matrix

These are proposed integration contracts, informed by the current repository documentation and suite submodule manifest. No cross-repository integration is asserted as implemented. Reuse existing interfaces only after local discovery and version qualification. The suite is not a required runtime.

| Component | Proposed responsibility | Input → output | Qualification boundary |
| --- | --- | --- | --- |
| KP15-SUITE | Workbench orchestration and evidence intake | Local model experiment manifest → evidence bundle and artifact IDs | Optional bridge; follow current placement and CPU lease rules; no target execution |
| KP14 | Legacy workbench interoperability | Read-only report/evidence export → legacy consumer | No duplicate orchestration or migration mandate |
| QIHSE | Authoritative persistence and optional lease authority | Authenticated artifact/graph request → verified object ID and receipt | API only; check access, identity, permissions, persistence, fencing |
| KEYSTONE | Derived mechanism retrieval and correlation | Authorized summaries + source IDs → ranked candidate references | Advisory only; validate against authoritative records |
| METHRA | Resource-aware scheduling and candidate reconstruction support | Immutable typed task + limits → bounded result | Verify lease interface and numerical reference; no assumed tensor backend |
| Angryier | Bounded symbolic analysis of reconstructed executable functions or native kernels | Explicit machine-level input/constraints → witness, counterexample or unknown | No direct neural tensor SMT claim; unsupported semantics stay unknown |
| radare3 | Native inference-runtime/kernel inventory and static facts | Pinned binary → function/CFG/xref facts and versioned export | Not a transformer graph analyser; map native provenance only where demonstrated |
| VEXEL / ISANITY | Native decode and instruction semantics authority | Machine code + qualified ISA catalogue → typed decode/semantics | Pin matching catalogues and consumer versions; no floating-point equivalence by assumption |
| ARCHWAY | Independent bounded native decode/evidence peer | Selected native binary region → typed decode observations | Keep independent decode evidence separate; do not conflate hints with proofs |
| RustDeBugger (rdb) | Optional host-process debugging of controlled local inference runtimes | Local native process + authorized stop → registers/memory observations | Separate from neural semantic debugger; no unrestricted attach or credential collection |
| DEXWARD | Mobile deployment analysis, if a supported on-device model is packaged in an Android app | Authorized APK/native library + model identity → package/runtime boundary evidence | No claim of existing Android neural instrumentation |
| STRATA | Optional component inventory for an explicitly authorized local inference service | Local service artifacts → component/interface evidence | Offline/local first; no external discovery required |
| Exploit-Index | Optional reference lookup for runtime/dependency vulnerabilities | Confirmed component version → cited candidate advisory | Not neural mechanism evidence; verify applicability independently |
| CITADEL | Optional future execution isolation and resource placement | Declared experiment job → isolated result receipt | Respect existing execution holds; no deployment, host changes or federation dependency |
| ARXANT | Optional human-facing agent orchestration | Typed plan request → bounded local runner invocation and evidence IDs | Agent proposes; deterministic engine enforces; no prompt/data egress by default |

Other KP15 submodules and optional third-party tools remain out of scope until a specific research workload requires them. HPC/distributed execution remains an adapter design rather than a claimed repository integration. Do not add git submodules merely to express a relationship.

### Integration protocol and first vertical slice

1. Create a local experiment with a pinned tiny checkpoint, public/synthetic workload, site selection, budget and metric declaration.
2. Run existing audited interventions and the future TRACE/DEBUG adapters; write a local evidence manifest and immutable output hashes.
3. Validate every artifact and provenance edge; distinguish measured, inferred, contradicted, inconclusive and unsupported claims.
4. Opt in to QIHSE publication through the current authenticated API/bridge. Store manifest and selected artifacts according to clearance and retention rules; require a durable acknowledgement and verify returned content identity. Never scan backing database files. Outages retain local evidence in an explicitly unsynchronised state.
5. Opt in to KEYSTONE indexing of authorized summaries; retrieve candidate IDs and resolve them against the authoritative manifest. Do not transfer hidden state/prompt material to an index by default.
6. Export a KP15-compatible local research bundle after the actual interface is validated. For local experiments use the suite's local corpus policy, not a fabricated external campaign.
7. Optionally submit independent bounded jobs through a qualified METHRA/worker adapter. Discover the current lease policy (the documented KP15 host limit is half of available CPU cores), include memory/GPU budgets, renew/fence leases, cancel cleanly and reject duplicate/stale results.

The first external handoff should be QIHSE evidence round-trip, then KEYSTONE rebuild, then the KP15 bridge. Scheduling and machine-code analysis follow only when their workloads justify them. Use scoped principals, version negotiation, explicit capability discovery, idempotency keys, typed errors and timeouts. Never embed credentials or internal endpoints in experiment documents.

## 4. Initial experiment backlog

| ID | Research question | Primary instruments | Controls / measurable exit |
| --- | --- | --- | --- |
| E01 | Can observation leave behavior unchanged? | TRACE | Uninstrumented vs traced logits; trace completeness and overhead |
| E02 | Can an intervention be replayed and reversed? | DEBUG, FAULT | A→B→A, no-op fork, cache vs full-prefix reference |
| E03 | Can a known circuit be recovered? | TOMOGRAPH, CIRCUIT | Model organism, matched random nodes, held-out intervention effect |
| E04 | Is a distributed feature causal? | TOMOGRAPH, CIRCUIT | Reconstruction fidelity, sham projection, necessity/sufficiency |
| E05 | Which mechanism changed after a controlled edit? | DIFF | Known injected change, unchanged control, reciprocal patch |
| E06 | Does a model compensate after a fault? | FAULT, CIRCUIT | Matched perturbation magnitude, timing and baseline performance |
| E07 | When does a known task mechanism emerge? | ONTOGENY | Same dataset and checkpoints; uncertainty and missing steps |
| E08 | Does prior commitment alter correction behavior? | EXPERIMENT, DEBUG | Counterbalanced evidence/history, fresh-context and paraphrase controls |
| E09 | Can a known mechanism be transplanted? | GRAFT | Donor, recipient, sham transfer, unrelated KEEP tasks |
| E10 | Can a known computation be reconstructed independently? | DECOMPILE | Executable reference, held-out and boundary cases, counterexamples |
| E11 | Can a second operator reproduce a finding? | ATLAS, EXPERIMENT | Independent replay; exact artifact IDs and preregistered metrics |
| E12 | Can evidence survive service outage and index rebuild? | QIHSE/KEYSTONE bridge | Local run, failed publish, retry, reconciliation and authority checks |

Experiments are not automatically findings. Record null results and ambiguous cases. No universal thresholds: declare metric, tolerance, sample size, split, precision and stopping rule per workload before evaluating the held-out split.

## 5. Implementation rules and status tracking

- Work in small, tested vertical slices. Start with P0, P1 and E01/E02 on tiny supported models.
- Reuse the existing package and audit/state modules; add new subpackages only when the boundary warrants them. Document source paths after implementation, not speculative APIs as existing.
- Use safe local checkpoint loading and restricted tensor formats; do not execute arbitrary remote model code or untrusted serialization by default.
- Enforce maximum forwards, generated tokens, wall time, memory, artifact bytes, queue length and worker count; record actual usage.
- Preserve original checkpoints, clean controls and exact code/model/tokenizer/workload bindings. Never overwrite inputs or mark incomplete results as qualified.
- Maintain an evidence obligation ledger for each mechanism: proposition, assumptions, observations, alternatives, test, result and unresolved cases.
- Keep qualification statuses separate: planned, implemented, fixture-tested, model-tested, independently replicated. An instrument can occupy different states for different adapters.
- Each milestone update must identify affected files, exact validation commands, results or failure, artifact IDs where available and known limits. Benchmarks need the tested environment and reference baseline.

**Immediate next engineering task:** inventory and freeze the existing audit/intervention APIs, then implement a bounded observer-only trace on one tiny decoder model; verify no-op parity, stable coordinates and replayable local evidence. Build the first debugger around full-prefix recomputation, and only then qualify resumable token and intra-layer execution.

## 6. Source anchors

Current documented interfaces: [NOETOME capability guide](docs/neurosurgery/CAPABILITIES.md), [operations](docs/OPERATIONS.md), [KP15 workbench](https://github.com/SWORDIntel/KP15-SUITE), [QIHSE](https://github.com/SWORDIntel/QIHSE), [KEYSTONE](https://github.com/SWORDIntel/KEYSTONE), [METHRA](https://github.com/SWORDIntel/METHRA), [radare3](https://github.com/SWORDIntel/radare3), [ISANITY](https://github.com/SWORDIntel/ISANITY), [VEXEL](https://github.com/SWORDIntel/VEXEL), [Angryier](https://github.com/SWORDIntel/Angryier), [DEXWARD](https://github.com/SWORDIntel/DEXWARD). Repository documentation is design evidence, not independent qualification of a cross-project integration.
