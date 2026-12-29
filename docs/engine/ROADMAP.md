# Delivery roadmap and acceptance gates

Status: bounded local P0/P1 fixture plus narrow debugger/diff/causal implementation,
correlational KEEP/DROP screening and tiny hidden-channel activation patching;
full phase gates remain open. [Current commands and limits](guides/analysis.md)
distinguish this local slice from the broader planned instruments.
Local CLI/bridge and actual tiny torch MLP replay are qualified only to the
extent recorded in the retained local qualification report; no advanced backend,
service or independent scientific replication is implied.
Dependencies are explicit. Prefer a small working vertical slice to eleven empty
instrument wrappers. No timeline estimate is credible until P0 establishes the
independent backend, target model, hardware and dependency constraints.

## Next delivery decision: two tracks, one shared artifact

Use the existing local result, trace and journal as the first handoff. The neural team must show that another process can reproduce the result; the API team must show that another authorized client can retrieve the original bytes. These answer different questions. Neither team needs a new model, a daemon or a remote worker for its first deliverable. The nine-agent proposal retained in the parent KP15 `corpus/NOETOME-PLANNING/01_sources/` is design input, not a deployment order.

| Order and owner | Deliverable | Evidence to accept it; what to do if blocked |
|---|---|---|
| 0 — both leads | Record the local checkout revision **and** dirty/untracked input hashes, wheel/fixture digests, runner limits and available review routes. Identify the authorized QIHSE API source or SDK export and its revision separately from `kp15d` and the UI. | Two reproducible baseline records, or an explicit missing API input. Never substitute an older remote tree or follow protected appliance symlinks. Missing API access blocks the API track only. |
| 1N — B1 runtime + B2 experiments; B3 verifies | Offline, unprivileged replay of the pinned wheel in fresh processes, with read-only inputs and separate output directories. Record backend/build, dtype, input, intervention, RNG, comparator and resource usage. | Three independent `[5] → [3] → [5]` runs, unchanged no-op output, and checked artifact hashes. Budget exhaustion must not report completion. Verify process termination and memory enforcement separately before claiming hard limits. This is fixture evidence, not a mechanism discovery. |
| 1A — A1 contracts + A2 identity + A3 state, alongside 1N | Specify one versioned headless storage contract: principal, scope, payload versus analysis identity, length, algorithm, and distinct local/pending, stored and read-back-verified outcomes. | Map each operation to an authorized interface. Reconcile the feedback’s three source observations on that revision: digest mislabelling, offline success receipts and metadata-only writes. Record confirmed, absent or unresolved with evidence; do not treat source observations as runtime results. |
| 2 — A3 + B2; B3 verifies independently | After 1A and explicit access to a test namespace, publish the retained fixture evidence with a scoped principal. No dependency on a new neural instrument. | A fresh authorized client after a supported restart reads the same bytes, length and typed digest. Check scope denial, duplicate submission and outage; retain local evidence and pending status on failure. No verified receipt for metadata alone. |
| 3 — separate optional integrations | A3: rebuild a KEYSTONE projection from verified QIHSE identities. B1: qualify METHRA admission before larger resource requests. A2: qualify request authentication before remote dispatch. | Respect revocation and resolve index hits to evidence; demonstrate denial and release of resource leases; reject unauthorized requests. None of these is implied by step 2 or required for local replay. |

**Historical 1N partial evidence (local source tree and wheel):** The integration test executes three fresh unprivileged CLI processes per distribution using hashed read-only fixture copies and distinct output directories, followed by a no-op control. The wheel is rebuilt offline without dependency downloads and SHA-256-pinned to `5df418c9b15366d3ad0691dc3c832127c394c8c17bbcfcd9b76d7f4f23bb25bb`; a probe verifies imports resolve inside the wheel, not the source tree. Results verify artifact lengths/digests, exact phase outputs and distinct run IDs. Retained wheel receipt: `corpus/NOETOME-PLANNING/06_reports/local-integration/qualification-azznm761/fresh-process-replay-wheel.json`; the wheel is under `corpus/NOETOME/package-final/`. This uses the host's installed torch, not a clean installed environment; it does **not** freeze all source bytes, prove RNG independence, measure peak memory, or enforce a hard process deadline. The failed first attempt using Python `-I` is retained: it returned `unsupported` because `-I` hid user-site torch; the subsequent `-E` run clears `PYTHONPATH`, runs outside the source tree and verifies the wheel import origin. Do not mark the full 1N gate complete until the remaining checks are satisfied.

A later, separately reviewed offline wheel for the bounded tiny-model CPU slice
was retained in the KP15 parent at
`corpus/NOETOME-PLANNING/06_reports/release-review/final-wheels/noetome-0.1.0-py3-none-any.whl`
(SHA-256 `8a4f3e803fde3e5b9f323fda8ed3ea85897b14d5b04b974c1df87a31e3eec076`);
its explicit-candidate qualification recorded 160 passed tests and 91 passed
subtests. This is evidence for that built wheel, not for every later source or
documentation revision, QIHSE publication, or signed promotion. The private
KP15 parent publishes the thin CLI/bridge and a pinned submodule; the rest of
the integration gates in this roadmap remain open.

- [x] Post-swarm local wheel qualification (1N, tiny CPU fixture only): the
  working tree based on `100ec7c` built offline and passed both explicit wheel
  tests, including three fresh unprivileged A→B→A replays. The installed evidence
  verifier accepted a matching result digest and rejected a mismatch without
  importing PyTorch. Wheel SHA-256:
  `ea2d87fd7a866b452cbd137d44288d26d25bd579a6ecadd14c3ebee40240c65f`.
  The KP15 parent retains the wheel and receipts in
  `corpus/NOETOME-PLANNING/06_reports/swarm-wheel-100ec7c/`.

- [x] Offline rank-one adapter rehearsal: the built-in CPU fixture fits only
  adapter factors, records disjoint held-out MSE and verifies exact baseline,
  sham and restored parity. The [offline runbook](guides/BLACKWELL-OFFLINE-RUNBOOK.md)
  describes the local-only receipt and the separate production admission gate.
- [x] [Controlled CPU ablation runbook](guides/cpu-iteration.md#controlled-ablation):
  the documented pinned tiny-MLP command reproduced the held-out intervention,
  matched controls, and exact reset in three fresh unprivileged runs. A wrong
  digest blocked the command. This verifies the ablation stage only.
- [x] [Synthetic CPU adapter fit and reload runbook](guides/cpu-iteration.md#fit-an-adapter-without-changing-the-base):
  the documented commands fit and reloaded an unmerged rank-one adapter in
  separate processes. Held-out MSE fell from `0.4427083` to `0.0000341`, exact
  sham/reset parity and base bytes were preserved, and a wrong adapter digest
  was rejected before output creation. This is one local synthetic rehearsal.
- [x] Built-in adapter numerical cross-check: `tests/test_lora_oracle.py`
  independently reproduces the rank-one factors with finite differences and
  recomputes held-out predictions and MSE from the fixture and adapter bytes.
  This checks only the planted 2×2 CPU fixture, not a user-checkpoint workflow.
- [x] Tiny output-layer adapter artifact codec: `tests/test_lora_artifact.py`
  verifies deterministic rank-one JSON round-trip and rejects wrong checkpoint
  or adapter digests, wrong geometry, and malformed or oversized artifacts.
  This qualifies the local codec only, not end-to-end fitting or evaluation.

### How the nine roles work

One CEO chooses priorities and resolves cross-team contract disputes. The two working leads own delivery and fixes: **API** has A1 contracts, A2 identity and A3 state; **NOETOME** has B1 runtime, B2 experiments and B3 qualification. Leads integrate routine changes. An author cannot be the sole reviewer, including B3 or the CEO. Review the combined revision; technical review does not replace signed promotion. Model names in the feedback are suggestions, not permissions or proof of availability.

Nine roles are not nine simultaneous jobs. Start with at most four concurrent model calls and a separate aggregate CPU ceiling of half the discovered host cores. Assign each SWACP task a baseline, scope, attempt ID, budget, reviewer and acceptance artifact. Distinguish message delivery from accepted work and verified integration. Keep a single bug history with stable IDs, observations, evidence, owner and disposition; both lead views and the CEO summary reference it. Reuse the existing runner journal only after an acknowledged event survives restart without duplicate work. Until expired holders demonstrably cannot integrate against a newer revision, use a single integration writer. On uncertain ownership pause writes; do not create a second coordinator or database.

### What to build after replay

The P0–P6 sections below describe capability families, not a single queue. Start with three operator questions on reviewed local fixtures. A transformer is a separate adapter gate: qualify one architecture, hook cleanup and no-op parity before using it for any claim. No training producer becomes a runtime dependency.

1. **Replay debugger (SG-01):** Can another process reproduce an intervention at a named boundary? Ship a manifest and paired traces. Fresh replay is not resume; advertise fork only when two children diverge independently without changing their parent.
2. **Semantic diff (SG-03):** Which fixed inputs behave differently between two checkpoints? Ship paired outputs for a planted regression and a function-preserving neuron permutation. Representation change alone must not be reported as behavior change. This comparison need not wait for P3 circuit discovery.
3. **Causal workbench (SG-02):** Does a proposed component explain a held-out effect better than an irrelevant component? Freeze the metric and splits before search; retain sham, restoration, failed hypotheses and counterexamples. Abstain when the controls do not distinguish explanations.

Then select **one** extension by its prerequisite: competing explanations, state carryover, lineage and learned features (SG-04–07) need suitable controls; ATLAS, grafts and numerical diagnosis (SG-08/09/11) need verified provenance, compatible components or a qualified comparator respectively. Distributed replication (SG-12) needs authority and resource admission; bounded neural reconstruction (SG-10) can start on a finite local domain and does not need a cluster. For each proposal record the operator question, smallest discriminating test, output artifact, measured cost and abstention rule before allocating implementation work.

## P0 — select and qualify an independent model backend

**Depends on:** nothing. **Output:** reproducible backend/contract baseline.

Implemented subset: strict JSON model/checkpoint/experiment contracts and a tiny
known-algorithm torch CPU fixture. Backend comparisons, dependency-lock/license
qualification and arbitrary model formats remain open.

- Compare a minimal eager framework backend with qualified interpretation
  libraries against required capture, intervention, cleanup and state semantics.
  Record revisions, licenses, dependency hashes and unsupported operations.
  Keep the lightweight analysis core independent of the co-located `aegis_lab` package.
- Select a tiny, local, known-algorithm CPU model organism and one checkpoint.
  Use deterministic local fixtures, not mandatory AI-generated data. First qualify
  eager inference, not training/quantized kernels or general MoE support.
- Specify versioned contracts for component coordinates, bounded caches,
  reversible interventions, checkpoint binding and audit records. Reuse suitable
  framework/KP15 facilities; implement missing NOETOME semantics with tests.
- Keep parent KP15 `training/` tooling optional and separate.
  No aegis_lab, nebius or VectorReVamp installation is required to build or test
  the engine; do not move their source checkouts or start jobs in this phase.
- Resolve G1/G2/G3 from [INTEGRATION.md](INTEGRATION.md) as separate shared fixes
  when those integration modes are implemented; keep their state visible.

**Exit:** backend qualification fixtures pass in an isolated environment without
all training tools; pinned dependencies and capability matrix recorded. No
remote API, QIHSE or GPU qualification inferred from this phase.

## P1 — infrastructure and the first end-to-end slice

**Depends on:** P0. **Output:** inventory → trace → intervention → replay → report.

Implemented subset: local inventory/validation/run, one hidden-scale operation,
A→B→A replay, bounded trace/journal and result hashes, optional dataset validation,
CLI and thin bridge. CPU torch work is single-threaded. Public run commands now
supervise one POSIX child per job with enforced wall deadline/cancellation; inner
functions remain cooperative. Low-level optional RLIMIT_AS support is not default
CLI memory admission. No remote worker, cross-engine lease or durable storage is claimed.
This subset does not satisfy every P1 exit requirement below.

- Implement package/CLI, schemas, one adapter, bounded TRACE and the experiment
  run journal. Inventory/validate work without importing torch or loading weights.
- [x] Local [experiment evidence read-back](guides/analysis.md#verify-retained-experiment-evidence):
  verify declared trace/journal and interruption bytes by length and SHA-256,
  independently of execution status, with optional exact result digest pinning.
  Checked on fresh unprivileged local CLI reads of completed and cancelled fixtures.
- [x] Second local CPU fixture: [`rectified_mix`](../../examples/rectified_mix.experiment.json)
  uses `3 → 3 → 2` geometry and nonzero biases. Three fresh unprivileged CLI
  runs matched the hand-calculated hidden values and both outputs. The no-op
  stayed unchanged; a two-forward cap returned partial evidence without claiming
  restoration. This qualifies the fixture on the existing CPU adapter only.
- Implement and test NOETOME intervention/measurement/audit contracts over the
  qualified backend. Run baseline A, reversible intervention B, restored baseline
  A; preserve complete lineage.
- Add thin `NoetomeBridge`, `kp15ctl` dispatch, optional configuration and genuine
  capability/status reporting. No fabricated available status if dependencies,
  model format or operation are unsupported.
- Retain tensor chunks and a small result manifest locally. CPU, memory, token,
  pass, trace-byte and wall-time ceilings cover all controls and retries.
- Include cancellation and partial-result reporting before adding expensive work.

**Exit:** synthetic CPU fixture runs through CLI → bridge → independent model runtime
→ retained artifacts; no-change equivalence and 3/3 clean-room A→B→A pass under
an unprivileged identity. Missing engine, bad schema, source digest mismatch,
invalid geometry, exception and cancellation paths retain honest outcomes.

## P2 — qualified DEBUG and suite infrastructure boundaries

**Depends on:** P1. **Output:** true qualified resume/fork plus deployable CPU lane.

- [x] Tiny CPU fixture: bind v2 `after-relu` states to the reported PyTorch
  version, device/dtype and continuation revision. Matching states resume and
  offline forks retain the producer binding; mismatches and unbound v1 states
  are rejected before continuation. This is not a full runtime attestation.
- Implement named safe boundaries and full inference state binding. Support a
  narrow, measured resume contract before expanding breakpoint types.
- Prove fork independence, cache/RNG restoration and hook cleanup. Refuse resume
  across changed model, tokenizer, backend, state layout or intervention code.
- [x] Offline GPU snapshot screening: `gpu inventory` and `gpu plan` read the
  [synthetic mixed-card snapshot](../../examples/gpu_inventory.synthetic.csv),
  retain its digest, and screen each UUID against free memory independently.
  Verified candidate, insufficient and unknown results on synthetic inputs;
  no live device access, resource admission, or GPU backend was qualified.
- Qualify METHRA-owned CPU admission; introduce GPU admission only if separately
  implemented and tested. Never translate instructions directly into forwards.
- [x] Offline [single-device budget estimate](guides/gpu-budget.md): synthetic
  checks count five ablation passes or adapter fit plus paired evaluation;
  reject malformed specs and report exceeded caps. No hardware was queried,
  workload executed, or resource admission qualified.
- [x] Offline [GPU job-plan check](guides/gpu-job-plan.md): synthetic tests
  bind a decision to exact plan bytes with one declared GPU UUID and explicit
  time/cost estimates and limits, and reject missing, denied, stale, changed
  and malformed records. A structural match is not authority or admission.
- [x] [Offline Blackwell runbook](guides/BLACKWELL-OFFLINE-RUNBOOK.md): exercised
  controlled CPU ablation, paired adapter rehearsal, pinned local read-back,
  and a four-card synthetic placement/decision check. The live 2+2 host,
  safetensors interchange and GPU launch remain unqualified.
- Qualify QIHSE publication/read-back and optional KEYSTONE indexing after G1.
  Exercise backend outage, process restart, idempotent publication and tenant
  rejection. Local-only execution remains useful without either service.
- Add headless remote requests only after G2. Test unauthorized/invalid requests,
  cancellation and duplicate request IDs against the actual boundary.
- Add opt-in host/VM/OCI packaging, non-root worker, read-only inputs and offline
  deployment verification. Update architecture generator/guides/HTML together.

**Exit:** uninterrupted/resumed trajectories agree within preregistered backend
criteria; no-op branches agree and edited branches remain independent; actual
storage survives a new client/restart and digest-verified read-back. Remote and
GPU capabilities remain disabled if their respective gates are unmet.

## P3 — mechanism discovery

**Depends on:** P1; P2 DEBUG for workflows needing resume. **Output:** validated
candidate circuits, tomography and resilience measurements.

- CIRCUIT: attribution screening → exact activation/path interventions → matched
  controls → causal scrubbing/counterexamples. Gradient ranking is not evidence
  of a verified circuit. Path patching gets explicit semantics and tests.
  - [x] Local tiny-MLP causal fixture: reject unequal candidate/control scale
    factors and verify abstention for a matched, output-relevant control. This
    does not qualify circuit discovery or close P3.
- TOMOGRAPH: qualify one decomposition backend first; compare reconstruction
  fidelity with causal relevance. Account for reconstruction error interventions.
- FAULT: controlled residual/attention/weight perturbations; router/cache faults
  only for qualified backends. Quantify critical/redundant/compensatory behavior.
- Add domain-specific ATLAS records with evidence stages, compatibility, negative
  results and reproducibility links; use local records before retrieval services.

**Exit:** recover a known mechanism in a model organism and reject a deliberately
wrong hypothesis. Held-out effects, preservation metrics, uncertainty, replay and
negative controls are recorded; insufficient evidence stays inconclusive.

## P4 — comparative and developmental experiments

**Depends on:** P1 for paired behavioral DIFF; P3 for claims attributing a difference to a mechanism. ONTOGENY needs pinned checkpoint lineage; hysteresis needs matched state controls. **Output:** DIFF, ONTOGENY and contextual hysteresis recipes.

- DIFF: start with compatible checkpoints, then investigate representation
  alignment. Bind tokenizer/preprocessing/quantization differences explicitly.
- [x] DIFF (local tiny-MLP fixtures): count only attempted forwards when a pair
  fails, and reject outputs that do not match the declared width.
- [x] DIFF (`rectified_mix`, two outputs): three fresh CPU cycles detected a
  change confined to the second output on two of four pinned inputs. The
  restored baseline and a hidden-unit permutation both preserved every paired
  output exactly; the permutation still changed checkpoint bytes and parameters.
- ONTOGENY: compare ordered training snapshots with known step/data lineage;
  missing metadata/checkpoints remain visible. Pythia is a candidate dataset,
  not a downloaded or locally qualified dependency.
  - [x] Offline checkpoint lineage: `ontogeny validate` verified three handwritten
    tiny-MLP checkpoints (steps 0, 4, 9), each with a pinned model, weights, and
    declared local data, and each non-root snapshot naming its immediate parent
    by snapshot digest. A missing, changed, invalid, or out-of-order link fails
    validation; this checks integrity, not actual data use or training effects.

    ```sh
    python3 -B -S bin/noetome.py ontogeny validate --spec examples/ontogeny/lineage.json \
      --expected-spec-sha256 cc419a8cb8a8d743236db62975f21c766583807bd4a3718f299f3bd387641acd
    ```

    Use a trusted pre-recorded root digest for other bundles. V1 accepts exactly
    three snapshots; longer chains and branches remain open.
  - [x] Adjacent CPU behavior on the shipped synthetic lineage: both `0 → 4` and
    `4 → 9` differed on `1` and `3`, and matched on `-2` and `0` at zero tolerance.
    The local fixture run used 16 attempted forwards and 1,156 trace bytes (caps:
    16 attempts, 2,048 trace bytes, 25 s aggregate deadline). Replay with local
    PyTorch; the output directory must be new and its parent must exist:

    ```sh
    python3 -B examples/ontogeny/compare_adjacent.py --output-dir ./ontogeny-cpu-run
    ```

    Retains `comparison.json` and each edge's DIFF result and trace. This is an
    observation on four frozen inputs, not evidence of training causality,
    a mechanism, or general equivalence. Other lineages and the broader P4 gate
    remain open.
- Hysteresis: counterbalanced A/B histories; repetition, position, recency and
  token-frequency controls; fixed decisive-correction sweep. Patch state only
  after establishing a reproducible behavioral effect.

**Exit:** known controlled checkpoint differences are localized; held-out tests
separate functional change from alignment/tokenizer artifacts. History-dependent
effects carry uncertainty and competing explanations, not anthropomorphic claims.

## P5 — neural engineering and computational reconstruction

**Depends on:** P3/P4. **Output:** GRAFT and DECOMPILE research prototypes.

- [x] Local offline artifact receipts: on Linux, build a bounded manifest of
  chosen files and verify exact receipt and artifact bytes. The synthetic CLI
  read-back and tamper cases were tested independently. This is not an approval,
  execution result, filesystem snapshot, or GPU qualification. Use
  `python3 -m noetome.runtime.offline_receipts --help`.

- GRAFT: same-architecture compatible components first, then learned alignment;
  cross-architecture transfer stays research-gated. Preserve donor and recipient,
  write candidates separately and test hidden dependencies/preservation.
- DECOMPILE: reconstruct a known-algorithm organism as a compact function/state
  machine; independently implement and test intermediate/output agreement over
  held-out inputs and boundary cases. State the domain, tolerance and failures.
- Use METHRA for any native machine-code analysis, not as a neural tensor decoder.
  Angryier may assess an exported bounded program separately; an SMT result about
  that program is not a proof about the full neural model.

**Exit:** measured recipient/function behavior with explicit counterexamples and
limits. Failure is a valid research outcome; do not gate shipping on a universal
neural decompiler or general transplantation claim.

## P6 — bounded autonomous experimentation and cumulative ATLAS

**Depends on:** P2/P3; advanced experiment families depend on P4/P5.
**Output:** hypothesis competition and cumulative reproducible mechanism records.

- The local deterministic A→B→A runner is not a hypothesis controller; add
  information-gain trial selection across explicit competing hypotheses.
- Persist candidate-selection history, resource consumption, negative results,
  dataset access and stopping rules. Never tune selection on held-out results.
- Learned recommendations cannot change scope, load arbitrary code, increase
  budgets, fetch remote targets or automatically deploy modified checkpoints.
- Index ATLAS through KEYSTONE with QIHSE-backed lineage and independent replication
  status. Test stale/retracted records and complete derived-index reconstruction.

**Exit:** a bounded controller can disprove its initial hypothesis, exhaust its
budget honestly and resume without rerunning completed trials or resetting
counters. Scientific promotion remains evidence-gated, not controller confidence.

## Validation layers

| Layer | Required tests |
|---|---|
| Schema/unit | Version rejection, finite metrics, shape/axis validation, digest algorithms, path confinement, bounds and unknown capabilities |
| Backend qualification | Target semantics, intervention ordering, cache limits, cleanup and provenance verified against NOETOME contracts; no aegis_lab/nebius/VectorReVamp dependency |
| Optional dataset handoff | Artifact hashes, producer provenance, synthetic labels, independent label validation, deduplication and frozen held-out splits; consumers work without generator code |
| Deterministic fixture | Known circuit and negative hypothesis; unmodified trace equality; A→B→A; fork isolation; cancellation/exception cleanup |
| Real CPU integration | CLI/bridge → actual package → local checkpoint; no mock-only runtime qualification |
| Persistence | Actual authenticated put/get bytes, restarted-client durability, principal rejection, missing chunk, corrupt manifest and offline publication state |
| Control/resource | Actual auth rejection, concurrency/lease denial, worker timeout, cancellation, peak-memory ceiling and no hidden retries |
| Research validity | Disjoint splits, matched controls, reverse intervention, uncertainty, preservation workload and independent replication |
| Deployment/docs | Offline non-root CPU smoke; existing engine behavior preserved; generated map/guide consistency and browser accessibility |

Heavy model/GPU runs are opt-in with pinned assets and explicit resource admission;
CI without those assets reports not-run, not passed. Retain results and logs in
the run's corpus/state paths. Planning checks validate source links, instrument
coverage, original hashes and training separation, not runtime qualification.
The separate local qualification report in the KP15 parent at
`corpus/NOETOME-PLANNING/06_reports/local-cpu-qualification.md`
records actual execution results. Architecture HTML is not regenerated here.
