# NOETOME (formerly Ablation)

**An experimental reverse-engineering environment for artificial cognition.**

NOETOME is intended to evolve from a neural surgery toolkit into a full reverse-engineering laboratory for neural computation.

The existing machinery already covers structural surgery, activation patching, neuron interactions, directional editing, recovery, quantisation and independently measured interventions. The next significant advancement is not simply the ability to manipulate more neurons. It is the ability to discover, reconstruct and experimentally verify the computational mechanisms responsible for complex behaviour.

Think of the progression from a hex editor to a full reverse-engineering laboratory.

For the current implementation, see the [capability and interface guide](docs/neurosurgery/CAPABILITIES.md), [surgery manual](docs/neurosurgery/README.md), [neuron steering guide](docs/neurosurgery/NEURON_STEERING.md) and [operations guide](docs/OPERATIONS.md).

**Development roadmap:** [Full engineering and research roadmap](ROADMAP.md) — phased implementation, evidence contracts, experiment backlog, acceptance gates and KP15 ecosystem integration.

## Current toolkit — local quick start

NOETOME evolves the `aegis-lab` model surgery toolkit in this repository.
`src/aegis_lab` retains its existing commands; the peer `src/noetome` package
adds bounded experiments, debugger, behavioral DIFF, evidence verification,
checkpoint lineage and CPU adapter fitting. See the [engine migration and
capability map](docs/engine/README.md).

The combined `aegis-lab` distribution retains the existing editing dependencies.
For dependency-free engine commands, use `python3 bin/noetome.py capabilities`
or the standard-library `lora` modes directly from source. Tensor execution
still requires the appropriate backend. Optional native components are not
fetched by recursive checkout. The old, unmapped `QIHSE` and `NOT_STISLA`
gitlinks are retained in Git history; the in-tree `not_stisla/` sources and
existing native library configuration are unchanged.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e .
aegis-neurosurgery --help
aegis-neurosurgery-advanced --help
```

Run from the repository root, with compatible local model/tokenizer assets and an appropriate PyTorch build. CPU operation does not require QIHSE or external workers. Use the [surgery manual](docs/neurosurgery/README.md) and [qualification evidence](docs/neurosurgery/QUALIFICATION.md) for measured workflows and supported architecture limits. Preview is read-only; apply to a separate checkpoint and independently validate it.

## **1. Experimental research programmes**

The important architectural principle is to make each of these stages programmable, composable and reproducible, using the existing intervention and audit machinery as the foundation.

| Research programme           | Experimental objective                                                 |
| ---------------------------- | ---------------------------------------------------------------------- |
| Neural debugging             | Pause, inspect and manipulate computation during inference.            |
| Cognitive tomography         | Reconstruct distributed representations of concepts and relationships. |
| Circuit discovery            | Identify functional pathways rather than individual neurons.           |
| Neural fault injection       | Investigate failure propagation and compensatory mechanisms.           |
| Cognitive hysteresis         | Measure context-dependent commitment, correction and reversal.        |
| Differential analysis        | Explain behavioural differences between model versions.                |
| Developmental analysis       | Observe capabilities forming during training.                          |
| Functional transplantation   | Transfer a learned mechanism between compatible models.                |
| Computational reconstruction | Reproduce learned operations outside their original network.           |
| Experimental automation      | Generate, test and falsify mechanistic hypotheses autonomously.        |

### 1.1 Scientific objective and operating doctrine

NOETOME should make a neural model an experimentally inspectable computational system: its internal operations, data dependencies, intermediate representations and behavioral changes become objects of investigation. The target is not a larger collection of activation edits but a coherent workflow from observation to a falsifiable mechanism and independently reproducible evidence.

The analogy with the KP15 reverse-engineering suite is deliberate. A binary analyst distinguishes an instruction decode from a lifted semantic operation, a candidate control-flow edge from a verified execution path, and an inferred function from a demonstrated equivalent implementation. NOETOME should enforce analogous distinctions for neural computation, without pretending a transformer is an ordinary instruction stream.

```text
Inventory -> Observe -> Hypothesize -> Intervene -> Measure
    ^                                      |
    |                                      v
    +-- Counterexample / refine <- Falsify / replicate
                                           |
                                           v
                                Qualified mechanism atlas
```

Every programme must define its model, task domain, input splits, intervention, controls, numerical tolerances and experimental budget. A useful finding includes the exact conditions under which it fails. Neural activity, correlation, causal effect, mechanism reconstruction and generalization are different levels of evidence.

### 1.2 Research programme definitions

| Programme | Initial experimental unit | Primary outputs | Success criterion |
| --- | --- | --- | --- |
| Neural debugging | One supported decoder model, layer/token stop, reversible edit | Site trace, state fork, trajectory and replay record | No-op parity; branch-local modification; original state restored |
| Cognitive tomography | Feature decomposition of selected residual/MLP sites | Feature basis, reconstruction and causal validation report | Quantified reconstruction; held-out feature interventions beat matched controls |
| Circuit discovery | Known toy-model computation, clean/corrupt input pairs | Typed candidate causal graph, per-edge evidence | Known circuit recovered, distractors rejected, held-out sufficiency/necessity measured |
| Fault and resilience | Controlled perturbation at an identified site | Propagation, recovery and interaction measurements | Reversible controlled response; compensatory behavior distinguished from noise |
| Cognitive hysteresis | Counterbalanced commitment/correction histories | Reversal curves, threshold estimates and intervention results | Effect isolated from token/order/wording confounds or explicitly rejected |
| Differential analysis | Related checkpoints with one controlled change | Coordinate mapping, behavioral delta, reciprocal patch evidence | Known change identified; untouched and sham controls preserved |
| Developmental analysis | Ordered training checkpoints | Capability trajectory, mechanism revisions and uncertainty | Comparable measurements across pinned checkpoints; missing data explicit |
| Functional transplantation | Compatible donor and recipient with known mechanism | Graft recipe, alignment, target and KEEP scores | Mechanism-specific transfer exceeds sham; preservation limits met |
| Computational reconstruction | Small known algorithm in a model organism | Typed neural IR, executable candidate, obligation ledger | Independent implementation matches held-out intermediate/final behavior within domain |
| Experimental automation | Finite set of competing hypotheses | Trial DAG, decision log, negative results, budget accounting | Bounded reproducible tests discriminate hypotheses or report inconclusive |

### 1.3 Common experimental substrate

These are proposed contracts; existing CLI commands and plan schemas remain supported.

- **Site identity:** checkpoint and adapter binding, original layer ID, tensor role, axes, token/batch scope and observation timing.
- **Observation and execution:** bounded trace capture, full-prefix replay reference, adapter-specific resumable state, immutable execution branches and explicit unsupported sites.
- **Intervention:** typed operation, geometry, source/target mapping, signed dose and units, composition order, lifetime and restoration rules.
- **Experiment:** hypothesis and alternatives, disjoint discovery/search/test sets, matched controls, budget and preregistered acceptance criteria.
- **Evidence:** exact model, tokenizer, code and workload identities, numerical results, failures, uncertainty, provenance and independent replication records.
- **Mechanism:** typed graph or executable approximation, supported input domain, causal evidence, unresolved obligations and counterexamples.

The first implementation should reuse the existing PyTorch adapter, patching, steering, plan and audit machinery under `src/aegis_lab/`. Start with eager dense decoder models and small synthetic workloads; qualify additional model families individually. No universal architecture, cache-resume or hardware support is implied.

### 1.4 Research pipeline and first vertical slice

1. Inventory a pinned local checkpoint and supported tensor sites.
2. Execute an unmodified workload and capture reference outputs.
3. Record a bounded, observer-only trace; verify it does not change the reference behavior.
4. Fork via full-prefix recomputation and apply a known reversible perturbation.
5. Run zero-dose, sham, matched-site and A→B→A restoration controls.
6. Evaluate held-out effects, preserve exact producer audits and record unresolved cases.
7. Export an immutable local evidence envelope, then optionally publish its authorized artifacts through a qualified suite adapter.

This slice establishes the numerical reference and provenance chain needed for every later programme. True token-cache and intra-layer continuation are subsequent milestones, not prerequisites for a useful first debugger.

### 1.5 Relationship with KP15-SUITE and related projects

NOETOME is a distinct neural reverse-engineering instrument alongside the native machine-code and application-analysis tools. It should retain a standalone installation and local execution path. Integrations are opt-in, versioned handoffs, not a requirement to run the whole ecosystem.

| Project | Integration point (proposed) |
| --- | --- |
| [KP15-SUITE](https://github.com/SWORDIntel/KP15-SUITE) | Common research workbench, local corpus placement, evidence envelopes and resource policy |
| [KP14](https://github.com/SWORDIntel/KP14) | Read-only legacy report/evidence interoperability where needed |
| [QIHSE](https://github.com/SWORDIntel/QIHSE) | Authenticated authoritative artifact and graph persistence, receipts and optional leases |
| [KEYSTONE](https://github.com/SWORDIntel/KEYSTONE) | Derived mechanism, experiment and counterexample retrieval; never authoritative |
| [METHRA](https://github.com/SWORDIntel/METHRA) | Resource-leased task orchestration and bounded reconstruction workloads after qualification |
| [Angryier](https://github.com/SWORDIntel/Angryier) | Symbolic counterexample search for restricted reconstructed executable functions or native code; not general tensor solving |
| [radare3](https://github.com/SWORDIntel/radare3) | Static analysis and native runtime/kernel provenance, not transformer graph reconstruction |
| [VEXEL](https://github.com/SWORDIntel/VEXEL) / [ISANITY](https://github.com/SWORDIntel/ISANITY) | Machine-code decoding and pinned instruction semantics for native-runtime investigation |
| ARCHWAY / rdb | Independent native decode evidence and controlled host-process debugging; separate from the neural debugger |
| [DEXWARD](https://github.com/SWORDIntel/DEXWARD) | Optional on-device Android inference and managed/native boundary analysis |
| [STRATA](https://github.com/SWORDIntel/STRATA) / Exploit-Index | Optional authorized service/component inventory and runtime advisory references |
| [CITADEL](https://github.com/SWORDIntel/CITADEL) | Future isolated execution placement, subject to existing qualification and execution holds |
| [ARXANT](https://github.com/SWORDIntel/ARXANT) | Optional agent-facing planning and orchestration; deterministic local runner enforces scope and budgets |

```text
NOETOME: observations, interventions, numerical evidence
    | 
    +-> QIHSE: authoritative evidence and lineage
    |       |
    |       +-> KEYSTONE: derived searchable references
    |
    +-> KP15: research intake / evidence reports
    |
    +-> METHRA: optional qualified resource-leased tasks
    |
    +-> Native analysis instruments: only for actual executable code
```

QIHSE owns authoritative persistence when enabled; KEYSTONE only accelerates retrieval. Use authenticated APIs and scoped principals, not direct database file access. Keep raw prompt and activation material local unless separately authorized. If a service is missing, preserve local evidence and report unsynchronized state; never claim durable external persistence from an in-memory fallback. The documented KP15 host resource limits apply when running under its workbench.

The [full integration matrix and qualification sequence](ROADMAP.md#3-kp15-ecosystem-handoff-matrix) specifies inputs, outputs, responsibilities, security boundaries and failure semantics. The initial integration target is an authenticated evidence round trip, followed by advisory index rebuilding and workbench intake. No external repository, submodule, deployment or adapter is changed merely by documenting this design.

## **2. Instruments worth developing**

### **Neural debugger — essentially GDB for transformers**

Introduce an instrumented execution environment with breakpoints and watchpoints at layer, token, attention-head, expert, neuron and feature boundaries.

The operator should be able to inspect intermediate representations, modify them, fork execution and compare counterfactual trajectories.

**Conceptual debugger interface — execution suspended**

| Illustrative state | Value |
| --- | --- |
| Layer | 18 / 32 |
| Token position | 147 |
| Breakpoint | Post-attention residual |
| Original trajectory | Interpretation A |
| Modified trajectory | Interpretation B |

A proposed interface, not an implemented debugger or measured result.

The difficult engineering problem is resumable computation: correctly preserving residual states, KV caches, token positions, RNG state, routing decisions and model-specific execution state.

This would enable actual neural fault reproduction rather than repeatedly restarting an entire experiment.

### **Cognitive tomography**

Move beyond individual neuron attribution towards reconstructing distributed representations.

Train or import multiple feature decomposition systems—sparse autoencoders, crosscoders, transcoders and supervised subspace probes—and compare their representations against direct interventions on the original network.

The research question is whether seemingly singular concepts are actually composed of smaller functional representations, and whether those representations change depending on context.

Sparse feature decomposition is already an active research area, but reconstruction fidelity and causal relevance remain important unresolved problems.

### **Automatic circuit discovery**

The current bounded neuron-group optimisation could evolve into a much more general graph-search engine.

Instead of identifying five neurons whose combined intervention produces an effect, discover the pathways connecting information extraction, intermediate transformation and output selection.

Use gradient-based attribution for candidate screening, exact activation and path patching for verification, and causal scrubbing to challenge the reconstructed circuit.

Google DeepMind's AtP\* research offers a useful starting point for reducing the number of expensive intervention passes. Anthropic's attribution-graph research provides a complementary approach to reconstructing feature-level computation.

### **Neural fault injection and resilience analysis**

Apply principles borrowed from hardware reliability engineering and software fault injection.

Introduce controlled perturbations into residual streams, attention matrices, router outputs, weights and cached states. Measure not merely performance deterioration, but how the model compensates.

Investigate whether models contain functional redundancy, alternative reasoning pathways, error-correcting mechanisms or distributed representations that survive substantial damage.

Potentially, you could distinguish components that are critical, redundant, compensatory or only recruited when another mechanism fails.

### **Cognitive hysteresis**

Construct controlled experiments where a model receives ambiguous information, commits to an interpretation and subsequently receives a decisive correction.

Measure how strongly the original interpretation persists as a function of its repetition, context position, evidence strength and previous generated outputs.

An especially interesting measurement would be the difference between the evidence required to establish an interpretation and the evidence required to dislodge it.

Use counterbalanced conversation histories to isolate anchoring, then patch internal states to identify where persistence occurs.

You could eventually investigate whether apparent stubbornness results from contextual conditioning, internal representation persistence, prior generated tokens or some combination.

### **Neural differential analysis**

Build the equivalent of BinDiff for models.

Compare base versus instruction-tuned checkpoints, successive releases, quantised versus original models, fine-tuned derivatives and different architectures.

Rather than merely reporting changed weights, determine which functional representations and computational pathways have changed.

Crosscoder-based model diffing has already demonstrated the feasibility of comparing internal representations, including across architectures.

The existing surgery and validation engine could take this further by experimentally testing whether identified differences account for specific behavioural changes.

### **Developmental tomography**

Rather than dissecting only completed models, examine their development throughout training.

Identify the checkpoint at which a particular capability emerges. Trace how its representation changes, whether its circuit develops gradually or abruptly, and whether early mechanisms are subsequently replaced.

EleutherAI's Pythia suite is particularly suitable because it provides 154 intermediate checkpoints per model, with controlled training-data ordering across model sizes.

This is effectively developmental biology for neural networks.

### **Functional transplantation**

One of the more ambitious experiments.

Identify a validated computational mechanism in model A and attempt to reproduce its function in model B, initially using closely related checkpoints.

The experiment would progress from same-architecture component replacement to learned representation alignment and eventually cross-architecture functional transfer.

Unlike ordinary distillation, the objective would be to transfer a **specific internal computational function**, not merely imitate the donor's outputs.

Failure is useful here: it could reveal hidden dependencies between mechanisms that initially appeared independent.

### **Neural decompilation**

Probably the most ambitious long-term direction.

Attempt to express identified neural mechanisms as compact mathematical functions, decision graphs, state machines or executable programs.

Start with deliberately trained model organisms implementing known algorithms, then progress towards arithmetic, relational reasoning, symbolic operations and entity tracking.

For every reconstructed mechanism, test whether an independently implemented version can reproduce its intermediate and final behaviour over held-out inputs.

The ultimate objective is not merely knowing *where* a computation occurs, but understanding *what computation is performed*.

## **3. Autonomous experimental engine**

This is what could bring everything together.

Instead of requiring a researcher to manually design thousands of interventions, introduce an experimental controller that maintains competing hypotheses and selects experiments according to their expected ability to distinguish between them.

A possible machine-readable experiment specification:

```yaml
experiment: contextual_hysteresis

hypothesis:
  claim: "Earlier semantic commitments influence later selection"
  competing:
    - surface_token_frequency
    - recent_context_dominance
    - persistent_distributed_representation

interventions:
  - activation_patch
  - path_patch
  - context_counterfactual
  - residual_subspace_projection

search:
  strategy: information_gain
  max_forward_passes: 10000
  checkpoint_resume: true

validation:
  heldout_prompts: required
  matched_controls: required
  reverse_intervention: required
  preserve_baseline_capabilities: true
  independent_replication: required
```

This is a proposed schema, not the existing CLI contract.

The controller should be capable of disproving its own hypotheses. A negative experiment should be retained as valuable evidence, rather than silently discarded.

## **4. Proposed instrument families**

Retain the existing `aegis_lab` package and intervention infrastructure initially, avoiding an unnecessary rewrite.

| Proposed instrument | Purpose                                      |
| ------------------- | -------------------------------------------- |
| `TRACE`             | Internal execution tracing                   |
| `DEBUG`             | Breakpoints and counterfactual execution     |
| `TOMOGRAPH`         | Distributed representation discovery         |
| `CIRCUIT`           | Causal computational graph reconstruction    |
| `DIFF`              | Functional checkpoint comparison             |
| `FAULT`             | Controlled perturbation and resilience       |
| `ONTOGENY`          | Training-time mechanism development          |
| `GRAFT`             | Functional transplantation                   |
| `DECOMPILE`         | Computational reconstruction                 |
| `EXPERIMENT`        | Automated experimental orchestration         |
| `ATLAS`             | Searchable catalogue of validated mechanisms |

ATLAS could eventually become particularly valuable: an indexed repository of experimentally identified circuits, their dependencies, checkpoint compatibility, counterexamples and replication status. QIHSE and KEYSTONE could serve as optional storage and retrieval backends.

## **5. Full implementation roadmap**

The [engineering roadmap](ROADMAP.md) is the canonical development plan. It includes eight delivery phases, detailed work packages, dependencies, exit gates, proposed versioned schemas, the KP15 handoff matrix and twelve initial experiments.

| Phase | Scope | Required milestone |
| --- | --- | --- |
| P0 | Baseline and qualification | Freeze audited fixtures and existing regression baseline |
| P1 | Experimental substrate and TRACE | No-op trace parity, typed sites, bounded provenance |
| P2 | DEBUG, FAULT, initial EXPERIMENT | Deterministic fork/replay, reversible perturbation and bounded runner |
| P3 | TOMOGRAPH, CIRCUIT | Known-mechanism recovery and held-out causal verification |
| P4 | DIFF, ONTOGENY, hysteresis | Validated alignment, longitudinal and controlled path-dependence experiments |
| P5 | GRAFT, DECOMPILE | Controlled mechanism transfer and independent executable reconstruction |
| P6 | ATLAS, mature EXPERIMENT, ecosystem bridges | Independent replication, authenticated persistence, advisory retrieval |
| P7 | Scaling and qualification | Measured resource/performance gains and reproducible supported release |

### Immediate development priorities

1. Preserve existing CLI and audit contracts, inventory available adapter sites and freeze deterministic fixtures.
2. Implement observer-only TRACE and verify numerical parity.
3. Implement a replay-based DEBUG fork and a reversible FAULT experiment with A→B→A validation.
4. Build the bounded EXPERIMENT runner and the first known-circuit discovery benchmark.
5. Introduce authenticated QIHSE evidence export, followed by KEYSTONE and KP15 handoffs, once local evidence is reliable.

The long-term ambition is to treat neural networks as reverse-engineerable computational systems rather than opaque statistical artefacts. The existing surgery toolkit remains the foundation; new research instruments and cross-suite interfaces are planned until qualified against explicit tests. No model experiment or integration implementation is claimed by this roadmap.
