# NOETOME (formerly Ablation)

**An experimental reverse-engineering environment for artificial cognition.**

NOETOME is intended to evolve from a neural surgery toolkit into a full reverse-engineering laboratory for neural computation.

The existing machinery already covers structural surgery, activation patching, neuron interactions, directional editing, recovery, quantisation and independently measured interventions. The next significant advancement is not simply the ability to manipulate more neurons. It is the ability to discover, reconstruct and experimentally verify the computational mechanisms responsible for complex behaviour.

Think of the progression from a hex editor to a full reverse-engineering laboratory.

For the current implementation, see the [capability and interface guide](docs/neurosurgery/CAPABILITIES.md), [surgery manual](docs/neurosurgery/README.md), [neuron steering guide](docs/neurosurgery/NEURON_STEERING.md) and [operations guide](docs/OPERATIONS.md).

## **1. Experimental research programmes**

The important architectural principle is to make each of these stages programmable, composable and reproducible, using the existing intervention and audit machinery as the foundation.

| Research programme           | Experimental objective                                                 |
| ---------------------------- | ---------------------------------------------------------------------- |
| Neural debugging             | Pause, inspect and manipulate computation during inference.            |
| Cognitive tomography         | Reconstruct distributed representations of concepts and relationships. |
| Circuit discovery            | Identify functional pathways rather than individual neurons.           |
| Neural fault injection       | Investigate failure propagation and compensatory mechanisms.           |
| Differential analysis        | Explain behavioural differences between model versions.                |
| Developmental analysis       | Observe capabilities forming during training.                          |
| Functional transplantation   | Transfer a learned mechanism between compatible models.                |
| Computational reconstruction | Reproduce learned operations outside their original network.           |
| Experimental automation      | Generate, test and falsify mechanistic hypotheses autonomously.        |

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

## **5. Implementation priorities**

### 01 — Experimental infrastructure

Unified intervention API, reproducible execution state, experiment schemas and provenance.

### 02 — Mechanism discovery

Attribution screening, circuit graphs, causal verification and fault injection.

### 03 — Comparative cognition

Model diffing, developmental analysis and semantic persistence experiments.

### 04 — Neural engineering

Functional transplantation, mechanism reconstruction and executable approximations.

### 05 — Autonomous research

Hypothesis competition, experimental scheduling and cumulative mechanism atlas.

The immediate priorities are the neural debugger, automated circuit discovery and experimental controller. They provide reusable machinery for virtually every other research programme described above.

The long-term ambition would be to treat neural networks as reverse-engineerable computational systems rather than opaque statistical artefacts.

These are proposed research and engineering directions grounded in the existing repository documentation and published interpretability research. The roadmap does not establish that every proposed instrument is feasible across all architectures or that the proposed experiments have been run. Several of the later programmes are genuine open research problems.
