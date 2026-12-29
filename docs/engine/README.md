# NOETOME documentation index

The integrated source tree has two peer Python packages and one distribution.
There is no nested engine checkout.

| Package | Entry points | Preserved scope |
|---|---|---|
| `src/aegis_lab` | `aegis`, `aegis-neurosurgery`, `aegis-neurosurgery-advanced` | Existing model adapters, surgery plans, guarded editing/validation, recovery, quantization, and optional service and hardware surfaces. See [toolkit capabilities](../neurosurgery/CAPABILITIES.md). |
| `src/noetome` | `noetome`, `python3 bin/noetome.py` | Typed local evidence, replay, debugger, behavioral DIFF, causal work, lineage, CPU rank-one iteration and existing checkpoint surgery commands. See [analysis](guides/analysis.md) and [CPU runbook](guides/cpu-iteration.md). |

The combined `aegis-lab` wheel retains the previous install requirements and
extras; it now requires Python 3.10 or later. A source checkout still permits
`python3 -I -S bin/noetome.py capabilities` with no installed model libraries.
Tensor-backed features load their dependencies only when invoked. Co-location
does not change backend qualification or imply engine-to-toolkit dispatch.

This is a local candidate. The KP15 launcher contract remains `bin/noetome.py`
relative to `suite/NOETOME`; switching its published pin is a separate step.

- [Architecture](ARCHITECTURE.md): boundaries and planned engine roles.
- [Integration](INTEGRATION.md): suite interfaces and qualification gates.
- [Roadmap](ROADMAP.md): staged work and acceptance criteria.
- [Sources](SOURCES.md): source observations and limitations.
- [Bounded analysis](guides/analysis.md): supervised execution, tiny-model debugger,
  behavioral diff, causal controls, Ablation-derived local screening/patching and limits.
- [Local dataset handoff](guides/datasets.md): implemented optional consumer,
  strict v1 manifest, CLI usage, limits and tests.

These documents stand alone; references to KP15-SUITE paths are contextual code
paths, not links into this repository. KP15's generated architecture HTML is a
separate site. A future private NOETOME website requires a responsive layout
usable on Android and iOS (including touch and keyboard access); no site is
shipped or deployed here.
