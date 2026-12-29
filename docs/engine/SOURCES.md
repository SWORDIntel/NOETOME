# Sources and confidence boundaries

Original planning snapshot: 2026-12-10. Original source hashes below remain
unchanged. The subsequent local CPU slice is separate implementation evidence:
see qualification report in the KP15 parent (`corpus/NOETOME-PLANNING/06_reports/local-cpu-qualification.md`).
Only actual local fixture checks recorded there establish execution evidence;
no cloud jobs, services, remote or GPU experiments are inferred. Planning
material is operator-supplied private source; source hashes identify snapshots,
not permissions to redistribute. Large corpus evidence is not bundled here.

## Supplied documents

### Experimental roadmap

Original: `NOETOME_Experimental_Roadmap.pdf`, eight pages, supplied from the
operator's Downloads directory. SHA-256:
`491652bc283845b02e0ebccda1f9dde77a26af695e60ec9699d0d0e81313e12d`.

Retained full text extraction in the KP15 parent (`corpus/NOETOME-PLANNING/01_sources/NOETOME_Experimental_Roadmap.txt`)
using `pdftotext -layout`; SHA-256:
`edf9bd70f22a6c6e98924c471e13ea1e15ec4bac22cc57f2ebd6c9173cf6686f`.
The PDF remains in its original location; the extraction preserves prose, not
all graphic geometry. Diagrams are illustrative, not measured results.

| PDF pages | Requirement incorporated |
|---|---|
| 1 | Neural debugging, cognitive tomography, circuit discovery, neural fault injection, differential analysis, developmental analysis, functional transplantation, computational reconstruction, experimental automation |
| 2 | Breakpoints/counterfactual execution and full resumable state; multi-method feature decomposition |
| 3 | Attribution screening followed by exact intervention/scrubbing; resilience and compensation |
| 4 | Contextual hysteresis controls and functional checkpoint comparison |
| 5 | Training snapshots, compatible-first grafting and known-algorithm reconstruction |
| 6 | Competing hypotheses, bounded experiments, heldouts/controls/reverse intervention/independent replication; retain negatives |
| 7 | All eleven instruments and QIHSE/KEYSTONE storage/retrieval retained; aegis_lab packaging suggestion explicitly rejected by operator |
| 8 | Infrastructure → discovery → comparison → engineering → automation; debugger/circuits/controller priority; open research limits |

The named AtP*, attribution-graph, crosscoder and Pythia research references were
not independently reviewed here. Treat them as research leads, not pinned
libraries, implementation evidence or reproduced results. The PDF itself says
its shared conversation URL could not be independently opened.

### QIHSE API / NOETOME nine-agent feedback

The retained operator-supplied design in the KP15 parent (`corpus/NOETOME-PLANNING/01_sources/QIHSE_API_NOETOME_Agent_Structure_Plan.md`) is preserved unchanged; its SHA-256 is in the parent source manifest (`corpus/NOETOME-PLANNING/01_sources/manifest.json`). Sections 2–10 inform ownership, coordination, identity and storage gates; section 14 informs the operator-facing milestones in the [delivery roadmap](ROADMAP.md). Its remote snapshot is not the local implementation baseline. Its model recommendations, literature references and proposed SWACP guarantees were not independently qualified by this documentation change.

### KP15 architecture

The supplied `Documents/KP15-SUITE/docs/architecture.html` resolves to the current
checkout's architecture HTML (`docs/architecture.html` in KP15-SUITE), not a second
architecture fork. Snapshot SHA-256:
`478854ffa283eb42234e47b7b885c935fe9d1e85de7a2cb7cd22a44f76c73ec1`.

Read its graph/relationship structure and the source definitions used to build
it; cross-checked relevant runtime source rather than relying on narrative
capability claims. Existing unrelated modifications were present and preserved.

## Current source anchors

Line numbers are observations from this snapshot and may move in later work.

| Source | Observation used |
|---|---|
| KP15 `docs/build_architecture_doc.py`, lines 68–196 | Thirteen current engine nodes, ownership, explicit design-stage qualifications and protected QIHSE handling |
| KP15 `docs/architecture_guides.py` | Shared guide/workflow definitions consumed by the generator |
| KP15 `tests/test_architecture_explorer.py`, lines 46–143 | Node/guide/source consistency, generated HTML consistency, proposed edges and protected-tree tests |
| KP15 `AI_WORKBENCH_GUIDE.md`, lines 34–69 | Explicit principal requirement, authenticated API/SDK access and artifact lineage |
| KP15 `bridge/engine_bridge.py`, lines 647–753 | Thin capabilities/run pattern, honest missing-engine behavior and master bridge integration point |
| KP15 `bin/kp15ctl`, line 33 onward | Existing Bash dispatch to component tools; status text is not a capability qualification |
| KP15 `api/kp15d.py`, lines 97–149, 164–194 | Generic shell job path; token created but not checked before dispatch; prerequisite G2 |
| KP15 `bridge/qihse_bridge.py`, lines 99–105, 293–385 | Hash fallback, offline receipts and metadata-only payload handoff; prerequisite G1 |
| KP15 `bridge/input_classifier.py`, lines 1–29 | Existing content-based native/Android/firmware classifier; model lane must be added deliberately |
| KP15 `suite/METHRA/crates/methra-re/src/native_handoff.rs`, lines 253–261 | Native lease record has no verified neural/GPU admission interface |
| KP15 `suite/METHRA/crates/methra-runtime/src/dag.rs`, lines 1–4, 26–30 | Single-threaded reference scheduler and task/unit budget; prerequisite G3 |
| KP15 `Makefile`, lines 4–12 | Existing safe-core cap; avoid adding unrestricted numerical worker pools |
| KP15 `deploy/oci/DESIGN.md` | Existing deployment documentation to extend rather than introducing a new appliance |

## Historical separate-training proposal (superseded for Ablation)

The local evolution candidate co-locates `aegis_lab` and `noetome` in canonical
NOETOME. The paragraphs below document the earlier split, not the intended
end state. Published KP15 pins have not been changed by this candidate.

The operator explicitly rejected aegis_lab as a NOETOME runtime/decompilation
dependency. Its only contemplated KP15 role is AI synthetic testing-data
generation, outside `suite/`. This supersedes the original plan's reuse proposal;
the original PDF/text remains unchanged as historical source evidence.

The operator requested nebius, VectorReVamp and Ablation as submodules. They are
pinned under the KP15 parent `training/`, not imported by NOETOME. The standalone
Ablation development checkout and the KP15 submodule were aligned to the same
committed revision on `SWORDIntel/Ablation`. Uncommitted drafts do not change the
submodule pin.

| Source | Observation used |
|---|---|
| KP15 `training/Ablation` (initial pin `b0eaeeeadaf74351d7531cfe63c61a1be0a295ba`) | Source checkout for review; does not qualify the proposed synthetic-data producer or add a NOETOME dependency |
| KP15 `training/nebius/pyproject.toml` | Python 3.10+ training harness with nebius-harness/nebius-runner entry points and separate optional trainer dependencies |
| KP15 `training/nebius/docs/HARNESS.md` | Offline planning/validation is separate from explicit cloud submission |
| KP15 `training/nebius/nebius_harness/cli.py`, line 163 | Local plan construction inspected; no job was launched |
| KP15 `training/VectorReVamp/README.md` and `training/VectorReVamp/setup.py` | Test/data generation tooling; source inclusion does not establish quality or runtime qualification |

The source manifest records exact submodule commits and published remotes. P0 now
qualifies an independent model backend, not an aegis_lab adapter. No training tool
code was executed or changed, and no general resumable neural debugger was
established by this inspection.

## Verification record

The source manifest and retained planning checks live under
`corpus/NOETOME-PLANNING/` in the KP15 parent.
CodeGraph retrieval was incomplete (fan-out/lexical budget limits), so relevant
source was inspected directly. Link/hash/coverage checks validate documentation,
not runtime qualification, research conclusions or third-party integrations.
The manifest status now distinguishes implemented local fixtures from proposed
advanced integration without replacing historical source digests.
