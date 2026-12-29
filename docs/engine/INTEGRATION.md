# KP15 integration map

Status: private KP15 parent publishes the local CPU CLI, thin bridge and pinned
NOETOME submodule; remote execution, storage and resource admission remain proposed.
Paths below are repository-root relative unless explicitly marked upstream.
Historical source observations are not live integration tests. The table records
integration goals; the local implementation boundary is stated separately below.
See [SOURCES.md](SOURCES.md) for links and [ROADMAP.md](ROADMAP.md) for gates.

## 1. Every architectural level

| Level | Current integration point | Proposed change | Required evidence before calling it integrated |
|---|---|---|---|
| Source/package | Private parent pins independent `suite/NOETOME` submodule | Qualify additional backend pins and licenses beyond the tiny CPU fixture | Clean installation, build and core tests with aegis_lab/nebius/VectorReVamp absent; no developer-home dependency |
| Intake | `bin/kp15_intake.py`, `bridge/intake_pipeline.py`, `bridge/input_classifier.py` | Add explicit model-manifest intake lane; metadata-only inventory first | No weights loaded during classification; shard/tokenizer binding; native/archive behavior unchanged |
| Core model runtime | Local `torch-tiny-mlp-v1` two-layer ReLU fixture only | Qualified framework adapter plus NOETOME-owned analysis/intervention contracts | Known-model fixture and pinned local checkpoint tests; state, geometry, cleanup and audit guarantees verified |
| Optional training/data tooling | Pinned `training/nebius` and `training/VectorReVamp` submodules; external Ablation | Optional training/jobs and synthetic test generation; aegis_lab contemplated only as a synthetic testing-data producer | Reviewed artifact-only handoff; no producer import or automatic cloud execution from NOETOME |
| Execution/resources | METHRA scheduling policy; `methra-runtime/src/dag.rs`; `MethraExecutionLease` | Add a qualified neural admission translation with CPU/RAM/device/VRAM/forward budgets | Denial, expiry, concurrent allocation, cancellation and restart tests; no nested unrestricted pool |
| Engine bridge | Published `bridge/engine_bridge.py` has thin `NoetomeBridge` and lazy `Kp15SuiteBridge.noetome` | Typed methods beyond experiment operations, if needed | Missing engine is unavailable, not successful; structured argv; strict JSON/version checks and bounded timeout reporting |
| Operator CLI | `bin/kp15ctl noetome` delegates structured arguments to the local launcher | Additional help/status surfaces only if required | Other commands remain unchanged; no Python interpolation of user paths; missing package honest |
| Agent/RPC | `api/kp15d.py:97`; `bin/kp15agent-cli` | Typed capability/run/status/cancel/resume requests with principal and request ID | Authentication enforced before dispatch; no arbitrary-shell translation; restart/cancel tested |
| Configuration | `config/kp15.toml`, `config/kp15.host.toml` | Optional `[noetome]` settings for executable, qualified backends, storage mode and ceilings | Defaults disabled; paths portable; malformed/unknown options fail; no automatic downloads |
| Artifacts | Corpus/state layout and `qihse.artifact.v1` | Neural schemas + immutable chunks wrapped by suite provenance envelope | Content/parent hashes verify, partial manifests stay partial, source models never overwritten |
| Authoritative persistence | `bridge/qihse_bridge.py` and authenticated QIHSE API/SDK | Qualified byte-storage adapter with explicit principal and durable server receipts | Put/get exact bytes, algorithm-correct hashes, auth rejection, outage and restart persistence |
| Retrieval/ATLAS | KEYSTONE advisory index | Index compact mechanism summaries, compatibility, evidence stage and authoritative IDs | Scope-filtered retrieval; stale/missing artifact reported; deterministic rebuild and deletion/retraction handling |
| Planning | `suite/parrot-sabot` evidence feeders | Optional compact NOETOME report feeder | Digest/schema validation; imported text remains untrusted evidence, not instructions or verified findings |
| Native analysis | ISANITY/VEXEL/radare3/METHRA/Angryier | Separate native-runtime/kernel artifact references alongside neural reports | Exact binary hash and address mapping; no tensor-to-instruction identity conflation |
| Debugging | `suite/rdb`, `RdbBridge` | Optional correlation of native worker diagnostics with neural run IDs | Native debug event cannot masquerade as neural breakpoint/resume evidence |
| Android | `suite/DEXWARD` extraction and JNI boundaries | Explicit transfer of discovered model assets to model intake; libraries stay native | Model format/backend qualified; extraction does not execute model or imply Android inference support |
| Fingerprinting/intelligence | STRATA and Exploit-Index | Optional model-runtime SBOM/version context | A matched component/CVE is advisory, never proof of model mechanism or exploitation |
| Windows lab | `suite/sysmonctl-rs` | Optional separate driver/runtime diagnostics linked by run ID | No automatic driver load, DACL probe or VM mutation from a neural experiment |
| Other suite directories | ARCHWAY and `bla` are present but absent from the supplied 13-node map | Record their interfaces if an actual requirement emerges | No fabricated integration edge solely to connect every directory |
| Host deployment | Top-level `Makefile`, bootstrap scripts | Explicit opt-in package build/test/install targets using suite CPU ceiling | No torch dependency added to every native engine; release CLI retained |
| VM/OCI deployment | `deploy/oci/`, `deploy/scripts/`, `systemd/` | Optional unprivileged offline CPU worker profile; GPU profile only after qualification | Read-only inputs/root, bounded writable artifacts, no nested VM, no new public listener |
| Documentation | `docs/build_architecture_doc.py`, `docs/architecture_guides.py`, generated HTML | Add proposed neural node, four-stage guide, workflow and status-tagged edges | Source/HTML consistency, keyboard/offline UI tests, source links and no protected-tree reads |
| Tests/observability | `tests/`, suite-local tests, run journals | Contract/replay/real-boundary suites and structured resource metrics | Tests reflect both negative outcomes and unsupported backends; no success-shaped mock presented as live integration |

## 2. Inter-engine edge policy

The initial required edges are:

1. **KP15 control → NOETOME:** validated requests, capability discovery and lifecycle.
2. **METHRA resource policy → NOETOME:** bounded admission, not neural semantics.
3. **NOETOME → qualified model backend:** independent inspection and intervention.
4. **NOETOME → local immutable evidence / QIHSE:** provenance and publication state.
5. **QIHSE-backed mechanism records → KEYSTONE:** rebuildable advisory retrieval.

Other edges are conditional on a concrete artifact/workflow. “Integrated at every
level” means consistent identity, control, resources, evidence, operation and
verification—not every engine running on every experiment.

`training/` is a separate optional producer area, not another suite engine.
Reviewed datasets/checkpoints may flow from it to NOETOME or other consumers,
but there is no required runtime edge to aegis_lab, nebius or VectorReVamp. Keep their package
dependencies, credentials, job lifecycle and cloud costs out of suite defaults.
See the parent KP15-SUITE `training/README.md` for the optional training layout
and artifact contract; this path is not present in standalone NOETOME.

Add the eventual NOETOME node to the execution/product area or a dedicated neural
band without crowding the existing fixed map. Mark unimplemented edges dashed and
label them proposed. Update `NODES`, `EDGES`, `TOOL_GUIDES` and `WORKFLOWS` together;
then regenerate HTML, rather than hand-editing `docs/architecture.html`. Current
tests include exact tab/map assertions, so a deliberate layout extension needs
matching tests, not relaxed assertions. The present plan leaves these files alone.

## 3. Implemented local CLI and proposed remote request flow

From the repository root (choose a fresh output directory on every run):

```sh
mkdir -p corpus/NOETOME
bin/kp15ctl noetome capabilities --format json
bin/kp15ctl noetome inventory --model suite/NOETOME/examples/absolute_sum.model.json
bin/kp15ctl noetome experiment validate --spec suite/NOETOME/examples/absolute_sum.experiment.json
bin/kp15ctl noetome experiment run --spec suite/NOETOME/examples/absolute_sum.experiment.json --output-dir corpus/NOETOME/bridge-first-run
```

The direct launcher is `python3 suite/NOETOME/bin/noetome.py` with identical arguments.
The parent and source repositories are private; initialize the pinned submodule
with `git submodule update --init -- suite/NOETOME` from an authorized parent clone.
The parent bridge's timeout is bounded, but an escaped detached descendant may
keep inherited pipes open and must be reported as cleanup unconfirmed.
`NoetomeBridge.capabilities()`, `.inventory(model)`, `.validate(spec)` and
`.run(spec, output_dir)` use structured argv; `Kp15SuiteBridge.noetome` is lazy.
The optional artifact consumer exposes `dataset validate --manifest PATH`.
There is no experiment status/cancel/resume command, ATLAS query, daemon route,
QIHSE publication or METHRA neural resource admission. The CLI additionally exposes
bounded `debug`, `diff` and `causal` commands through the same launcher; see
[analysis commands](guides/analysis.md). Execution uses parent-supervised POSIX workers;
internal functions remain cooperative. This is not a persistent remote job service.

Request handling: authenticate/authorize where applicable → schema validation →
resolve bound local artifacts → capability check → estimate/admit resources →
execute in unprivileged worker → validate output manifest → publish if requested
→ emit a small result referencing retained evidence. This is the future remote
flow, not the local CLI's authentication/storage contract. Local validation may
read bounded JSON checkpoint data for shape/digest checks but must not instantiate
a torch model, contact QIHSE or execute a model plugin.

Keep structured arguments end-to-end. Checkpoint IDs are not paths supplied to a
shell. Validate output roots and symlink resolution. Keep requests idempotent;
unknown completion requires status/receipt inspection, not blind execution retry.
A status response must distinguish installed, available, qualified and running.

## 4. Observed gaps: integration prerequisites, not fixes made here

### G1 — QIHSE publication does not yet establish durable tensor storage

At `bridge/qihse_bridge.py:313-353`, offline fallback can return `verified: True`;
graph data is only held in client memory. At `:359-385`, `put_artifact` computes
metadata but sends `payload_base64: None`. At `:99-105`, a missing BLAKE3 module
falls back to SHA-256, while `:368` still prefixes `blake3:`.

**Gate:** qualify or repair the shared authenticated transport before NOETOME
publication. Require actual payload transfer, algorithm-correct IDs, authenticated
server receipts and independent read-back. Do not clone this client into NOETOME
or accept its offline receipt as publication. Until then, retain honest local
artifacts with publication state `local-only`/`pending`; required publication
fails closed. Sending a principal string is not proof of principal authorization.

### G2 — API token creation is not request authentication

`api/kp15d.py:168` reads/creates a token, but `:185-191` dispatches parsed requests
without checking it. The generic `run` handler at `:114-149` executes a shell
command. Its advertised lease policy is not enforced by that handler.

**Gate:** do not enable a NOETOME remote execution route through this path as-is.
Add tested authentication/authorization and a typed, allowlisted execution path
in the shared daemon before exposing it. Local CLI operation remains possible;
loopback binding alone is not authorization. No daemon was started in this task.

### G3 — existing lease records are not a GPU lease service

`MethraExecutionLease` in `suite/METHRA/crates/methra-re/src/native_handoff.rs:255`
contains lease/job identity, timeout, instruction budget and maximum states.
`suite/METHRA/crates/methra-runtime/src/dag.rs:1-4` explicitly describes a
single-threaded reference scheduler; `ExecutionBudget` tracks tasks/units.

**Gate:** keep METHRA's ownership, but qualify a real shared admission interface
for neural resources. Do not claim those structs already enforce VRAM or
forward-pass budgets. First delivery is CPU-only with explicit local limits;
mark cross-engine admission unqualified until integration tests establish it.

### G4 — roadmap feasibility is not backend qualification

The PDF proposes resumable computation and open research programmes. Existing
capture hooks and intervention APIs do not prove complete cache/RNG/router state
capture or resume. The implemented tiny torch MLP backend supports local forwards,
hidden scaling and a single actual hidden-activation pause/resume/fork boundary;
transformer resume, general state capture and GPU support remain unqualified. The inspected training tools are not substitutes for those backends.

**Gate:** record the selected backend revision and dependency hashes, select one
model and prove equivalence before calling DEBUG resumable. No claim of
cross-architecture grafting, neural decompilation completeness or working GPU
support follows from this plan.

## 5. Deployment and evidence lifecycle

- Pin NOETOME source, selected backend, Python and model/runtime assets;
  keep CPU and optional GPU dependency sets distinct. Reuse current dependencies
  before adding TransformerLens/SAE/crosscoder packages; license, version and
  adapter qualification precede integration.
- No model weights bundled in container images by default. Mount reviewed local
  assets read-only; make run roots explicit. Test a network-disabled CPU install
  using pre-staged artifacts.
- No public bind. Remote execution stays on the existing headless control plane
  after G2; a worker needs no listening socket.
- Publish immutable tensor chunks first, then their verified manifest and result.
  Keep request/attempt IDs, chunk checksums and server receipt identities so an
  interrupted upload can resume idempotently without rerunning the experiment.
- Local-only experiments must work without QIHSE/KEYSTONE; “required publication”
  must fail if either required boundary cannot be verified. An unavailable search
  index must not erase authoritative experiment evidence.
- KEYSTONE indexes bounded summaries, not giant activations or unrestricted
  prompts. Inherit principal/tenant/classification filters; resolve authoritative
  artifact references before presenting claims as validated.
- Garbage collection may remove disposable staging only after verified final
  publication or explicit retention expiry. Retain failures, model debt,
  counterexamples, release executables and reproducibility assets. Never delete
  source checkpoints or useful evidence as build cleanup.
