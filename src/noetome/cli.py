"""JSON command surface for bounded local CPU analysis; no shell or daemon."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _parser():
    parser = _Parser(prog="noetome")
    commands = parser.add_subparsers(dest="command", required=True)
    capabilities = commands.add_parser("capabilities")
    capabilities.add_argument("--format", choices=["json"], default="json")
    inventory = commands.add_parser("inventory")
    inventory.add_argument("--model", required=True)
    gpu = commands.add_parser("gpu", help="read or screen a saved GPU snapshot; no GPU execution")
    gpu_actions = gpu.add_subparsers(dest="action", required=True)
    for action in ("inventory", "plan"):
        command = gpu_actions.add_parser(action)
        command.add_argument("--snapshot", required=True)
        command.add_argument("--expected-snapshot-sha256")
        if action == "plan":
            command.add_argument("--estimated-peak-device-bytes", type=int, required=True)
    experiment = commands.add_parser("experiment")
    actions = experiment.add_subparsers(dest="action", required=True)
    validate = actions.add_parser("validate")
    validate.add_argument("--spec", required=True)
    run = actions.add_parser("run")
    run.add_argument("--spec", required=True)
    run.add_argument("--output-dir", required=True)
    verify = actions.add_parser("verify", help="verify retained local experiment evidence")
    verify.add_argument("--output-dir", required=True)
    verify.add_argument("--expected-result-sha256")
    dataset = commands.add_parser("dataset")
    dataset_actions = dataset.add_subparsers(dest="action", required=True)
    dataset_validate = dataset_actions.add_parser("validate")
    dataset_validate.add_argument("--manifest", required=True)
    ontogeny = commands.add_parser("ontogeny", help="inspect pinned local checkpoint lineage")
    ontogeny_actions = ontogeny.add_subparsers(dest="action", required=True)
    ontogeny_validate = ontogeny_actions.add_parser("validate")
    ontogeny_validate.add_argument("--spec", required=True)
    ontogeny_validate.add_argument("--expected-spec-sha256", required=True)
    for name in ("diff", "causal"):
        tool = commands.add_parser(name)
        tool_actions = tool.add_subparsers(dest="action", required=True)
        for action in ("validate", "run"):
            command = tool_actions.add_parser(action)
            command.add_argument("--spec", required=True)
            if action == "run":
                command.add_argument("--output-dir", required=True)
        if name == "causal":
            causal_actions = tool_actions
    # These are tiny-MLP causal methods; keep the top-level capability envelope stable.
    for action in ("patch", "screen"):
        command = causal_actions.add_parser(action)
        command.add_argument("--model", required=True)
        command.add_argument("--spec", required=True)
        command.add_argument("--output-dir", required=True)
        command.add_argument("--timeout-seconds", type=float, default=30)
        if action == "screen":
            command.add_argument("--top-k", type=int)
    debug = commands.add_parser("debug")
    debug_actions = debug.add_subparsers(dest="action", required=True)
    for action in ("validate", "pause", "resume", "fork"):
        command = debug_actions.add_parser(action)
        if action != "pause":
            command.add_argument("--state", required=True)
            command.add_argument("--expected-state-sha256")
        if action in ("pause", "resume"):
            command.add_argument("--model", required=True)
        if action in ("pause", "fork"):
            command.add_argument("--output-dir", required=True)
        if action == "pause":
            command.add_argument("--inputs", nargs="+", type=float, required=True)
        if action == "resume":
            command.add_argument("--index", type=int)
            command.add_argument("--scale", type=float)
        if action != "validate":
            command.add_argument("--timeout-seconds", type=float, default=30)
    surgery = commands.add_parser("surgery")
    surgery_actions = surgery.add_subparsers(dest="action", required=True)
    for action in ("validate", "run"):
        command = surgery_actions.add_parser(action)
        command.add_argument("--spec", required=True)
        if action == "run":
            command.add_argument("--output-dir", required=True)
            command.add_argument("--timeout-seconds", type=float, default=300)
    gguf_surgery = commands.add_parser("gguf-surgery")
    gguf_surgery_actions = gguf_surgery.add_subparsers(dest="action", required=True)
    for action in ("validate", "run"):
        command = gguf_surgery_actions.add_parser(action)
        command.add_argument("--spec", required=True)
        if action == "run":
            command.add_argument("--output-dir", required=True)
            command.add_argument("--timeout-seconds", type=float, default=300)
    lora = commands.add_parser("lora", help="offline adapter-only tiny CPU fitting and evaluation")
    lora_actions = lora.add_subparsers(dest="action", required=True)
    lora_fixture = lora_actions.add_parser("fixture")
    lora_fixture.add_argument("--output-dir", required=True)
    lora_fixture.add_argument("--timeout-seconds", type=float, default=5)
    for action in ("fit", "evaluate"):
        command = lora_actions.add_parser(action)
        command.add_argument("--spec", required=True)
        command.add_argument("--expected-spec-sha256", required=True)
        command.add_argument("--output-dir", required=True)
        if action == "evaluate":
            command.add_argument("--adapter", required=True)
            command.add_argument("--expected-adapter-sha256", required=True)
    return parser


def _debug(args):
    from .runtime.debugger import (
        fork_hidden_state,
        load_state,
        pause_hidden_state,
        resume_hidden_state,
    )
    from .runtime.execution import run_worker

    if args.action == "validate":
        state = load_state(args.state, expected_state_sha256=args.expected_state_sha256)
        return {"schema": "noetome.debug-validation.v1", "valid": True,
                "state_sha256": state["state_sha256"], "execution_performed": False}
    kwargs = {} if args.action == "pause" else {
        "expected_state_sha256": args.expected_state_sha256}
    if args.action == "pause":
        function, arguments = pause_hidden_state, (args.model, args.inputs, args.output_dir)
    elif args.action == "fork":
        function, arguments = fork_hidden_state, (args.state, args.output_dir)
    else:
        if (args.index is None) != (args.scale is None):
            raise ValueError("--index and --scale must be supplied together")
        function, arguments = resume_hidden_state, (args.model, args.state)
        if args.index is not None:
            kwargs["intervention"] = {"site": "hidden", "operation": "scale",
                                      "index": args.index, "value": args.scale}
    worker = run_worker(function, *arguments, timeout_seconds=args.timeout_seconds, **kwargs)
    execution = {"status": worker.status, "cleanup_confirmed": worker.cleanup_confirmed,
                 "memory_enforcement": worker.memory_enforcement}
    if worker.status == "completed" and worker.cleanup_confirmed:
        return {**worker.value, "execution_boundary": execution}
    return {"schema": "noetome.debug-result.v1",
            "status": "failed" if worker.status == "completed" else worker.status,
            "reason": worker.error or "worker cleanup was not confirmed", "execution_boundary": execution,
            "model_debt": ["Interrupted operations may leave partial local artifacts; inspect the output directory."]}


def _causal_method(args):
    """Supervise a whole local method and retain an honest terminal JSON record."""
    import hashlib
    import math
    import os

    from .contracts import _decode, read_bytes
    from .runtime.execution import run_worker
    from .runtime.session import _fresh_directory, _open

    if not math.isfinite(args.timeout_seconds) or not 0 < args.timeout_seconds <= 300:
        raise ValueError("timeout_seconds: expected >0 and <=300")
    raw = read_bytes(args.spec)
    declaration = _decode(raw)
    if args.action == "patch":
        from .runtime.patching import run_hidden_patching
        function, kwargs = run_hidden_patching, {}
    else:
        from .runtime.screening import screen_hidden, validate_screening
        validate_screening(args.model, declaration)
        function, kwargs = screen_hidden, {"top_k": args.top_k}
    output, fd = _fresh_directory(args.output_dir)
    try:
        worker = run_worker(function, args.model, declaration,
                            timeout_seconds=args.timeout_seconds, **kwargs)
        completed = worker.status == "completed" and worker.cleanup_confirmed
        result = {"schema": "noetome.causal-method-result.v1", "method": args.action,
                  "status": "completed" if completed else "failed" if worker.status == "completed" else worker.status,
                  "analysis": worker.value if completed else None,
                  "reason": None if completed else worker.error or "worker cleanup was not confirmed",
                  "identity": {"spec_sha256": hashlib.sha256(raw).hexdigest()},
                  "execution_boundary": {"status": worker.status,
                                         "cleanup_confirmed": worker.cleanup_confirmed,
                                         "memory_enforcement": worker.memory_enforcement},
                  "publication": {"state": "local-only", "qihse_published": False},
                  "model_debt": ["Tiny-MLP fixture observations do not establish general model mechanisms or replication.",
                                 "No authenticated QIHSE publication or hard memory isolation."] +
                                ([] if completed else ["Worker incomplete; no valid screening or patching analysis."]),
                  "output_dir": str(output)}
        data = (json.dumps(result, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        with _open(fd, "result.pending") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace("result.pending", "result.json", src_dir_fd=fd, dst_dir_fd=fd)
        os.fsync(fd)
        return result
    finally:
        os.close(fd)


def main(argv=None):
    try:
        args = _parser().parse_args(argv)
        if args.command == "capabilities":
            from .adapters.torch_backend import capabilities
            result = {"schema": "noetome.capabilities.v1", **capabilities(),
                      "commands": ["inventory", "experiment", "dataset", "debug", "diff", "causal"],
                      "debug_boundary": "tiny-mlp-after-relu",
                      "execution_scope": "local-posix-worker-not-a-security-sandbox"}
        elif args.command == "inventory":
            from .contracts import load_model_bundle
            from .runtime.session import _hash
            path = Path(args.model).resolve(strict=True)
            digest = _hash(path)
            model, _ = load_model_bundle(path, expected_model_sha256=digest)
            result = {"schema": "noetome.inventory.v1", "model": model,
                      "model_sha256": digest, "execution_performed": False}
        elif args.command == "gpu":
            from .runtime.gpu_inventory import load_gpu_inventory, plan_gpu_placement
            if args.action == "inventory":
                result = load_gpu_inventory(args.snapshot, expected_sha256=args.expected_snapshot_sha256)
            else:
                result = plan_gpu_placement(args.snapshot, args.estimated_peak_device_bytes,
                                            expected_sha256=args.expected_snapshot_sha256)
        elif args.command == "dataset":
            from .datasets import validate_dataset
            result = validate_dataset(args.manifest)
        elif args.command == "debug":
            result = _debug(args)
        elif args.command == "surgery":
            from .runtime.surgery import run_transformer_surgery, validate_surgery_spec
            result = (validate_surgery_spec(args.spec) if args.action == "validate" else
                      run_transformer_surgery(args.spec, args.output_dir,
                                              timeout_seconds=args.timeout_seconds))
        elif args.command == "gguf-surgery":
            from .runtime.gguf_surgery import run_gguf_surgery, validate_gguf_surgery_spec
            result = (validate_gguf_surgery_spec(args.spec) if args.action == "validate" else
                      run_gguf_surgery(args.spec, args.output_dir,
                                       timeout_seconds=args.timeout_seconds))
        elif args.command == "ontogeny":
            from .runtime.ontogeny import validate_ontogeny
            result = validate_ontogeny(args.spec, expected_spec_sha256=args.expected_spec_sha256)
        elif args.command == "diff":
            from .runtime.diff import run_behavioral_diff, validate_diff
            result = (validate_diff(args.spec) if args.action == "validate" else
                      run_behavioral_diff(args.spec, args.output_dir))
        elif args.command == "causal":
            from .runtime.causal import load_causal, run_causal
            if args.action in ("patch", "screen"):
                result = _causal_method(args)
            elif args.action == "validate":
                from .runtime.session import _hash
                digest = _hash(args.spec)
                load_causal(args.spec, expected_spec_sha256=digest)
                result = {"schema": "noetome.causal-validation.v1", "valid": True,
                          "spec_sha256": digest, "execution_performed": False}
            else:
                result = run_causal(args.spec, args.output_dir)
        elif args.command == "lora":
            if args.action == "fixture":
                from .runtime.lora import run_lora_fixture
                result = run_lora_fixture(args.output_dir, timeout_seconds=args.timeout_seconds)
            else:
                from .runtime.lora_cpu import run_cpu_lora
                result = run_cpu_lora(args.spec, args.output_dir, expected_spec_sha256=args.expected_spec_sha256,
                                      adapter_path=getattr(args, "adapter", None),
                                      expected_adapter_sha256=getattr(args, "expected_adapter_sha256", None))
        elif args.action == "verify":
            from .runtime.evidence import verify_experiment_evidence
            result = verify_experiment_evidence(args.output_dir,
                                                expected_result_sha256=args.expected_result_sha256)
        elif args.action == "validate":
            from .contracts import load_experiment
            from .runtime.session import _hash
            digest = _hash(args.spec)
            spec = load_experiment(args.spec, expected_spec_sha256=digest)
            result = {"schema": "noetome.validation.v1", "valid": True,
                      "spec_sha256": digest, "repetitions": spec["repetitions"],
                      "execution_performed": False}
        else:
            from .runtime.session import run_experiment
            result = run_experiment(args.spec, args.output_dir)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        executing = (args.command in ("experiment", "diff", "surgery", "gguf-surgery") and args.action == "run"
                     or args.command == "causal" and args.action in ("run", "patch", "screen")
                     or args.command == "debug" and args.action != "validate"
                     or args.command == "lora")
        return 1 if executing and result.get("status") not in ("completed", "paused") else 0
    except KeyboardInterrupt:
        result = {"schema": "noetome.error.v1", "error": {
            "type": "KeyboardInterrupt", "message": "interrupted before result publication"}}
        code = 130
    except Exception as exc:  # noqa: BLE001 — command boundary reports unexpected failures as nonzero JSON.
        result = {"schema": "noetome.error.v1", "error": {
            "type": type(exc).__name__, "message": str(exc)[:512]}}
        code = 2
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return code
