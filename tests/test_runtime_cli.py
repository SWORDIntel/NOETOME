"""Controlled budget/failure tests and real CLI boundaries; retain run evidence."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from noetome.adapters import torch_backend
from noetome.contracts import ValidationError
from noetome.runtime import session


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        evidence = (ROOT.parents[1] / "corpus" / "NOETOME" / "runtime-tests"
                    if (ROOT.parents[1] / "bridge/engine_bridge.py").is_file()
                    else ROOT / ".qualification/runtime-tests")
        evidence.mkdir(parents=True, exist_ok=True)
        self.work = Path(tempfile.mkdtemp(prefix=self._testMethodName + "-", dir=evidence))
        for item in (ROOT / "examples").glob("*.json"):
            shutil.copyfile(item, self.work / item.name)
        self.spec_path = self.work / "absolute_sum.experiment.json"
        self.spec = json.loads(self.spec_path.read_text())
        self.calls = []

    def configure(self, **changes):
        for key, value in changes.items():
            if key in self.spec["budgets"]:
                self.spec["budgets"][key] = value
            else:
                self.spec[key] = value
        self.spec_path.write_text(json.dumps(self.spec))

    def forward(self, model, inputs, intervention=None, *, expected_model_sha256=None):
        self.assertEqual(expected_model_sha256, self.spec["model"]["sha256"])
        self.assertEqual(inputs, [2, -3])
        self.calls.append(intervention)
        # Mutating these private arguments must not contaminate the next forward.
        inputs[0] = 99
        return {"output": [3.0 if intervention else 5.0],
                "hidden": [0.0 if intervention else 2.0, 0.0, 0.0, 3.0]}

    def run_controlled(self, **kwargs):
        with patch.object(torch_backend, "run_forward", side_effect=self.forward):
            return session._run_experiment_local(self.spec_path, self.work / "run", **kwargs)

    def evidence(self, result):
        run = Path(result["output_dir"])
        self.assertEqual(json.loads((run / "result.json").read_text()), result)
        self.assertFalse((run / "result.pending").exists())
        for artifact in result["artifacts"]:
            raw = (run / artifact["path"]).read_bytes()
            self.assertEqual(len(raw), artifact["bytes"])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), artifact["sha256"])
        self.assertEqual((run / "trace.jsonl").stat().st_size, result["consumed"]["trace_bytes"])
        self.assertLessEqual(result["consumed"]["trace_bytes"], self.spec["budgets"]["max_trace_bytes"])
        self.assertFalse(result["publication"]["qihse_published"])
        self.assertEqual(result["scientific_outcome"], "not-tested")
        events = [json.loads(line) for line in (run / "journal.jsonl").read_text().splitlines()]
        self.assertEqual([e["sequence"] for e in events], list(range(1, len(events) + 1)))
        self.assertEqual(events[-1]["status"], result["status"])

    def test_repetitions_are_aba_all_calls_counted_and_inputs_immutable(self):
        for repetitions in (1, 2, 3):
            with self.subTest(repetitions=repetitions):
                self.configure(repetitions=repetitions)
                before = {p.name: p.read_bytes() for p in self.work.glob("*.json")}
                with patch.object(torch_backend, "run_forward", side_effect=self.forward):
                    result = session._run_experiment_local(self.spec_path, self.work / f"run-{repetitions}")
                self.assertEqual(result["status"], "completed")
                self.assertEqual(result["consumed"]["forwards"], repetitions * 3)
                self.assertEqual(len(result["comparisons"]), repetitions)
                self.assertTrue(all(x["baseline_restored"] for x in result["comparisons"]))
                self.assertTrue(all(x["intervention_output_changed"] for x in result["comparisons"]))
                self.assertEqual(before, {p.name: p.read_bytes() for p in self.work.glob("*.json")})
                self.evidence(result)
        self.assertEqual(len(self.calls), 18)

    def test_forward_budget_retains_first_trace(self):
        self.configure(max_forwards=1)
        result = self.run_controlled()
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["consumed"]["forwards"], 1)
        self.assertGreater(result["consumed"]["trace_bytes"], 0)
        self.evidence(result)

    def test_trace_budget_never_writes_oversize_record(self):
        self.configure(max_trace_bytes=1)
        result = self.run_controlled()
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["consumed"]["forwards"], 1)
        self.assertEqual(result["consumed"]["trace_bytes"], 0)
        self.evidence(result)

    def test_cancellation_before_first_forward(self):
        result = self.run_controlled(cancel_check=lambda: True)
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(result["consumed"]["forwards"], 0)
        self.evidence(result)

    def test_cancellation_after_first_forward_retains_evidence(self):
        result = self.run_controlled(cancel_check=lambda: len(self.calls) > 0)
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(result["consumed"]["forwards"], 1)
        self.assertGreater(result["consumed"]["trace_bytes"], 0)
        self.evidence(result)

    def test_supervised_backend_failure_preserves_v1_artifacts(self):
        with patch.object(torch_backend, "run_forward", side_effect=RuntimeError("controlled failure")):
            result = session.run_experiment(self.spec_path, self.work / "supervised-failure")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["consumed"]["forwards"], 1)
        self.assertIn("controlled failure", result["reason"])
        self.evidence(result)

    def test_worker_address_space_limit_is_applied_or_explicitly_unsupported(self):
        from noetome.runtime.execution import memory_capability, run_worker
        if memory_capability() == "unsupported":
            result = run_worker(lambda: None, timeout_seconds=2, memory_bytes=1 << 32)
            self.assertEqual((result.status, result.memory_enforcement),
                             ("unsupported", "unsupported"))
            return
        import resource
        hard = resource.getrlimit(resource.RLIMIT_AS)[1]
        limit = min(1 << 32, hard) if hard != resource.RLIM_INFINITY else 1 << 32
        result = run_worker(lambda: resource.getrlimit(resource.RLIMIT_AS),
                            timeout_seconds=2, memory_bytes=limit)
        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual(result.memory_enforcement, "rlimit-as")
        self.assertEqual(result.value, [limit, limit])
        self.assertTrue(result.cleanup_confirmed)

    def test_supervised_blocked_forward_timeout_and_cancellation(self):
        self.configure(timeout_seconds=0.35)
        marker = self.work / "blocked-worker.pid"
        def blocked(*args, **kwargs):
            marker.write_text(str(os.getpid()))
            time.sleep(10)
        for status in ("partial", "cancelled"):
            marker.unlink(missing_ok=True)
            with patch.object(torch_backend, "run_forward", side_effect=blocked):
                result = session.run_experiment(
                    self.spec_path, self.work / status,
                    cancel_check=(lambda: marker.exists()) if status == "cancelled" else None)
            self.assertEqual(result["status"], status)
            self.assertEqual(result["consumed"]["forwards"], 1)
            self.assertTrue(marker.exists())
            with self.assertRaises(ProcessLookupError):
                os.kill(int(marker.read_text()), 0)
            self.evidence(result)

    def test_deadline_after_forward_is_partial_not_completed(self):
        clock = [0.0]
        def forward(*args, **kwargs):
            observation = self.forward(*args, **kwargs)
            clock[0] = 31.0
            return observation
        with patch.object(session.time, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(torch_backend, "run_forward", side_effect=forward):
            result = session._run_experiment_local(self.spec_path, self.work / "run")
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["consumed"]["forwards"], 1)
        self.assertEqual(result["consumed"]["elapsed_seconds"], 31.0)
        self.evidence(result)

    def test_backend_failure_counts_attempt_and_retains_previous_evidence(self):
        def forward(*args, **kwargs):
            if self.calls:
                raise RuntimeError("controlled failure")
            return self.forward(*args, **kwargs)
        with patch.object(torch_backend, "run_forward", side_effect=forward):
            result = session._run_experiment_local(self.spec_path, self.work / "run")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["consumed"]["forwards"], 2)
        self.assertGreater(result["consumed"]["trace_bytes"], 0)
        self.evidence(result)

    def test_keyboard_interrupt_and_unavailable_are_distinct(self):
        for exception, status in ((KeyboardInterrupt(), "cancelled"),
                                  (torch_backend.BackendUnavailable("missing"), "unsupported")):
            with patch.object(torch_backend, "run_forward", side_effect=exception):
                result = session._run_experiment_local(self.spec_path, self.work / status)
            self.assertEqual(result["status"], status)
            self.assertEqual(result["consumed"]["forwards"], 1)
            self.evidence(result)

    def test_nonfinite_backend_output_is_failed(self):
        with patch.object(torch_backend, "run_forward", return_value={"output": [float("nan")], "hidden": [0] * 4}):
            result = session._run_experiment_local(self.spec_path, self.work / "run")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["consumed"]["trace_bytes"], 0)
        self.evidence(result)

    def test_changed_checkpoint_fails_after_retaining_observation(self):
        def forward(*args, **kwargs):
            observation = self.forward(*args, **kwargs)
            checkpoint = self.work / "absolute_sum.checkpoint.json"
            checkpoint.write_bytes(checkpoint.read_bytes() + b"\n")
            return observation
        with patch.object(torch_backend, "run_forward", side_effect=forward):
            result = session._run_experiment_local(self.spec_path, self.work / "run")
        self.assertEqual(result["status"], "failed")
        self.assertIn("checkpoint changed", result["reason"])
        self.assertEqual(result["consumed"]["forwards"], 1)
        self.assertGreater(result["consumed"]["trace_bytes"], 0)
        self.evidence(result)

    def test_exact_trace_ceiling_stops_before_extra_forward(self):
        record = {"schema": "noetome.trace.v1", "repetition": 1, "phase": "A",
                  "forward": 1, "output": [5.0], "hidden": [2.0, 0.0, 0.0, 3.0]}
        self.configure(max_trace_bytes=len(session._json(record)))
        result = self.run_controlled()
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["consumed"]["forwards"], 1)
        self.assertEqual(result["consumed"]["trace_bytes"], self.spec["budgets"]["max_trace_bytes"])
        self.evidence(result)

    def test_restore_mismatch_does_not_become_scientific_success(self):
        self.configure(repetitions=1)
        def forward(*args, **kwargs):
            observation = self.forward(*args, **kwargs)
            if len(self.calls) == 3:
                observation["output"][0] = 8.0
            return observation
        with patch.object(torch_backend, "run_forward", side_effect=forward):
            result = session._run_experiment_local(self.spec_path, self.work / "run")
        self.assertEqual(result["status"], "completed")
        self.assertFalse(result["comparisons"][0]["baseline_restored"])
        self.evidence(result)

    def test_cancellation_predicate_error_is_retained_failure(self):
        def broken():
            raise RuntimeError("cancel predicate unavailable")
        result = self.run_controlled(cancel_check=broken)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["consumed"]["forwards"], 0)
        self.evidence(result)

    def test_invalid_spec_is_not_admitted(self):
        self.configure(repetitions=True)
        with self.assertRaises(ValidationError):
            self.run_controlled()
        self.assertFalse((self.work / "run").exists())

    def test_existing_file_directory_symlink_and_parent_symlink_are_rejected(self):
        existing = self.work / "existing"
        existing.mkdir()
        (existing / "keep").write_text("unchanged")
        regular = self.work / "regular"
        regular.write_text("unchanged")
        link = self.work / "link"
        link.symlink_to(existing, target_is_directory=True)
        dangling = self.work / "dangling"
        dangling.symlink_to(self.work / "absent", target_is_directory=True)
        for output in (existing, regular, link, dangling, link / "child",
                       self.work / "missing" / "child", self.work / ".." / "escape"):
            with self.subTest(path=output), self.assertRaises((OSError, ValueError)):
                session._run_experiment_local(self.spec_path, output)
        self.assertEqual((existing / "keep").read_text(), "unchanged")
        self.assertEqual(regular.read_text(), "unchanged")
        self.assertFalse((existing / "child").exists())

    def test_atomic_summary_publication(self):
        replace = os.replace
        seen = []
        def publish(source, target, **kwargs):
            self.assertEqual((source, target), ("result.pending", "result.json"))
            self.assertFalse((self.work / "run" / "result.json").exists())
            pending = json.loads((self.work / "run" / source).read_text())
            self.assertEqual(pending["status"], "completed")
            seen.append(True)
            return replace(source, target, **kwargs)
        with patch.object(session.os, "replace", side_effect=publish):
            result = self.run_controlled()
        self.assertEqual(seen, [True])
        self.evidence(result)

    def test_failed_publication_keeps_trace_and_pending_summary(self):
        with patch.object(session.os, "replace", side_effect=OSError("controlled publication failure")), \
                self.assertRaisesRegex(OSError, "publication failure"):
            self.run_controlled()
        run = self.work / "run"
        self.assertFalse((run / "result.json").exists())
        self.assertGreater((run / "trace.jsonl").stat().st_size, 0)
        pending = json.loads((run / "result.pending").read_text())
        self.assertEqual(pending["status"], "completed")
        self.assertFalse(pending["publication"]["qihse_published"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch not installed")
    def test_real_torch_aba(self):
        self.configure(repetitions=1)
        result = session.run_experiment(self.spec_path, self.work / "real")
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["comparisons"][0]["baseline_restored"])
        trace = [json.loads(x) for x in (self.work / "real" / "trace.jsonl").read_text().splitlines()]
        self.assertEqual([r["output"] for r in trace], [[5.0], [3.0], [5.0]])
        self.evidence(result)

    def cli(self, *args, no_site=False, module=False):
        argv = [sys.executable]
        if no_site:
            argv.append("-S")
        argv += ["-m", "noetome"] if module else [str(ROOT / "bin" / "noetome.py")]
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src"),
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        proc = subprocess.run(argv + list(args), cwd=self.work, env=env,
                              capture_output=True, text=True, timeout=40, check=False)
        self.assertEqual(proc.stderr, "", proc.stderr)
        return proc.returncode, json.loads(proc.stdout)

    def test_launcher_and_module_metadata_without_site_packages(self):
        for module in (False, True):
            for args, schema in ((["capabilities", "--format", "json"], "noetome.capabilities.v1"),
                                 (["inventory", "--model", str(self.work / "absolute_sum.model.json")], "noetome.inventory.v1"),
                                 (["experiment", "validate", "--spec", str(self.spec_path)], "noetome.validation.v1")):
                code, response = self.cli(*args, no_site=True, module=module)
                self.assertEqual(code, 0, response)
                self.assertEqual(response["schema"], schema)

    def test_cli_errors_and_unsupported_run_are_nonzero_json(self):
        for args in (("experiment", "resume"), ("inventory",), ("nonsense",)):
            code, response = self.cli(*args)
            self.assertEqual(code, 2)
            self.assertEqual(response["schema"], "noetome.error.v1")
        code, result = self.cli("experiment", "run", "--spec", str(self.spec_path),
                                "--output-dir", str(self.work / "unsupported"), no_site=True)
        self.assertEqual(code, 1)
        self.assertEqual(result["status"], "unsupported")
        self.evidence(result)


if __name__ == "__main__":
    unittest.main()
