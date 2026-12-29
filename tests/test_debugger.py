"""Actual hidden-layer pause/continue and independent saved-state branches."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from noetome.adapters import torch_backend
from noetome.contracts import ValidationError
from noetome.runtime import debugger


@unittest.skipUnless(torch_backend.capabilities()["available"], "optional CPU torch not installed")
class DebuggerTests(unittest.TestCase):
    def setUp(self):
        evidence = (ROOT.parents[1] / "corpus/NOETOME-PLANNING/06_reports/debugger-tests"
                    if (ROOT.parents[1] / "bridge/engine_bridge.py").is_file()
                    else ROOT / ".qualification/debugger-tests")
        evidence.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="debugger-", dir=evidence))
        for path in (ROOT / "examples").glob("absolute_sum.*.json"):
            shutil.copyfile(path, self.root / path.name)
        self.model = self.root / "absolute_sum.model.json"

    def pause(self):
        return debugger.pause_hidden_state(self.model, [2, -3], self.root / "parent")

    def test_pause_is_not_replay_and_equivalence(self):
        import torch
        before_threads = torch.get_num_threads()
        before_rng = torch.get_rng_state().clone()
        saved = self.pause()
        self.assertEqual(saved["status"], "paused")
        self.assertEqual(saved["hidden"], [2, 0, 0, 3])
        state = debugger.load_state(saved["state_path"])
        self.assertEqual(state["schema"], "noetome.debug-state.v2")
        binding = {"torch_version": str(torch.__version__), "device": "cpu",
                   "dtype": "float64", "continuation": "after-relu-hidden-vector-scale.v1"}
        self.assertEqual(saved["runtime_binding"], binding)
        self.assertEqual(state["runtime_binding"], binding)
        self.assertEqual(state["stage"], "after-relu")
        self.assertEqual(state["input_sha256"], debugger._digest([2, -3]))
        before_bytes = Path(saved["state_path"]).read_bytes()
        for intervention in (None, {"site": "hidden", "operation": "scale", "index": 0, "value": 1},
                             {"site": "hidden", "operation": "scale", "index": 0, "value": 0}):
            expected = torch_backend.run_forward(self.model, [2, -3], intervention)
            # Fresh inference would call ReLU: a real continuation must not.
            with patch.object(torch, "relu", side_effect=AssertionError("replay, not continuation")):
                continued = debugger.resume_hidden_state(self.model, saved["state_path"], intervention)
            self.assertEqual(continued["observation"], expected)
            self.assertEqual(continued["execution"], "continued-from-hidden")
            self.assertEqual(continued["runtime_binding"], binding)
        self.assertEqual(Path(saved["state_path"]).read_bytes(), before_bytes)
        self.assertEqual(torch.get_num_threads(), before_threads)
        self.assertTrue(torch.equal(torch.get_rng_state(), before_rng))

    def test_two_forks_do_not_contaminate_parent_or_each_other(self):
        parent = self.pause()
        original = Path(parent["state_path"]).read_bytes()
        with patch.object(torch_backend, "_import_torch", side_effect=AssertionError("fork imported torch")):
            a = debugger.fork_hidden_state(parent["state_path"], self.root / "fork-a")
            b = debugger.fork_hidden_state(parent["state_path"], self.root / "fork-b")
        for child in (a, b):
            self.assertEqual(debugger.load_state(child["state_path"])["runtime_binding"],
                             parent["runtime_binding"])
        self.assertEqual(len({parent["run_id"], a["run_id"], b["run_id"]}), 3)
        self.assertEqual(debugger.load_state(a["state_path"])["parent_state_sha256"], parent["state_sha256"])
        branch = {"site": "hidden", "operation": "scale", "index": 0, "value": 0}
        self.assertEqual(debugger.resume_hidden_state(self.model, a["state_path"], branch)["observation"]["output"], [3])
        self.assertEqual(debugger.resume_hidden_state(self.model, b["state_path"])["observation"]["output"], [5])
        self.assertEqual(debugger.resume_hidden_state(self.model, parent["state_path"])["observation"]["output"], [5])
        self.assertEqual(Path(parent["state_path"]).read_bytes(), original)

    def test_reject_runtime_binding_mismatch_before_continuation(self):
        import torch

        saved = self.pause()
        for module, attr, value in ((torch, "__version__", "0.0.fixture"),
                                    (torch_backend, "_DTYPE", "float32"),
                                    (torch_backend, "_DEVICE", "other"),
                                    (torch_backend, "_DEBUG_CONTINUATION", "future.v2")):
            with self.subTest(attr=attr), patch.object(module, attr, value), \
                    patch.object(debugger, "continue_hidden") as continuation:
                with self.assertRaisesRegex(ValidationError, "runtime binding mismatch"):
                    debugger.resume_hidden_state(self.model, saved["state_path"],
                                                 expected_state_sha256=saved["state_sha256"])
                continuation.assert_not_called()

    def test_reject_unbound_v1_resume_and_fork(self):
        saved = self.pause()
        state = json.loads(Path(saved["state_path"]).read_bytes())
        for key in ("runtime_binding", "state_sha256"):
            del state[key]
        state["schema"] = "noetome.debug-state.v1"
        state["state_sha256"] = debugger._digest(state)
        unbound = self.root / "legacy-state.json"
        unbound.write_bytes(debugger._json(state))
        with patch.object(debugger, "continue_hidden") as continuation:
            with self.assertRaisesRegex(ValidationError, "v1 state lacks a runtime binding"):
                debugger.resume_hidden_state(self.model, unbound)
            continuation.assert_not_called()
        fork_dir = self.root / "legacy-fork"
        with self.assertRaisesRegex(ValidationError, "v1 state lacks a runtime binding"):
            debugger.fork_hidden_state(unbound, fork_dir)
        self.assertFalse(fork_dir.exists())

    def test_reject_stale_incompatible_tampered_and_malformed(self):
        parent = self.pause()
        path = Path(parent["state_path"])
        original = path.read_bytes()
        for mutation in (lambda x: x.update(hidden=[9, 0, 0, 3]),
                         lambda x: x.update(stage="before-relu"),
                         lambda x: x.update(schema="noetome.debug-state.future"),
                         lambda x: x.update(runtime_binding={}),
                         lambda x: x["runtime_binding"].update(torch_version="a" * 129),
                         lambda x: x.update(backend="other"),
                         lambda x: x.update(state_sha256="0" * 64),
                         lambda x: x.update(hidden=[float("nan"), 0, 0, 3]),
                         lambda x: x.update(hidden=[True, 0, 0, 3]),
                         lambda x: x.update(geometry={"hidden_size": 4})):
            state = json.loads(original)
            mutation(state)
            path.write_text(json.dumps(state))
            with self.subTest(state=state):
                with self.assertRaises(ValidationError):
                    debugger.resume_hidden_state(self.model, path)
                with self.assertRaises(ValidationError):
                    debugger.fork_hidden_state(path, self.root / "invalid-fork")
        path.write_bytes(original)
        with self.assertRaisesRegex(ValidationError, "manifest SHA-256 mismatch"):
            debugger.resume_hidden_state(self.model, path, expected_model_sha256="0" * 64)
        self.model.write_bytes(self.model.read_bytes() + b" ")
        with self.assertRaises(ValidationError):
            debugger.resume_hidden_state(self.model, path)
        self.model.write_bytes(self.model.read_bytes()[:-1])
        checkpoint = self.root / "absolute_sum.checkpoint.json"
        checkpoint.write_bytes(checkpoint.read_bytes() + b" ")
        with self.assertRaises(ValidationError):
            debugger.resume_hidden_state(self.model, path)
        path.write_bytes(original + b" " * debugger.MAX_STATE_BYTES)
        with self.assertRaises(ValidationError):
            debugger.load_state(path)

    def test_external_digest_pin_rejects_self_consistent_modified_state(self):
        saved = self.pause()
        path = Path(saved["state_path"])
        state = json.loads(path.read_text())
        state["hidden"][0] = 0
        state["state_sha256"] = debugger._digest({key: value for key, value in state.items()
                                                   if key != "state_sha256"})
        path.write_text(json.dumps(state))
        # Without a trusted external pin, a recomputed digest is not authentication.
        self.assertEqual(debugger.load_state(path)["hidden"][0], 0)
        with self.assertRaisesRegex(ValidationError, "external SHA-256 pin mismatch"):
            debugger.load_state(path, expected_state_sha256=saved["state_sha256"])
        with self.assertRaisesRegex(ValidationError, "external SHA-256 pin mismatch"):
            debugger.resume_hidden_state(self.model, path,
                                         expected_state_sha256=saved["state_sha256"])
        with self.assertRaisesRegex(ValidationError, "external SHA-256 pin mismatch"):
            debugger.fork_hidden_state(path, self.root / "forged",
                                       expected_state_sha256=saved["state_sha256"])

    def test_reject_valid_but_different_model_checkpoint(self):
        saved = self.pause()
        checkpoint = self.root / "absolute_sum.checkpoint.json"
        weights = json.loads(checkpoint.read_text())
        weights["b2"][0] += 1
        checkpoint.write_text(json.dumps(weights))
        model = json.loads(self.model.read_text())
        model["checkpoint"]["sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        self.model.write_text(json.dumps(model))
        with self.assertRaisesRegex(ValidationError, "model/checkpoint/geometry mismatch"):
            debugger.resume_hidden_state(self.model, saved["state_path"])

    def test_reject_checkpoint_change_during_continuation(self):
        saved = self.pause()
        checkpoint = self.root / "absolute_sum.checkpoint.json"
        actual = debugger.continue_hidden
        def changed(*args, **kwargs):
            result = actual(*args, **kwargs)
            checkpoint.write_bytes(checkpoint.read_bytes() + b" ")
            return result
        with patch.object(debugger, "continue_hidden", side_effect=changed), \
                self.assertRaisesRegex(ValidationError, "SHA-256 mismatch"):
            debugger.resume_hidden_state(self.model, saved["state_path"])

    def test_supervised_separate_process_pause_and_continue(self):
        from noetome.runtime.execution import run_worker
        paused = run_worker(debugger.pause_hidden_state, self.model, [2, -3],
                            self.root / "worker-pause", timeout_seconds=20)
        self.assertEqual(paused.status, "completed", paused.error)
        self.assertTrue(paused.cleanup_confirmed)
        resumed = run_worker(debugger.resume_hidden_state, self.model,
                             paused.value["state_path"], timeout_seconds=20)
        self.assertEqual(resumed.status, "completed", resumed.error)
        self.assertTrue(resumed.cleanup_confirmed)
        self.assertEqual(resumed.value["observation"]["output"], [5])

    def test_pause_never_runs_output_and_continue_never_runs_input(self):
        from unittest import mock

        import torch
        real_matmul = torch.Tensor.__matmul__
        shapes = []
        def observe(left, right):
            shapes.append((tuple(left.shape), tuple(right.shape)))
            return real_matmul(left, right)
        with mock.patch.object(torch.Tensor, "__matmul__", observe):
            saved = self.pause()
            self.assertEqual(shapes, [((4, 2), (2,))])
            shapes.clear()
            debugger.resume_hidden_state(self.model, saved["state_path"])
            self.assertEqual(shapes, [((1, 4), (4,))])
