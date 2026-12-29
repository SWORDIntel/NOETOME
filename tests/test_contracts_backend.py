"""Independent contract checks and real optional CPU fixture qualification."""
from __future__ import annotations

import builtins
import copy
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from noetome import contracts
from noetome.adapters import torch_backend

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
MODEL = EXAMPLES / "absolute_sum.model.json"
SPEC = EXAMPLES / "absolute_sum.experiment.json"


class ContractsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for source in EXAMPLES.glob("absolute_sum.*.json"):
            (self.root / source.name).write_bytes(source.read_bytes())
        self.model = self.root / MODEL.name
        self.spec = self.root / SPEC.name
        self.checkpoint = self.root / "absolute_sum.checkpoint.json"

    def write(self, path, obj):
        path.write_text(json.dumps(obj), encoding="utf-8")

    def mutate_model(self, mutate):
        obj = json.loads(self.model.read_text())
        mutate(obj)
        self.write(self.model, obj)

    def mutate_spec(self, mutate):
        obj = json.loads(self.spec.read_text())
        mutate(obj)
        self.write(self.spec, obj)

    def bind_checkpoint(self):
        self.mutate_model(lambda obj: obj["checkpoint"].update(
            sha256=hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()))

    def test_valid_fixture_without_torch_import(self):
        original_import = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("validation must not import torch")
            return original_import(name, *args, **kwargs)
        with mock.patch("builtins.__import__", side_effect=guarded):
            self.assertEqual(contracts.load_model(self.model)["geometry"]["hidden_size"], 4)
            self.assertEqual(contracts.load_experiment(self.spec)["inputs"], [2, -3])
            self.assertEqual(torch_backend.capabilities()["device"], "cpu")

    def test_invalid_model_fields_backend_and_geometry(self):
        original = self.model.read_bytes()
        mutations = [
            lambda x: x.update(extra=1),
            lambda x: x.pop("backend"),
            lambda x: x.update(schema="future"),
            lambda x: x.update(backend="remote"),
            lambda x: x["geometry"].update(input_size=True),
            lambda x: x["geometry"].update(input_size=2.0),
            lambda x: x["geometry"].update(hidden_size=65),
            lambda x: x["geometry"].update(output_size=0),
            lambda x: x["checkpoint"].update(sha256="A" * 64),
            lambda x: x["checkpoint"].update(sha256="0" * 64),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                self.model.write_bytes(original)
                self.mutate_model(mutate)
                with self.assertRaises(contracts.ValidationError):
                    contracts.load_model(self.model)

    def test_checkpoint_shape_and_numeric_rejections(self):
        original = self.checkpoint.read_bytes()
        mutations = [
            lambda x: x.update(w1=[[1, 0]]),
            lambda x: x["w1"].__setitem__(0, [1]),
            lambda x: x.update(b1=[0]),
            lambda x: x.update(w2=[[1, 1, 1]]),
            lambda x: x.update(b2=[False]),
            lambda x: x.update(b2=[float("nan")]),
            lambda x: x.update(b2=[float("inf")]),
            lambda x: x.update(b2=[10 ** 400]),
            lambda x: x.update(schema="noetome.checkpoint.v2"),
            lambda x: x.update(code="never executed"),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                obj = json.loads(original)
                mutate(obj)
                self.write(self.checkpoint, obj)
                self.bind_checkpoint()
                with self.assertRaises(contracts.ValidationError):
                    contracts.load_model(self.model)

    def test_bound_checkpoint_bytes(self):
        self.checkpoint.write_bytes(self.checkpoint.read_bytes() + b" ")
        with self.assertRaisesRegex(contracts.ValidationError, "SHA-256"):
            contracts.load_model(self.model)

    def test_bound_model_bytes(self):
        self.model.write_bytes(self.model.read_bytes() + b" ")
        with self.assertRaisesRegex(contracts.ValidationError, "SHA-256"):
            contracts.load_experiment(self.spec)
        with self.assertRaisesRegex(contracts.ValidationError, "SHA-256"):
            torch_backend.run_forward(self.model, [2, -3], expected_model_sha256="0" * 64)

    def test_bound_experiment_bytes(self):
        digest = hashlib.sha256(self.spec.read_bytes()).hexdigest()
        contracts.load_experiment(self.spec, expected_spec_sha256=digest)
        self.spec.write_bytes(self.spec.read_bytes() + b" ")
        with self.assertRaisesRegex(contracts.ValidationError, "SHA-256"):
            contracts.load_experiment(self.spec, expected_spec_sha256=digest)

    def test_paths(self):
        original = self.model.read_bytes()
        for path in ("../outside.json", "/etc/passwd", "C:/weights.json", "x\\weights.json", "", "missing.json", "."):
            with self.subTest(path=path):
                self.model.write_bytes(original)
                self.mutate_model(lambda x, path=path: x["checkpoint"].update(path=path))
                with self.assertRaises(contracts.ValidationError):
                    contracts.load_model(self.model)
        link = self.root / "escape"
        link.symlink_to(self.root.parent, target_is_directory=True)
        self.model.write_bytes(original)
        self.mutate_model(lambda x: x["checkpoint"].update(path="escape/anything.json"))
        with self.assertRaises(contracts.ValidationError):
            contracts.load_model(self.model)

    def test_fifo_does_not_block(self):
        fifo = self.root / "fifo"
        os.mkfifo(fifo)
        with self.assertRaises(contracts.ValidationError):
            contracts.read_bytes(fifo)

    def test_json_bounds_and_duplicate_fields(self):
        for raw in (b'{"schema":1,"schema":2}', b"[" * 2000 + b"]" * 2000,
                    b"\xff", b"{}" + b" " * contracts.MAX_JSON_BYTES):
            self.model.write_bytes(raw)
            with self.assertRaises(contracts.ValidationError):
                contracts.load_model(self.model)

    def test_experiment_invalid_fields_numbers_and_budgets(self):
        original = self.spec.read_bytes()
        mutations = [
            lambda x: x.update(extra=0),
            lambda x: x.update(schema="unknown"),
            lambda x: x.update(inputs=[True, 2]),
            lambda x: x.update(inputs=[float("nan"), 2]),
            lambda x: x.update(inputs=[1]),
            lambda x: x.update(repetitions=True),
            lambda x: x.update(repetitions=4),
            lambda x: x["intervention"].update(index=True),
            lambda x: x["intervention"].update(index=4),
            lambda x: x["intervention"].update(value=False),
            lambda x: x["intervention"].update(value=float("inf")),
            lambda x: x["intervention"].update(operation="execute"),
            lambda x: x["intervention"].update(site="weights"),
            lambda x: x["budgets"].update(max_forwards=True),
            lambda x: x["budgets"].update(max_forwards=10),
            lambda x: x["budgets"].update(max_trace_bytes=0),
            lambda x: x["budgets"].update(max_trace_bytes=1_048_577),
            lambda x: x["budgets"].update(timeout_seconds=0),
            lambda x: x["budgets"].update(timeout_seconds=301),
            lambda x: x["budgets"].update(timeout_seconds=True),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                self.spec.write_bytes(original)
                self.mutate_spec(mutate)
                with self.assertRaises(contracts.ValidationError):
                    contracts.load_experiment(self.spec)

    def test_small_budgets_are_valid_for_partial_runs(self):
        self.mutate_spec(lambda x: x["budgets"].update(max_forwards=1, max_trace_bytes=1, timeout_seconds=0.001))
        contracts.load_experiment(self.spec)

    def test_absent_backend_is_honest(self):
        with mock.patch.object(importlib.util, "find_spec", return_value=None):
            self.assertFalse(torch_backend.capabilities()["available"])
        original_import = builtins.__import__
        def absent(name, *args, **kwargs):
            if name == "torch":
                raise ImportError("deliberately absent")
            return original_import(name, *args, **kwargs)
        with mock.patch("builtins.__import__", side_effect=absent), \
                self.assertRaises(torch_backend.BackendUnavailable):
            torch_backend.run_forward(self.model, [2, -3])


@unittest.skipUnless(torch_backend.capabilities()["available"], "optional torch not installed")
class RealCPUBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch

    def test_known_algorithm_exactly(self):
        for inputs in ([2, -3], [-2, 3], [0, 0], [-7, -4], [0.5, -0.25]):
            with self.subTest(inputs=inputs):
                actual = torch_backend.run_forward(MODEL, inputs)
                self.assertEqual(actual["output"], [sum(abs(x) for x in inputs)])
                self.assertEqual(actual["hidden"], [max(inputs[0], 0), max(-inputs[0], 0),
                                                     max(inputs[1], 0), max(-inputs[1], 0)])

    def test_three_clean_aba_runs_preserve_bytes_threads_rng(self):
        torch = self.torch
        before_threads = torch.get_num_threads()
        before_rng = torch.get_rng_state().clone()
        before_bytes = {p: p.read_bytes() for p in EXAMPLES.glob("*.json")}
        intervention = {"site": "hidden", "operation": "scale", "index": 0, "value": 0}
        original_intervention = copy.deepcopy(intervention)
        for _ in range(3):
            first = torch_backend.run_forward(MODEL, [2, -3])
            altered = torch_backend.run_forward(MODEL, [2, -3], intervention)
            restored = torch_backend.run_forward(MODEL, [2, -3])
            self.assertEqual(first, restored)
            self.assertEqual(first["output"], [5])
            self.assertEqual(altered["output"], [3])
            self.assertEqual(altered["hidden"], [0, 0, 0, 3])
            self.assertEqual(torch.get_num_threads(), before_threads)
            self.assertTrue(torch.equal(torch.get_rng_state(), before_rng))
        self.assertEqual(intervention, original_intervention)
        self.assertEqual({p: p.read_bytes() for p in before_bytes}, before_bytes)

    def test_noop_and_negative_scaling(self):
        baseline = torch_backend.run_forward(MODEL, [2, -3])
        for scale, expected in ((1, 5), (-1, 1), (0.5, 4)):
            altered = torch_backend.run_forward(MODEL, [2, -3],
                {"site": "hidden", "operation": "scale", "index": 0, "value": scale})
            self.assertEqual(altered["output"], [expected])
            if scale == 1:
                self.assertEqual(altered, baseline)

    def test_forward_uses_one_thread_and_restores_inference_mode(self):
        torch = self.torch
        original_relu = torch.relu
        previous_mode = torch.is_inference_mode_enabled()
        def checked_relu(value):
            self.assertEqual(torch.get_num_threads(), 1)
            self.assertTrue(torch.is_inference_mode_enabled())
            return original_relu(value)
        with mock.patch.object(torch, "relu", side_effect=checked_relu):
            torch_backend.run_forward(MODEL, [2, -3])
        self.assertEqual(torch.is_inference_mode_enabled(), previous_mode)

    def test_execution_exception_restores_threads_and_rng(self):
        torch = self.torch
        before_threads = torch.get_num_threads()
        before_rng = torch.get_rng_state().clone()
        with mock.patch.object(torch, "relu", side_effect=RuntimeError("injected execution error")), \
                self.assertRaisesRegex(RuntimeError, "injected execution error"):
            torch_backend.run_forward(MODEL, [2, -3])
        self.assertEqual(torch.get_num_threads(), before_threads)
        self.assertTrue(torch.equal(torch.get_rng_state(), before_rng))
        self.assertEqual(torch_backend.run_forward(MODEL, [2, -3])["output"], [5])


if __name__ == "__main__":
    unittest.main()
