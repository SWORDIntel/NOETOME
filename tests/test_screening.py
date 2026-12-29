"""Pinned one-layer correlational ranking; no intervention or dose inference."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from noetome.adapters import torch_backend
from noetome.cli import main
from noetome.contracts import ValidationError
from noetome.runtime.screening import screen_hidden, validate_screening


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        evidence = ROOT / ".qualification" / "screening-tests"
        evidence.mkdir(parents=True, exist_ok=True)
        self.work = Path(tempfile.mkdtemp(prefix="screening-", dir=evidence))
        for name in ("causal_control.model.json", "causal_control.checkpoint.json"):
            shutil.copyfile(ROOT / "examples" / name, self.work / name)
        self.model = self.work / "causal_control.model.json"
        self.checkpoint = self.work / "causal_control.checkpoint.json"
        self.declaration = {
            "model_sha256": hashlib.sha256(self.model.read_bytes()).hexdigest(),
            "checkpoint_sha256": hashlib.sha256(self.checkpoint.read_bytes()).hexdigest(),
            "keep_inputs": [[2, 1], [-1, -1]],
            "drop_inputs": [[-2, 1], [1, -2]],
        }

    def test_metadata_has_no_runtime_execution_and_pins_both_files(self):
        with patch.object(torch_backend, "pause_hidden", side_effect=AssertionError("executed")):
            metadata = validate_screening(self.model, self.declaration)
        raw = json.dumps({key: self.declaration[key] for key in ("keep_inputs", "drop_inputs")},
                         sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(metadata["input_declarations_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(metadata["geometry"]["hidden_size"], 4)
        for field in ("model_sha256", "checkpoint_sha256"):
            original = self.declaration[field]
            self.declaration[field] = "0" * 64
            with self.subTest(field=field), self.assertRaises(ValidationError):
                validate_screening(self.model, self.declaration)
            self.declaration[field] = original
        self.checkpoint.write_bytes(self.checkpoint.read_bytes() + b" ")
        with self.assertRaises(ValidationError):
            validate_screening(self.model, self.declaration)

    def test_disjoint_bounded_declarations(self):
        for group, vectors in (("keep_inputs", [[2, 1], [2.0, 1.0]]),
                               ("drop_inputs", [[2, 1]]),
                               ("keep_inputs", [[1, 1]] * 9),
                               ("drop_inputs", [[float("nan"), 1]]),
                               ("keep_inputs", [[True, 1]]),
                               ("drop_inputs", [])):
            with self.subTest(group=group, vectors=vectors):
                original = self.declaration[group]
                self.declaration[group] = vectors
                with self.assertRaises(ValidationError):
                    validate_screening(self.model, self.declaration)
                self.declaration[group] = original

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch unavailable")
    def test_rank_stability_and_distinct_keep_enriched_controls(self):
        a = screen_hidden(self.model, self.declaration, top_k=2)
        b = screen_hidden(self.model, self.declaration, top_k=2)
        self.assertEqual(a, b)
        self.assertTrue(a["screening_only"])
        self.assertEqual(a["geometry"]["hidden_size"], 4)
        self.assertEqual([item["channel"] for item in a["target_enriched"]], [1, 3])
        self.assertEqual([item["channel"] for item in a["keep_enriched_controls"]], [0, 2])
        self.assertAlmostEqual(a["target_enriched"][0]["contrast_score"], 8 / 15)
        self.assertFalse({item["channel"] for item in a["target_enriched"]} &
                         {item["channel"] for item in a["keep_enriched_controls"]})
        self.assertLessEqual(len(a["target_enriched"]), 2)
        self.assertLessEqual(len(a["keep_enriched_controls"]), 2)
        self.assertTrue(all(item["contrast_score"] > 0 for group in
                            (a["target_enriched"], a["keep_enriched_controls"]) for item in group))
        self.assertNotIn("dose", a)
        self.assertNotIn("causal_effect", a)
        for top_k in (0, 5, True, 1.0):
            with self.subTest(top_k=top_k), self.assertRaises(ValidationError):
                screen_hidden(self.model, self.declaration, top_k=top_k)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch unavailable")
    def test_cli_screening_supervised_result(self):
        path = self.work / "screening.json"
        path.write_text(json.dumps(self.declaration))
        output = self.work / "screening-run"
        capture = io.StringIO()
        with redirect_stdout(capture):
            code = main(["causal", "screen", "--model", str(self.model),
                         "--spec", str(path), "--output-dir", str(output),
                         "--top-k", "2"])
        self.assertEqual(code, 0)
        result = json.loads(capture.getvalue())
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["execution_boundary"]["cleanup_confirmed"])
        self.assertTrue(result["analysis"]["screening_only"])
        self.assertEqual(json.loads((output / "result.json").read_text()), result)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch unavailable")
    def test_shipped_example_screening(self):
        root = ROOT / "examples"
        declaration = json.loads((root / "causal_control.screening.json").read_text())
        result = screen_hidden(root / "causal_control.model.json", declaration, top_k=2)
        self.assertTrue(result["screening_only"])
        self.assertEqual([row["channel"] for row in result["target_enriched"]], [1, 3])

    def test_zero_and_nonfinite_profiles_fail_closed(self):
        with (patch.object(torch_backend, "pause_hidden", return_value=[0.0] * 4),
              self.assertRaisesRegex(ValidationError, "zero")):
            screen_hidden(self.model, self.declaration)
        with patch.object(torch_backend, "pause_hidden", return_value=[1.0, 0.0, 1.0, 1.0]):
            self.assertTrue(screen_hidden(self.model, self.declaration)["screening_only"])
        with (patch.object(torch_backend, "pause_hidden", return_value=[float("inf")] * 4),
              self.assertRaisesRegex(ValidationError, "nonfinite")):
            screen_hidden(self.model, self.declaration)
        with (patch.object(torch_backend, "pause_hidden", return_value=[1.0] * 3),
              self.assertRaisesRegex(ValidationError, "width")):
            screen_hidden(self.model, self.declaration)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch unavailable")
    def test_checkpoint_change_after_final_measurement_rejected(self):
        real = torch_backend.pause_hidden
        calls = 0

        def mutate_last(*args, **kwargs):
            nonlocal calls
            calls += 1
            result = real(*args, **kwargs)
            if calls == 4:
                self.checkpoint.write_bytes(self.checkpoint.read_bytes() + b" ")
            return result

        with (patch.object(torch_backend, "pause_hidden", side_effect=mutate_last),
              self.assertRaises(ValidationError)):
            screen_hidden(self.model, self.declaration)


if __name__ == "__main__":
    unittest.main()
