"""Finite causal tests on a pinned known-mechanism tiny MLP, not general claims."""
from __future__ import annotations

import hashlib
import importlib.util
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
from noetome.runtime.causal import load_causal, run_causal


class CausalTests(unittest.TestCase):
    def setUp(self):
        evidence = (ROOT.parents[1] / "corpus/NOETOME-PLANNING/06_reports/causal-tests"
                    if (ROOT.parents[1] / "bridge/engine_bridge.py").is_file()
                    else ROOT / ".qualification/causal-tests")
        evidence.mkdir(parents=True, exist_ok=True)
        self.work = Path(tempfile.mkdtemp(prefix=self._testMethodName + "-", dir=evidence))
        for name in ("causal_control.model.json", "causal_control.checkpoint.json"):
            shutil.copyfile(ROOT / "examples" / name, self.work / name)
        self.spec_path = self.work / "causal.json"
        self.spec = {
            "schema": "noetome.causal.v1",
            "model": {"path": "causal_control.model.json", "sha256": hashlib.sha256(
                (self.work / "causal_control.model.json").read_bytes()).hexdigest()},
            "selection_inputs": [[2, -3]], "heldout_inputs": [[4, -1]],
            "hypotheses": [{"id": name,
                            "intervention": {"site": "hidden", "operation": "scale", "index": index, "value": 0},
                            "irrelevant": {"site": "hidden", "operation": "scale", "index": 3, "value": 0}}
                           for name, index in (("positive-x", 0), ("wrong-negative-x", 1))],
            "metric": {"kind": "absolute-output-delta", "output_index": 0,
                       "minimum_effect": 1, "maximum_control_delta": 0},
            "budgets": {"max_forwards": 20, "max_trace_bytes": 65536,
                        "timeout_seconds": 30},
        }
        self.save()

    def save(self):
        self.spec_path.write_text(json.dumps(self.spec), encoding="utf-8")

    def test_strict_schema_frozen_inputs_and_finite_bounds(self):
        for change in (lambda s: s.update(schema="noetome.causal.v9"),
                       lambda s: s.update(heldout_inputs=[[2, -3]]),
                       lambda s: s.update(heldout_inputs=[[2.0, -3.0]]),
                       lambda s: s["metric"].update(minimum_effect=float("nan")),
                       lambda s: s["metric"].update(maximum_control_delta=1),
                       lambda s: s["hypotheses"][0]["irrelevant"].update(index=0),
                       lambda s: s["budgets"].update(max_forwards=257)):
            with self.subTest(change=change):
                original = json.loads(json.dumps(self.spec))
                change(self.spec)
                self.save()
                with self.assertRaises(ValidationError):
                    load_causal(self.spec_path)
                self.spec = original
                self.save()

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch unavailable")
    def test_irrelevant_control_must_match_candidate_scale(self):
        self.spec["selection_inputs"] = [[2, 3]]
        self.spec["heldout_inputs"] = [[4, 1]]
        self.spec["metric"]["maximum_control_delta"] = 0.04
        for hypothesis in self.spec["hypotheses"]:
            hypothesis["irrelevant"].update(index=2, value=0.99)
        self.save()
        # The output-connected control only looks neutral because it was scaled less.
        with self.assertRaisesRegex(ValidationError, "match the candidate scale factor"):
            run_causal(self.spec_path, self.work / "mismatched")
        self.assertFalse((self.work / "mismatched").exists())

        for hypothesis in self.spec["hypotheses"]:
            hypothesis["intervention"]["value"] = 0.5
            hypothesis["irrelevant"]["value"] = 0.5
        self.save()
        result = run_causal(self.spec_path, self.work / "matched")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["scientific_outcome"], "inconclusive")
        self.assertIsNone(result["selected_hypothesis"])
        for assessment in result["hypotheses"]:
            for split, effect in (("selection", 1.5), ("heldout", 0.5)):
                check, = assessment[split]["checks"]
                self.assertEqual(check["irrelevant_effect"], effect)
                self.assertFalse(check["controls_passed"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch unavailable")
    def test_planted_effect_and_wrong_hypothesis_heldout(self):
        result = run_causal(self.spec_path, self.work / "run")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["scientific_outcome"], "supported-on-heldout")
        self.assertEqual(result["selected_hypothesis"], "positive-x")
        self.assertEqual(result["consumed"]["forwards"], 20)
        self.assertEqual([row["selection"]["state"] for row in result["hypotheses"]],
                         ["supported-on-inputs", "rejected-on-inputs"])
        self.assertEqual([row["heldout"]["state"] for row in result["hypotheses"]],
                         ["supported-on-inputs", "rejected-on-inputs"])
        self.assertFalse(result["publication"]["qihse_published"])
        self.assertEqual(json.loads((self.work / "run" / "result.json").read_text()), result)
        for artifact in result["artifacts"]:
            raw = (self.work / "run" / artifact["path"]).read_bytes()
            self.assertEqual((len(raw), hashlib.sha256(raw).hexdigest()),
                             (artifact["bytes"], artifact["sha256"]))
        self.assertEqual(len((self.work / "run" / "trace.jsonl").read_text().splitlines()), 20)
        self.assertTrue(all(check["irrelevant_engaged"]
                            for hypothesis in result["hypotheses"]
                            for split in ("selection", "heldout")
                            for check in hypothesis[split]["checks"]))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch unavailable")
    def test_controls_fail_closed_and_keep_counterexample(self):
        real = torch_backend.run_forward
        def corrupted(model, inputs, intervention=None, **kwargs):
            obs = real(model, inputs, intervention, **kwargs)
            if intervention is not None and intervention["value"] == 1:
                obs["output"][0] += 0.1
            return obs
        with patch.object(torch_backend, "run_forward", side_effect=corrupted):
            result = run_causal(self.spec_path, self.work / "run")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["scientific_outcome"], "inconclusive")
        self.assertIsNone(result["selected_hypothesis"])
        self.assertTrue(any(not row["controls_passed"] for hypothesis in result["hypotheses"]
                            for row in hypothesis["selection"]["checks"]))
        self.assertEqual(result["consumed"]["forwards"], 20)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch unavailable")
    def test_inactive_irrelevant_control_cannot_support_hypothesis(self):
        real = torch_backend.run_forward

        def ignored_control(model, inputs, intervention=None, **kwargs):
            if intervention is not None and intervention["index"] == 3:
                return real(model, inputs, None, **kwargs)
            return real(model, inputs, intervention, **kwargs)

        with patch.object(torch_backend, "run_forward", side_effect=ignored_control):
            result = run_causal(self.spec_path, self.work / "inactive-control")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["scientific_outcome"], "inconclusive")
        self.assertIsNone(result["selected_hypothesis"])
        self.assertTrue(all(not check["irrelevant_engaged"]
                            for hypothesis in result["hypotheses"]
                            for split in ("selection", "heldout")
                            for check in hypothesis[split]["checks"]))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch unavailable")
    def test_budget_counts_controls_and_retains_failed_attempt(self):
        self.spec["budgets"]["max_forwards"] = 6
        self.save()
        result = run_causal(self.spec_path, self.work / "run")
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["scientific_outcome"], "not-tested")
        self.assertEqual(result["consumed"]["forwards"], 6)
        self.assertEqual(json.loads((self.work / "run" / "result.json").read_text()), result)
        self.assertTrue(result["artifacts"])

    def test_unavailable_backend_retains_explicit_unsupported_and_attempt(self):
        with patch.object(torch_backend, "run_forward", side_effect=torch_backend.BackendUnavailable("no torch")):
            result = run_causal(self.spec_path, self.work / "run")
        self.assertEqual(result["status"], "unsupported")
        self.assertEqual(result["scientific_outcome"], "not-tested")
        self.assertEqual(result["consumed"]["forwards"], 1)
        self.assertEqual(json.loads((self.work / "run" / "result.json").read_text()), result)

    def test_nonfinite_comparison_is_failed_evidence_not_a_positive(self):
        def huge(model, inputs, intervention=None, **kwargs):
            return {"output": [1e308 if intervention and intervention["value"] == 0 else -1e308],
                    "hidden": [1.0, 0.0, 0.0, 0.0]}
        with patch.object(torch_backend, "run_forward", side_effect=huge):
            result = run_causal(self.spec_path, self.work / "run")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["scientific_outcome"], "not-tested")
        self.assertIn("nonfinite", result["reason"])
        self.assertEqual(result["consumed"]["forwards"], 20)

    def test_cancelled_worker_does_not_claim_a_causal_result(self):
        result = run_causal(self.spec_path, self.work / "run", cancel_check=lambda: True)
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(result["scientific_outcome"], "not-tested")
        self.assertEqual(json.loads((self.work / "run" / "result.json").read_text()), result)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch unavailable")
    def test_heldout_disagrees_and_rejects_selection(self):
        real = torch_backend.run_forward
        def discrepancy(model, inputs, intervention=None, **kwargs):
            obs = real(model, inputs, intervention, **kwargs)
            if inputs == [4, -1] and intervention is not None and intervention["index"] == 0:
                # A fake backend that ignores the planted B intervention on heldout.
                obs = real(model, inputs, None, **kwargs)
            return obs
        with patch.object(torch_backend, "run_forward", side_effect=discrepancy):
            result = run_causal(self.spec_path, self.work / "run")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["scientific_outcome"], "rejected-on-heldout")
        self.assertEqual(result["hypotheses"][0]["heldout"]["state"], "rejected-on-inputs")
