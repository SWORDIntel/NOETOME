"""Producer-independent local dataset contract tests."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from noetome.datasets import DatasetValidationError, validate_dataset


def fixture(root):
    manifest = {
        "schema": "noetome.dataset.v1", "frozen": True,
        "producer": {"name": "unit-fixture", "revision": "test-v1"},
        "provenance": {"synthetic": True, "generation_ref": "fixture-v1",
                       "lineage_ref": "handwritten", "license_ref": "test-only"},
        "review": {"ref": "review-note", "sha256": "0" * 64},
        "validation": {"ref": "validation-note", "sha256": "1" * 64},
        "splits": {},
    }
    for split in ("train", "validation", "test"):
        raw = json.dumps({"id": split, "input": "example " + split, "label": "synthetic"}).encode() + b"\n"
        (root / (split + ".jsonl")).write_bytes(raw)
        manifest["splits"][split] = {"path": split + ".jsonl",
                                     "sha256": hashlib.sha256(raw).hexdigest(), "rows": 1}
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path, manifest


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.path, self.manifest = fixture(self.root)

    def save(self):
        self.path.write_text(json.dumps(self.manifest), encoding="utf-8")

    def shard(self, raw):
        (self.root / "test.jsonl").write_bytes(raw)
        self.manifest["splits"]["test"]["sha256"] = hashlib.sha256(raw).hexdigest()
        self.save()

    def test_happy(self):
        result = validate_dataset(self.path)
        self.assertEqual(result["rows"], 3)
        self.assertEqual(result["status"], "validated")
        self.assertEqual(result["manifest_sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertIn("references not authenticated", result["qualification"])

    def test_hash_mismatch(self):
        (self.root / "test.jsonl").write_bytes(b"changed")
        with self.assertRaisesRegex(DatasetValidationError, "hash mismatch"):
            validate_dataset(self.path)

    def test_missing_review(self):
        del self.manifest["review"]
        self.save()
        with self.assertRaises(DatasetValidationError):
            validate_dataset(self.path)

    def test_paths(self):
        for name in ("../train.jsonl", "/train.jsonl", "https://host/data", "x/../train.jsonl", "x\\data"):
            with self.subTest(name=name):
                self.manifest["splits"]["test"]["path"] = name
                self.save()
                with self.assertRaises(DatasetValidationError):
                    validate_dataset(self.path)

    def test_symlinks(self):
        (self.root / "alias.jsonl").symlink_to("test.jsonl")
        self.manifest["splits"]["test"]["path"] = "alias.jsonl"
        self.save()
        with self.assertRaises(DatasetValidationError):
            validate_dataset(self.path)
        (self.root / "alias.json").symlink_to("manifest.json")
        with self.assertRaises(DatasetValidationError):
            validate_dataset(self.root / "alias.json")
        (self.root / "alias-dir").symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(DatasetValidationError):
            validate_dataset(self.root / "alias-dir" / "manifest.json")

    def test_content_leakage_ignores_ids_labels_and_normalizes_whitespace(self):
        raw = json.dumps({"id": "different-id", "input": " example\ttrain ", "label": "other"}).encode()
        self.shard(raw)
        with self.assertRaisesRegex(DatasetValidationError, "content / split leakage"):
            validate_dataset(self.path)

    def test_nonfinite_duplicate_keys_nested_and_bad_utf8(self):
        for raw in (b'{"id":"x","input":"a","label":NaN}',
                    b'{"id":"x","input":"a","label":1e999}',
                    b'{"id":"x","id":"y","input":"a","label":"x"}',
                    b'[' * 17 + b'0' + b']' * 17, b'\xff'):
            with self.subTest(raw=raw):
                self.shard(raw)
                with self.assertRaises(DatasetValidationError):
                    validate_dataset(self.path)

    def test_size_limits(self):
        for constant, value in (("MAX_MANIFEST_BYTES", 5), ("MAX_TOTAL_BYTES", 5),
                                ("MAX_ROW_BYTES", 5), ("MAX_ROWS", 2)):
            with self.subTest(constant=constant), patch("noetome.datasets." + constant, value), \
                    self.assertRaises(DatasetValidationError):
                validate_dataset(self.path)

    def test_schema_and_counts(self):
        for key, value in (("schema", "future"), ("frozen", False), ("unknown", 1)):
            original = self.manifest.copy()
            self.manifest[key] = value
            self.save()
            with self.assertRaises(DatasetValidationError):
                validate_dataset(self.path)
            self.manifest = original
        for value in (True, 0, 10001, 2):
            self.manifest["splits"]["test"]["rows"] = value
            self.save()
            with self.assertRaises(DatasetValidationError):
                validate_dataset(self.path)

    def test_cli_without_site_packages(self):
        launcher = Path(__file__).resolve().parents[1] / "bin" / "noetome.py"
        command = [sys.executable, "-S", str(launcher), "dataset", "validate", "--manifest", str(self.path)]
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads(result.stdout)["rows"], 3)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})
        (self.root / "test.jsonl").write_bytes(b"changed")
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(json.loads(result.stdout)["schema"], "noetome.error.v1")

    def test_actual_overlarge_manifest(self):
        self.path.write_bytes(b" " * 65537)
        with self.assertRaisesRegex(DatasetValidationError, "byte limit"):
            validate_dataset(self.path)

    def test_duplicate_content_within_split(self):
        row = {"id": "extra", "input": "example test", "label": "other"}
        raw = (self.root / "test.jsonl").read_bytes() + json.dumps(row).encode()
        self.manifest["splits"]["test"]["rows"] = 2
        self.shard(raw)
        with self.assertRaisesRegex(DatasetValidationError, "content / split leakage"):
            validate_dataset(self.path)

    def test_missing_validation(self):
        del self.manifest["validation"]
        self.save()
        with self.assertRaises(DatasetValidationError):
            validate_dataset(self.path)

    def test_blank_line_rejected(self):
        raw = (self.root / "test.jsonl").read_bytes() + b"\n"
        self.shard(raw)
        with self.assertRaises(DatasetValidationError):
            validate_dataset(self.path)


if __name__ == "__main__":
    unittest.main()
