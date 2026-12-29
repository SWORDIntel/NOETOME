# Local synthetic dataset handoff

Date: 2026-12-10. Contract version: `noetome.dataset.v1`.

## Scope and usage

NOETOME validates optional local artifacts without importing their producers.
Python 3.10+ and a POSIX host are required. Torch, cloud access and training
submodules are not required. From a standalone NOETOME checkout (replace the
manifest path with an existing local manifest):

```sh
python3 bin/noetome.py dataset validate --manifest /path/to/reviewed/manifest.json
```

The manifest and its three JSONL shards must already exist. This command does
not generate, train, execute, publish or modify data. It emits a bounded JSON
summary on stdout and exits 0 on success. Invalid artifacts produce a JSON error
and exit 2. CLI argument errors also exit 2. No rows are printed.

Python callers use `noetome.datasets.validate_dataset(path) -> dict` and catch
`DatasetValidationError`, a `ValueError` subclass. This module uses only the
standard library. It does not fetch references or execute plugins.

## Exact manifest schema

Every field below is required. Unknown fields and duplicate JSON keys are errors.
There are exactly three nonempty splits and one JSONL file per split. The example
below is a shape illustration: replace digest placeholders with real lowercase
SHA-256 hex strings before validation.

```json
{
  "schema": "noetome.dataset.v1",
  "producer": {"name": "producer-name", "revision": "immutable-source-revision"},
  "provenance": {
    "synthetic": true,
    "generation_ref": "generation-record-id",
    "lineage_ref": "input-lineage-record-id",
    "license_ref": "license-record-id"
  },
  "review": {"ref": "review-record-id", "sha256": "REVIEW_RECORD_SHA256"},
  "validation": {"ref": "validation-record-id", "sha256": "VALIDATION_RECORD_SHA256"},
  "frozen": true,
  "splits": {
    "train": {"path": "train.jsonl", "sha256": "TRAIN_SHA256", "rows": 1},
    "validation": {"path": "validation.jsonl", "sha256": "VALIDATION_SHA256", "rows": 1},
    "test": {"path": "test.jsonl", "sha256": "TEST_SHA256", "rows": 1}
  }
}
```

Each JSONL row has exactly three nonempty string fields:

```json
{"id":"stable-record-id","input":"synthetic example input","label":"declared label"}
```

`producer.revision` is an explicit nonempty revision identifier, not proof of a
clean source tree. Generation records should identify settings, seeds, model and
tokenizer hashes, and any dirty-source digest. Lineage and license records should
explain input rights and origins. The validator requires reference strings but
does not retrieve or authenticate these records. Review and validation reference
digests are syntax-checked only; shard digests are checked against actual bytes.

## Bounds and integrity

- Manifest: at most 65,536 bytes; JSON nesting depth at most 16.
- All shard bytes combined: at most 8,388,608 bytes, including newlines.
- Each JSONL row: at most 65,536 bytes excluding its LF delimiter.
- All splits combined: at most 10,000 rows, each split at least one row.
- Every text field: nonempty after stripping whitespace, at most 4,096 characters.
- JSON must be UTF-8. Nonfinite constants and overflowing floats are rejected.
  Booleans are not accepted as row counts. Blank lines are rejected; a final LF
  is optional. Unknown schemas, fields and extra rows are rejected.
- Shard paths are relative to the manifest directory. Absolute paths, dot/dot-dot
  components, backslashes, colon paths and symlinks are rejected. Parent directory
  symlinks are rejected too. Inputs must be regular files, not devices or FIFOs.
- Each shard is bound by SHA-256 of its exact bytes and an exact row count.
  `frozen` must be the boolean `true`. The returned `manifest_sha256` binds the
  exact manifest bytes; retain this digest for subsequent comparisons.
- Record IDs must be unique globally. Input text is normalized with Unicode NFC
  and whitespace collapse, then hashed. Repeated content is rejected both within
  and across splits, even with different IDs or labels. Case and punctuation
  remain significant; semantic near-duplicates are not detected.

Frozen means a declared split assignment bound to bytes, not filesystem write
protection. Validation checks bytes read during that call; it does not lock the
files or promise that a later reader sees the same bytes. Revalidate or use a
content-addressed immutable store before any later use.

## Result and qualification limits

Success has schema `noetome.dataset-validation.v1`, `status: validated`,
`manifest_sha256`, total `rows`, `split_rows` and a `qualification` list.
Success establishes only the bounded local schema, content checks and shard
integrity. It does **not** establish review authenticity, label truth, license
validity, clean producer revision, mechanism validation, scientific replication,
or authoritative publication. A synthetic label is not ground truth.

The consumer supports text rows only. It does not load checkpoints, change model
inputs, tune splits or provide a producer export adapter. Keep datasets under
the KP15 parent's `corpus/TRAINING/<topic>/` when integrated; keep provenance
and run records in the parent's `state/training/<run-id>/`. In a standalone checkout,
keep inputs outside the source tree. Leave optional producer sources unchanged.

## Focused checks

From this standalone checkout, without initializing training submodules:

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests -p test_datasets.py -v
```

These deterministic fixtures test success, digest mismatch, missing review,
unsafe paths and symlinks, byte/row bounds, malformed/nonfinite JSON, blank rows,
and content leakage with changed IDs and labels. They do not qualify a producer.
