import hashlib
import json
import os

import pytest

from noetome.contracts import MAX_JSON_BYTES, ValidationError
from noetome.runtime.offline_receipts import build_offline_receipt, main, verify_offline_receipt


@pytest.fixture
def bundle(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "train/adapter.json").write_bytes(b'{"rank":1}\n')
    (tmp_path / "evaluation.json").write_bytes(b'{"status":"partial"}\n')
    files = ["train/adapter.json", "evaluation.json"]
    receipt = build_offline_receipt(tmp_path, files)
    raw = json.dumps(receipt, sort_keys=True).encode("utf-8")
    (tmp_path / "receipt.json").write_bytes(raw)
    return tmp_path, receipt, hashlib.sha256(raw).hexdigest()


def test_byte_receipt_deterministic_and_pinned_without_claiming_completion(bundle):
    root, receipt, digest = bundle
    assert receipt == build_offline_receipt(root, ["evaluation.json", "train/adapter.json"])
    assert receipt["artifacts"][1] == {"path": "train/adapter.json", "bytes": 11,
                                        "sha256": hashlib.sha256(b'{"rank":1}\n').hexdigest()}
    verified = verify_offline_receipt(root, "receipt.json", expected_receipt_sha256=digest)
    assert verified["artifacts"] == receipt["artifacts"]
    assert verified["receipt_sha256"] == digest and verified["receipt_digest_pinned"]
    assert verified["verified"] and verified["scope"] == "local-only"
    assert not verified["execution_performed"] and "status" not in verified
    assert not verify_offline_receipt(root, "receipt.json")["receipt_digest_pinned"]


def test_exact_receipt_pin_rejects_whitespace_change(bundle):
    root, _, digest = bundle
    path = root / "receipt.json"
    path.write_bytes(path.read_bytes() + b"\n")
    assert verify_offline_receipt(root, "receipt.json")["verified"]
    with pytest.raises(ValidationError, match="receipt SHA-256 mismatch"):
        verify_offline_receipt(root, "receipt.json", expected_receipt_sha256=digest)


@pytest.mark.parametrize(("replacement", "message"), [
    (b'{"rank":2}\n', "SHA-256 mismatch"), (b"short", "byte length mismatch"),
    (b'{"rank":111}\n', "exceeds allowed byte limit"), (None, "cannot read artifact"),
])
def test_pinned_receipt_does_not_accept_changed_artifact(bundle, replacement, message):
    root, _, digest = bundle
    path = root / "train/adapter.json"
    if replacement is None:
        path.unlink()
    else:
        path.write_bytes(replacement)
    with pytest.raises(ValidationError, match=message):
        verify_offline_receipt(root, "receipt.json", expected_receipt_sha256=digest)


@pytest.mark.parametrize("path", ["", "../train/adapter.json", "train//adapter.json",
                                  "./evaluation.json", "/evaluation.json", "C:sample",
                                  "train\\adapter.json"])
def test_unsafe_path_rejected_by_builder_and_verifier(bundle, path):
    root, receipt, _ = bundle
    with pytest.raises(ValidationError, match="relative artifact path"):
        build_offline_receipt(root, [path])
    receipt["artifacts"][0]["path"] = path
    (root / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValidationError, match="relative artifact path"):
        verify_offline_receipt(root, "receipt.json")


@pytest.mark.parametrize("location", ["directory", "file", "root", "receipt"])
def test_symlink_rejected_at_any_path_component(bundle, location):
    root, _, _ = bundle
    if location == "root":
        symlink = root / "alias"
        symlink.symlink_to(root, target_is_directory=True)
        root = symlink
    else:
        relative = {"directory": "train", "file": "train/adapter.json",
                    "receipt": "receipt.json"}[location]
        path = root / relative
        target = path.with_name("real")
        path.rename(target)
        path.symlink_to(target, target_is_directory=location == "directory")
    with pytest.raises(ValidationError, match="cannot (?:read|access)"):
        verify_offline_receipt(root, "receipt.json")


def test_fifo_and_oversized_local_inputs_fail_without_being_consumed(tmp_path):
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    with pytest.raises(ValidationError, match="regular file"):
        build_offline_receipt(tmp_path, ["fifo"])
    (tmp_path / "too-big").write_bytes(b"x" * (MAX_JSON_BYTES + 1))
    with pytest.raises(ValidationError, match="exceeds allowed byte limit"):
        build_offline_receipt(tmp_path, ["too-big"])


@pytest.mark.parametrize("invalid", ["duplicate", "self", "boolean", "algorithm", "oversized-total"])
def test_invalid_manifest_rejected_before_reading_artifacts(bundle, invalid):
    root, receipt, _ = bundle
    entries = receipt["artifacts"]
    if invalid == "duplicate":
        entries.append(entries[0].copy())
    elif invalid == "self":
        entries[0]["path"] = "receipt.json"
    elif invalid == "boolean":
        entries[0]["bytes"] = True
    elif invalid == "algorithm":
        receipt["algorithm"] = "sha512"
    else:
        entries[:] = [{"path": f"not-created-{i}", "bytes": MAX_JSON_BYTES,
                       "sha256": "0" * 64} for i in range(9)]
    (root / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValidationError) as caught:
        verify_offline_receipt(root, "receipt.json")
    assert "cannot read artifact" not in str(caught.value)


def test_cli_build_and_verify_emit_json_and_tamper_exits_nonzero(bundle, capsys):
    root, receipt, _ = bundle
    assert main(["build", "--root", str(root), "--artifact", "evaluation.json",
                 "--artifact", "train/adapter.json"]) == 0
    output = capsys.readouterr().out
    assert json.loads(output) == receipt
    (root / "cli-receipt.json").write_bytes(output.encode("utf-8"))
    digest = hashlib.sha256(output.encode("utf-8")).hexdigest()
    args = ["verify", "--root", str(root), "--receipt", "cli-receipt.json",
            "--expected-receipt-sha256", digest]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["receipt_digest_pinned"]
    (root / "train/adapter.json").write_bytes(b'{"rank":2}\n')
    with pytest.raises(SystemExit) as caught:
        main(args)
    streams = capsys.readouterr()
    assert caught.value.code == 2 and streams.out == "" and "mismatch" in streams.err
