import hashlib
import json

import pytest

from noetome.contracts import ValidationError
from noetome.runtime.gpu_inventory import MAX_DEVICES, MAX_SNAPSHOT_BYTES, load_gpu_inventory, plan_gpu_placement

MIB = 1 << 20
GPU_1, GPU_2, GPU_3, GPU_4 = (
    f"GPU-{number:08x}-0000-0000-0000-000000000000" for number in range(1, 5)
)
SNAPSHOT = (
    f'{GPU_4}, 00000000:9B:00.0, "RTX PRO 6000 Blackwell Max-Q, synthetic B", 98304, 45000, [N/A]\r\n'
    f"{GPU_1}, 0000:8B:00.0, RTX PRO 6000 Blackwell synthetic A, 98304, 80000, 600.00\r\n"
    f"{GPU_3}, 00000000:60:00.0, RTX PRO 6000 Blackwell Max-Q synthetic A, 98304, [Not Supported], 300.00\r\n"
    f"{GPU_2}, 00000001:2C:00.0, RTX PRO 6000 Blackwell synthetic B, 98304, 35000, 600.00\r\n"
).encode()


@pytest.fixture
def snapshot(tmp_path):
    path = tmp_path / "synthetic-gpus.csv"
    path.write_bytes(SNAPSHOT)
    return path


def test_mixed_snapshot_preserves_observed_values_and_unknowns(snapshot):
    sha256 = hashlib.sha256(SNAPSHOT).hexdigest()
    result = load_gpu_inventory(snapshot, expected_sha256=sha256)
    assert result["schema_version"] == 1
    assert result["status"] == "snapshot"
    assert result["freshness"] == "unverified"
    assert result["topology"] == result["power_grouping"] == "unknown"
    assert result["live_probe_performed"] is False
    assert result["source_sha256"] == sha256
    assert [gpu["uuid"] for gpu in result["devices"]] == [GPU_1, GPU_2, GPU_3, GPU_4]
    assert result["devices"][0] == {
        "uuid": GPU_1, "pci_bus_id": "00000000:8b:00.0", "name": "RTX PRO 6000 Blackwell synthetic A",
        "memory_total_mib": 98304, "memory_free_mib": 80000, "power_limit_w": 600.0,
    }
    assert result["devices"][2]["memory_free_mib"] is None
    assert result["devices"][3]["power_limit_w"] is None
    assert result["devices"][3]["name"].endswith(", synthetic B")
    assert snapshot.read_bytes() == SNAPSHOT


def test_placement_compares_per_device_without_admitting(snapshot):
    result = plan_gpu_placement(snapshot, 45_000 * MIB)
    assert result["status"] == "planning_only"
    assert result["execution_performed"] is False
    assert result["human_approval_required"] is result["resource_admission_required"] is True
    assert result["cost_estimate_required"] is True
    assert [(gpu["uuid"], gpu["status"]) for gpu in result["placements"]] == [
        (GPU_1, "candidate"), (GPU_2, "insufficient_snapshot_memory"),
        (GPU_3, "unknown_memory"), (GPU_4, "candidate"),
    ]
    above_every_single_device = plan_gpu_placement(snapshot, 80_000 * MIB + 1)
    assert all(row["status"] != "candidate" for row in above_every_single_device["placements"])


@pytest.mark.parametrize("row", [
    b"uuid,pci.bus_id,name,memory.total,memory.free,power.limit\n",
    b"No devices were found\n",
    b"\xff",
    f"{GPU_1},00000000:8b:00.0,Foo,2,3,4\n".encode(),
    f"{GPU_1},00000000:8b:00.0,Foo,2 MiB,0,4\n".encode(),
    f"{GPU_1},00000000:8b:00.0,Foo,2,0,nan\n".encode(),
    f"{GPU_1},00000000:8b:00.0,\"Foo\nBar\",2,0,4\n".encode(),
    f"{GPU_1},00000000:8b:00.0,\"Foo,2,0,4\n".encode(),
    SNAPSHOT + f"{GPU_1.lower()},0000:8a:00.0,Foo,2,0,4\n".encode(),
    SNAPSHOT + f"GPU-99999999-0000-0000-0000-000000000000,0000:8B:00.0,Foo,2,0,4\n".encode(),
    b"x" * (MAX_SNAPSHOT_BYTES + 1),
    "".join(f"GPU-{i:08x}-0000-0000-0000-000000000000,0000:{i:02x}:00.0,Foo,2,0,4\n"
            for i in range(MAX_DEVICES + 1)).encode(),
])
def test_invalid_snapshot_is_rejected(tmp_path, row):
    path = tmp_path / "invalid.csv"
    path.write_bytes(row)
    with pytest.raises(ValidationError):
        load_gpu_inventory(path)


def test_empty_file_and_bad_pin_do_not_claim_live_status(tmp_path, snapshot):
    path = tmp_path / "empty.csv"
    path.write_bytes(b"\n")
    plan = plan_gpu_placement(path, MIB)
    assert plan["inventory"]["status"] == "empty_snapshot"
    assert plan["placements"] == []
    with pytest.raises(ValidationError, match="SHA-256 mismatch"):
        load_gpu_inventory(snapshot, expected_sha256="0" * 64)
    with pytest.raises(ValidationError, match="SHA-256 pin"):
        load_gpu_inventory(snapshot, expected_sha256="NOT A DIGEST")


@pytest.mark.parametrize("value", [True, 0, -1, 1.0, 1 << 63])
def test_peak_bytes_require_bounded_positive_integer(snapshot, value):
    with pytest.raises(ValidationError, match="peak device bytes"):
        plan_gpu_placement(snapshot, value)


def test_cli_emits_snapshot_only_json(snapshot, capsys):
    from noetome.cli import main

    args = ["--snapshot", str(snapshot)]
    assert main(["gpu", "inventory", *args]) == 0
    inventory = json.loads(capsys.readouterr().out)
    assert inventory["live_probe_performed"] is False
    assert main(["gpu", "plan", *args, "--estimated-peak-device-bytes", str(79_000 * MIB),
                 "--expected-snapshot-sha256", inventory["source_sha256"]]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["inventory"] == inventory
    assert [row["uuid"] for row in plan["placements"] if row["status"] == "candidate"] == [GPU_1]
    assert main(["gpu", "plan", *args, "--estimated-peak-device-bytes", "0"]) == 2
    assert json.loads(capsys.readouterr().out)["schema"] == "noetome.error.v1"
