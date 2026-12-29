"""Offline GPU inventory and one-device-at-a-time memory screening."""
from __future__ import annotations

import csv
import hashlib
import io
import re

from ..contracts import ValidationError, read_bytes

MAX_SNAPSHOT_BYTES = 65_536
MAX_DEVICES = 64
_MIB = 1 << 20
_MAX_PEAK_BYTES = (1 << 63) - 1
_UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.ASCII | re.I)
_PCI_BUS_ID = re.compile(r"([0-9a-f]{4}|[0-9a-f]{8}):([0-9a-f]{2}):([01][0-9a-f])\.([0-7])", re.ASCII | re.I)
_UNKNOWN = {"n/a", "[n/a]", "not supported", "[not supported]"}


def _memory(value, where):
    if value.lower() in _UNKNOWN:
        return None
    if re.fullmatch(r"[0-9]{1,9}", value) is None:
        raise ValidationError(f"{where}: expected memory in whole MiB or N/A (nounits CSV)")
    return int(value)


def _power(value, where):
    if value.lower() in _UNKNOWN:
        return None
    if re.fullmatch(r"[0-9]{1,6}(?:\.[0-9]{1,6})?", value) is None or float(value) <= 0:
        raise ValidationError(f"{where}: expected a positive power limit in watts or N/A (nounits CSV)")
    return float(value)


def _devices(text):
    seen_uuid, seen_pci = set(), set()
    devices = []
    reader = csv.reader(io.StringIO(text, newline=""), skipinitialspace=True, strict=True)
    try:
        for row in reader:
            where = f"GPU snapshot line {reader.line_num}"
            if not row:
                continue
            if len(row) != 6 or len(devices) >= MAX_DEVICES:
                raise ValidationError(f"{where}: expected six columns and at most {MAX_DEVICES} devices")
            if any(not value.isprintable() for value in row):
                raise ValidationError(f"{where}: control characters are not allowed")
            uuid, pci, name, total, free, power = (value.strip() for value in row)
            match = _PCI_BUS_ID.fullmatch(pci)
            if _UUID.fullmatch(uuid) is None or match is None or not 1 <= len(name) <= 160:
                raise ValidationError(f"{where}: expected a GPU UUID, PCI bus ID and bounded name")
            uuid = "GPU-" + uuid[4:].lower()
            pci = f"{match[1].zfill(8)}:{match[2]}:{match[3]}.{match[4]}".lower()
            if uuid in seen_uuid or pci in seen_pci:
                raise ValidationError(f"{where}: duplicate GPU UUID or PCI bus ID")
            total, free = _memory(total, where), _memory(free, where)
            if total == 0 or (total is not None and free is not None and free > total):
                raise ValidationError(f"{where}: inconsistent total/free device memory")
            devices.append({"uuid": uuid, "pci_bus_id": pci, "name": name,
                            "memory_total_mib": total, "memory_free_mib": free,
                            "power_limit_w": _power(power, where)})
            seen_uuid.add(uuid)
            seen_pci.add(pci)
    except csv.Error as exc:
        raise ValidationError(f"GPU snapshot line {reader.line_num}: invalid CSV") from exc
    return sorted(devices, key=lambda device: device["uuid"])


def load_gpu_inventory(path, *, expected_sha256=None):
    """Read saved ``uuid,pci.bus_id,name,memory.total,memory.free,power.limit`` CSV.

    Uses the ``csv,noheader,nounits`` format. See ``status`` for an empty input;
    neither empty nor valid input establishes present-day device availability.
    """
    if expected_sha256 is not None and (
        type(expected_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None
    ):
        raise ValidationError("GPU snapshot SHA-256 pin must be 64 lowercase hexadecimal characters")
    raw = read_bytes(path, max_bytes=MAX_SNAPSHOT_BYTES)
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValidationError("GPU snapshot SHA-256 mismatch")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValidationError("GPU snapshot must be UTF-8") from exc
    devices = _devices(text)
    return {
        "schema": "noetome.gpu-inventory.v1", "schema_version": 1,
        "status": "snapshot" if devices else "empty_snapshot",
        "source_sha256": digest, "freshness": "unverified", "devices": devices,
        "topology": "unknown", "power_grouping": "unknown", "live_probe_performed": False,
    }


def plan_gpu_placement(inventory_path, estimated_peak_device_bytes, *, expected_sha256=None):
    """Compare a caller-supplied estimate independently against saved free MiB.

    Candidate is only a snapshot-based memory signal; not a fit, reservation,
    multi-device plan, cost estimate, or permission to execute a GPU workload.
    """
    if (type(estimated_peak_device_bytes) is not int
            or not 1 <= estimated_peak_device_bytes <= _MAX_PEAK_BYTES):
        raise ValidationError("estimated peak device bytes must be an integer in [1, 2^63-1]")
    inventory = load_gpu_inventory(inventory_path, expected_sha256=expected_sha256)
    placements = []
    for device in inventory["devices"]:
        free = device["memory_free_mib"]
        free_bytes = None if free is None else free * _MIB
        status = (
            "unknown_memory" if free_bytes is None else
            "insufficient_snapshot_memory" if free_bytes < estimated_peak_device_bytes else
            "candidate"
        )
        placements.append({"uuid": device["uuid"], "pci_bus_id": device["pci_bus_id"],
                           "snapshot_free_bytes": free_bytes, "status": status})
    return {
        "schema": "noetome.gpu-placement-plan.v1", "schema_version": 1,
        "status": "planning_only", "inventory": inventory,
        "estimated_peak_device_bytes": estimated_peak_device_bytes, "placements": placements,
        "human_approval_required": True, "resource_admission_required": True,
        "cost_estimate_required": True, "execution_performed": False,
    }
