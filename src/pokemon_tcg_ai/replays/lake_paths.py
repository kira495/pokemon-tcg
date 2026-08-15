"""Versioned paths for the policy-independent semantic replay lake."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

LAKE_SCHEMA_VERSION = "replay-lake.v2"
EXTRACTION_VERSION = "replay-semantic-extract.v2"
TRAJECTORY_LABEL_VERSION = "replay-trajectory-labels.v1"
SHADOW_TRACE_VERSION = "replay-heuristic-shadow.v1"
SPLIT_MANIFEST_VERSION = "replay-split-manifest.v1"
CASE_BANK_VERSION = "replay-critical-case-bank.v1"

# Verified Hetzner block volume (EXT4 /dev/sdb). Do not fall back to the
# false /mnt/volume-nbg1-1 path which resolves onto the root filesystem.
EXPECTED_VOLUME_UUID = "66bcc3e8-cfe6-4256-bae3-f3a19ecb6ab1"
EXPECTED_VOLUME_SOURCE = "/dev/sdb"
EXPECTED_VOLUME_MOUNT = "/mnt/HC_Volume_106620528"

VOLUME_ROOT = Path(
    os.environ.get(
        "POKEMON_TCG_REPLAY_VOLUME_ROOT",
        f"{EXPECTED_VOLUME_MOUNT}/pokemon-replay-lake",
    )
).resolve()
LAKE_ROOT = VOLUME_ROOT / "lake" / LAKE_SCHEMA_VERSION
SLIM_REPLAY_ROOT = VOLUME_ROOT / "store" / "observations.v1"
SHADOW_ROOT = VOLUME_ROOT / "shadow" / SHADOW_TRACE_VERSION
MANIFEST_ROOT = VOLUME_ROOT / "manifests"
TEMP_ROOT = VOLUME_ROOT / "tmp"
REPORT_ROOT = VOLUME_ROOT / "reports"

# Raw source archives are deliberately kept in their existing compressed
# location.  Nothing in the replay pipeline expands them into a raw JSON tree.
REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_ZIP_ROOT = REPO_ROOT / "data" / "replays" / "zips"
INVENTORY_ROOT = REPO_ROOT / "outputs" / "replays" / "corpus_inventory"
CHECKPOINT_NAME = "checkpoint_manifest.jsonl"
QUARANTINE_NAME = "quarantine.jsonl"
HARD_FREE_RESERVE_BYTES = 100 * 1024**3
PEAK_TARGET_BYTES = 800 * 1024**3

# Tables written during semantic extraction. Analysis tables are derived later
# from these without rereading the raw zips.
CORE_TABLES = (
    "sources",
    "episodes",
    "seats",
    "decks",
    "deck_cards",
    "observations",
    "decisions",
    "options",
    "selections",
    "events",
    "transitions",
    "state_fingerprints",
    "quarantine",
)


def table_dir(root: Path, table: str) -> Path:
    return root / "tables" / table


def shard_path(
    root: Path,
    table: str,
    *,
    date: str,
    source_sha256: str,
    shard_index: int = 0,
) -> Path:
    """Deterministic shard path independent of worker PID or completion order."""

    digest = source_sha256[:16]
    name = f"{table}-date={date}-src={digest}-shard={shard_index:04d}.parquet"
    return table_dir(root, table) / f"date={date}" / name


def checkpoint_path(root: Path) -> Path:
    return root / "manifests" / CHECKPOINT_NAME


def quarantine_path(root: Path) -> Path:
    return root / "manifests" / QUARANTINE_NAME


def extraction_manifest_path(root: Path) -> Path:
    return root / "manifests" / "extraction_manifest.json"


def _findmnt(path: Path) -> dict[str, str]:
    try:
        out = subprocess.check_output(
            [
                "findmnt",
                "-n",
                "-T",
                str(path),
                "-o",
                "TARGET,SOURCE,FSTYPE,UUID,SIZE,AVAIL",
            ],
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise RuntimeError(f"findmnt failed for {path}: {exc}") from exc
    parts = out.split()
    if len(parts) < 4:
        raise RuntimeError(f"unexpected findmnt output for {path}: {out!r}")
    return {
        "target": parts[0],
        "source": parts[1],
        "fstype": parts[2],
        "uuid": parts[3],
        "size": parts[4] if len(parts) > 4 else "",
        "avail": parts[5] if len(parts) > 5 else "",
        "raw": out,
    }


def inspect_volume(path: Path | None = None) -> dict[str, Any]:
    """Return machine-readable mount/device facts for capacity reports."""

    root = (path or VOLUME_ROOT).resolve()
    mount = _findmnt(root if root.exists() else Path(EXPECTED_VOLUME_MOUNT))
    usage = shutil.disk_usage(
        root if root.exists() else Path(EXPECTED_VOLUME_MOUNT)
    )
    return {
        "volume_root": str(root),
        "mount_target": mount["target"],
        "source": mount["source"],
        "fstype": mount["fstype"],
        "uuid": mount["uuid"],
        "size_label": mount["size"],
        "avail_label": mount["avail"],
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
        "hard_reserve_bytes": HARD_FREE_RESERVE_BYTES,
        "peak_target_bytes": PEAK_TARGET_BYTES,
        "writable": root.exists() and os.access(root, os.W_OK),
        "expected_uuid": EXPECTED_VOLUME_UUID,
        "expected_source": EXPECTED_VOLUME_SOURCE,
        "expected_mount": EXPECTED_VOLUME_MOUNT,
        "is_expected_device": (
            mount["uuid"] == EXPECTED_VOLUME_UUID
            or mount["source"] == EXPECTED_VOLUME_SOURCE
            or mount["target"] == EXPECTED_VOLUME_MOUNT
        ),
        "is_root_filesystem": mount["target"] == "/",
    }


def capacity_allows(projected_peak_bytes: int, *, free_bytes: int) -> bool:
    """projected + 20% margin + 100 GiB reserve must fit in free space."""

    if projected_peak_bytes < 0:
        raise ValueError("projected_peak_bytes must be non-negative")
    with_margin = int(projected_peak_bytes * 1.20)
    return free_bytes > HARD_FREE_RESERVE_BYTES + with_margin


def require_volume_layout(
    *,
    projected_peak_bytes: int = 0,
    create: bool = True,
    allow_unverified_for_tests: bool = False,
) -> dict[str, Any]:
    """Refuse replay artifacts outside the dedicated mounted volume.

    The gate reserves 100 GiB for recovery and prevents accidental fallback
    to the repository filesystem or tmpfs. Set
    ``POKEMON_TCG_REPLAY_ALLOW_TEST_VOLUME=1`` only for unit tests using a
    temporary directory that is not the production corpus volume.
    """

    if projected_peak_bytes < 0:
        raise ValueError("projected_peak_bytes must be non-negative")
    if not VOLUME_ROOT.is_absolute():
        raise RuntimeError("replay volume root must be absolute")

    test_override = os.environ.get("POKEMON_TCG_REPLAY_ALLOW_TEST_VOLUME") == "1"
    if allow_unverified_for_tests or test_override:
        if create:
            for path in (
                LAKE_ROOT,
                SLIM_REPLAY_ROOT,
                SHADOW_ROOT,
                MANIFEST_ROOT,
                TEMP_ROOT,
                REPORT_ROOT,
            ):
                path.mkdir(parents=True, exist_ok=True)
            for name in ("TMPDIR", "TEMP", "TMP"):
                os.environ[name] = str(TEMP_ROOT)
        return {
            "mode": "test_override",
            "volume_root": str(VOLUME_ROOT),
        }

    info = inspect_volume(VOLUME_ROOT.parent if not VOLUME_ROOT.exists() else VOLUME_ROOT)
    if info["is_root_filesystem"]:
        raise RuntimeError(
            "refusing to write replay artifacts on the root filesystem; "
            f"resolved mount={info['mount_target']} source={info['source']}. "
            f"Use {EXPECTED_VOLUME_MOUNT}/pokemon-replay-lake on "
            f"{EXPECTED_VOLUME_SOURCE}."
        )
    if not info["is_expected_device"]:
        raise RuntimeError(
            "replay volume is not the verified 1TB EXT4 device: "
            f"got source={info['source']} uuid={info['uuid']} "
            f"target={info['mount_target']}; expected "
            f"{EXPECTED_VOLUME_SOURCE} / {EXPECTED_VOLUME_UUID}"
        )
    if info["fstype"] != "ext4":
        raise RuntimeError(f"expected ext4, got {info['fstype']}")

    if create:
        try:
            for path in (
                LAKE_ROOT,
                SLIM_REPLAY_ROOT,
                SHADOW_ROOT,
                MANIFEST_ROOT,
                TEMP_ROOT,
                REPORT_ROOT,
            ):
                path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(
                f"cannot create replay volume layout under {VOLUME_ROOT}: {exc}. "
                f"Provision with: sudo chown $USER:$USER {EXPECTED_VOLUME_MOUNT} "
                f"&& mkdir -p {VOLUME_ROOT}"
            ) from exc

    if not VOLUME_ROOT.is_dir() or not os.access(VOLUME_ROOT, os.W_OK):
        raise RuntimeError(
            f"replay volume is not writable: {VOLUME_ROOT}; provision it with "
            f"the current user as owner before running ingestion "
            f"(sudo chown $USER:$USER {EXPECTED_VOLUME_MOUNT})"
        )

    # Write/delete probe proving durable access.
    probe = VOLUME_ROOT / ".write_probe"
    try:
        probe.write_text("ok\n", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        raise RuntimeError(f"write probe failed on {VOLUME_ROOT}: {exc}") from exc

    usage_free = info["free_bytes"]
    if not capacity_allows(projected_peak_bytes, free_bytes=usage_free):
        required = HARD_FREE_RESERVE_BYTES + int(projected_peak_bytes * 1.20)
        raise RuntimeError(
            "insufficient replay-volume space: "
            f"free={usage_free}, reserve_plus_projection_margin={required}"
        )
    if projected_peak_bytes and projected_peak_bytes > PEAK_TARGET_BYTES:
        raise RuntimeError(
            f"projected peak {projected_peak_bytes} exceeds soft target "
            f"{PEAK_TARGET_BYTES}; switch to Tier A + budgeted Tier B"
        )

    for name in ("TMPDIR", "TEMP", "TMP"):
        os.environ[name] = str(TEMP_ROOT)

    info["mode"] = "verified"
    info["tmpdir"] = str(TEMP_ROOT)
    info["projected_peak_bytes"] = projected_peak_bytes
    (MANIFEST_ROOT / "capacity_report.json").write_text(
        json.dumps(info, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return info


__all__ = [
    "CASE_BANK_VERSION",
    "CHECKPOINT_NAME",
    "CORE_TABLES",
    "EXPECTED_VOLUME_MOUNT",
    "EXPECTED_VOLUME_SOURCE",
    "EXPECTED_VOLUME_UUID",
    "EXTRACTION_VERSION",
    "HARD_FREE_RESERVE_BYTES",
    "INVENTORY_ROOT",
    "LAKE_ROOT",
    "LAKE_SCHEMA_VERSION",
    "MANIFEST_ROOT",
    "PEAK_TARGET_BYTES",
    "QUARANTINE_NAME",
    "RAW_ZIP_ROOT",
    "REPORT_ROOT",
    "REPO_ROOT",
    "SHADOW_TRACE_VERSION",
    "SHADOW_ROOT",
    "SLIM_REPLAY_ROOT",
    "SPLIT_MANIFEST_VERSION",
    "TEMP_ROOT",
    "TRAJECTORY_LABEL_VERSION",
    "VOLUME_ROOT",
    "capacity_allows",
    "checkpoint_path",
    "extraction_manifest_path",
    "inspect_volume",
    "quarantine_path",
    "require_volume_layout",
    "shard_path",
    "table_dir",
]
