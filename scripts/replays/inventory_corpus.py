"""Refresh the machine-readable replay corpus inventory.

Hashes every daily zip under ``data/replays/zips/``, records host capacity,
and writes JSON + Markdown reports under ``outputs/replays/corpus_inventory/``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from pokemon_tcg_ai.replays.lake_paths import (
    INVENTORY_ROOT,
    RAW_ZIP_ROOT,
    VOLUME_ROOT,
    inspect_volume,
)
from pokemon_tcg_ai.replays.store import iter_zip_episodes


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _host_snapshot() -> dict:
    mem: dict[str, int] = {}
    with open("/proc/meminfo", encoding="utf-8") as handle:
        for line in handle:
            key, value = line.split(":")
            mem[key] = int(value.strip().split()[0]) * 1024
    disk = shutil.disk_usage(_REPO_ROOT)
    tmp = shutil.disk_usage("/tmp")
    rota = None
    try:
        out = subprocess.check_output(
            ["lsblk", "-bno", "ROTA", "/dev/sda"], text=True
        ).strip().splitlines()
        rota = int(out[-1]) if out else None
    except Exception:
        rota = None
    snapshot = {
        "logical_cpus": os.cpu_count(),
        "ram_total_bytes": mem.get("MemTotal"),
        "ram_available_bytes": mem.get("MemAvailable"),
        "disk_total_bytes": disk.total,
        "disk_free_bytes": disk.free,
        "tmp_total_bytes": tmp.total,
        "tmp_free_bytes": tmp.free,
        "disk_rotational": rota,
        "platform": platform.platform(),
    }
    try:
        snapshot["replay_volume"] = inspect_volume()
    except Exception as exc:  # Inventory remains useful before volume provisioning.
        snapshot["replay_volume"] = {"inspect_error": f"{type(exc).__name__}: {exc}"}
    return snapshot


def _schema_sample(path: Path) -> dict | None:
    """Read at most one episode from an archive for light schema evidence."""

    for episode_id, document, _payload in iter_zip_episodes(path, limit=1):
        if document is None:
            return {"episode_id": episode_id, "parseable": False}
        steps = document.get("steps")
        return {
            "episode_id": episode_id,
            "parseable": True,
            "top_level_keys": sorted(document),
            "step_entry_keys": (
                sorted(steps[0][0])
                if isinstance(steps, list)
                and steps
                and isinstance(steps[0], list)
                and steps[0]
                and isinstance(steps[0][0], dict)
                else []
            ),
        }
    return None


def _sha256_file(path: Path) -> tuple[str, float]:
    started = time.perf_counter()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest(), time.perf_counter() - started


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-root", default=str(RAW_ZIP_ROOT))
    parser.add_argument("--out", default=str(INVENTORY_ROOT))
    args = parser.parse_args(argv)

    zip_root = Path(args.zip_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "source_hashes.jsonl"
    index_path = zip_root / "index" / "manifest.csv"

    index_by_date: dict[str, dict] = {}
    if index_path.exists():
        with index_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                index_by_date[row["date"]] = row

    done: dict[str, dict] = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["path"]] = row

    zips = sorted(zip_root.glob("*.zip"))
    print(f"hashing {len(zips)} zips; already done {len(done)}", flush=True)
    with checkpoint.open("a", encoding="utf-8") as handle:
        for index, path in enumerate(zips, 1):
            rel = str(path.relative_to(_REPO_ROOT))
            if (
                rel in done
                and done[rel].get("sha256")
                and done[rel].get("size_bytes") == path.stat().st_size
            ):
                print(f"[{index}/{len(zips)}] skip {path.name}", flush=True)
                continue
            digest, elapsed = _sha256_file(path)
            date = path.name.split("episodes-")[-1].removesuffix(".zip")
            index_row = index_by_date.get(date, {})
            row = {
                "path": rel,
                "name": path.name,
                "date": date,
                "size_bytes": path.stat().st_size,
                "mtime_utc": datetime.fromtimestamp(
                    path.stat().st_mtime, timezone.utc
                ).isoformat(),
                "sha256": digest,
                "index_episode_count": (
                    int(index_row["episode_count"])
                    if index_row.get("episode_count")
                    else None
                ),
                "index_total_bytes_uncompressed": (
                    int(index_row["total_bytes"])
                    if index_row.get("total_bytes")
                    else None
                ),
                "hashed_at_utc": _now(),
                "hash_seconds": round(elapsed, 3),
            }
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            print(
                f"[{index}/{len(zips)}] {path.name} "
                f"{row['size_bytes']/1e6:.0f}MB sha={digest[:12]}… "
                f"{row['hash_seconds']}s",
                flush=True,
            )

    rows = [
        json.loads(line)
        for line in checkpoint.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows.sort(key=lambda row: row["date"])
    sample_paths = [zips[0]] if zips else []
    if len(zips) > 1:
        sample_paths.append(zips[-1])
    schema_samples = {
        path.name: _schema_sample(path)
        for path in sample_paths
    }
    inventory = {
        "inventory_version": "replay-corpus-inventory.v1",
        "created_at_utc": _now(),
        "host": _host_snapshot(),
        "paths": {
            "zip_root": "data/replays/zips",
            "parquet_v1_root": "data/replays/parquet",
            "lake_root": str(VOLUME_ROOT),
            "index_manifest": "data/replays/zips/index/manifest.csv",
            "download_manifest": "data/replays/manifest.jsonl",
        },
        "corpus": {
            "zip_count": len(rows),
            "zip_bytes_total": sum(row["size_bytes"] for row in rows),
            "index_episode_count_total": sum(
                row["index_episode_count"] or 0 for row in rows
            ),
            "date_min": rows[0]["date"] if rows else None,
            "date_max": rows[-1]["date"] if rows else None,
            "index_uncompressed_bytes_total": sum(
                row["index_total_bytes_uncompressed"] or 0 for row in rows
            ),
        },
        "sources": rows,
        "schema_samples": schema_samples,
        "existing_v1_partitions": {
            "episodes": sorted(
                path.name
                for path in (_REPO_ROOT / "data/replays/parquet/episodes").glob(
                    "date=*"
                )
            ),
            "decisions": sorted(
                path.name
                for path in (_REPO_ROOT / "data/replays/parquet/decisions").glob(
                    "date=*"
                )
            ),
        },
        "notes": [
            "SHA-256 covers compressed daily archives, not individual episode JSON members.",
            "index_episode_count comes from the official Kaggle daily index manifest.",
            "Existing replay-extract.v1 is intentionally thin and incomplete relative to the full corpus.",
        ],
    }
    (out_dir / "corpus_inventory.json").write_text(
        json.dumps(inventory, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    host = inventory["host"]
    corpus = inventory["corpus"]
    lines = [
        "# Replay corpus inventory",
        "",
        f"Generated: `{inventory['created_at_utc']}`",
        "",
        "## Host",
        f"- Logical CPUs: {host['logical_cpus']}",
        (
            f"- RAM available: {host['ram_available_bytes']/1e9:.1f} GB / "
            f"{host['ram_total_bytes']/1e9:.1f} GB"
        ),
        (
            f"- Disk free: {host['disk_free_bytes']/1e9:.1f} GB / "
            f"{host['disk_total_bytes']/1e9:.1f} GB"
        ),
        f"- /tmp free: {host['tmp_free_bytes']/1e9:.1f} GB",
        (
            f"- Rotational disk: {host['disk_rotational']} "
            "(0 = SSD/non-rotational)"
        ),
        "",
        "## Corpus",
        f"- Daily zips: **{corpus['zip_count']}**",
        f"- Date range: **{corpus['date_min']} → {corpus['date_max']}**",
        f"- Index episode count: **{corpus['index_episode_count_total']:,}**",
        f"- Compressed bytes: **{corpus['zip_bytes_total']/1e9:.1f} GB**",
        (
            f"- Index claimed uncompressed: "
            f"**{corpus['index_uncompressed_bytes_total']/1e12:.2f} TB**"
        ),
        "",
        "## Sources",
        "| date | episodes | zip MB | sha256 |",
        "| --- | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['date']} | {row['index_episode_count']} | "
            f"{row['size_bytes']/1e6:.0f} | `{row['sha256'][:16]}…` |"
        )
    (out_dir / "corpus_inventory.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"wrote {out_dir / 'corpus_inventory.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
