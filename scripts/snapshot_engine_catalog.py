"""Regenerate the checked-in CABT static card/attack catalog snapshot."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import platform
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIBRARY = ROOT / "simulator" / "build" / "libcg.so"
DEFAULT_OUTPUT = (
    ROOT
    / "src"
    / "pokemon_tcg_ai"
    / "catalogs"
    / "cabt_engine_v1.json"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _read_catalog(library_path: Path) -> tuple[list[dict], list[dict]]:
    library = ctypes.cdll.LoadLibrary(str(library_path))
    library.GameInitialize()
    records: list[list[dict]] = []
    for function_name in ("AllCard", "AllAttack"):
        function = getattr(library, function_name)
        function.restype = ctypes.c_char_p
        raw = function()
        if raw is None:
            raise RuntimeError(f"CABT {function_name} returned null")
        value = json.loads(raw.decode("utf-8"))
        if not isinstance(value, list):
            raise RuntimeError(f"CABT {function_name} did not return an array")
        records.append(value)
    return records[0], records[1]


def snapshot_catalog(library_path: Path, output_path: Path) -> None:
    cards, attacks = _read_catalog(library_path)
    catalog = {"cards": cards, "attacks": attacks}
    document = {
        "schema_version": 1,
        "catalog_fingerprint": _fingerprint(catalog),
        "source": {
            "platform": f"{platform.system().lower()}/{platform.machine()}",
            "library_sha256": _sha256_file(library_path),
            "api_header_sha256": _sha256_file(
                ROOT / "simulator" / "ptcg_engine" / "Api.h"
            ),
            "api_type_header_sha256": _sha256_file(
                ROOT / "simulator" / "ptcg_engine" / "ApiType.h"
            ),
        },
        **catalog,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            document,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(output_path),
                "cards": len(cards),
                "attacks": len(attacks),
                "catalog_fingerprint": document["catalog_fingerprint"],
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    snapshot_catalog(args.library.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
