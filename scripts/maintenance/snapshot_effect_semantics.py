"""Generate or verify the checked full-corpus Effect IR semantic manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pokemon_tcg_ai.effects.semantics_manifest import (
    DEFAULT_EFFECT_SEMANTICS_MANIFEST_PATH,
    build_effect_semantics_manifest,
    compare_effect_semantics_manifests,
    load_effect_semantics_manifest,
    write_effect_semantics_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate or check semantic hashes for every compiled card effect."
        )
    )
    parser.add_argument(
        "--cards",
        type=Path,
        default=ROOT / "data" / "EN_Card_Data.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_EFFECT_SEMANTICS_MANIFEST_PATH,
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail and report affected card IDs instead of updating drift.",
    )
    args = parser.parse_args()

    current = build_effect_semantics_manifest(args.cards.resolve())
    previous = (
        load_effect_semantics_manifest(args.output.resolve())
        if args.output.exists()
        else None
    )
    diff = (
        compare_effect_semantics_manifests(previous, current)
        if previous is not None
        else None
    )
    drift = previous is None or (diff is not None and diff.has_changes)
    payload = {
        "status": "drift" if drift else "ok",
        "output": str(args.output),
        "effects": current["effect_count"],
        "manifest_fingerprint": current["manifest_fingerprint"],
        "diff": diff.to_data() if diff is not None else None,
    }

    if args.check:
        print(json.dumps(payload, indent=2))
        if drift:
            raise SystemExit(1)
        return

    write_effect_semantics_manifest(current, args.output.resolve())
    payload["status"] = "written"
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
