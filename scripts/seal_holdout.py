"""Seal a freshly generated teacher-imitation holdout (ADR-0013 §7, Step 6.3).

Verifies dataset integrity (ids, splits, content fingerprints), proves
fingerprint-disjointness against EVERY prior corpus, and writes the sealed
manifest (hash-stamped, immutable) recording the holdout id, sizing
analysis, stratum designations, and composition. No model is evaluated here
— sealing must not read agreement.

The sealed manifest is the object the holdout ledger's `started` event
references; consumption happens exactly once via
scripts/evaluate_sealed_holdout.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from research.datasets.fingerprint import (
    FINGERPRINT_SCHEMA_VERSION,
    assert_fingerprint_disjoint,
    dataset_fingerprints,
    read_split_rows,
    verify_dataset_integrity,
)
from research.records.frozen_config import write_frozen_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--holdout-id", required=True)
    parser.add_argument(
        "--prior-corpus",
        type=Path,
        action="append",
        required=True,
        help="Every prior dataset directory (repeat); disjointness is proven against each.",
    )
    parser.add_argument(
        "--designations",
        type=Path,
        required=True,
        help="JSON {run_label_substring: {stratum, designated_seat}}.",
    )
    parser.add_argument("--sizing", type=Path, required=True, help="Sizing analysis JSON.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    integrity = verify_dataset_integrity(args.dataset)
    fingerprints = dataset_fingerprints(args.dataset)
    disjoint_against = []
    for prior in args.prior_corpus:
        prior_fps = dataset_fingerprints(prior)
        assert_fingerprint_disjoint(
            fingerprints, prior_fps, candidate_name=str(args.dataset), prior_name=str(prior)
        )
        disjoint_against.append({"corpus": str(prior), "games": len(prior_fps)})

    designations = json.loads(args.designations.read_text(encoding="utf-8"))
    per_stratum_games: dict[str, set] = defaultdict(set)
    unmapped = set()
    for split in ("train", "val", "test"):
        for row in read_split_rows(args.dataset, split):
            game_id = row["game_id"]
            for key, spec in designations.items():
                if key in game_id:
                    per_stratum_games[spec["stratum"]].add(game_id)
                    break
            else:
                unmapped.add(game_id)
    if unmapped:
        raise SystemExit(f"{len(unmapped)} games match no designation (e.g. {sorted(unmapped)[:3]})")

    manifest = {
        "id": args.holdout_id,
        "kind": "sealed_teacher_imitation_holdout",
        "dataset": str(args.dataset),
        "fingerprint_schema_version": FINGERPRINT_SCHEMA_VERSION,
        "integrity": integrity,
        "fingerprint_disjoint_against": disjoint_against,
        "designations": designations,
        "games_per_stratum": {k: len(v) for k, v in sorted(per_stratum_games.items())},
        "sizing_analysis": json.loads(args.sizing.read_text(encoding="utf-8")),
        "single_use_rule": (
            "globally single-use; one sealed evaluation per candidate "
            "artifact hash, ever; a started event without completed burns it "
            "(research/records/ledger.py enforces)"
        ),
    }
    digest = write_frozen_config(args.out, manifest)
    print(f"sealed holdout manifest: {args.out}")
    print(f"holdout_id: {args.holdout_id}")
    print(f"content_hash: {digest}")
    print(f"games per stratum: {manifest['games_per_stratum']}")


if __name__ == "__main__":
    main()
