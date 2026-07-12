"""Canonical game-content fingerprints and dataset integrity (R5 Step 5).

``decision_id``/``game_id`` embed the source run *path*, so the same replay
re-exported from a different directory gets fresh ids with identical content.
ID-level dedup therefore cannot catch re-exports; the content fingerprint
can: a versioned hash over the normalized observation/action trajectory plus
terminal result, excluding paths, run ids, timestamps, feature vectors, and
every other volatile or derived field.

Two games collide iff every decision's (seat, ordinal, select header,
option identities, chosen options) sequence AND the terminal result match.
A single changed action or a different result changes the fingerprint.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


FINGERPRINT_SCHEMA_VERSION = "fingerprint_schema_v1"

SPLITS = ("train", "val", "test")


class DatasetIntegrityError(RuntimeError):
    """Duplicate ids, split leakage, or content-duplicate games."""


def _canonical(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def game_fingerprint(rows: Sequence[Mapping[str, Any]]) -> str:
    """Fingerprint one game from its dataset decision rows (any seats/splits).

    Normalized content per decision: seat, decision ordinal, select header
    type/context, the option identity digests in engine order, and the
    identity digests of the chosen options. Terminal content: the outcome
    result and winner. Nothing else enters the hash.
    """
    if not rows:
        raise ValueError("no rows for game")
    decisions = []
    for row in sorted(rows, key=lambda r: (int(r["seat"]), int(r["decision_ordinal"]))):
        options = row.get("options") or ()
        by_index = {option["index"]: option["identity_digest"] for option in options}
        header = row.get("select_header") or {}
        decisions.append(
            [
                int(row["seat"]),
                int(row["decision_ordinal"]),
                header.get("type"),
                header.get("context"),
                [option["identity_digest"] for option in options],
                sorted(
                    by_index[index]
                    for index in (row.get("behavior") or {}).get("chosen_indices") or ()
                    if index in by_index
                ),
            ]
        )
    outcome = (rows[0].get("outcome") or {})
    payload = {
        "schema": FINGERPRINT_SCHEMA_VERSION,
        "decisions": decisions,
        "result": [outcome.get("result"), outcome.get("winner")],
    }
    return hashlib.sha256(_canonical(payload)).hexdigest()


def read_split_rows(dataset_dir: str | Path, split: str) -> Iterable[dict[str, Any]]:
    path = Path(dataset_dir) / f"{split}.jsonl.gz"
    if not path.exists():
        return
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def dataset_fingerprints(dataset_dir: str | Path) -> dict[str, str]:
    """game_id -> content fingerprint over every split of a dataset."""
    by_game: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for split in SPLITS:
        for row in read_split_rows(dataset_dir, split):
            by_game[row["game_id"]].append(row)
    return {game_id: game_fingerprint(rows) for game_id, rows in by_game.items()}


def verify_dataset_integrity(dataset_dir: str | Path) -> dict[str, Any]:
    """Hard-fail on duplicate ids, split leakage, or content-duplicate games.

    * every ``decision_id`` is globally unique;
    * every ``game_id`` lives in exactly one split (game-level split policy);
    * no two distinct game_ids share a content fingerprint (a re-export of
      the same game under a new id is a duplicate, not new data).
    """
    dataset_dir = Path(dataset_dir)
    decision_ids: dict[str, str] = {}
    game_splits: dict[str, set[str]] = defaultdict(set)
    by_game: dict[str, list[dict[str, Any]]] = defaultdict(list)
    duplicate_decisions: list[str] = []

    for split in SPLITS:
        for row in read_split_rows(dataset_dir, split):
            decision_id = row["decision_id"]
            if decision_id in decision_ids:
                duplicate_decisions.append(decision_id)
            decision_ids[decision_id] = split
            game_splits[row["game_id"]].add(split)
            by_game[row["game_id"]].append(row)

    leaked = {game: sorted(splits) for game, splits in game_splits.items() if len(splits) > 1}
    fingerprints: dict[str, list[str]] = defaultdict(list)
    for game_id, rows in by_game.items():
        fingerprints[game_fingerprint(rows)].append(game_id)
    content_duplicates = {
        digest: sorted(games) for digest, games in fingerprints.items() if len(games) > 1
    }

    problems = []
    if duplicate_decisions:
        problems.append(f"{len(duplicate_decisions)} duplicate decision_ids (e.g. {duplicate_decisions[:3]})")
    if leaked:
        sample = dict(list(leaked.items())[:3])
        problems.append(f"{len(leaked)} games appear in multiple splits (e.g. {sample})")
    if content_duplicates:
        sample = dict(list(content_duplicates.items())[:3])
        problems.append(
            f"{len(content_duplicates)} content-duplicate game groups (e.g. {sample})"
        )
    if problems:
        raise DatasetIntegrityError(f"{dataset_dir}: " + "; ".join(problems))

    return {
        "dataset": str(dataset_dir),
        "fingerprint_schema_version": FINGERPRINT_SCHEMA_VERSION,
        "games": len(by_game),
        "decisions": len(decision_ids),
        "distinct_fingerprints": len(fingerprints),
        "verified": True,
    }


def assert_fingerprint_disjoint(
    candidate: Mapping[str, str],
    prior: Mapping[str, str],
    *,
    candidate_name: str = "candidate",
    prior_name: str = "prior",
) -> None:
    """Sealed-holdout requirement: no content overlap with ANY prior corpus."""
    overlap = set(candidate.values()) & set(prior.values())
    if overlap:
        raise DatasetIntegrityError(
            f"{candidate_name} shares {len(overlap)} game fingerprints with "
            f"{prior_name} — fingerprint-disjointness is required"
        )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Verify dataset id/split/content integrity.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    report = verify_dataset_integrity(args.dataset)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()


__all__ = [
    "DatasetIntegrityError",
    "FINGERPRINT_SCHEMA_VERSION",
    "assert_fingerprint_disjoint",
    "dataset_fingerprints",
    "game_fingerprint",
    "read_split_rows",
    "verify_dataset_integrity",
]
