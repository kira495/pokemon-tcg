"""Development-trace exposure preflight (ADR-0013 §7, exposure_gate_v1).

Estimates, from development data, the exposure a candidate WOULD get if the
given contexts routed to the learned head, and blocks sealed-holdout
generation on a clear miss of any frozen floor. Advisory: the live dev-tier
evaluation (TraceV2 ``policy_handled_by``) remains authoritative — but no
holdout is ever spent on a candidate that already misses on paper.

Exposure is measured over teacher-behavior decisions in the development
dataset: routed share of non-forced decisions, share of games containing at
least one routed decision, per-primary-stratum routed share, and the
strategic-context composition rule.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

if __name__ == "__main__":  # direct-script bootstrap must precede package imports
    import sys as _sys

    _root = Path(__file__).resolve().parents[2]
    for _p in (str(_root), str(_root / "src")):
        if _p not in _sys.path:
            _sys.path.insert(0, _p)

from research.analysis.eligibility import row_stratum
from research.datasets.fingerprint import read_split_rows
from research.records.frozen_config import load_frozen_config
from research.records.primary_opponents import (
    load_primary_opponent_set,
    primary_stratum_keys,
)


def exposure_preflight(
    rows: Iterable[Mapping[str, Any]],
    routed_contexts: set[str],
    gate: Mapping[str, Any],
    primary_strata: list[str],
) -> dict[str, Any]:
    never = set(gate["never_routed"])
    illegal = routed_contexts & never
    if illegal:
        raise ValueError(f"contexts {sorted(illegal)} are never routed (frozen gate)")

    nonforced_total = 0
    nonforced_routed = 0
    games: dict[str, bool] = {}
    stratum_totals: dict[str, int] = defaultdict(int)
    stratum_routed: dict[str, int] = defaultdict(int)
    routed_by_context: dict[str, int] = defaultdict(int)

    for row in rows:
        if len(row.get("options") or ()) <= 1:
            continue  # forced decisions excluded from all counts
        context = row["context_key"]
        routed = context in routed_contexts
        nonforced_total += 1
        games.setdefault(row["game_id"], False)
        stratum = row_stratum(row)
        if stratum in primary_strata:
            stratum_totals[stratum] += 1
        if routed:
            nonforced_routed += 1
            games[row["game_id"]] = True
            routed_by_context[context] += 1
            if stratum in primary_strata:
                stratum_routed[stratum] += 1

    if not nonforced_total or not games:
        raise ValueError("no non-forced development decisions to measure exposure on")

    decision_share = nonforced_routed / nonforced_total
    game_share = sum(1 for touched in games.values() if touched) / len(games)
    stratum_shares = {
        stratum: (stratum_routed[stratum] / stratum_totals[stratum])
        if stratum_totals[stratum]
        else None
        for stratum in primary_strata
    }
    strategic = set(gate["strategic_contexts"])
    strategic_share = (
        sum(count for context, count in routed_by_context.items() if context in strategic)
        / nonforced_routed
        if nonforced_routed
        else 0.0
    )

    checks = {
        "min_learned_share_of_nonforced_decisions": decision_share
        >= gate["min_learned_share_of_nonforced_decisions"],
        "min_learned_share_of_games": game_share >= gate["min_learned_share_of_games"],
        "min_decision_exposure_per_primary_stratum": all(
            share is not None and share >= gate["min_decision_exposure_per_primary_stratum"]
            for share in stratum_shares.values()
        ),
        "strategic_context_routed": bool(strategic & routed_contexts),
        "min_strategic_share_of_learned_decisions": strategic_share
        >= gate["min_strategic_share_of_learned_decisions"],
    }
    return {
        "routed_contexts": sorted(routed_contexts),
        "nonforced_decisions": nonforced_total,
        "decision_share": round(decision_share, 4),
        "game_share": round(game_share, 4),
        "per_primary_stratum_share": {
            k: (round(v, 4) if v is not None else None) for k, v in stratum_shares.items()
        },
        "strategic_share_of_routed": round(strategic_share, 4),
        "routed_by_context": dict(sorted(routed_by_context.items())),
        "checks": checks,
        "holdout_generation_blocked": not all(checks.values()),
        "_note": (
            "advisory preflight over development data; the live dev-tier "
            "TraceV2 exposure evaluation remains authoritative"
        ),
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Exposure preflight before holdout spending.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--behavior", nargs="+", required=True)
    parser.add_argument("--routed-contexts", nargs="+", required=True)
    parser.add_argument(
        "--gate",
        type=Path,
        default=None,
        help="Frozen exposure gate config (default research/configs/promotion/exposure_gate_v1.json).",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    gate = load_frozen_config(
        args.gate or root / "research/configs/promotion/exposure_gate_v1.json"
    )
    primary = primary_stratum_keys(load_primary_opponent_set())
    behaviors = set(args.behavior)
    rows = (
        row
        for row in read_split_rows(args.dataset, args.split)
        if row["behavior"]["policy"] in behaviors
    )
    report = exposure_preflight(rows, set(args.routed_contexts), gate, primary)
    report["gate_content_hash"] = gate["content_hash"]
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    print(text)
    if report["holdout_generation_blocked"]:
        raise SystemExit("EXPOSURE PREFLIGHT: BLOCKED — do not generate a sealed holdout")


if __name__ == "__main__":
    main()


__all__ = ["exposure_preflight"]
