"""LIVE exposure evaluation from hybrid TraceV2 records (Step 6.6).

The authoritative exposure measurement (ADR-0013 §7): what the deployed
hybrid actually routed in real dev-tier games, read from the
``policy_handled_by`` annotations the runtime stamped on every decision.
Same floors as the advisory preflight (frozen exposure_gate_v1).
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

if __name__ == "__main__":  # direct-script bootstrap must precede package imports
    import sys as _sys

    _root = Path(__file__).resolve().parents[2]
    for _p in (str(_root), str(_root / "src")):
        if _p not in _sys.path:
            _sys.path.insert(0, _p)

from research.records.frozen_config import load_frozen_config


def live_exposure(
    runs: dict[str, dict[str, Any]],
    gate: dict[str, Any],
    *,
    root: Path,
) -> dict[str, Any]:
    """``runs``: {run_dir: {stratum, hybrid_seat}} — reads the hybrid seat's
    trace files and aggregates routed shares against the frozen floors."""
    nonforced_total = 0
    nonforced_routed = 0
    games: dict[str, bool] = {}
    stratum_totals: dict[str, int] = defaultdict(int)
    stratum_routed: dict[str, int] = defaultdict(int)
    routed_by_context: dict[str, int] = defaultdict(int)
    fallback_by_context: dict[str, int] = defaultdict(int)

    for run_dir, spec in runs.items():
        seat = int(spec["hybrid_seat"])
        stratum = spec["stratum"]
        for trace in sorted((root / run_dir).rglob(f"p{seat}_trace_v2.jsonl.gz")):
            game_key = f"{run_dir}:{trace.parent.name}"
            games.setdefault(game_key, False)
            with gzip.open(trace, "rt", encoding="utf-8") as handle:
                for line in handle:
                    record = json.loads(line)
                    if record.get("record") != "decision":
                        continue
                    if len(record.get("options") or ()) <= 1:
                        continue  # forced decisions excluded
                    handled = record.get("policy_handled_by")
                    context = record.get("context_key")
                    nonforced_total += 1
                    stratum_totals[stratum] += 1
                    if handled == "primary":
                        nonforced_routed += 1
                        stratum_routed[stratum] += 1
                        routed_by_context[context] += 1
                        games[game_key] = True
                    else:
                        fallback_by_context[context] += 1

    if not nonforced_total:
        raise ValueError("no non-forced hybrid decisions found in the given runs")

    decision_share = nonforced_routed / nonforced_total
    game_share = sum(1 for v in games.values() if v) / len(games)
    stratum_shares = {
        stratum: stratum_routed[stratum] / total if total else None
        for stratum, total in sorted(stratum_totals.items())
    }
    strategic = set(gate["strategic_contexts"])
    strategic_share = (
        sum(v for c, v in routed_by_context.items() if c in strategic) / nonforced_routed
        if nonforced_routed
        else 0.0
    )
    checks = {
        "min_learned_share_of_nonforced_decisions": decision_share
        >= gate["min_learned_share_of_nonforced_decisions"],
        "min_learned_share_of_games": game_share >= gate["min_learned_share_of_games"],
        "min_decision_exposure_per_primary_stratum": all(
            share is not None
            and share >= gate["min_decision_exposure_per_primary_stratum"]
            for share in stratum_shares.values()
        ),
        "strategic_context_routed": bool(strategic & set(routed_by_context)),
        "min_strategic_share_of_learned_decisions": strategic_share
        >= gate["min_strategic_share_of_learned_decisions"],
        "never_routed_respected": not (
            set(gate["never_routed"]) & set(routed_by_context)
        ),
    }
    return {
        "measurement": "live TraceV2 policy_handled_by (authoritative)",
        "games": len(games),
        "nonforced_decisions": nonforced_total,
        "decision_share": round(decision_share, 4),
        "game_share": round(game_share, 4),
        "per_primary_stratum_share": {
            k: round(v, 4) if v is not None else None for k, v in stratum_shares.items()
        },
        "strategic_share_of_routed": round(strategic_share, 4),
        "routed_by_context": dict(sorted(routed_by_context.items())),
        "fallback_by_context": dict(sorted(fallback_by_context.items())),
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Authoritative live exposure evaluation.")
    parser.add_argument("--runs", type=Path, required=True, help="JSON {run_dir: {stratum, hybrid_seat}}.")
    parser.add_argument("--gate", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    gate = load_frozen_config(args.gate or root / "research/configs/promotion/exposure_gate_v1.json")
    runs = json.loads(args.runs.read_text(encoding="utf-8"))
    report = live_exposure(runs, gate, root=root)
    report["gate_content_hash"] = gate["content_hash"]
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"LIVE EXPOSURE: {'PASSED' if report['passed'] else 'FAILED'}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()


__all__ = ["live_exposure"]
