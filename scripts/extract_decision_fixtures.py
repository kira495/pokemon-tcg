"""Extract per-decision observation fixtures from battle replays.

Reads ``replay.json`` files produced by ``run_battles.py`` and writes one
gzipped JSONL fixture per game containing every decision observation for
both seats, plus the action the live agent actually took. These fixtures
back the bit-exact parity tests and, later, the offline exporter's
online==offline gate.

Usage:
    python scripts/extract_decision_fixtures.py \
        outputs/evals/<run>/battle_0001/replay.json \
        --out tests/fixtures/decisions/<name>.jsonl.gz [--max-decisions N]
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def extract_decisions(replay: Mapping[str, Any], max_decisions: int | None = None) -> list[dict]:
    """One record per decision: an ACTIVE agent on a select-bearing obs.

    The recorded ``action`` is the agent's answer to THIS observation, which
    kaggle replays store at the NEXT step (steps[t+1][seat].action —
    verified against live trace-v2 ordinals).
    """
    records: list[dict[str, Any]] = []
    steps = replay.get("steps") or []
    for step_index, step in enumerate(steps):
        for agent_index, agent_state in enumerate(step):
            if agent_state.get("status") != "ACTIVE":
                continue
            obs = agent_state.get("observation") or {}
            select = obs.get("select")
            if not isinstance(select, Mapping):
                continue
            if not select.get("option"):
                continue
            if int(select.get("maxCount") or 0) <= 0:
                continue
            action = (
                steps[step_index + 1][agent_index].get("action")
                if step_index + 1 < len(steps)
                else None
            )
            records.append(
                {
                    "step": step_index,
                    "agent_index": agent_index,
                    "action": action,
                    "status": agent_state.get("status"),
                    "obs": {
                        "current": obs.get("current"),
                        "select": select,
                    },
                }
            )
            if max_decisions is not None and len(records) >= max_decisions:
                return records
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-decisions", type=int, default=None)
    args = parser.parse_args()

    replay = json.loads(args.replay.read_text(encoding="utf-8"))
    records = extract_decisions(replay, args.max_decisions)
    if not records:
        print("no decisions found", file=sys.stderr)
        raise SystemExit(1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as handle:
        header = {
            "source_replay": str(args.replay),
            "rewards": replay.get("rewards"),
            "statuses": replay.get("statuses"),
            "decision_count": len(records),
        }
        handle.write(json.dumps({"fixture_header": header}, sort_keys=True) + "\n")
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    print(f"wrote {len(records)} decisions to {args.out}")


if __name__ == "__main__":
    main()
