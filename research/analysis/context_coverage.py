"""Context-coverage audit over TraceV2 decision records (R5 Step 2).

Enumerates every observed ``(select_type, context_key, action-kind set)``
combination with frequencies and replay examples. This is the prerequisite
for decomposing the ``other`` catch-all routing context into named contexts:
no context is named or routed until this audit shows what actually lives in
it (``choose_prize`` and ``other`` are never routed — ADR-0013 §7).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any


MAX_EXAMPLES_PER_ROW = 3


def iter_trace_files(roots: Iterable[str | Path]) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        root = Path(root)
        if root.is_file():
            files.append(root)
        else:
            files.extend(sorted(root.rglob("*trace_v2.jsonl.gz")))
    return files


def audit_contexts(trace_files: Iterable[str | Path]) -> dict[str, Any]:
    from research.stores.trace_v2 import read_decisions

    row_counts: Counter[tuple] = Counter()
    forced_counts: Counter[tuple] = Counter()
    examples: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    context_totals: Counter[str] = Counter()
    decisions = 0

    for path in trace_files:
        for record in read_decisions(path):
            decisions += 1
            header = record.get("select_header") or {}
            select_type = header.get("type")
            context_key = record.get("context_key")
            kinds = tuple(
                sorted({str(option.get("kind")) for option in record.get("options") or ()})
            )
            key = (str(select_type), str(context_key), kinds)
            row_counts[key] += 1
            context_totals[str(context_key)] += 1
            if len(record.get("options") or ()) <= 1:
                forced_counts[key] += 1
            if len(examples[key]) < MAX_EXAMPLES_PER_ROW:
                examples[key].append(
                    {
                        "trace": str(path),
                        "game_id": record.get("game_id"),
                        "seat": record.get("seat"),
                        "turn": record.get("turn"),
                        "decision_ordinal": record.get("decision_ordinal"),
                        "raw_context": header.get("context"),
                        "option_count": len(record.get("options") or ()),
                    }
                )

    rows = [
        {
            "select_type": select_type,
            "context_key": context_key,
            "action_kinds": list(kinds),
            "decisions": count,
            "forced_decisions": forced_counts.get((select_type, context_key, kinds), 0),
            "share_of_context": (
                round(count / context_totals[context_key], 6)
                if context_totals[context_key]
                else None
            ),
            "examples": examples[(select_type, context_key, kinds)],
        }
        for (select_type, context_key, kinds), count in sorted(
            row_counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]
    return {
        "decisions": decisions,
        "context_totals": dict(sorted(context_totals.items(), key=lambda kv: -kv[1])),
        "rows": rows,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Audit (select_type, context, action kinds) coverage.")
    parser.add_argument("roots", nargs="+", type=Path, help="Run dirs or trace files to scan.")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    files = iter_trace_files(args.roots)
    if not files:
        raise SystemExit(f"no *trace_v2.jsonl.gz files under {args.roots}")
    report = audit_contexts(files)
    report["trace_files"] = len(files)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    print(
        f"{report['decisions']} decisions across {len(files)} trace files, "
        f"{len(report['rows'])} distinct (select_type, context, kinds) rows"
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path as _Path

    _root = _Path(__file__).resolve().parents[2]
    for _p in (str(_root), str(_root / "src")):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    main()


__all__ = ["audit_contexts", "iter_trace_files"]
