"""Build a bounded critical-decision review case bank from lake + shadow data.

Two-pass: rank disagreements from slim shadow metadata, then hydrate only the
selected decision IDs with observations/options.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from pokemon_tcg_ai.replays.case_bank import CASE_BANK_VERSION
from pokemon_tcg_ai.replays.lake_paths import LAKE_ROOT, REPORT_ROOT, SHADOW_ROOT
from pokemon_tcg_ai.replays.lake_read import list_dates, load_table
from pokemon_tcg_ai.replays.lake_write import atomic_write_parquet

_SLIM_COLS = [
    "decision_id",
    "episode_id",
    "seat",
    "decision_seq",
    "select_type",
    "select_context",
    "status",
    "semantic_agreement",
    "recorded_candidate_retained",
    "recorded_candidate_generated",
    "recorded_semantic_option_ids",
    "heuristic_semantic_option_ids",
]


def _json_default(value: object) -> object:
    """Parquet list columns arrive as ndarrays, which json cannot encode."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value)


def _rank_key(row: dict) -> tuple:
    turns = row.get("turns_to_terminal")
    turns_val = float(turns) if turns is not None and pd.notna(turns) else 0.0
    return (
        not bool(row.get("recorded_candidate_retained", False)),
        bool(row.get("forced_decision", False)),
        -turns_val,
        str(row["decision_id"]),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake-root", default=str(LAKE_ROOT))
    parser.add_argument("--shadow-root", default=str(SHADOW_ROOT))
    parser.add_argument("--report-root", default=str(REPORT_ROOT))
    parser.add_argument("--per-context-limit", type=int, default=100)
    args = parser.parse_args(argv)
    root = Path(args.lake_root)
    shadow_root = Path(args.shadow_root)
    dates = list_dates("episodes", root=root)
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for date in dates:
        shadow_path = shadow_root / f"shadow-date={date}" / "heuristic-shadow.parquet"
        if not shadow_path.exists():
            continue
        shadow = pd.read_parquet(shadow_path, columns=_SLIM_COLS)
        # ``semantic_agreement`` round-trips as object dtype, where ``~`` would
        # do integer bitwise negation instead of boolean negation.
        agreement = shadow["semantic_agreement"].fillna(False).astype(bool)
        candidates = shadow[(shadow["status"] == "completed") & (~agreement)]
        if candidates.empty:
            continue
        decisions = load_table(
            "decisions",
            root=root,
            dates=[date],
            columns=["decision_id", "forced_decision"],
        )
        trajectories = load_table(
            "trajectory_labels",
            root=root,
            dates=[date],
            columns=["decision_id", "turns_to_terminal", "terminal"],
        )
        merged = candidates.merge(decisions, on="decision_id", how="left")
        if not trajectories.empty:
            merged = merged.merge(trajectories, on="decision_id", how="left")
        print(f"case_bank rank {date}: disagreements={len(merged)}", flush=True)
        for row in merged.to_dict("records"):
            context = (str(row.get("select_type")), str(row.get("select_context")))
            item = dict(row)
            item["date"] = date
            grouped[context].append(item)

    selected_meta: list[dict] = []
    for context, rows in sorted(grouped.items()):
        ranked = sorted(rows, key=_rank_key)
        selected_meta.extend(ranked[: args.per_context_limit])
    print(f"case_bank selected={len(selected_meta)} contexts={len(grouped)}", flush=True)

    by_date: dict[str, list[dict]] = defaultdict(list)
    for row in selected_meta:
        by_date[str(row["date"])].append(row)

    selected: list[dict] = []
    for date, metas in sorted(by_date.items()):
        ids = {row["decision_id"] for row in metas}
        observations = load_table(
            "observations",
            root=root,
            dates=[date],
            columns=["decision_id", "observation_json"],
        )
        options = load_table("options", root=root, dates=[date])
        shadow = pd.read_parquet(
            shadow_root / f"shadow-date={date}" / "heuristic-shadow.parquet"
        )
        shadow = shadow[shadow["decision_id"].isin(ids)]
        obs_map = {
            row.decision_id: row.observation_json
            for row in observations.itertuples(index=False)
            if row.decision_id in ids
        }
        option_groups = {
            decision_id: group.to_dict("records")
            for decision_id, group in options[options["decision_id"].isin(ids)].groupby(
                "decision_id"
            )
        }
        shadow_map = shadow.set_index("decision_id").to_dict("index")
        for meta in metas:
            decision_id = meta["decision_id"]
            shadow_row = shadow_map.get(decision_id, {})
            selected.append(
                {
                    "case_id": f"case:{decision_id}",
                    "decision_id": decision_id,
                    "episode_id": meta["episode_id"],
                    "seat": int(meta["seat"]),
                    "semantic_context": (meta["select_type"], meta["select_context"]),
                    "actor_visible_observation_json": obs_map.get(decision_id),
                    "legal_options_json": json.dumps(
                        option_groups.get(decision_id, []),
                        sort_keys=True,
                        default=_json_default,
                    ),
                    "recorded_semantic_option_ids": shadow_row.get(
                        "recorded_semantic_option_ids",
                        meta.get("recorded_semantic_option_ids"),
                    ),
                    "heuristic_semantic_option_ids": shadow_row.get(
                        "heuristic_semantic_option_ids",
                        meta.get("heuristic_semantic_option_ids"),
                    ),
                    "heuristic_trace_json": shadow_row.get("heuristic_trace_json"),
                    "realized_terminal": meta.get("terminal"),
                    "selection_reason": (
                        "heuristic_semantic_disagreement"
                        if bool(meta.get("recorded_candidate_generated", False))
                        else "candidate_generation_failure"
                    ),
                    "case_bank_version": CASE_BANK_VERSION,
                }
            )
        print(f"case_bank hydrate {date}: cases={len(metas)}", flush=True)

    cases = pd.DataFrame(selected)
    path = Path(args.report_root) / "critical_case_bank.parquet"
    if cases.empty:
        cases = pd.DataFrame(
            columns=[
                "case_id",
                "decision_id",
                "episode_id",
                "seat",
                "semantic_context",
                "case_bank_version",
            ]
        )
    atomic_write_parquet(cases, path)
    summary = {
        "case_count": len(cases),
        "path": str(path),
        "contexts": len(grouped),
        "selection": "semantic heuristic disagreement, balanced by prompt context",
        "case_bank_version": CASE_BANK_VERSION,
    }
    (Path(args.report_root) / "critical_case_bank.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
