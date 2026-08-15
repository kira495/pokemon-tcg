"""Quality audit over semantic lake shards (no raw ZIP reread required).

Streams date partitions and projects columns so a full corpus fits in RAM.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from pokemon_tcg_ai.replays.lake_paths import LAKE_ROOT, REPORT_ROOT
from pokemon_tcg_ai.replays.lake_read import list_dates, load_table

_EPISODE_COLUMNS = [
    "episode_id",
    "date",
    "content_sha256",
    "missing_rewards",
    "missing_deck_0",
    "missing_deck_1",
    "missing_first_player",
    "unfinished",
    "finish_reason",
    "unknown_card_count",
    "has_search_begin_input",
]
_DECISION_COLUMNS = [
    "decision_id",
    "date",
    "selection_valid",
    "chosen_in_range",
    "forced_decision",
    "unknown_select_type",
    "unknown_select_context",
    "select_type",
    "actor_state_json",
]
_OPTION_COLUMNS = ["option_type", "card_id"]
_SEAT_COLUMNS = ["episode_id", "seat"]


def audit_lake(root: Path = LAKE_ROOT) -> dict[str, Any]:
    dates = list_dates("episodes", root=root)
    episode_count = 0
    decision_count = 0
    option_count = 0
    seat_count = 0
    date_set: set[str] = set()
    flag_sums = {
        "missing_rewards": 0,
        "missing_decks": 0,
        "missing_first_player": 0,
        "unfinished": 0,
        "step_limit_endings": 0,
        "unknown_card_episodes": 0,
        "search_begin_episodes": 0,
        "duplicate_episode_ids": 0,
        "duplicate_content_sha": 0,
    }
    seen_episode_ids: set[str] = set()
    seen_content_sha: set[str] = set()
    selection_valid = 0
    chosen_in_range = 0
    forced_decision = 0
    unknown_select_type = 0
    unknown_select_context = 0
    select_type_counts: Counter[str] = Counter()
    option_type_counts: Counter[str] = Counter()
    options_missing_card = 0
    leak_count = 0
    leak_checked = 0
    leak_budget = 5000

    for date in dates:
        episodes = load_table(
            "episodes", root=root, dates=[date], columns=_EPISODE_COLUMNS
        )
        seats = load_table("seats", root=root, dates=[date], columns=_SEAT_COLUMNS)
        decisions = load_table(
            "decisions", root=root, dates=[date], columns=_DECISION_COLUMNS
        )
        options = load_table(
            "options", root=root, dates=[date], columns=_OPTION_COLUMNS
        )
        episode_count += len(episodes)
        decision_count += len(decisions)
        option_count += len(options)
        seat_count += len(seats)
        if not episodes.empty:
            date_set.update(episodes["date"].astype(str).unique().tolist())
            flag_sums["missing_rewards"] += int(
                episodes["missing_rewards"].fillna(False).sum()
            )
            flag_sums["missing_decks"] += int(
                (
                    episodes["missing_deck_0"].fillna(False)
                    | episodes["missing_deck_1"].fillna(False)
                ).sum()
            )
            flag_sums["missing_first_player"] += int(
                episodes["missing_first_player"].fillna(False).sum()
            )
            flag_sums["unfinished"] += int(episodes["unfinished"].fillna(False).sum())
            flag_sums["step_limit_endings"] += int(
                (episodes["finish_reason"] == "episode_step_limit").sum()
            )
            flag_sums["unknown_card_episodes"] += int(
                (episodes["unknown_card_count"] > 0).sum()
            )
            flag_sums["search_begin_episodes"] += int(
                episodes["has_search_begin_input"].fillna(False).sum()
            )
            for episode_id in episodes["episode_id"].astype(str):
                if episode_id in seen_episode_ids:
                    flag_sums["duplicate_episode_ids"] += 1
                else:
                    seen_episode_ids.add(episode_id)
            for digest in episodes["content_sha256"].dropna().astype(str):
                if digest in seen_content_sha:
                    flag_sums["duplicate_content_sha"] += 1
                else:
                    seen_content_sha.add(digest)
        if not decisions.empty:
            selection_valid += int(decisions["selection_valid"].fillna(False).sum())
            chosen_in_range += int(decisions["chosen_in_range"].fillna(False).sum())
            forced_decision += int(decisions["forced_decision"].fillna(False).sum())
            unknown_select_type += int(
                decisions["unknown_select_type"].fillna(False).sum()
            )
            unknown_select_context += int(
                decisions["unknown_select_context"].fillna(False).sum()
            )
            select_type_counts.update(
                decisions["select_type"].astype(str).value_counts().to_dict()
            )
            if leak_checked < leak_budget:
                for raw in decisions["actor_state_json"].head(
                    leak_budget - leak_checked
                ):
                    leak_checked += 1
                    try:
                        state = json.loads(raw)
                    except Exception:
                        continue
                    opponent = state.get("opponent") or {}
                    if opponent.get("hand_card_ids") not in (None, []):
                        leak_count += 1
        if not options.empty:
            option_type_counts.update(
                options["option_type"].astype(str).value_counts().head(30).to_dict()
            )
            options_missing_card += int(options["card_id"].isna().sum())

    quarantine_path = root / "manifests" / "quarantine.jsonl"
    quarantine = []
    if quarantine_path.exists():
        for line in quarantine_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                quarantine.append(json.loads(line))

    report: dict[str, Any] = {
        "audit_version": "replay-lake-quality-audit.v1",
        "lake_root": str(root),
        "episode_count": episode_count,
        "decision_count": decision_count,
        "option_count": option_count,
        "seat_count": seat_count,
        "quarantine_count": len(quarantine),
        "dates": sorted(date_set),
        **flag_sums,
        "perspective_leak_sample": {
            "checked_decisions": leak_checked,
            "opponent_hand_id_leaks": leak_count,
        },
        "quarantine_reasons": dict(Counter(row.get("reason") for row in quarantine)),
    }
    if decision_count:
        report["selection_valid_rate"] = selection_valid / decision_count
        report["chosen_in_range_rate"] = chosen_in_range / decision_count
        report["forced_decision_rate"] = forced_decision / decision_count
        report["unknown_select_type_rate"] = unknown_select_type / decision_count
        report["unknown_select_context_rate"] = unknown_select_context / decision_count
        report["select_type_counts"] = dict(select_type_counts)
    if option_count:
        report["option_type_counts"] = dict(option_type_counts.most_common(30))
        report["options_missing_card_id_rate"] = options_missing_card / option_count
    return report


def write_audit(
    root: Path = LAKE_ROOT,
    out_dir: Path = REPORT_ROOT / "quality_audit",
) -> dict[str, Any]:
    report = audit_lake(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "quality_audit.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Replay lake quality audit",
        "",
        f"- Episodes: **{report.get('episode_count', 0)}**",
        f"- Decisions: **{report.get('decision_count', 0)}**",
        f"- Options: **{report.get('option_count', 0)}**",
        f"- Quarantine: **{report.get('quarantine_count', 0)}**",
        f"- Selection valid rate: {report.get('selection_valid_rate')}",
        f"- Chosen in-range rate: {report.get('chosen_in_range_rate')}",
        f"- Search-begin episodes: {report.get('search_begin_episodes')}",
        f"- Perspective leaks (sample): {report.get('perspective_leak_sample')}",
    ]
    (out_dir / "quality_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


__all__ = ["audit_lake", "write_audit"]
