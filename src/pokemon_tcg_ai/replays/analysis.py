"""Ladder analysis over ingested episode/decision extracts.

Score-band framing follows ``notebook_splits/myso1987-...`` (bands over
the per-seat ladder rating).  Win-rate intervals reuse the arena's Wilson
implementation so ladder and local tournament tables read identically.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pokemon_tcg_ai.arena.stats import wilson_interval

LADDER_REPORT_VERSION = "replay-ladder-report.v1"

SCORE_BANDS = (
    (1100.0, "1100+"),
    (1000.0, "1000-1099"),
    (900.0, "900-999"),
    (800.0, "800-899"),
    (700.0, "700-799"),
    (600.0, "600-699"),
    (500.0, "500-599"),
    (float("-inf"), "<500"),
)


def score_band(score: float | None) -> str:
    if score is None:
        return "unknown"
    for threshold, label in SCORE_BANDS:
        if score >= threshold:
            return label
    return "unknown"


def _rate_entry(wins: int, games: int) -> dict[str, Any]:
    low, high = wilson_interval(wins, games) if games else (0.0, 1.0)
    return {
        "games": games,
        "wins": wins,
        "win_rate": wins / games if games else None,
        "win_rate_ci95": [low, high] if games else None,
    }


def build_ladder_report(
    episodes: Any,
    decisions: Any | None = None,
    *,
    top_archetypes: int = 12,
    min_matchup_games: int = 10,
) -> dict[str, Any]:
    """Aggregate ladder statistics from the episodes (+decisions) tables."""

    import pandas as pd

    seat_frames = []
    for seat in (0, 1):
        opponent = 1 - seat
        frame = pd.DataFrame(
            {
                "episode_id": episodes["episode_id"],
                "date": episodes["date"],
                "seat": seat,
                "archetype": episodes.get(
                    f"archetype_{seat}", pd.Series(dtype=object)
                ),
                "opponent_archetype": episodes.get(
                    f"archetype_{opponent}", pd.Series(dtype=object)
                ),
                "score": episodes.get(f"updated_score_{seat}"),
                "team_name": episodes.get(f"team_name_{seat}"),
                "won": episodes["winner_seat"] == seat,
                "draw": episodes["winner_seat"].isna(),
                "went_first": episodes["first_player_seat"] == seat,
                "step_count": episodes["step_count"],
            }
        )
        seat_frames.append(frame)
    seats = pd.concat(seat_frames, ignore_index=True)
    seats["band"] = seats["score"].map(score_band)

    # Archetype frequency: overall and by score band.
    frequency = (
        seats.groupby("archetype", dropna=False)
        .agg(games=("episode_id", "count"), wins=("won", "sum"))
        .reset_index()
        .sort_values("games", ascending=False)
    )
    archetype_frequency = [
        {
            "archetype": row["archetype"],
            **_rate_entry(int(row["wins"]), int(row["games"])),
            "share": float(row["games"]) / len(seats) if len(seats) else None,
        }
        for _, row in frequency.iterrows()
    ]
    band_counts = (
        seats.groupby(["band", "archetype"])
        .size()
        .reset_index(name="games")
    )
    by_band: dict[str, list[dict[str, Any]]] = {}
    for band, group in band_counts.groupby("band"):
        total = int(group["games"].sum())
        ranked = group.sort_values("games", ascending=False).head(10)
        by_band[str(band)] = [
            {
                "archetype": row["archetype"],
                "games": int(row["games"]),
                "share": int(row["games"]) / total if total else None,
            }
            for _, row in ranked.iterrows()
        ]

    # Matchup matrix among the most common archetypes.
    leaders = [
        entry["archetype"]
        for entry in archetype_frequency[:top_archetypes]
    ]
    decisive = seats[
        seats["archetype"].isin(leaders)
        & seats["opponent_archetype"].isin(leaders)
        & ~seats["draw"]
    ]
    matchup_groups = (
        decisive.groupby(["archetype", "opponent_archetype"])
        .agg(games=("episode_id", "count"), wins=("won", "sum"))
        .reset_index()
    )
    matchups = [
        {
            "archetype": row["archetype"],
            "opponent": row["opponent_archetype"],
            **_rate_entry(int(row["wins"]), int(row["games"])),
        }
        for _, row in matchup_groups.iterrows()
        if int(row["games"]) >= min_matchup_games
        and row["archetype"] != row["opponent_archetype"]
    ]

    # First-player advantage, overall and per band.
    decisive_all = seats[~seats["draw"]]
    first = decisive_all[decisive_all["went_first"]]
    first_player = {
        "overall": _rate_entry(int(first["won"].sum()), len(first)),
        "by_band": {
            str(band): _rate_entry(int(group["won"].sum()), len(group))
            for band, group in first.groupby("band")
            if len(group) >= min_matchup_games
        },
    }

    game_length = {
        "step_count_p50": float(episodes["step_count"].median()),
        "step_count_p95": float(episodes["step_count"].quantile(0.95)),
        "by_top_archetype": {
            archetype: float(group["step_count"].median())
            for archetype, group in seats[
                seats["archetype"].isin(leaders)
            ].groupby("archetype")
        },
    }

    decision_stats: dict[str, Any] | None = None
    if decisions is not None and len(decisions):
        by_type = (
            decisions.groupby("select_type")
            .agg(
                count=("episode_id", "count"),
                mean_options=("option_count", "mean"),
                first_option_rate=(
                    "chosen_index",
                    lambda values: float((values == 0).mean()),
                ),
            )
            .reset_index()
            .sort_values("count", ascending=False)
        )
        decision_stats = {
            "total_decisions": int(len(decisions)),
            "in_range_rate": float(decisions["chosen_in_range"].mean()),
            "by_select_type": [
                {
                    "select_type": row["select_type"],
                    "count": int(row["count"]),
                    "mean_options": float(row["mean_options"]),
                    "first_option_rate": float(row["first_option_rate"]),
                }
                for _, row in by_type.iterrows()
            ],
        }

    return {
        "report_version": LADDER_REPORT_VERSION,
        "episode_count": int(len(episodes)),
        "date_range": [
            str(episodes["date"].min()),
            str(episodes["date"].max()),
        ],
        "archetype_frequency": archetype_frequency,
        "archetypes_by_band": by_band,
        "matchups": sorted(
            matchups, key=lambda item: -item["games"]
        ),
        "first_player": first_player,
        "game_length": game_length,
        "decisions": decision_stats,
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    def rate(value: float | None) -> str:
        return "—" if value is None else f"{value:.3f}"

    def ci(value: Any) -> str:
        return (
            "—"
            if not value
            else f"[{value[0]:.3f}, {value[1]:.3f}]"
        )

    lines = [
        "# Ladder replay report",
        "",
        f"{report['episode_count']} episodes, "
        f"{report['date_range'][0]} → {report['date_range'][1]}.",
        "",
        "## Archetype frequency and win rate",
        "",
        "| archetype | games | share | win rate | 95% CI |",
        "| --- | --- | --- | --- | --- |",
    ]
    for entry in report["archetype_frequency"][:15]:
        lines.append(
            f"| {entry['archetype']} | {entry['games']} "
            f"| {rate(entry['share'])} | {rate(entry['win_rate'])} "
            f"| {ci(entry['win_rate_ci95'])} |"
        )
    lines += [
        "",
        "## Matchups (top archetypes, decisive games)",
        "",
        "| archetype | vs | n | win rate | 95% CI |",
        "| --- | --- | --- | --- | --- |",
    ]
    for entry in report["matchups"][:40]:
        lines.append(
            f"| {entry['archetype']} | {entry['opponent']} "
            f"| {entry['games']} | {rate(entry['win_rate'])} "
            f"| {ci(entry['win_rate_ci95'])} |"
        )
    overall = report["first_player"]["overall"]
    lines += [
        "",
        "## First-player advantage",
        "",
        f"Overall: {rate(overall['win_rate'])} "
        f"{ci(overall['win_rate_ci95'])} over {overall['games']} "
        "decisive seat-games.",
        "",
    ]
    for band, entry in sorted(
        report["first_player"]["by_band"].items()
    ):
        lines.append(
            f"- {band}: {rate(entry['win_rate'])} "
            f"{ci(entry['win_rate_ci95'])} (n={entry['games']})"
        )
    game_length = report["game_length"]
    lines += [
        "",
        f"Game length steps p50/p95: {game_length['step_count_p50']:.0f}"
        f"/{game_length['step_count_p95']:.0f}.",
    ]
    if report.get("decisions"):
        decisions = report["decisions"]
        lines += [
            "",
            "## Recorded decisions",
            "",
            f"{decisions['total_decisions']} decisions, "
            f"in-range rate {rate(decisions['in_range_rate'])}.",
            "",
            "| select type | count | mean options | first-option rate |",
            "| --- | --- | --- | --- |",
        ]
        for entry in decisions["by_select_type"][:12]:
            lines.append(
                f"| {entry['select_type']} | {entry['count']} "
                f"| {entry['mean_options']:.2f} "
                f"| {entry['first_option_rate']:.3f} |"
            )
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "LADDER_REPORT_VERSION",
    "build_ladder_report",
    "render_markdown",
    "score_band",
]
