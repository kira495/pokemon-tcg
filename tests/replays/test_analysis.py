"""Ladder report aggregation over synthetic extract tables."""

from __future__ import annotations

import pandas as pd

from pokemon_tcg_ai.replays.analysis import (
    build_ladder_report,
    render_markdown,
    score_band,
)


def _episodes() -> pd.DataFrame:
    rows = []
    # 30 Dragapult (seat 0) vs Crustle (seat 1) games: Dragapult wins 20.
    for index in range(30):
        winner = 0 if index < 20 else 1
        rows.append(
            {
                "episode_id": f"e{index}",
                "date": "2026-08-13",
                "step_count": 100 + index,
                "winner_seat": winner,
                "first_player_seat": index % 2,
                "archetype_0": "Dragapult",
                "archetype_1": "Crustle Wall",
                "updated_score_0": 1150.0,
                "updated_score_1": 950.0,
                "team_name_0": "alpha",
                "team_name_1": "beta",
            }
        )
    return pd.DataFrame(rows)


def _decisions() -> pd.DataFrame:
    rows = []
    for index in range(40):
        rows.append(
            {
                "episode_id": f"e{index % 30}",
                "date": "2026-08-13",
                "step_index": 2,
                "seat": index % 2,
                "turn": 1,
                "select_type": (
                    "PlayOption" if index % 4 else "AttackOption"
                ),
                "select_context": "TurnAction",
                "option_count": 4,
                "chosen_index": 0 if index % 2 else 1,
                "chosen_count": 1,
                "chosen_in_range": True,
                "seat_is_winner": index % 2 == 0,
            }
        )
    return pd.DataFrame(rows)


def test_score_band_edges() -> None:
    assert score_band(None) == "unknown"
    assert score_band(1200.0) == "1100+"
    assert score_band(1100.0) == "1100+"
    assert score_band(1099.9) == "1000-1099"
    assert score_band(499.0) == "<500"


def test_build_ladder_report_frequencies_and_matchups() -> None:
    report = build_ladder_report(
        _episodes(), _decisions(), min_matchup_games=5
    )
    assert report["episode_count"] == 30

    frequency = {
        entry["archetype"]: entry
        for entry in report["archetype_frequency"]
    }
    assert frequency["Dragapult"]["games"] == 30
    assert frequency["Dragapult"]["win_rate"] == 20 / 30
    assert frequency["Crustle Wall"]["win_rate"] == 10 / 30

    matchup = next(
        entry
        for entry in report["matchups"]
        if entry["archetype"] == "Dragapult"
    )
    assert matchup["opponent"] == "Crustle Wall"
    assert matchup["games"] == 30
    assert matchup["win_rate"] == 20 / 30
    low, high = matchup["win_rate_ci95"]
    assert low < 20 / 30 < high

    bands = report["archetypes_by_band"]
    assert bands["1100+"][0]["archetype"] == "Dragapult"
    assert bands["900-999"][0]["archetype"] == "Crustle Wall"


def test_build_ladder_report_first_player_and_decisions() -> None:
    report = build_ladder_report(
        _episodes(), _decisions(), min_matchup_games=5
    )
    overall = report["first_player"]["overall"]
    assert overall["games"] == 30
    # Winner seat 0 on 20 games with alternating first player: seat 0 goes
    # first in even-indexed games (10 of the first 20 + none later)...
    expected_first_wins = sum(
        1
        for index in range(30)
        if (0 if index < 20 else 1) == index % 2
    )
    assert overall["wins"] == expected_first_wins

    decisions = report["decisions"]
    assert decisions["total_decisions"] == 40
    assert decisions["in_range_rate"] == 1.0
    by_type = {
        entry["select_type"]: entry
        for entry in decisions["by_select_type"]
    }
    assert by_type["PlayOption"]["count"] == 30
    assert by_type["AttackOption"]["count"] == 10


def test_render_markdown_sections() -> None:
    report = build_ladder_report(
        _episodes(), _decisions(), min_matchup_games=5
    )
    markdown = render_markdown(report)
    assert "# Ladder replay report" in markdown
    assert "## Archetype frequency and win rate" in markdown
    assert "## Matchups" in markdown
    assert "## First-player advantage" in markdown
    assert "## Recorded decisions" in markdown
    assert "Dragapult" in markdown
