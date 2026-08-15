"""Family matchups with first-player strata and policy-instance provenance."""
from __future__ import annotations

from typing import Any

import pandas as pd

from pokemon_tcg_ai.arena.stats import bradley_terry_strengths, wilson_interval

MATCHUP_ATLAS_VERSION = "replay-matchup-atlas.v1"


def policy_instance(row: pd.Series) -> str:
    """Prefer submission identity; otherwise use stable weekly team/deck proxy."""
    submission = row.get("submission_id")
    if pd.notna(submission):
        return f"submission:{submission}"
    date = pd.to_datetime(row.get("date"), errors="coerce")
    week = str(date.to_period("W")) if pd.notna(date) else "unknown-week"
    return f"proxy:{row.get('team_name')}|{row.get('exact_deck_fingerprint')}|{week}"


def _policy_instance_series(seat_rows: pd.DataFrame) -> pd.Series:
    """Vectorized form of ``policy_instance`` for full-corpus builds."""
    if "submission_id" in seat_rows.columns:
        submission = seat_rows["submission_id"]
        has_submission = submission.notna()
    else:
        submission = pd.Series(pd.NA, index=seat_rows.index)
        has_submission = pd.Series(False, index=seat_rows.index)
    date = pd.to_datetime(seat_rows["date"], errors="coerce") if "date" in seat_rows.columns else pd.Series(
        pd.NaT, index=seat_rows.index
    )
    week = date.dt.to_period("W").astype(str)
    week = week.where(date.notna(), "unknown-week")
    team = seat_rows["team_name"] if "team_name" in seat_rows.columns else pd.Series(None, index=seat_rows.index)
    fingerprint = (
        seat_rows["exact_deck_fingerprint"]
        if "exact_deck_fingerprint" in seat_rows.columns
        else pd.Series(None, index=seat_rows.index)
    )
    proxy = (
        "proxy:"
        + team.astype(str)
        + "|"
        + fingerprint.astype(str)
        + "|"
        + week.astype(str)
    )
    return pd.Series(
        "submission:" + submission.astype(str), index=seat_rows.index
    ).where(has_submission, proxy)


def build_matchup_atlas(episodes: pd.DataFrame, seats: pd.DataFrame) -> dict[str, Any]:
    seat_rows = seats.copy()
    if "date" not in seat_rows.columns and "date" in episodes.columns:
        seat_rows = seat_rows.merge(
            episodes[["episode_id", "date"]], on="episode_id", how="left"
        )
    seat_rows["policy_instance"] = _policy_instance_series(seat_rows)

    ep = episodes.dropna(subset=["winner_seat"]).copy()
    if ep.empty or seat_rows.empty:
        return {
            "report_version": MATCHUP_ATLAS_VERSION,
            "policy_instance_definition": (
                "submission_id, else team_name + exact_deck_fingerprint + date_week"
            ),
            "matchups": [],
            "bradley_terry_strengths": {},
        }

    seat_slim = seat_rows[["episode_id", "seat", "archetype"]].copy()
    seat_slim["archetype"] = seat_slim["archetype"].fillna("unknown").astype(str)
    s0 = seat_slim.loc[seat_slim["seat"] == 0, ["episode_id", "archetype"]].rename(
        columns={"archetype": "arch0"}
    )
    s1 = seat_slim.loc[seat_slim["seat"] == 1, ["episode_id", "archetype"]].rename(
        columns={"archetype": "arch1"}
    )
    ep = ep.merge(s0, on="episode_id", how="inner").merge(s1, on="episode_id", how="inner")
    if ep.empty:
        return {
            "report_version": MATCHUP_ATLAS_VERSION,
            "policy_instance_definition": (
                "submission_id, else team_name + exact_deck_fingerprint + date_week"
            ),
            "matchups": [],
            "bradley_terry_strengths": {},
        }

    first_seat = ep["first_player_seat"]
    winner = ep["winner_seat"]
    left = pd.DataFrame(
        {
            "family": ep["arch0"],
            "opponent_family": ep["arch1"],
            "went_first": first_seat.eq(0),
            "won": winner.eq(0),
        }
    )
    right = pd.DataFrame(
        {
            "family": ep["arch1"],
            "opponent_family": ep["arch0"],
            "went_first": first_seat.eq(1),
            "won": winner.eq(1),
        }
    )
    rows = pd.concat([left, right], ignore_index=True)

    # One +1 per episode on the winner's side of the sorted family pair.
    pairs: dict[tuple[str, str], list[float]] = {}
    for family, opponent, won_seat0 in zip(
        ep["arch0"].tolist(), ep["arch1"].tolist(), winner.eq(0).tolist()
    ):
        key = tuple(sorted((family, opponent)))
        score = pairs.setdefault(key, [0.0, 0.0])
        if won_seat0:
            score[0 if key[0] == family else 1] += 1.0
        else:
            score[0 if key[0] == opponent else 1] += 1.0

    table = []
    for keys, group in rows.groupby(["family", "opponent_family", "went_first"]):
        wins, games = int(group["won"].sum()), len(group)
        low, high = wilson_interval(wins, games)
        table.append(
            {
                "family": keys[0],
                "opponent_family": keys[1],
                "went_first": bool(keys[2]),
                "games": games,
                "effective_sample_size": games,
                "wins": wins,
                "win_rate": wins / games,
                "win_rate_ci95": [low, high],
            }
        )
    return {
        "report_version": MATCHUP_ATLAS_VERSION,
        "policy_instance_definition": (
            "submission_id, else team_name + exact_deck_fingerprint + date_week"
        ),
        "matchups": sorted(
            table, key=lambda x: (-x["games"], x["family"], x["opponent_family"])
        ),
        "bradley_terry_strengths": bradley_terry_strengths(
            {key: tuple(value) for key, value in pairs.items()}
        ),
    }


__all__ = ["MATCHUP_ATLAS_VERSION", "build_matchup_atlas", "policy_instance"]
