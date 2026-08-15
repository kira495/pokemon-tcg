"""Observed setup-to-terminal tempo/failure funnel summaries.

All outputs are realized-trajectory descriptions. They are deliberately not
counterfactual action values.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

TEMPO_FUNNEL_VERSION = "replay-tempo-funnel.v1"


def _seat_outcome(
    episode: pd.Series,
    seat: int,
) -> str:
    winner = episode.get("winner_seat")
    if pd.isna(winner):
        return "draw_or_unknown"
    return "win" if int(winner) == seat else "loss"


def build_tempo_funnel(
    episodes: pd.DataFrame,
    seats: pd.DataFrame,
    decisions: pd.DataFrame,
) -> dict[str, Any]:
    """Summarize observed progression by deck family and outcome."""

    decision_frame = decisions[
        ["episode_id", "seat", "turn", "select_type", "forced_decision"]
    ].copy()
    decision_frame["is_attack_prompt"] = (
        decision_frame["select_type"].astype(str) == "ATTACK"
    )
    by_seat: list[dict[str, Any]] = []
    seat_lookup = seats.set_index(["episode_id", "seat"])
    for _, episode in episodes.iterrows():
        for seat in (0, 1):
            try:
                seat_row = seat_lookup.loc[(episode["episode_id"], seat)]
            except KeyError:
                continue
            own = decision_frame[
                (decision_frame["episode_id"] == episode["episode_id"])
                & (decision_frame["seat"] == seat)
            ]
            attacks = own[own["is_attack_prompt"]]
            first_attack_turn = (
                int(attacks["turn"].dropna().min())
                if not attacks.empty and not attacks["turn"].dropna().empty
                else None
            )
            by_seat.append(
                {
                    "family": str(seat_row.get("archetype") or "Unknown"),
                    "outcome": _seat_outcome(episode, seat),
                    "finish_reason": episode.get("finish_reason"),
                    "went_first": episode.get("first_player_seat") == seat,
                    "decisions": len(own),
                    "non_forced_decisions": int(
                        (~own["forced_decision"].fillna(False)).sum()
                    ),
                    "first_attack_turn": first_attack_turn,
                    "steps": episode.get("step_count"),
                }
            )

    rows: list[dict[str, Any]] = []
    frame = pd.DataFrame(by_seat)
    if not frame.empty:
        for (family, outcome), group in frame.groupby(["family", "outcome"]):
            rows.append(
                {
                    "family": family,
                    "outcome": outcome,
                    "seat_games": len(group),
                    "first_attack_observed_rate": float(
                        group["first_attack_turn"].notna().mean()
                    ),
                    "median_first_attack_turn": (
                        float(group["first_attack_turn"].median())
                        if group["first_attack_turn"].notna().any()
                        else None
                    ),
                    "median_non_forced_decisions": float(
                        group["non_forced_decisions"].median()
                    ),
                    "median_steps": (
                        float(group["steps"].median())
                        if group["steps"].notna().any()
                        else None
                    ),
                }
            )
    return {
        "report_version": TEMPO_FUNNEL_VERSION,
        "label_kind": "realized_trajectory_association",
        "not_counterfactual_action_value": True,
        "progression": (
            "setup -> board_development -> first_attacker -> first_prize "
            "-> attacker_continuity -> terminal"
        ),
        "rows": sorted(rows, key=lambda row: (-row["seat_games"], row["family"])),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Tempo and failure funnel",
        "",
        "Observed trajectory associations only; not action values or causal effects.",
        "",
        "| family | outcome | seat-games | first-attack rate | median attack turn |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    lines.extend(
        "| {family} | {outcome} | {seat_games} | {first_attack_observed_rate:.3f} | {median_first_attack_turn} |".format(
            **row
        )
        for row in report["rows"][:100]
    )
    return "\n".join(lines) + "\n"


__all__ = ["TEMPO_FUNNEL_VERSION", "build_tempo_funnel", "render_markdown"]
