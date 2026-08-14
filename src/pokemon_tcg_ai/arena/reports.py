"""Tournament report over validated arena result rows.

Only legally completed games enter win-rate statistics; every other row is
surfaced in the health section instead of silently widening denominators.
Match points follow the legacy round-robin convention (3/1/0).
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .results import select_job_results
from .schedule import ArenaManifest
from .stats import bradley_terry_strengths, wilson_interval

ARENA_REPORT_VERSION = "arena-tournament-report.v1"

_MATCH_POINTS = {"win": 3, "draw": 1, "loss": 0}


def _percentile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = max(0, math.ceil(probability * len(ordered)) - 1)
    return ordered[index]


def _outcome_for(row: Mapping[str, Any], *, as_a: bool) -> str:
    outcome = row["outcome_a"]
    if outcome == "draw" or as_a:
        return outcome
    return "win" if outcome == "loss" else "loss"


def _rate_block(wins: int, draws: int, games: int) -> dict[str, Any]:
    low, high = wilson_interval(wins, games) if games else (0.0, 1.0)
    return {
        "games": games,
        "wins": wins,
        "draws": draws,
        "losses": games - wins - draws,
        "win_rate": wins / games if games else None,
        "score_rate": (wins + 0.5 * draws) / games if games else None,
        "win_rate_ci95": [low, high] if games else None,
    }


def build_report(
    manifest: ArenaManifest,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    selected = select_job_results(rows)
    job_by_id = manifest.job_by_id()

    legal: list[tuple[Any, Mapping[str, Any]]] = []
    issue_counts: Counter[str] = Counter()
    illegal_count = 0
    unplayed_count = 0
    for job_id, row in selected.items():
        job = job_by_id[job_id]
        if row.get("legal_completion"):
            legal.append((job, row))
            continue
        issue_counts.update(row.get("completion_issues", ()))
        if row.get("statuses"):
            illegal_count += 1
        else:
            unplayed_count += 1

    # --- matchup matrix -------------------------------------------------
    matchup_rows: dict[tuple[str, str, str], list[Mapping[str, Any]]] = (
        defaultdict(list)
    )
    for job, row in legal:
        matchup_rows[
            (job.policy_a_key, job.policy_b_key, job.condition)
        ].append(row)
    matchups: list[dict[str, Any]] = []
    for (policy_a, policy_b, condition), games in sorted(
        matchup_rows.items()
    ):
        wins_a = sum(
            1 for row in games if row["outcome_a"] == "win"
        )
        draws = sum(1 for row in games if row["outcome_a"] == "draw")
        steps = [int(row["step_count"]) for row in games]
        matchups.append(
            {
                "policy_a": policy_a,
                "policy_b": policy_b,
                "condition": condition,
                **_rate_block(wins_a, draws, len(games)),
                "step_count_p50": _percentile(steps, 0.50),
                "step_count_p95": _percentile(steps, 0.95),
            }
        )

    # --- standings ------------------------------------------------------
    per_policy: dict[str, dict[str, Any]] = {
        policy.policy_key: {
            "games": 0,
            "wins": 0,
            "draws": 0,
            "match_points": 0,
            "seat_games": [0, 0],
            "seat_wins": [0, 0],
        }
        for policy in manifest.policies
    }
    pair_scores: dict[tuple[str, str], tuple[float, float]] = {}
    for job, row in legal:
        for policy_key, as_a in (
            (job.policy_a_key, True),
            (job.policy_b_key, False),
        ):
            seat = job.policy_a_seat if as_a else job.policy_b_seat
            outcome = _outcome_for(row, as_a=as_a)
            entry = per_policy[policy_key]
            entry["games"] += 1
            entry["wins"] += outcome == "win"
            entry["draws"] += outcome == "draw"
            entry["match_points"] += _MATCH_POINTS[outcome]
            entry["seat_games"][seat] += 1
            entry["seat_wins"][seat] += outcome == "win"
            if job.policy_a_key == job.policy_b_key:
                break  # mirror games credit the shared entry once
        if job.policy_a_key != job.policy_b_key:
            key = (job.policy_a_key, job.policy_b_key)
            score_a = (
                1.0
                if row["outcome_a"] == "win"
                else 0.5 if row["outcome_a"] == "draw" else 0.0
            )
            old_a, old_b = pair_scores.get(key, (0.0, 0.0))
            pair_scores[key] = (old_a + score_a, old_b + 1.0 - score_a)

    strengths = bradley_terry_strengths(pair_scores)
    standings: list[dict[str, Any]] = []
    for policy_key, entry in per_policy.items():
        block = _rate_block(
            entry["wins"], entry["draws"], entry["games"]
        )
        seat_rates = [
            entry["seat_wins"][seat] / entry["seat_games"][seat]
            if entry["seat_games"][seat]
            else None
            for seat in (0, 1)
        ]
        standings.append(
            {
                "policy": policy_key,
                **block,
                "match_points": entry["match_points"],
                "bradley_terry_strength": strengths.get(policy_key),
                "seat0_win_rate": seat_rates[0],
                "seat1_win_rate": seat_rates[1],
                "seat_win_gap": (
                    seat_rates[0] - seat_rates[1]
                    if None not in seat_rates
                    else None
                ),
            }
        )
    standings.sort(
        key=lambda item: (
            -(item["score_rate"] or 0.0),
            -item["match_points"],
            item["policy"],
        )
    )

    # --- seat advantage -------------------------------------------------
    def _seat_block(
        games: Sequence[tuple[Any, Mapping[str, Any]]],
    ) -> dict[str, Any]:
        total = 0
        seat0_wins = 0
        draws = 0
        for job, row in games:
            outcome_seat0 = _outcome_for(
                row, as_a=job.policy_a_seat == 0
            )
            total += 1
            seat0_wins += outcome_seat0 == "win"
            draws += outcome_seat0 == "draw"
        return _rate_block(seat0_wins, draws, total)

    mirrors = [
        (job, row)
        for job, row in legal
        if job.policy_a_key == job.policy_b_key
    ]
    seat_advantage = {
        "all_games_seat0": _seat_block(legal),
        "mirror_games_seat0": _seat_block(mirrors),
    }

    # --- telemetry aggregates -------------------------------------------
    telemetry: dict[str, dict[str, Any]] = {}
    for job, row in legal:
        for role, policy_key in (
            ("telemetry_a", job.policy_a_key),
            ("telemetry_b", job.policy_b_key),
        ):
            payload = row.get(role)
            if not payload:
                continue
            entry = telemetry.setdefault(
                policy_key,
                {
                    "decisions": 0,
                    "invalid_selections": 0,
                    "callback_errors": 0,
                    "fallback_count": 0,
                    "fallback_reasons": Counter(),
                    "attack_selections": 0,
                    "latency_total_seconds": 0.0,
                    "latency_count": 0,
                    "latency_p95_max": 0.0,
                },
            )
            entry["decisions"] += payload["decisions"]
            entry["invalid_selections"] += payload["invalid_selections"]
            entry["callback_errors"] += len(payload["callback_errors"])
            entry["fallback_count"] += payload["fallback_count"]
            entry["fallback_reasons"].update(
                payload["fallback_diagnostics"]["reason_counts"]
            )
            entry["attack_selections"] += payload[
                "attack_selection_count"
            ]
            latency = payload["decision_latency"]
            entry["latency_total_seconds"] += latency["total_seconds"]
            entry["latency_count"] += latency["count"]
            if latency["p95_seconds"] is not None:
                entry["latency_p95_max"] = max(
                    entry["latency_p95_max"], latency["p95_seconds"]
                )
    telemetry_out = {
        policy_key: {
            "decisions": entry["decisions"],
            "invalid_selections": entry["invalid_selections"],
            "callback_errors": entry["callback_errors"],
            "fallback_count": entry["fallback_count"],
            "fallback_rate": (
                entry["fallback_count"] / entry["decisions"]
                if entry["decisions"]
                else None
            ),
            "fallback_reasons": dict(
                entry["fallback_reasons"].most_common(8)
            ),
            "attack_selection_share": (
                entry["attack_selections"] / entry["decisions"]
                if entry["decisions"]
                else None
            ),
            "mean_decision_seconds": (
                entry["latency_total_seconds"] / entry["latency_count"]
                if entry["latency_count"]
                else None
            ),
            "p95_decision_seconds_upper_bound": (
                entry["latency_p95_max"] or None
            ),
        }
        for policy_key, entry in sorted(telemetry.items())
    }

    step_counts = [int(row["step_count"]) for _job, row in legal]
    elapsed = [
        float(row["elapsed_seconds"])
        for row in selected.values()
        if row.get("elapsed_seconds") is not None
    ]
    return {
        "report_version": ARENA_REPORT_VERSION,
        "tournament_id": manifest.tournament_id,
        "manifest_fingerprint": manifest.fingerprint,
        "health": {
            "scheduled_jobs": len(manifest.jobs),
            "recorded_jobs": len(selected),
            "legal_completions": len(legal),
            "illegal_completions": illegal_count,
            "unplayed_failures": unplayed_count,
            "completion_issue_counts": dict(sorted(issue_counts.items())),
            "legal_completion_rate": (
                len(legal) / len(selected) if selected else None
            ),
        },
        "standings": standings,
        "matchups": matchups,
        "seat_advantage": seat_advantage,
        "game_length": {
            "step_count_p50": _percentile(step_counts, 0.50),
            "step_count_p95": _percentile(step_counts, 0.95),
            "step_count_max": max(step_counts) if step_counts else None,
        },
        "telemetry": telemetry_out,
        "wall_time": {
            "match_seconds_total": sum(elapsed),
            "match_seconds_mean": (
                statistics.fmean(elapsed) if elapsed else None
            ),
            "match_seconds_p95": _percentile(elapsed, 0.95),
        },
    }


def _format_rate(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def _format_ci(ci: Sequence[float] | None) -> str:
    if not ci:
        return "—"
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def render_markdown(report: Mapping[str, Any]) -> str:
    lines: list[str] = []
    health = report["health"]
    lines.append(f"# Arena tournament report: {report['tournament_id']}")
    lines.append("")
    lines.append(f"Manifest `{report['manifest_fingerprint'][:12]}…` — ")
    lines.append(
        f"{health['legal_completions']}/{health['recorded_jobs']} legal "
        f"completions of {health['scheduled_jobs']} scheduled "
        f"({_format_rate(health['legal_completion_rate'])})."
    )
    if health["completion_issue_counts"]:
        lines.append("")
        lines.append("| completion issue | count |")
        lines.append("| --- | --- |")
        for issue, count in health["completion_issue_counts"].items():
            lines.append(f"| {issue} | {count} |")

    lines.append("")
    lines.append("## Standings (legal games only)")
    lines.append("")
    lines.append(
        "| policy | games | W-D-L | score rate | win rate 95% CI | "
        "pts | BT strength | seat0 WR | seat1 WR |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for entry in report["standings"]:
        strength = entry["bradley_terry_strength"]
        lines.append(
            f"| {entry['policy']} | {entry['games']} "
            f"| {entry['wins']}-{entry['draws']}-{entry['losses']} "
            f"| {_format_rate(entry['score_rate'])} "
            f"| {_format_ci(entry['win_rate_ci95'])} "
            f"| {entry['match_points']} "
            f"| {'—' if strength is None else f'{strength:.3f}'} "
            f"| {_format_rate(entry['seat0_win_rate'])} "
            f"| {_format_rate(entry['seat1_win_rate'])} |"
        )

    lines.append("")
    lines.append("## Matchups")
    lines.append("")
    lines.append(
        "| A | B | condition | n | A wins | draws | A score rate | "
        "A win rate 95% CI | steps p50 | steps p95 |"
    )
    lines.append(
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    for entry in report["matchups"]:
        lines.append(
            f"| {entry['policy_a']} | {entry['policy_b']} "
            f"| {entry['condition']} | {entry['games']} "
            f"| {entry['wins']} | {entry['draws']} "
            f"| {_format_rate(entry['score_rate'])} "
            f"| {_format_ci(entry['win_rate_ci95'])} "
            f"| {entry['step_count_p50']} | {entry['step_count_p95']} |"
        )

    lines.append("")
    lines.append("## Seat advantage (seat 0 perspective)")
    lines.append("")
    lines.append("| scope | games | seat0 wins | draws | win rate | 95% CI |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for scope, block in report["seat_advantage"].items():
        lines.append(
            f"| {scope} | {block['games']} | {block['wins']} "
            f"| {block['draws']} | {_format_rate(block['win_rate'])} "
            f"| {_format_ci(block['win_rate_ci95'])} |"
        )

    lines.append("")
    lines.append("## Per-policy telemetry (legal games)")
    lines.append("")
    lines.append(
        "| policy | decisions | fallback rate | invalid | cb errors | "
        "attack share | mean s/decision | p95 ub |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for policy_key, entry in report["telemetry"].items():
        mean_latency = entry["mean_decision_seconds"]
        p95 = entry["p95_decision_seconds_upper_bound"]
        lines.append(
            f"| {policy_key} | {entry['decisions']} "
            f"| {_format_rate(entry['fallback_rate'])} "
            f"| {entry['invalid_selections']} "
            f"| {entry['callback_errors']} "
            f"| {_format_rate(entry['attack_selection_share'])} "
            f"| {'—' if mean_latency is None else f'{mean_latency * 1000:.1f}ms'} "
            f"| {'—' if p95 is None else f'{p95 * 1000:.1f}ms'} |"
        )

    game_length = report["game_length"]
    wall = report["wall_time"]
    lines.append("")
    lines.append(
        f"Game length steps p50/p95/max: {game_length['step_count_p50']}"
        f"/{game_length['step_count_p95']}/{game_length['step_count_max']}. "
        f"Match wall time mean "
        f"{_format_rate(wall['match_seconds_mean'])}s, "
        f"p95 {_format_rate(wall['match_seconds_p95'])}s, "
        f"total {wall['match_seconds_total']:.0f}s."
    )
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "ARENA_REPORT_VERSION",
    "build_report",
    "render_markdown",
]
