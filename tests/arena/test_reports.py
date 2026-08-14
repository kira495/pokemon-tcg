"""Report aggregation over hand-constructed result rows."""

from __future__ import annotations

import math

from pokemon_tcg_ai.arena.reports import build_report, render_markdown
from tests.arena.support import DECK_A, DECK_B, result_row, small_manifest


def _manifest():
    return small_manifest(
        keys=("alpha", "beta"),
        decks=(DECK_A, DECK_B),
        games_per_pairing=4,
        include_mirrors=True,
    )


def _rows(manifest):
    """alpha wins every cross game; mirrors won by seat 0; one failure."""

    rows = []
    cross = [
        job
        for job in manifest.jobs
        if job.policy_a_key != job.policy_b_key
    ]
    mirrors = [
        job
        for job in manifest.jobs
        if job.policy_a_key == job.policy_b_key
    ]
    for job in cross:
        outcome_a = "win" if job.policy_a_key == "alpha" else "loss"
        rows.append(result_row(job, manifest, outcome_a=outcome_a, steps=120))
    for job in mirrors[:-1]:
        outcome_a = "win" if job.policy_a_seat == 0 else "loss"
        rows.append(result_row(job, manifest, outcome_a=outcome_a, steps=80))
    rows.append(
        result_row(
            mirrors[-1],
            manifest,
            outcome_a=None,
            terminal=True,
            legal=False,
            issues=("worker_timeout",),
            worker_id=None,
        )
    )
    return rows


def test_build_report_health_and_standings() -> None:
    manifest = _manifest()
    rows = _rows(manifest)
    report = build_report(manifest, rows)

    health = report["health"]
    assert health["scheduled_jobs"] == len(manifest.jobs)
    assert health["recorded_jobs"] == len(manifest.jobs)
    assert health["legal_completions"] == len(manifest.jobs) - 1
    assert health["unplayed_failures"] == 1
    assert health["completion_issue_counts"] == {"worker_timeout": 1}

    standings = {entry["policy"]: entry for entry in report["standings"]}
    # alpha: 4 cross wins + mirror games; beta: 4 cross losses + mirrors.
    assert standings["alpha"]["wins"] >= 4
    assert standings["beta"]["wins"] <= standings["beta"]["games"] - 4
    assert report["standings"][0]["policy"] == "alpha"
    assert (
        standings["alpha"]["bradley_terry_strength"]
        > standings["beta"]["bradley_terry_strength"]
    )
    for entry in standings.values():
        assert entry["games"] == entry["wins"] + entry["draws"] + entry["losses"]
        expected_points = 3 * entry["wins"] + entry["draws"]
        assert entry["match_points"] == expected_points


def test_build_report_matchups_and_seat_advantage() -> None:
    manifest = _manifest()
    report = build_report(manifest, _rows(manifest))

    cross = next(
        entry
        for entry in report["matchups"]
        if entry["policy_a"] == "alpha" and entry["policy_b"] == "beta"
    )
    assert cross["games"] == 4
    assert cross["wins"] == 4
    assert cross["win_rate"] == 1.0
    assert cross["step_count_p50"] == 120

    # Two mirror pairings x 4 games = 8 scheduled, 7 legal, all seat-0 wins.
    mirror_block = report["seat_advantage"]["mirror_games_seat0"]
    assert mirror_block["games"] == 7
    assert mirror_block["wins"] == 7
    low, high = mirror_block["win_rate_ci95"]
    assert 0.0 < low < 1.0 and math.isclose(high, 1.0, abs_tol=1e-9)


def test_render_markdown_contains_key_sections() -> None:
    manifest = _manifest()
    report = build_report(manifest, _rows(manifest))
    markdown = render_markdown(report)
    assert "# Arena tournament report: test" in markdown
    assert "## Standings" in markdown
    assert "## Matchups" in markdown
    assert "## Seat advantage" in markdown
    assert "worker_timeout" in markdown
    assert "| alpha |" in markdown


def test_telemetry_aggregates_sum_decisions() -> None:
    manifest = _manifest()
    report = build_report(manifest, _rows(manifest))
    telemetry = report["telemetry"]
    legal_games = report["health"]["legal_completions"]
    # Every legal game contributes 10 decisions per side (support fixture).
    total = sum(entry["decisions"] for entry in telemetry.values())
    assert total == legal_games * 20
    for entry in telemetry.values():
        assert entry["fallback_rate"] == 0.0
        assert entry["mean_decision_seconds"] is not None
