"""Intersection-union promotion gate over arena result rows.

Ported from ``v1:research/analysis/{promotion,failure_taxonomy}.py`` at
``GATE_LOGIC_VERSION = "iut.v2"``.  Promotion requires **both**

* the fixed-weight stratified aggregate delta's CI lower bound above zero, and
* every stratum passing one-sided non-inferiority at the margin.

As an intersection-union test the overall level is at most the maximum
component alpha; no multiplicity correction is applied and none is claimed.

Why the taxonomy travels with the gate
--------------------------------------

The gate is only meaningful once "what counts as a win" is written down.  On
branch ``v1`` that definition was load-bearing in a way that is easy to
under-read: opponent crashes are real wins under Kaggle scoring, and once they
were counted, four consecutive outcome-based learning stages turned out to be
learning crash-induction rather than skill.  A gate ported without its
accounting would silently re-open that hole.

The four categories and their arithmetic:

``clean``
    Reward-decided.  Counted as played, won iff the candidate's reward is the
    higher one.
``opponent_error_win``
    The *opponent's* policy failed — invalid selection or callback error.  The
    candidate survives, so this is a candidate **win**.
``candidate_agent_error``
    The *candidate's* policy failed.  Counted as a **loss**, and it separately
    trips the safety flag: a run with any of these is rejected regardless of
    the win rates.
``infrastructure_invalid``
    Not attributable to either policy — environment exception, worker timeout,
    step-limit truncation, malformed terminal state.  Excluded symmetrically
    from both arms.  Above :data:`MAX_INFRASTRUCTURE_INVALID_RATE` of the
    scheduled games in any stratum in either arm, the verdict is voided as
    inconclusive: infrastructure failure is never a candidate rejection.

Calibration against this arena
------------------------------

Main's Stage-1 round-robin recorded 10,080/10,080 legal completions with zero
fallbacks, zero invalid selections, and zero callback errors across ~1.3M
decisions.  So on this harness ``opponent_error_win`` and
``candidate_agent_error`` are expected to be **empty categories**, and their
appearance is itself the finding.  They are implemented rather than assumed
away precisely so that a regression shows up as a category count instead of a
quiet shift in a win rate.

This also means historical ``v1`` win rates are not comparable to anything
measured here: they were computed on a harness where those categories were
populated.  Keep the two bodies of evidence separate.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .harness import WORKER_TIMEOUT_ISSUE
from .stats import (
    DEFAULT_NONINFERIORITY_MARGIN,
    Stratum,
    noninferiority_ok,
    stratified_delta,
)


#: Bump whenever gate logic, strata definitions, or margins change.  A
#: promotion verdict requires a calibration report stamped with the SAME
#: version.
GATE_LOGIC_VERSION = "iut.v2"

CATEGORY_CLEAN = "clean"
CATEGORY_OPPONENT_ERROR_WIN = "opponent_error_win"
CATEGORY_CANDIDATE_AGENT_ERROR = "candidate_agent_error"
CATEGORY_INFRASTRUCTURE_INVALID = "infrastructure_invalid"

CATEGORIES = (
    CATEGORY_CLEAN,
    CATEGORY_OPPONENT_ERROR_WIN,
    CATEGORY_CANDIDATE_AGENT_ERROR,
    CATEGORY_INFRASTRUCTURE_INVALID,
)

MAX_INFRASTRUCTURE_INVALID_RATE = 0.10

#: Completion issues that are the harness's fault, not a policy's.  Mapped
#: from ``arena.harness.COMPLETION_ISSUES``; the two policy-attributable
#: members of that tuple are handled by seat instead, via telemetry.
INFRASTRUCTURE_ISSUES = frozenset(
    {
        "invalid_final_agent_count",
        "non_done_status",
        "environment_exception",
        "episode_step_limit_reached",
        "invalid_final_rewards",
        WORKER_TIMEOUT_ISSUE,
    }
)

#: Completion issues attributable to a specific seat's policy.
POLICY_ISSUES = frozenset({"policy_callback_error", "invalid_policy_selection"})


def _telemetry_failed(telemetry: Mapping[str, Any] | None) -> bool:
    if not telemetry:
        return False
    if (telemetry.get("invalid_selections") or 0) > 0:
        return True
    return bool(telemetry.get("callback_errors"))


def classify_game(
    row: Mapping[str, Any],
    *,
    candidate_role: str,
) -> dict[str, Any]:
    """Classify one arena result row from the candidate's point of view.

    ``candidate_role`` is ``"a"`` or ``"b"`` — which side of the row the
    candidate policy played.  Returns the category plus the two facts the gate
    needs: whether the game is decidable, and whether the candidate won it.
    """

    if candidate_role not in {"a", "b"}:
        raise ValueError(f"candidate_role must be 'a' or 'b', got {candidate_role!r}")
    opponent_role = "b" if candidate_role == "a" else "a"

    candidate_telemetry = row.get(f"telemetry_{candidate_role}")
    opponent_telemetry = row.get(f"telemetry_{opponent_role}")
    issues = set(row.get("completion_issues") or ())

    # Candidate fault outranks everything: it is a loss and a safety failure,
    # and must never be laundered into an infrastructure exclusion.
    if _telemetry_failed(candidate_telemetry):
        return _result(CATEGORY_CANDIDATE_AGENT_ERROR, decidable=True, won=False)
    if _telemetry_failed(opponent_telemetry):
        return _result(CATEGORY_OPPONENT_ERROR_WIN, decidable=True, won=True)

    # A policy-attributed issue with no telemetry to attribute it to cannot be
    # assigned to a seat, so it is infrastructure rather than a guess.
    if issues & INFRASTRUCTURE_ISSUES or issues & POLICY_ISSUES:
        return _result(CATEGORY_INFRASTRUCTURE_INVALID, decidable=False, won=False)
    if row.get("environment_exception"):
        return _result(CATEGORY_INFRASTRUCTURE_INVALID, decidable=False, won=False)
    if not row.get("legal_completion") or not row.get("rewards_are_valid"):
        return _result(CATEGORY_INFRASTRUCTURE_INVALID, decidable=False, won=False)

    rewards = row.get("rewards") or ()
    if len(rewards) != 2 or any(value is None for value in rewards):
        return _result(CATEGORY_INFRASTRUCTURE_INVALID, decidable=False, won=False)

    seat_index = 0 if candidate_role == "a" else 1
    candidate_reward = rewards[seat_index]
    opponent_reward = rewards[1 - seat_index]
    return _result(
        CATEGORY_CLEAN,
        decidable=True,
        won=candidate_reward > opponent_reward,
    )


def _result(category: str, *, decidable: bool, won: bool) -> dict[str, Any]:
    return {"category": category, "decidable": decidable, "won": won}


def stratum_key(row: Mapping[str, Any], *, candidate_role: str) -> str:
    """``opponent x candidate-seat`` — the primary stratification."""

    job = row.get("job") or {}
    opponent_role = "b" if candidate_role == "a" else "a"
    opponent = job.get(f"policy_{opponent_role}_key", "unknown")
    seat_a = job.get("policy_a_seat", 0)
    candidate_seat = seat_a if candidate_role == "a" else 1 - int(seat_a)
    return f"{opponent}|seat{candidate_seat}"


def category_counts(
    rows: Sequence[Mapping[str, Any]],
    *,
    candidate_role: str,
) -> dict[str, int]:
    counts = dict.fromkeys(CATEGORIES, 0)
    for row in rows:
        counts[classify_game(row, candidate_role=candidate_role)["category"]] += 1
    return counts


def infrastructure_invalid_rates(
    rows: Sequence[Mapping[str, Any]],
    *,
    candidate_role: str,
) -> dict[str, float]:
    """Per-stratum share of scheduled games lost to infrastructure."""

    totals: dict[str, list[int]] = {}
    for row in rows:
        key = stratum_key(row, candidate_role=candidate_role)
        entry = totals.setdefault(key, [0, 0])
        entry[1] += 1
        if (
            classify_game(row, candidate_role=candidate_role)["category"]
            == CATEGORY_INFRASTRUCTURE_INVALID
        ):
            entry[0] += 1
    return {
        key: (invalid / scheduled if scheduled else 0.0)
        for key, (invalid, scheduled) in totals.items()
    }


def build_strata(
    candidate_rows: Sequence[Mapping[str, Any]],
    baseline_rows: Sequence[Mapping[str, Any]],
    *,
    candidate_role: str = "a",
    baseline_role: str = "a",
    weights: Mapping[str, float] | None = None,
) -> list[Stratum]:
    """Opponent x seat strata over decidable games in both arms.

    A stratum exists only where both arms have at least one decidable game;
    equal weights unless ``weights`` says otherwise.
    """

    def counts(
        rows: Sequence[Mapping[str, Any]], role: str
    ) -> dict[str, tuple[int, int]]:
        table: dict[str, list[int]] = {}
        for row in rows:
            classified = classify_game(row, candidate_role=role)
            if not classified["decidable"]:
                continue
            entry = table.setdefault(stratum_key(row, candidate_role=role), [0, 0])
            entry[1] += 1
            if classified["won"]:
                entry[0] += 1
        return {key: (wins, games) for key, (wins, games) in table.items()}

    candidate = counts(candidate_rows, candidate_role)
    baseline = counts(baseline_rows, baseline_role)
    strata: list[Stratum] = []
    for key in sorted(set(candidate) & set(baseline)):
        candidate_wins, candidate_games = candidate[key]
        baseline_wins, baseline_games = baseline[key]
        strata.append(
            Stratum(
                name=key,
                weight=(weights or {}).get(key, 1.0),
                candidate_wins=candidate_wins,
                candidate_games=candidate_games,
                baseline_wins=baseline_wins,
                baseline_games=baseline_games,
            )
        )
    return strata


def iut_promotion_gate(
    strata: Sequence[Stratum],
    noninferiority_margin: float = DEFAULT_NONINFERIORITY_MARGIN,
    *,
    safety_failures: int = 0,
    invalid_rates: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """The intersection-union verdict, with safety checked first."""

    aggregate = stratified_delta(strata)
    stratum_reports = []
    all_noninferior = True
    for stratum in strata:
        ok = noninferiority_ok(
            stratum.candidate_wins,
            stratum.candidate_games,
            stratum.baseline_wins,
            stratum.baseline_games,
            margin=noninferiority_margin,
        )
        all_noninferior = all_noninferior and ok
        stratum_reports.append(
            {
                "name": stratum.name,
                "candidate": [stratum.candidate_wins, stratum.candidate_games],
                "baseline": [stratum.baseline_wins, stratum.baseline_games],
                "noninferior": ok,
            }
        )

    breached = sorted(
        name
        for name, rate in (invalid_rates or {}).items()
        if rate > MAX_INFRASTRUCTURE_INVALID_RATE
    )
    if safety_failures > 0:
        decision, reason = "rejected", "candidate_agent_error"
    elif breached:
        decision, reason = "inconclusive", "evaluation_invalid_rate_exceeded"
    elif aggregate.low > 0 and all_noninferior:
        decision, reason = (
            "promoted",
            "aggregate_ci_positive_and_all_strata_noninferior",
        )
    elif aggregate.high < 0:
        decision, reason = "rejected", "aggregate_ci_negative"
    elif aggregate.low > 0 and not all_noninferior:
        decision, reason = "rejected", "stratum_noninferiority_failed"
    else:
        decision, reason = "inconclusive", "aggregate_ci_spans_zero"

    return {
        "decision": decision,
        "reason": reason,
        "gate_logic_version": GATE_LOGIC_VERSION,
        "aggregate": {
            "delta": aggregate.delta,
            "ci95": [aggregate.low, aggregate.high],
            "per_stratum": list(aggregate.per_stratum),
        },
        "noninferiority_margin": noninferiority_margin,
        "strata": stratum_reports,
        "safety_failures": safety_failures,
        "invalid_rate_breaches": breached,
        "test": "intersection_union",
    }


__all__ = [
    "CATEGORIES",
    "CATEGORY_CANDIDATE_AGENT_ERROR",
    "CATEGORY_CLEAN",
    "CATEGORY_INFRASTRUCTURE_INVALID",
    "CATEGORY_OPPONENT_ERROR_WIN",
    "GATE_LOGIC_VERSION",
    "INFRASTRUCTURE_ISSUES",
    "MAX_INFRASTRUCTURE_INVALID_RATE",
    "POLICY_ISSUES",
    "build_strata",
    "category_counts",
    "classify_game",
    "infrastructure_invalid_rates",
    "iut_promotion_gate",
    "stratum_key",
]
