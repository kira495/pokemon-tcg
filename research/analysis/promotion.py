"""Intersection-union promotion test (addendum §6, ADR-0009, ADR-0013).

Promotion requires BOTH:
  (a) the fixed-weight stratified aggregate delta's CI lower bound > 0, AND
  (b) every primary stratum passes one-sided non-inferiority against the
      margin (rejecting "candidate worse by >= margin" at the same alpha).

As an intersection-union test the overall level is at most the maximum
component alpha; no further multiplicity correction is applied and none is
claimed. Verdicts: promoted / rejected / inconclusive (inconclusive when the
aggregate CI spans zero — typically an n problem, not a quality signal).

Result semantics (gate_logic_version iut.v2, ADR-0013 §2–3):

* clean_win / clean_loss / draw — reward-decided, counted as before;
* verified opponent-agent errors count as CANDIDATE WINS (Kaggle scores the
  survivor +1; verified means the exact wire pattern, never a guess);
* candidate-agent errors count as candidate LOSSES and additionally reject
  the run on safety grounds;
* infrastructure-invalid games (runner/container/unattributed residue) are
  excluded symmetrically; >10% of scheduled games in any stratum in either
  arm voids the verdict (inconclusive, ``evaluation_invalid_rate_exceeded``)
  — infrastructure failure is never a candidate rejection.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from research.analysis.failure_taxonomy import (
    CATEGORY_CANDIDATE_AGENT_ERROR,
    CATEGORY_CLEAN,
    CATEGORY_OPPONENT_ERROR_WIN,
    MAX_INFRASTRUCTURE_INVALID_RATE,
    classify_game,
    infrastructure_invalid_rates,
    stratum_key,
)
from research.analysis.stats import Stratum, noninferiority_ok, stratified_delta


# Bump whenever gate logic, strata definitions, or margins change; a
# promotion verdict requires a calibration report stamped with the SAME
# version (recalibration discipline, Amendment A10).
# iut.v2 (2026-07-12, ADR-0013): opponent_error_win counted as candidate win,
# candidate_agent_error as loss + safety rejection, infrastructure-invalid
# excluded symmetrically with a 10%-per-stratum ceiling.
GATE_LOGIC_VERSION = "iut.v2"

PHASE_INTERIM = "interim"
PHASE_CONFIRMATION = "confirmation"

# Reward-decided results only — the diagnostic notion of "clean". The gate's
# decidable set is wider (opponent_error_win, candidate_agent_error).
CLEAN_RESULTS = ("clean_win", "clean_loss", "draw")


def iut_promotion_gate(
    strata: Sequence[Stratum],
    noninferiority_margin: float = 0.05,
) -> dict:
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

    if aggregate.low > 0 and all_noninferior:
        decision, reason = "promoted", "aggregate_ci_positive_and_all_strata_noninferior"
    elif aggregate.high < 0:
        decision, reason = "rejected", "aggregate_ci_negative"
    elif aggregate.low > 0 and not all_noninferior:
        decision, reason = "rejected", "stratum_noninferiority_failed"
    else:
        decision, reason = "inconclusive", "aggregate_ci_spans_zero"

    return {
        "decision": decision,
        "reason": reason,
        "aggregate": {
            "delta": aggregate.delta,
            "ci95": [aggregate.low, aggregate.high],
            "per_stratum": list(aggregate.per_stratum),
        },
        "noninferiority_margin": noninferiority_margin,
        "strata": stratum_reports,
        "test": "intersection_union",
    }


def _decidable_outcome(game: Mapping) -> tuple[bool, bool]:
    """(counts_as_game, counts_as_win) under iut.v2 semantics."""
    classified = classify_game(game)
    category = classified["category"]
    if category == CATEGORY_OPPONENT_ERROR_WIN:
        return True, True
    if category == CATEGORY_CANDIDATE_AGENT_ERROR:
        return True, False
    if category == CATEGORY_CLEAN:
        return True, game.get("candidate_result") == "clean_win"
    return False, False  # infrastructure-invalid: excluded symmetrically


def strata_from_game_records(
    candidate_games: Sequence[Mapping],
    baseline_games: Sequence[Mapping],
) -> list[Stratum]:
    """Opponent x seat strata from research-run game records.

    Decidable games (iut.v2) count; infrastructure-invalid games are excluded
    from both arms. A stratum exists when both arms have at least one
    decidable game in it.
    """

    def counts(games: Sequence[Mapping]) -> dict[str, tuple[int, int]]:
        table: dict[str, list[int]] = {}
        for game in games:
            key = stratum_key(game)
            if key is None:
                continue
            decidable, win = _decidable_outcome(game)
            if not decidable:
                continue
            wins, total = table.setdefault(key, [0, 0])
            table[key][1] = total + 1
            if win:
                table[key][0] = wins + 1
        return {key: (wins, total) for key, (wins, total) in table.items()}

    candidate = counts(candidate_games)
    baseline = counts(baseline_games)
    strata = []
    for key in sorted(set(candidate) & set(baseline)):
        cw, cg = candidate[key]
        bw, bg = baseline[key]
        strata.append(Stratum(key, 1.0, cw, cg, bw, bg))
    return strata


def _invalid_rate_breach(
    candidate_games: Sequence[Mapping],
    baseline_games: Sequence[Mapping] | None,
) -> dict | None:
    """Per-stratum infrastructure-invalid rates, both arms (ADR-0013 §3)."""
    rates = {"candidate": infrastructure_invalid_rates(candidate_games)}
    if baseline_games is not None:
        rates["baseline"] = infrastructure_invalid_rates(baseline_games)
    breaches = {
        arm: {key: rate for key, rate in arm_rates.items() if rate > MAX_INFRASTRUCTURE_INVALID_RATE}
        for arm, arm_rates in rates.items()
    }
    breaches = {arm: found for arm, found in breaches.items() if found}
    return {"rates": rates, "breaches": breaches} if breaches else None


def _calibration_ok(calibration: Mapping | None, target: float = 0.05) -> tuple[bool, str]:
    if calibration is None:
        return False, "no_calibration_report"
    if calibration.get("gate_logic_version") != GATE_LOGIC_VERSION:
        return False, (
            f"calibration is for gate logic {calibration.get('gate_logic_version')!r}, "
            f"current is {GATE_LOGIC_VERSION!r} — recalibrate"
        )
    rate = calibration.get("false_promotion_rate")
    if rate is None or rate > target:
        return False, f"observed false-promotion rate {rate!r} exceeds target {target}"
    return True, "ok"


def unified_gate(
    metrics: Mapping,
    candidate_games: Sequence[Mapping],
    baseline_games: Sequence[Mapping] | None,
    phase: str = PHASE_INTERIM,
    calibration: Mapping | None = None,
    noninferiority_margin: float = 0.05,
    compat: Mapping | None = None,
) -> dict:
    """The single authoritative promotion path (remediation C1).

    Evaluation-validity and safety gates first; then the intersection-union
    test over opponent x seat strata. Verdicts by phase:

    * interim      -> continue_positive_signal | inconclusive | futility_stop
                      | rejected (safety only). Interim looks can NEVER promote.
    * confirmation -> promoted | rejected | inconclusive. ``promoted``
                      additionally requires a current calibration report for
                      this gate-logic version.
    """
    if phase not in (PHASE_INTERIM, PHASE_CONFIRMATION):
        raise ValueError(f"unknown phase {phase!r}")

    def result(decision: str, reason: str, extra: Mapping | None = None) -> dict:
        payload = {
            "gate_logic_version": GATE_LOGIC_VERSION,
            "phase": phase,
            "decision": decision,
            "reason": reason,
            "noninferiority_margin": noninferiority_margin,
            "calibration": dict(calibration) if calibration else None,
            "compat": dict(compat) if compat else None,
        }
        if extra:
            payload.update(extra)
        return payload

    # Evaluation validity first: an invalid evaluation can neither promote
    # nor reject anyone (never a candidate rejection).
    breach = _invalid_rate_breach(candidate_games, baseline_games)
    if breach is not None:
        return result(
            "inconclusive",
            "evaluation_invalid_rate_exceeded",
            {"infrastructure_invalid": breach},
        )

    # Safety gate: the candidate's own errors reject the run (each such game
    # also counts as a candidate loss in the strata, per ADR-0013 §3).
    candidate_error_games = sum(
        1
        for game in candidate_games
        if classify_game(game)["category"] == CATEGORY_CANDIDATE_AGENT_ERROR
    )
    if candidate_error_games or metrics.get("our_error_rate"):
        return result(
            "rejected",
            "candidate_agent_error_safety",
            {"candidate_agent_error_games": candidate_error_games},
        )

    if baseline_games is None:
        return result("inconclusive", "no_baseline_comparison")

    strata = strata_from_game_records(candidate_games, baseline_games)
    if not strata:
        return result("inconclusive", "no_overlapping_decidable_strata")

    iut = iut_promotion_gate(strata, noninferiority_margin=noninferiority_margin)
    extra = {"iut": iut, "strata_count": len(strata)}

    if phase == PHASE_INTERIM:
        aggregate = iut["aggregate"]
        if aggregate["ci95"][1] < 0:
            return result("futility_stop", "aggregate_ci_negative", extra)
        if aggregate["ci95"][0] > 0:
            # Positive signal — still NOT a promotion (interim looks are
            # futility-only; promotion needs a fresh confirmation run).
            return result("continue_positive_signal", "aggregate_ci_positive_interim", extra)
        return result("inconclusive", "aggregate_ci_spans_zero", extra)

    # Confirmation phase.
    if iut["decision"] == "promoted":
        ok, why = _calibration_ok(calibration)
        if not ok:
            return result("inconclusive", f"calibration_not_current: {why}", extra)
        return result("promoted", iut["reason"], extra)
    if iut["decision"] == "rejected":
        return result("rejected", iut["reason"], extra)
    return result("inconclusive", iut["reason"], extra)


__all__ = [
    "GATE_LOGIC_VERSION",
    "PHASE_CONFIRMATION",
    "PHASE_INTERIM",
    "iut_promotion_gate",
    "strata_from_game_records",
    "unified_gate",
]
