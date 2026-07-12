"""Intersection-union promotion test (addendum §6, ADR-0009).

Promotion requires BOTH:
  (a) the fixed-weight stratified aggregate delta's CI lower bound > 0, AND
  (b) every primary stratum passes one-sided non-inferiority against the
      margin (rejecting "candidate worse by >= margin" at the same alpha).

As an intersection-union test the overall level is at most the maximum
component alpha; no further multiplicity correction is applied and none is
claimed. Verdicts: promoted / rejected / inconclusive (inconclusive when the
aggregate CI spans zero — typically an n problem, not a quality signal).
"""

from __future__ import annotations

from collections.abc import Sequence

from research.analysis.stats import Stratum, noninferiority_ok, stratified_delta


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


__all__ = ["iut_promotion_gate"]
