"""The evaluation and promotion charter: what must be true, decided in advance.

A charter is an ordered list of stages, each with thresholds that are written
down and fingerprinted *before* any result is seen.  Evaluation refuses to run
against a charter whose fingerprint does not match the one precommitted to, so
a threshold cannot be relaxed after the numbers come back.  That is the entire
point: the failure mode this prevents is not dishonesty, it is the ordinary
human tendency to discover, after seeing a 0.48 win rate, that 0.50 was always
a bit arbitrary.

The stage order runs cheapest-and-most-targeted to most-expensive-and-most-
independent:

1. ``TARGETED_SHADOW_SLICE`` -- did the change actually affect the decisions it
   was supposed to affect, offline and for free?
2. ``CONFIRMED_SEMANTIC_CASES`` -- does it satisfy the adjudicated cases that
   define correct play here? These are pass/fail, not statistical.
3. ``AFFECTED_DECK_ARENA`` -- does it hold up in controlled games on the decks
   it touches?
4. ``STABLE_REGRESSION_CORE`` -- did it break anything else?
5. ``VERSIONED_META_ANNEX`` -- record what meta assumptions it depends on, so a
   later meta shift has something to invalidate.
6. ``UNTOUCHED_CONFIRMATION`` -- does it still hold on evidence never used
   during development?

This module owns sequencing and precommitment only.  The statistics belong to
``arena.promotion.iut_promotion_gate`` and ``learning.gates.run_generalization_gate``
and are not reimplemented here; :func:`arena_stage_outcome` adapts the former's
output into a stage outcome.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable, Mapping, Sequence

from .authority import EvidenceKind, justifies_promotion
from .fingerprint import canonical_fingerprint

CHARTER_VERSION = "evidence-promotion-charter.v1"


class CharterError(ValueError):
    """Raised on a malformed charter or a precommitment violation."""


class CharterStage(str, Enum):
    """Ordered promotion stages."""

    TARGETED_SHADOW_SLICE = "targeted_shadow_slice"
    CONFIRMED_SEMANTIC_CASES = "confirmed_semantic_cases"
    AFFECTED_DECK_ARENA = "affected_deck_arena"
    STABLE_REGRESSION_CORE = "stable_regression_core"
    VERSIONED_META_ANNEX = "versioned_meta_annex"
    UNTOUCHED_CONFIRMATION = "untouched_confirmation"


STAGE_ORDER: tuple[CharterStage, ...] = (
    CharterStage.TARGETED_SHADOW_SLICE,
    CharterStage.CONFIRMED_SEMANTIC_CASES,
    CharterStage.AFFECTED_DECK_ARENA,
    CharterStage.STABLE_REGRESSION_CORE,
    CharterStage.VERSIONED_META_ANNEX,
    CharterStage.UNTOUCHED_CONFIRMATION,
)

_COMPARATORS: Mapping[str, Callable[[float, float], bool]] = {
    "ge": lambda observed, bound: observed >= bound,
    "gt": lambda observed, bound: observed > bound,
    "le": lambda observed, bound: observed <= bound,
    "lt": lambda observed, bound: observed < bound,
    "eq": lambda observed, bound: observed == bound,
}


@dataclass(frozen=True, kw_only=True)
class Threshold:
    """One precommitted numeric bar."""

    metric: str
    comparator: str
    bound: float
    #: A blocking threshold stops promotion. A non-blocking one is recorded and
    #: reported but does not by itself sink the change.
    blocking: bool = True
    rationale: str = ""

    def __post_init__(self) -> None:
        if self.comparator not in _COMPARATORS:
            raise CharterError(
                f"unknown comparator {self.comparator!r}; "
                f"expected one of {sorted(_COMPARATORS)}"
            )
        if not self.metric.strip():
            raise CharterError("threshold needs a metric name")

    def check(self, observed: float) -> bool:
        return _COMPARATORS[self.comparator](observed, self.bound)

    def to_data(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "comparator": self.comparator,
            "bound": self.bound,
            "blocking": self.blocking,
            "rationale": self.rationale,
        }


@dataclass(frozen=True, kw_only=True)
class StageSpec:
    """What a stage requires."""

    stage: CharterStage
    thresholds: tuple[Threshold, ...] = ()
    #: Evidence kinds this stage must be backed by.
    required_evidence: tuple[EvidenceKind, ...] = ()
    description: str = ""

    def to_data(self) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "thresholds": [t.to_data() for t in self.thresholds],
            "required_evidence": [k.value for k in self.required_evidence],
            "description": self.description,
        }


@dataclass(frozen=True, kw_only=True)
class Charter:
    """An ordered, fingerprintable set of stage specifications."""

    charter_id: str
    stages: tuple[StageSpec, ...]
    charter_version: str = CHARTER_VERSION

    def __post_init__(self) -> None:
        seen = [spec.stage for spec in self.stages]
        if len(set(seen)) != len(seen):
            raise CharterError("a stage may appear at most once in a charter")
        order = {stage: index for index, stage in enumerate(STAGE_ORDER)}
        if sorted(seen, key=lambda s: order[s]) != seen:
            raise CharterError(
                "charter stages must be declared in canonical order: "
                + ", ".join(s.value for s in STAGE_ORDER)
            )

    def spec_for(self, stage: CharterStage) -> StageSpec | None:
        for spec in self.stages:
            if spec.stage is stage:
                return spec
        return None

    def to_data(self) -> dict[str, Any]:
        return {
            "charter_id": self.charter_id,
            "stages": [spec.to_data() for spec in self.stages],
            "charter_version": self.charter_version,
        }

    @property
    def fingerprint(self) -> str:
        """Identity of the precommitted thresholds.

        Changing any bound, comparator, or blocking flag changes this, which is
        what makes after-the-fact edits detectable.
        """

        return canonical_fingerprint(self.to_data())


@dataclass(frozen=True, kw_only=True)
class StageOutcome:
    """Measured results for one stage."""

    stage: CharterStage
    metrics: Mapping[str, float] = field(default_factory=dict)
    evidence: tuple[EvidenceKind, ...] = ()
    notes: str = ""

    def to_data(self) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "metrics": dict(self.metrics),
            "evidence": [k.value for k in self.evidence],
            "notes": self.notes,
        }


@dataclass(frozen=True, kw_only=True)
class StageVerdict:
    """Whether one stage cleared its bars."""

    stage: CharterStage
    passed: bool
    failures: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_data(self) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "passed": self.passed,
            "failures": list(self.failures),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, kw_only=True)
class CharterVerdict:
    """The overall decision."""

    decision: str  # "promoted" | "rejected" | "incomplete"
    reason: str
    charter_fingerprint: str
    stage_verdicts: tuple[StageVerdict, ...]

    def to_data(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "reason": self.reason,
            "charter_fingerprint": self.charter_fingerprint,
            "stage_verdicts": [v.to_data() for v in self.stage_verdicts],
            "charter_version": CHARTER_VERSION,
        }


def evaluate_charter(
    charter: Charter,
    outcomes: Sequence[StageOutcome],
    *,
    precommitted_fingerprint: str,
) -> CharterVerdict:
    """Evaluate ``outcomes`` against a charter fixed in advance.

    ``precommitted_fingerprint`` must be the fingerprint recorded before the
    results existed. A mismatch is refused rather than reported, because a
    charter edited after the fact cannot be reasoned about at all.
    """

    if precommitted_fingerprint != charter.fingerprint:
        raise CharterError(
            "charter fingerprint does not match the precommitted value "
            f"({precommitted_fingerprint[:12]}… vs {charter.fingerprint[:12]}…); "
            "thresholds appear to have changed after they were committed"
        )

    by_stage = {outcome.stage: outcome for outcome in outcomes}
    duplicates = len(outcomes) - len(by_stage)
    if duplicates:
        raise CharterError("each stage may report at most one outcome")

    verdicts: list[StageVerdict] = []
    collected: list[EvidenceKind] = []

    for spec in charter.stages:
        outcome = by_stage.get(spec.stage)
        if outcome is None:
            verdicts.append(
                StageVerdict(
                    stage=spec.stage,
                    passed=False,
                    failures=("stage was not evaluated",),
                )
            )
            return CharterVerdict(
                decision="incomplete",
                reason=f"{spec.stage.value} has no outcome",
                charter_fingerprint=charter.fingerprint,
                stage_verdicts=tuple(verdicts),
            )

        failures: list[str] = []
        warnings: list[str] = []

        missing_evidence = [
            kind.value
            for kind in spec.required_evidence
            if kind not in outcome.evidence
        ]
        if missing_evidence:
            failures.append(
                f"missing required evidence: {', '.join(sorted(missing_evidence))}"
            )

        for threshold in spec.thresholds:
            if threshold.metric not in outcome.metrics:
                message = f"metric {threshold.metric!r} was not reported"
                (failures if threshold.blocking else warnings).append(message)
                continue
            observed = outcome.metrics[threshold.metric]
            if not threshold.check(observed):
                message = (
                    f"{threshold.metric}={observed} fails "
                    f"{threshold.comparator} {threshold.bound}"
                )
                (failures if threshold.blocking else warnings).append(message)

        passed = not failures
        verdicts.append(
            StageVerdict(
                stage=spec.stage,
                passed=passed,
                failures=tuple(failures),
                warnings=tuple(warnings),
            )
        )
        collected.extend(outcome.evidence)

        if not passed:
            return CharterVerdict(
                decision="rejected",
                reason=f"{spec.stage.value}: {failures[0]}",
                charter_fingerprint=charter.fingerprint,
                stage_verdicts=tuple(verdicts),
            )

    authorization = justifies_promotion(collected)
    if not authorization.permitted:
        return CharterVerdict(
            decision="rejected",
            reason=f"evidence does not authorize promotion: {authorization.reason}",
            charter_fingerprint=charter.fingerprint,
            stage_verdicts=tuple(verdicts),
        )

    return CharterVerdict(
        decision="promoted",
        reason=f"all {len(verdicts)} stages cleared; {authorization.reason}",
        charter_fingerprint=charter.fingerprint,
        stage_verdicts=tuple(verdicts),
    )


def arena_stage_outcome(
    gate_report: Mapping[str, Any],
    *,
    stage: CharterStage = CharterStage.AFFECTED_DECK_ARENA,
    notes: str = "",
) -> StageOutcome:
    """Adapt an ``arena.promotion.iut_promotion_gate`` report into an outcome.

    The statistics stay where they are; this only lifts the fields a charter
    threshold can be written against.
    """

    aggregate = gate_report.get("aggregate", {})
    ci = aggregate.get("ci95", [float("nan"), float("nan")])
    strata = gate_report.get("strata", [])
    metrics = {
        "delta": float(aggregate.get("delta", float("nan"))),
        "ci_low": float(ci[0]),
        "ci_high": float(ci[1]),
        "safety_failures": float(gate_report.get("safety_failures", 0)),
        "invalid_rate_breaches": float(len(gate_report.get("invalid_rate_breaches", []))),
        "noninferior_strata_fraction": (
            float(sum(1 for s in strata if s.get("noninferior"))) / len(strata)
            if strata
            else 0.0
        ),
        "gate_promoted": 1.0 if gate_report.get("decision") == "promoted" else 0.0,
    }
    return StageOutcome(
        stage=stage,
        metrics=metrics,
        evidence=(EvidenceKind.ARENA_OUTCOME,),
        notes=notes or str(gate_report.get("reason", "")),
    )


def default_charter(charter_id: str) -> Charter:
    """A reasonable starting charter.

    These bounds are a default to be argued with, not a discovered truth. The
    contract is that whatever bounds a campaign uses are fixed before results
    exist -- so a project should copy this, adjust it deliberately, and record
    the fingerprint.
    """

    return Charter(
        charter_id=charter_id,
        stages=(
            StageSpec(
                stage=CharterStage.TARGETED_SHADOW_SLICE,
                description="The change must move the decisions it targeted.",
                required_evidence=(EvidenceKind.HEURISTIC_SHADOW,),
                thresholds=(
                    Threshold(
                        metric="targeted_decisions_changed",
                        comparator="gt",
                        bound=0.0,
                        rationale="a change that alters nothing cannot fix anything",
                    ),
                    Threshold(
                        metric="untargeted_decisions_changed_rate",
                        comparator="le",
                        bound=0.05,
                        rationale="collateral drift means the rule is too broad",
                    ),
                ),
            ),
            StageSpec(
                stage=CharterStage.CONFIRMED_SEMANTIC_CASES,
                description="Adjudicated cases define correctness and are pass/fail.",
                required_evidence=(EvidenceKind.SEMANTIC_CASE,),
                thresholds=(
                    Threshold(
                        metric="case_failures",
                        comparator="eq",
                        bound=0.0,
                        rationale="a reviewed correctness case is not negotiable",
                    ),
                    Threshold(
                        metric="harmful_overrides",
                        comparator="eq",
                        bound=0.0,
                        rationale="matches the repo's existing zero-harmful-override target",
                    ),
                ),
            ),
            StageSpec(
                stage=CharterStage.AFFECTED_DECK_ARENA,
                description="Controlled games on the decks the change touches.",
                required_evidence=(EvidenceKind.ARENA_OUTCOME,),
                thresholds=(
                    Threshold(metric="gate_promoted", comparator="eq", bound=1.0),
                    Threshold(metric="safety_failures", comparator="eq", bound=0.0),
                    Threshold(
                        metric="ci_low",
                        comparator="gt",
                        bound=0.0,
                        rationale="the interval must exclude zero, not merely lean positive",
                    ),
                ),
            ),
            StageSpec(
                stage=CharterStage.STABLE_REGRESSION_CORE,
                description="Nothing else broke.",
                thresholds=(
                    Threshold(metric="test_failures", comparator="eq", bound=0.0),
                    Threshold(metric="semantic_freeze_drift", comparator="eq", bound=0.0),
                ),
            ),
            StageSpec(
                stage=CharterStage.VERSIONED_META_ANNEX,
                description=(
                    "Record the meta assumptions relied on, so a later shift has "
                    "something concrete to invalidate."
                ),
                thresholds=(
                    Threshold(
                        metric="meta_assumptions_recorded",
                        comparator="ge",
                        bound=1.0,
                        rationale="a change with no stated assumptions cannot expire",
                    ),
                ),
            ),
            StageSpec(
                stage=CharterStage.UNTOUCHED_CONFIRMATION,
                description="Evidence never used during development.",
                required_evidence=(EvidenceKind.ARENA_OUTCOME,),
                thresholds=(
                    Threshold(metric="gate_promoted", comparator="eq", bound=1.0),
                    Threshold(
                        metric="development_overlap",
                        comparator="eq",
                        bound=0.0,
                        rationale="confirmation is worthless if it reuses tuning data",
                    ),
                ),
            ),
        ),
    )


__all__ = [
    "CHARTER_VERSION",
    "STAGE_ORDER",
    "Charter",
    "CharterError",
    "CharterStage",
    "CharterVerdict",
    "StageOutcome",
    "StageSpec",
    "StageVerdict",
    "Threshold",
    "arena_stage_outcome",
    "default_charter",
    "evaluate_charter",
]
