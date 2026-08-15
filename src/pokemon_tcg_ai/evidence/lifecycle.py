"""The case lifecycle: from an observed divergence to a shipped change.

A "case" starts as one decision where something looked wrong -- typically a
replay decision where our heuristic, re-run offline, chose differently from the
recorded agent.  Most such divergences are not bugs.  Some are the recorded
agent misplaying, some are our heuristic being differently-but-equally
reasonable, and some are real defects.  Sorting those apart is the whole job,
and the states below exist so that a case cannot skip the sorting.

The critical separation this module enforces is between two things that look
similar in a spreadsheet and are not remotely the same:

*Automated triage* is a machine's guess at which layer diverged first -- the
``earliest_likely_layer`` field kira's case bank emits.  It is computed from
whether the recorded action was generated and retained by our candidate
pipeline.  It is a *routing hint*.  It is wrong sometimes, by construction.

*Adjudication* is a reviewer -- human or agent -- stating what the correct play
actually was and why, with evidence.  It requires an identity and a rationale.

Nothing here lets the first silently become the second.  A case cannot enter
``ADJUDICATED`` without an :class:`Adjudication`, and an :class:`Adjudication`
cannot be constructed without naming who made it.  That is deliberate: the
expensive failure mode in a pipeline like this is a plausible automated tag
being quoted downstream as a confirmed finding.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

from .authority import EvidenceKind, EvidenceUse, justifies_promotion
from .fingerprint import canonical_fingerprint

CASE_LIFECYCLE_VERSION = "evidence-case-lifecycle.v1"


class CaseLifecycleError(ValueError):
    """Raised on an illegal lifecycle transition or a missing prerequisite."""


class CaseState(str, Enum):
    """Where a case sits in the pipeline."""

    #: Emitted by an evidence source; nothing has been checked.
    OBSERVED = "observed"
    #: Our unchanged system was re-run and the divergence reproduced.
    SHADOW_REPRODUCED = "shadow_reproduced"
    #: Automatically classified and ranked for review.
    TRIAGED = "triaged"
    #: A reviewer has stated what correct play is here, with reasons.
    ADJUDICATED = "adjudicated"
    #: A concrete change is proposed to fix it.
    PATCH_CANDIDATE = "patch_candidate"
    #: The change is being evaluated against the targeted case itself.
    DEVELOPMENT = "development"
    #: The change is being evaluated against the frozen regression core.
    REGRESSION = "regression"
    #: The change is being evaluated on evidence untouched during development.
    CONFIRMATION = "confirmation"
    #: Shipped.
    PROMOTED = "promoted"
    #: Closed without shipping.
    REJECTED = "rejected"
    #: Parked; may be reopened.
    DEFERRED = "deferred"


#: Stages whose exit is decided by an evaluation rather than a judgement.
GATE_STATES: frozenset[CaseState] = frozenset(
    {CaseState.DEVELOPMENT, CaseState.REGRESSION, CaseState.CONFIRMATION}
)

TERMINAL_STATES: frozenset[CaseState] = frozenset(
    {CaseState.PROMOTED, CaseState.REJECTED}
)

_TRANSITIONS: Mapping[CaseState, frozenset[CaseState]] = {
    CaseState.OBSERVED: frozenset({CaseState.SHADOW_REPRODUCED, CaseState.DEFERRED}),
    CaseState.SHADOW_REPRODUCED: frozenset(
        {CaseState.TRIAGED, CaseState.REJECTED, CaseState.DEFERRED}
    ),
    CaseState.TRIAGED: frozenset(
        {CaseState.ADJUDICATED, CaseState.REJECTED, CaseState.DEFERRED}
    ),
    CaseState.ADJUDICATED: frozenset(
        {CaseState.PATCH_CANDIDATE, CaseState.REJECTED, CaseState.DEFERRED}
    ),
    CaseState.PATCH_CANDIDATE: frozenset(
        {CaseState.DEVELOPMENT, CaseState.REJECTED, CaseState.DEFERRED}
    ),
    CaseState.DEVELOPMENT: frozenset(
        {CaseState.REGRESSION, CaseState.REJECTED, CaseState.DEFERRED}
    ),
    CaseState.REGRESSION: frozenset(
        {CaseState.CONFIRMATION, CaseState.REJECTED, CaseState.DEFERRED}
    ),
    CaseState.CONFIRMATION: frozenset(
        {CaseState.PROMOTED, CaseState.REJECTED, CaseState.DEFERRED}
    ),
    # A parked case reopens at triage: whatever was known before must be
    # re-examined, because the corpus and the agent have both moved on.
    CaseState.DEFERRED: frozenset({CaseState.TRIAGED, CaseState.REJECTED}),
    CaseState.PROMOTED: frozenset(),
    CaseState.REJECTED: frozenset(),
}


@dataclass(frozen=True, kw_only=True)
class AutomatedTriage:
    """A machine's routing hint. Never a finding.

    Mirrors kira's ``replay-critical-case-bank.v1`` fields.  ``earliest_likely_layer``
    is inferred from whether our pipeline generated and retained the recorded
    action -- useful for routing, not evidence of anything.
    """

    selection_reason: str
    earliest_likely_layer: str
    source_version: str
    detail: Mapping[str, Any] = field(default_factory=dict)

    def to_data(self) -> dict[str, Any]:
        return {
            "selection_reason": self.selection_reason,
            "earliest_likely_layer": self.earliest_likely_layer,
            "source_version": self.source_version,
            "detail": dict(self.detail),
            "is_automated": True,
        }


@dataclass(frozen=True, kw_only=True)
class Adjudication:
    """A reviewer's judgement about what correct play is in this position."""

    #: Who decided. A non-empty identity is mandatory precisely so that an
    #: automated tag cannot be promoted into a judgement by omission.
    adjudicator: str
    #: Whether the case represents a genuine defect in our play.
    is_defect: bool
    #: Free-text reasoning. Required: a verdict without a reason is unreviewable.
    rationale: str
    #: The layer the reviewer holds responsible, if any.
    confirmed_layer: str | None = None
    #: Evidence the reviewer relied on.
    evidence: tuple[EvidenceKind, ...] = ()

    def __post_init__(self) -> None:
        if not self.adjudicator.strip():
            raise CaseLifecycleError(
                "adjudication requires a non-empty adjudicator identity; an "
                "automated triage tag is not an adjudication"
            )
        if not self.rationale.strip():
            raise CaseLifecycleError("adjudication requires a rationale")

    def to_data(self) -> dict[str, Any]:
        return {
            "adjudicator": self.adjudicator,
            "is_defect": self.is_defect,
            "rationale": self.rationale,
            "confirmed_layer": self.confirmed_layer,
            "evidence": [kind.value for kind in self.evidence],
            "is_automated": False,
        }


@dataclass(frozen=True, kw_only=True)
class GateResult:
    """The outcome of one evaluation stage."""

    stage: CaseState
    passed: bool
    summary: str
    evidence: tuple[EvidenceKind, ...] = ()

    def __post_init__(self) -> None:
        if self.stage not in GATE_STATES:
            raise CaseLifecycleError(
                f"{self.stage.value} is not an evaluation stage; "
                f"expected one of {sorted(s.value for s in GATE_STATES)}"
            )

    def to_data(self) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "passed": self.passed,
            "summary": self.summary,
            "evidence": [kind.value for kind in self.evidence],
        }


@dataclass(frozen=True, kw_only=True)
class LifecycleEvent:
    """One recorded transition."""

    from_state: CaseState
    to_state: CaseState
    actor: str
    note: str = ""

    def to_data(self) -> dict[str, Any]:
        return {
            "from_state": self.from_state.value,
            "to_state": self.to_state.value,
            "actor": self.actor,
            "note": self.note,
        }


@dataclass(frozen=True, kw_only=True)
class Case:
    """One case and everything established about it so far."""

    case_id: str
    decision_id: str
    semantic_context: str
    state: CaseState = CaseState.OBSERVED
    triage: AutomatedTriage | None = None
    adjudication: Adjudication | None = None
    gate_results: tuple[GateResult, ...] = ()
    history: tuple[LifecycleEvent, ...] = ()
    lifecycle_version: str = CASE_LIFECYCLE_VERSION

    # -- queries ---------------------------------------------------------
    @property
    def is_terminal(self) -> bool:
        return self.state in TERMINAL_STATES

    @property
    def confirmed_defect(self) -> bool:
        """True only when a reviewer said so. Automated tags never set this."""

        return bool(self.adjudication and self.adjudication.is_defect)

    def gate_result(self, stage: CaseState) -> GateResult | None:
        for result in reversed(self.gate_results):
            if result.stage is stage:
                return result
        return None

    def collected_evidence(self) -> tuple[EvidenceKind, ...]:
        kinds: list[EvidenceKind] = []
        if self.adjudication:
            kinds.extend(self.adjudication.evidence)
        for result in self.gate_results:
            kinds.extend(result.evidence)
        return tuple(dict.fromkeys(kinds))

    # -- transitions -----------------------------------------------------
    def advance(
        self,
        to_state: CaseState,
        *,
        actor: str,
        note: str = "",
        triage: AutomatedTriage | None = None,
        adjudication: Adjudication | None = None,
        gate_result: GateResult | None = None,
    ) -> "Case":
        """Return a new case moved to ``to_state``, or raise."""

        allowed = _TRANSITIONS[self.state]
        if to_state not in allowed:
            raise CaseLifecycleError(
                f"cannot move {self.case_id} from {self.state.value} to "
                f"{to_state.value}; legal next states are "
                f"{sorted(s.value for s in allowed) or ['(terminal)']}"
            )
        if not actor.strip():
            raise CaseLifecycleError("every transition must record an actor")

        next_triage = triage or self.triage
        next_adjudication = adjudication or self.adjudication

        if to_state is CaseState.TRIAGED and next_triage is None:
            raise CaseLifecycleError(
                "moving to triaged requires an AutomatedTriage classification"
            )
        if to_state is CaseState.ADJUDICATED and adjudication is None:
            raise CaseLifecycleError(
                "moving to adjudicated requires a new Adjudication; an "
                "AutomatedTriage tag cannot stand in for a reviewed judgement"
            )
        if to_state is CaseState.PATCH_CANDIDATE and not self.confirmed_defect:
            raise CaseLifecycleError(
                "only a case adjudicated as a defect may become a patch candidate"
            )

        results = self.gate_results
        if gate_result is not None:
            results = results + (gate_result,)
        elif self.state in GATE_STATES and to_state not in {
            CaseState.DEFERRED,
        }:
            raise CaseLifecycleError(
                f"leaving {self.state.value} requires a GateResult for that stage"
            )

        if self.state in GATE_STATES and gate_result is not None:
            if gate_result.stage is not self.state:
                raise CaseLifecycleError(
                    f"gate result is for {gate_result.stage.value} but the case "
                    f"is in {self.state.value}"
                )
            advancing = to_state not in {CaseState.REJECTED, CaseState.DEFERRED}
            if advancing and not gate_result.passed:
                raise CaseLifecycleError(
                    f"cannot advance past a failed {self.state.value} gate"
                )

        if to_state is CaseState.PROMOTED:
            evidence = list(self.collected_evidence())
            if gate_result is not None:
                evidence.extend(gate_result.evidence)
            verdict = justifies_promotion(evidence)
            if not verdict.permitted:
                raise CaseLifecycleError(
                    f"cannot promote {self.case_id}: {verdict.reason}"
                )

        event = LifecycleEvent(
            from_state=self.state, to_state=to_state, actor=actor, note=note
        )
        return replace(
            self,
            state=to_state,
            triage=next_triage,
            adjudication=next_adjudication,
            gate_results=results,
            history=self.history + (event,),
        )

    # -- serialization ---------------------------------------------------
    def to_data(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "decision_id": self.decision_id,
            "semantic_context": self.semantic_context,
            "state": self.state.value,
            "triage": self.triage.to_data() if self.triage else None,
            "adjudication": (
                self.adjudication.to_data() if self.adjudication else None
            ),
            "gate_results": [result.to_data() for result in self.gate_results],
            "history": [event.to_data() for event in self.history],
            "lifecycle_version": self.lifecycle_version,
        }

    @property
    def fingerprint(self) -> str:
        return canonical_fingerprint(self.to_data())


def case_from_case_bank_row(row: Mapping[str, Any]) -> Case:
    """Build an ``OBSERVED`` case from one ``replay-critical-case-bank.v1`` row.

    Only identity and the automated hint are carried across.  The row's
    ``review_status`` is deliberately ignored: it is the producer's field, and
    letting it seed our state would let an upstream default decide where a case
    starts in this pipeline.
    """

    missing = [key for key in ("case_id", "decision_id") if not row.get(key)]
    if missing:
        raise CaseLifecycleError(f"case bank row is missing {missing}")

    return Case(
        case_id=str(row["case_id"]),
        decision_id=str(row["decision_id"]),
        semantic_context=str(row.get("semantic_context", "")),
        triage=AutomatedTriage(
            selection_reason=str(row.get("selection_reason", "unknown")),
            earliest_likely_layer=str(row.get("earliest_likely_layer", "unknown")),
            source_version=str(row.get("case_bank_version", "unknown")),
            detail={
                key: row[key]
                for key in ("episode_id", "seat", "realized_terminal")
                if key in row
            },
        ),
    )


def legal_transitions(state: CaseState) -> frozenset[CaseState]:
    """States reachable in one step from ``state``."""

    return _TRANSITIONS[state]


def summarize(cases: Iterable[Case]) -> dict[str, Any]:
    """Count cases by state, plus how many are confirmed defects."""

    by_state: dict[str, int] = {}
    confirmed = 0
    total = 0
    for case in cases:
        total += 1
        by_state[case.state.value] = by_state.get(case.state.value, 0) + 1
        if case.confirmed_defect:
            confirmed += 1
    return {
        "lifecycle_version": CASE_LIFECYCLE_VERSION,
        "total": total,
        "by_state": dict(sorted(by_state.items())),
        "confirmed_defects": confirmed,
    }


__all__ = [
    "CASE_LIFECYCLE_VERSION",
    "GATE_STATES",
    "TERMINAL_STATES",
    "Adjudication",
    "AutomatedTriage",
    "Case",
    "CaseLifecycleError",
    "CaseState",
    "GateResult",
    "LifecycleEvent",
    "case_from_case_bank_row",
    "legal_transitions",
    "summarize",
]
