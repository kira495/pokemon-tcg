"""What each kind of evidence is allowed to be used for.

``docs/architecture.md`` already states the governing rule:

    Replay results are observational evidence; they do not establish
    counterfactual action quality and do not become live hidden-state inputs.

That sentence is correct and, until now, unenforced -- nothing stopped a replay
correlation from being written up as a strategic fact and shipped.  This module
turns it into a contract.

The shape of the problem: a recorded ladder game shows one action being taken
and one outcome following it.  It never shows what the *other* action would have
done, and the agents in the corpus are not a random sample -- they differ by
deck, skill, seat and meta period.  So replay evidence is genuinely excellent at
*finding* things to investigate and genuinely incapable of *settling* them.
Different evidence kinds fail in different ways, so each one gets an explicit
list of permitted uses and, more importantly, forbidden ones carrying the reason
they are forbidden.  The reasons are the durable part: they are the argument, so
a future reader can disagree with them on purpose rather than by accident.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Mapping

from .tiers import EvidenceTier


class EvidenceContractError(ValueError):
    """Raised when evidence is used outside its declared authority."""


class EvidenceKind(str, Enum):
    """A source of evidence about how the game should be played."""

    #: Recorded ladder action labels -- what some agent actually selected.
    REPLAY_BC = "replay_bc"
    #: Observational trajectory/terminal labels from recorded games.
    REPLAY_VALUE = "replay_value"
    #: Aggregate replay distributions (deck, matchup, decision, tempo atlases).
    REPLAY_AGGREGATE = "replay_aggregate"
    #: Our unchanged heuristic re-run offline against recorded observations.
    HEURISTIC_SHADOW = "heuristic_shadow"
    #: Adjudicated decision-lab / effect cases with a reviewed expected answer.
    SEMANTIC_CASE = "semantic_case"
    #: Traces emitted by our own live search.
    LIVE_SEARCH_TRACE = "live_search_trace"
    #: Controlled, seat-swapped arena games between policy arms.
    ARENA_OUTCOME = "arena_outcome"
    #: A controlled in-simulator A/B from one captured root position.
    COUNTERFACTUAL_EXPERIMENT = "counterfactual_experiment"


class AuthorityLevel(str, Enum):
    """How much weight a kind of evidence can bear."""

    #: An association observed in games we did not control.
    CORRELATIONAL = "correlational"
    #: A faithful reproduction of our own system's behaviour.  Says what we did,
    #: never what was right.
    DIAGNOSTIC = "diagnostic"
    #: A reviewed judgement about what the rules or correct play require.
    ADJUDICATED = "adjudicated"
    #: An experiment where we chose the intervention.
    CONTROLLED = "controlled"


class EvidenceUse(str, Enum):
    """Something someone might do on the strength of a piece of evidence."""

    #: Rank what a human or agent looks at next.
    PRIORITIZE_REVIEW = "prioritize_review"
    #: Emit a candidate case, fixture, or experiment to run.
    GENERATE_HYPOTHESIS = "generate_hypothesis"
    #: Attribute a failure to a specific layer of our own stack.
    LOCALIZE_DEFECT = "localize_defect"
    #: Train or weight a soft, overridable advisory signal.
    CALIBRATE_PRIOR = "calibrate_prior"
    #: Make a claim about the field or the meta.
    ESTABLISH_META_TREND = "establish_meta_trend"
    #: Assert what the correct action in a position *is*.
    DEFINE_CORRECTNESS = "define_correctness"
    #: Authorize shipping a behaviour change.
    JUSTIFY_PROMOTION = "justify_promotion"


AUTHORITY_MAP_VERSION = "evidence-authority.v1"


@dataclass(frozen=True, kw_only=True)
class Authorization:
    """The verdict on one (kind, use) pair."""

    kind: EvidenceKind
    use: EvidenceUse
    permitted: bool
    reason: str

    def require(self) -> None:
        """Raise :class:`EvidenceContractError` when not permitted."""

        if not self.permitted:
            raise EvidenceContractError(
                f"{self.kind.value} may not be used to {self.use.value}: {self.reason}"
            )


_LEVELS: Mapping[EvidenceKind, AuthorityLevel] = {
    EvidenceKind.REPLAY_BC: AuthorityLevel.CORRELATIONAL,
    EvidenceKind.REPLAY_VALUE: AuthorityLevel.CORRELATIONAL,
    EvidenceKind.REPLAY_AGGREGATE: AuthorityLevel.CORRELATIONAL,
    EvidenceKind.HEURISTIC_SHADOW: AuthorityLevel.DIAGNOSTIC,
    EvidenceKind.LIVE_SEARCH_TRACE: AuthorityLevel.DIAGNOSTIC,
    EvidenceKind.SEMANTIC_CASE: AuthorityLevel.ADJUDICATED,
    EvidenceKind.ARENA_OUTCOME: AuthorityLevel.CONTROLLED,
    EvidenceKind.COUNTERFACTUAL_EXPERIMENT: AuthorityLevel.CONTROLLED,
}

#: The ceiling each kind can reach on the evidence ladder no matter how much of
#: it is collected.  More replays make an association tighter, never causal.
_TIER_CEILINGS: Mapping[EvidenceKind, EvidenceTier] = {
    EvidenceKind.REPLAY_BC: EvidenceTier.HELD_OUT_PREDICTIVE,
    EvidenceKind.REPLAY_VALUE: EvidenceTier.HELD_OUT_PREDICTIVE,
    EvidenceKind.REPLAY_AGGREGATE: EvidenceTier.HELD_OUT_PREDICTIVE,
    EvidenceKind.HEURISTIC_SHADOW: EvidenceTier.DESCRIPTIVE,
    EvidenceKind.LIVE_SEARCH_TRACE: EvidenceTier.DESCRIPTIVE,
    EvidenceKind.SEMANTIC_CASE: EvidenceTier.SIMULATOR_VALIDATED,
    EvidenceKind.ARENA_OUTCOME: EvidenceTier.SIMULATOR_VALIDATED,
    EvidenceKind.COUNTERFACTUAL_EXPERIMENT: EvidenceTier.SIMULATOR_VALIDATED,
}

_PERMITTED: Mapping[EvidenceKind, frozenset[EvidenceUse]] = {
    EvidenceKind.REPLAY_BC: frozenset(
        {
            EvidenceUse.PRIORITIZE_REVIEW,
            EvidenceUse.GENERATE_HYPOTHESIS,
            EvidenceUse.CALIBRATE_PRIOR,
            EvidenceUse.ESTABLISH_META_TREND,
        }
    ),
    EvidenceKind.REPLAY_VALUE: frozenset(
        {
            EvidenceUse.PRIORITIZE_REVIEW,
            EvidenceUse.GENERATE_HYPOTHESIS,
            EvidenceUse.CALIBRATE_PRIOR,
            EvidenceUse.ESTABLISH_META_TREND,
        }
    ),
    EvidenceKind.REPLAY_AGGREGATE: frozenset(
        {
            EvidenceUse.PRIORITIZE_REVIEW,
            EvidenceUse.GENERATE_HYPOTHESIS,
            EvidenceUse.ESTABLISH_META_TREND,
        }
    ),
    EvidenceKind.HEURISTIC_SHADOW: frozenset(
        {
            EvidenceUse.PRIORITIZE_REVIEW,
            EvidenceUse.GENERATE_HYPOTHESIS,
            EvidenceUse.LOCALIZE_DEFECT,
        }
    ),
    EvidenceKind.LIVE_SEARCH_TRACE: frozenset(
        {
            EvidenceUse.PRIORITIZE_REVIEW,
            EvidenceUse.GENERATE_HYPOTHESIS,
            EvidenceUse.LOCALIZE_DEFECT,
        }
    ),
    EvidenceKind.SEMANTIC_CASE: frozenset(
        {
            EvidenceUse.PRIORITIZE_REVIEW,
            EvidenceUse.GENERATE_HYPOTHESIS,
            EvidenceUse.LOCALIZE_DEFECT,
            EvidenceUse.DEFINE_CORRECTNESS,
            EvidenceUse.JUSTIFY_PROMOTION,
        }
    ),
    EvidenceKind.ARENA_OUTCOME: frozenset(
        {
            EvidenceUse.PRIORITIZE_REVIEW,
            EvidenceUse.GENERATE_HYPOTHESIS,
            EvidenceUse.JUSTIFY_PROMOTION,
        }
    ),
    EvidenceKind.COUNTERFACTUAL_EXPERIMENT: frozenset(
        {
            EvidenceUse.PRIORITIZE_REVIEW,
            EvidenceUse.GENERATE_HYPOTHESIS,
            EvidenceUse.LOCALIZE_DEFECT,
            EvidenceUse.JUSTIFY_PROMOTION,
        }
    ),
}

#: Why a given use is refused.  Keyed most-specific first; a kind without an
#: entry for a use falls back to its authority level's generic reason.
_REFUSALS: Mapping[tuple[EvidenceKind, EvidenceUse], str] = {
    (EvidenceKind.REPLAY_BC, EvidenceUse.DEFINE_CORRECTNESS): (
        "a recorded action shows what one agent chose, not what was correct; "
        "even strong agents misplay, and the corpus is not a random sample"
    ),
    (EvidenceKind.REPLAY_BC, EvidenceUse.JUSTIFY_PROMOTION): (
        "imitating the ladder pool reproduces its mistakes and its meta; "
        "promotion needs an experiment we controlled"
    ),
    (EvidenceKind.REPLAY_BC, EvidenceUse.LOCALIZE_DEFECT): (
        "disagreeing with a recorded action locates a difference, not a defect; "
        "use heuristic shadow to attribute it to one of our layers"
    ),
    (EvidenceKind.REPLAY_VALUE, EvidenceUse.DEFINE_CORRECTNESS): (
        "trajectory labels are observational: the replay only shows what "
        "followed the action that was taken, never the counterfactual"
    ),
    (EvidenceKind.REPLAY_VALUE, EvidenceUse.JUSTIFY_PROMOTION): (
        "outcome association is confounded by deck, opponent strength, seat and "
        "meta period; it cannot carry a causal claim"
    ),
    (EvidenceKind.REPLAY_VALUE, EvidenceUse.LOCALIZE_DEFECT): (
        "an outcome label says a game was lost, not which decision lost it"
    ),
    (EvidenceKind.REPLAY_AGGREGATE, EvidenceUse.DEFINE_CORRECTNESS): (
        "a distribution over what the field does is a description of the field"
    ),
    (EvidenceKind.REPLAY_AGGREGATE, EvidenceUse.JUSTIFY_PROMOTION): (
        "aggregates cannot be paired to a controlled alternative"
    ),
    (EvidenceKind.REPLAY_AGGREGATE, EvidenceUse.CALIBRATE_PRIOR): (
        "pooled distributions average strong and weak agents together; "
        "calibrate from a strength-conditioned view instead"
    ),
    (EvidenceKind.REPLAY_AGGREGATE, EvidenceUse.LOCALIZE_DEFECT): (
        "an aggregate has no decision to attribute a defect to"
    ),
    (EvidenceKind.HEURISTIC_SHADOW, EvidenceUse.DEFINE_CORRECTNESS): (
        "shadowing shows our heuristic diverged from a recorded action; it does "
        "not show which of the two was right -- that requires adjudication"
    ),
    (EvidenceKind.HEURISTIC_SHADOW, EvidenceUse.JUSTIFY_PROMOTION): (
        "a shadow replays our own policy against fixed observations; nothing "
        "about the game was varied, so nothing was tested"
    ),
    (EvidenceKind.HEURISTIC_SHADOW, EvidenceUse.CALIBRATE_PRIOR): (
        "training on our own current output is a feedback loop, not evidence"
    ),
    (EvidenceKind.HEURISTIC_SHADOW, EvidenceUse.ESTABLISH_META_TREND): (
        "shadow output describes our agent, not the field"
    ),
    (EvidenceKind.LIVE_SEARCH_TRACE, EvidenceUse.DEFINE_CORRECTNESS): (
        "a trace is authoritative about what search did and why, not about "
        "whether the rules make that the right play"
    ),
    (EvidenceKind.LIVE_SEARCH_TRACE, EvidenceUse.JUSTIFY_PROMOTION): (
        "a trace records one decision; promotion needs outcomes across a "
        "controlled, seat-balanced schedule"
    ),
    (EvidenceKind.LIVE_SEARCH_TRACE, EvidenceUse.CALIBRATE_PRIOR): (
        "distilling a prior from live traces is permitted only through the "
        "authenticated trace-dataset bridge, which enforces root and feature "
        "parity; it is not a free-form use of trace evidence"
    ),
    (EvidenceKind.LIVE_SEARCH_TRACE, EvidenceUse.ESTABLISH_META_TREND): (
        "our own search traces describe our agent, not the field"
    ),
    (EvidenceKind.SEMANTIC_CASE, EvidenceUse.CALIBRATE_PRIOR): (
        "cases are a small hand-reviewed set chosen for being hard; fitting a "
        "prior to them would train on a deliberately unrepresentative sample"
    ),
    (EvidenceKind.SEMANTIC_CASE, EvidenceUse.ESTABLISH_META_TREND): (
        "cases are authored, not sampled from the field"
    ),
    (EvidenceKind.ARENA_OUTCOME, EvidenceUse.DEFINE_CORRECTNESS): (
        "winning more games shows an arm is better overall, not that any "
        "particular action in them was correct"
    ),
    (EvidenceKind.ARENA_OUTCOME, EvidenceUse.LOCALIZE_DEFECT): (
        "an end-to-end win rate is a symptom; diagnose it at the narrower gate "
        "that owns the suspected layer"
    ),
    (EvidenceKind.ARENA_OUTCOME, EvidenceUse.CALIBRATE_PRIOR): (
        "arena games are the promotion evidence; training on them would leave "
        "no independent set to promote against"
    ),
    (EvidenceKind.ARENA_OUTCOME, EvidenceUse.ESTABLISH_META_TREND): (
        "the arena roster is pinned by us and is not the field"
    ),
    (EvidenceKind.COUNTERFACTUAL_EXPERIMENT, EvidenceUse.DEFINE_CORRECTNESS): (
        "an experiment shows one action scored better from one position under "
        "one horizon; correctness is a rules question settled by adjudication"
    ),
    (EvidenceKind.COUNTERFACTUAL_EXPERIMENT, EvidenceUse.CALIBRATE_PRIOR): (
        "experiment roots are selected for being interesting, so they are a "
        "biased training sample"
    ),
    (EvidenceKind.COUNTERFACTUAL_EXPERIMENT, EvidenceUse.ESTABLISH_META_TREND): (
        "a controlled experiment describes the game, not the field playing it"
    ),
}

_LEVEL_REFUSALS: Mapping[AuthorityLevel, str] = {
    AuthorityLevel.CORRELATIONAL: (
        "correlational evidence comes from games we did not control"
    ),
    AuthorityLevel.DIAGNOSTIC: (
        "diagnostic evidence reproduces our own behaviour and judges nothing"
    ),
    AuthorityLevel.ADJUDICATED: "adjudicated evidence is a reviewed judgement",
    AuthorityLevel.CONTROLLED: "controlled evidence is an outcome measurement",
}


def authority_level(kind: EvidenceKind) -> AuthorityLevel:
    """Return the weight class of ``kind``."""

    return _LEVELS[kind]


def tier_ceiling(kind: EvidenceKind) -> EvidenceTier:
    """Highest ladder rung ``kind`` can reach regardless of sample size."""

    return _TIER_CEILINGS[kind]


def authorize(kind: EvidenceKind, use: EvidenceUse) -> Authorization:
    """Decide whether ``kind`` may be used to ``use``."""

    permitted = use in _PERMITTED[kind]
    if permitted:
        reason = f"{kind.value} is {_LEVELS[kind].value} evidence and supports this use"
    else:
        reason = _REFUSALS.get(
            (kind, use), _LEVEL_REFUSALS[_LEVELS[kind]]
        )
    return Authorization(kind=kind, use=use, permitted=permitted, reason=reason)


def require_authority(kind: EvidenceKind, use: EvidenceUse) -> None:
    """Raise unless ``kind`` may be used to ``use``."""

    authorize(kind, use).require()


def justifies_promotion(kinds: Iterable[EvidenceKind]) -> Authorization:
    """Whether a body of evidence may authorize a behaviour change.

    Promotion needs at least one kind we actually controlled.  A stack of
    correlational and diagnostic evidence, however tall, never becomes an
    experiment -- that is precisely the failure this contract exists to stop.
    """

    supplied = tuple(dict.fromkeys(kinds))
    if not supplied:
        return Authorization(
            kind=EvidenceKind.REPLAY_BC,
            use=EvidenceUse.JUSTIFY_PROMOTION,
            permitted=False,
            reason="no evidence was supplied",
        )
    controlling = [
        kind for kind in supplied if EvidenceUse.JUSTIFY_PROMOTION in _PERMITTED[kind]
    ]
    if controlling:
        names = ", ".join(kind.value for kind in controlling)
        return Authorization(
            kind=controlling[0],
            use=EvidenceUse.JUSTIFY_PROMOTION,
            permitted=True,
            reason=f"promotion is carried by {names}",
        )
    names = ", ".join(kind.value for kind in supplied)
    return Authorization(
        kind=supplied[0],
        use=EvidenceUse.JUSTIFY_PROMOTION,
        permitted=False,
        reason=(
            f"none of ({names}) is controlled or adjudicated evidence; "
            "accumulating observational support does not substitute for an "
            "experiment we ran"
        ),
    )


__all__ = [
    "AUTHORITY_MAP_VERSION",
    "AuthorityLevel",
    "Authorization",
    "EvidenceContractError",
    "EvidenceKind",
    "EvidenceUse",
    "authority_level",
    "authorize",
    "justifies_promotion",
    "require_authority",
    "tier_ceiling",
]
