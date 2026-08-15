"""A scoped, falsifiable claim about how the game should be played.

The unit of strategic intelligence is not "option 4 wins 3% more often".  That
sentence has no scope, no mechanism, and no way to be wrong usefully.  A
strategy record instead says:

    In *this kind of position*, with *this kind of deck*, against *this kind of
    threat*, prefer *this action* over *these alternatives* -- supported by
    *this much* evidence at *this rung* of the ladder, and known to reverse in
    *these* contexts.

The exceptions matter as much as the rule.  A pattern that reverses against a
particular threat is more useful than one that never mentions the reversal,
because the reversal is where a naive implementation would do damage.

Two invariants are enforced here:

1. A record cannot claim a rung its evidence cannot reach.  Replay evidence
   tops out at ``HELD_OUT_PREDICTIVE`` no matter how many games it covers; only
   a controlled experiment reaches ``SIMULATOR_VALIDATED``.
2. Scope must be structural.  A record scoped to a named deck is rejected --
   the repo's design rule is that a pattern found in one archetype is encoded
   through its mechanics and ``DeckProfile``, never a deck-name branch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .authority import EvidenceKind, tier_ceiling
from .fingerprint import canonical_fingerprint
from .tiers import EvidenceTier

STRATEGY_RECORD_VERSION = "evidence-strategy-record.v1"


class StrategyRecordError(ValueError):
    """Raised when a strategy record is internally inconsistent."""


@dataclass(frozen=True, kw_only=True)
class Support:
    """How much evidence stands behind the claim, and how consistent it is."""

    #: Decisions matching the context predicate.
    sample_size: int
    #: Distinct policy instances contributing, so one prolific bot cannot
    #: masquerade as a consensus.
    distinct_policy_instances: int
    #: Share of matching decisions from the strong cohort, if strength was
    #: estimated. ``None`` means the sample was not strength-conditioned, which
    #: is itself worth recording -- a pooled sample averages strong and weak.
    expert_fraction: float | None = None
    #: Shannon entropy of the observed action distribution, in bits.
    action_entropy: float | None = None
    #: Share choosing the preferred action.
    consensus_rate: float | None = None

    def __post_init__(self) -> None:
        if self.sample_size < 0 or self.distinct_policy_instances < 0:
            raise StrategyRecordError("support counts must be non-negative")
        if self.distinct_policy_instances > self.sample_size:
            raise StrategyRecordError(
                "distinct policy instances cannot exceed sample size"
            )
        for name, value in (
            ("expert_fraction", self.expert_fraction),
            ("consensus_rate", self.consensus_rate),
        ):
            if value is not None and not 0.0 <= value <= 1.0:
                raise StrategyRecordError(f"{name} must lie in [0, 1]")

    def to_data(self) -> dict[str, Any]:
        return {
            "sample_size": self.sample_size,
            "distinct_policy_instances": self.distinct_policy_instances,
            "expert_fraction": self.expert_fraction,
            "action_entropy": self.action_entropy,
            "consensus_rate": self.consensus_rate,
        }


@dataclass(frozen=True, kw_only=True)
class Effect:
    """The measured difference the preferred action is associated with."""

    #: What was measured, e.g. "win_rate", "turns_to_first_prize".
    metric: str
    #: Point estimate of preferred minus alternative.
    delta: float
    #: Inclusive 95% interval. An interval spanning zero is allowed and
    #: informative -- it is how a record honestly reports "no detectable effect".
    ci_low: float
    ci_high: float

    def __post_init__(self) -> None:
        if self.ci_low > self.ci_high:
            raise StrategyRecordError("ci_low must not exceed ci_high")
        if not self.ci_low <= self.delta <= self.ci_high:
            raise StrategyRecordError("delta must lie inside its confidence interval")

    @property
    def excludes_zero(self) -> bool:
        return self.ci_low > 0.0 or self.ci_high < 0.0

    def to_data(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "delta": self.delta,
            "ci95": [self.ci_low, self.ci_high],
            "excludes_zero": self.excludes_zero,
        }


@dataclass(frozen=True, kw_only=True)
class Exception_:
    """A context where the claim weakens or reverses."""

    #: Structural description of where it fails.
    context: str
    #: What happens instead.
    observed: str
    #: Whether the preference actually inverts, versus merely washing out.
    reverses: bool = False

    def to_data(self) -> dict[str, Any]:
        return {
            "context": self.context,
            "observed": self.observed,
            "reverses": self.reverses,
        }


@dataclass(frozen=True, kw_only=True)
class Scope:
    """Where the claim is asserted to hold.

    Every field is structural. There is deliberately no ``deck_name``: the
    design rule is that a pattern is expressed through mechanics and deck
    capability, so that it generalizes and so that no planner ends up
    dispatching on an archetype label.
    """

    #: Mechanic roles the acting deck must provide.
    required_roles: tuple[str, ...] = ()
    #: Structural deck capability conditions.
    deck_conditions: tuple[str, ...] = ()
    #: Opponent-side conditions (threat present, archetype capability).
    opponent_conditions: tuple[str, ...] = ()
    #: Game phase(s) it applies to.
    phases: tuple[str, ...] = ()
    #: CABT prompt identity, e.g. "MAIN/MAIN".
    prompt_contexts: tuple[str, ...] = ()

    _FORBIDDEN_FRAGMENTS = ("deck_name", "deck_id", "archetype_id", "deck_fingerprint")

    def __post_init__(self) -> None:
        for group in (
            self.required_roles,
            self.deck_conditions,
            self.opponent_conditions,
            self.prompt_contexts,
        ):
            for item in group:
                lowered = item.lower()
                for fragment in self._FORBIDDEN_FRAGMENTS:
                    if fragment in lowered:
                        raise StrategyRecordError(
                            f"scope condition {item!r} names {fragment}; scope must "
                            "be structural (mechanic roles and deck capability), "
                            "never a deck identity"
                        )

    def to_data(self) -> dict[str, Any]:
        return {
            "required_roles": list(self.required_roles),
            "deck_conditions": list(self.deck_conditions),
            "opponent_conditions": list(self.opponent_conditions),
            "phases": list(self.phases),
            "prompt_contexts": list(self.prompt_contexts),
        }


@dataclass(frozen=True, kw_only=True)
class StrategyRecord:
    """One scoped strategic claim with its support and its limits."""

    record_id: str
    #: One-sentence statement of the claim, in mechanism terms.
    claim: str
    #: Structural predicate describing the position.
    context_predicate: str
    #: The semantic action preferred when the predicate holds.
    preferred_action: str
    #: Actions it was compared against.
    alternatives: tuple[str, ...]
    scope: Scope
    support: Support
    effects: tuple[Effect, ...] = ()
    exceptions: tuple[Exception_, ...] = ()
    tier: EvidenceTier = EvidenceTier.DESCRIPTIVE
    supporting_evidence: tuple[EvidenceKind, ...] = ()
    #: Free-form pointers to the artifacts this was derived from.
    provenance: Mapping[str, Any] = field(default_factory=dict)
    record_version: str = STRATEGY_RECORD_VERSION

    def __post_init__(self) -> None:
        if not self.claim.strip():
            raise StrategyRecordError("a strategy record needs a claim")
        if not self.alternatives:
            raise StrategyRecordError(
                "a preference is only meaningful against stated alternatives"
            )
        if self.preferred_action in self.alternatives:
            raise StrategyRecordError(
                "the preferred action must not also be listed as an alternative"
            )
        if not self.supporting_evidence:
            raise StrategyRecordError("a strategy record needs supporting evidence")

        ceiling = max(
            (tier_ceiling(kind) for kind in self.supporting_evidence),
            key=lambda tier: tier.rank,
        )
        if self.tier.rank > ceiling.rank:
            kinds = ", ".join(kind.value for kind in self.supporting_evidence)
            raise StrategyRecordError(
                f"cannot claim {self.tier.value} from ({kinds}); that evidence "
                f"reaches at most {ceiling.value}. Reaching a higher rung "
                "requires a controlled experiment, not more observations."
            )

    @property
    def reversing_exceptions(self) -> tuple[Exception_, ...]:
        return tuple(item for item in self.exceptions if item.reverses)

    @property
    def is_actionable(self) -> bool:
        """Whether this record may justify changing how the agent plays."""

        return self.tier.is_causal

    def to_data(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "claim": self.claim,
            "context_predicate": self.context_predicate,
            "preferred_action": self.preferred_action,
            "alternatives": list(self.alternatives),
            "scope": self.scope.to_data(),
            "support": self.support.to_data(),
            "effects": [effect.to_data() for effect in self.effects],
            "exceptions": [item.to_data() for item in self.exceptions],
            "tier": self.tier.value,
            "supporting_evidence": [kind.value for kind in self.supporting_evidence],
            "provenance": dict(self.provenance),
            "record_version": self.record_version,
        }

    @property
    def fingerprint(self) -> str:
        return canonical_fingerprint(self.to_data())


def rank_for_experiments(
    records: Sequence[StrategyRecord], *, limit: int | None = None
) -> tuple[StrategyRecord, ...]:
    """Order records by how much a simulator experiment would tell us.

    Prefers claims that are not yet causal (an experiment would move them),
    with a real measured effect, broad support across distinct policy
    instances, and known exceptions -- a rule with a documented reversal is
    worth testing precisely because a naive implementation would get it wrong.
    """

    def key(record: StrategyRecord) -> tuple:
        return (
            record.tier.is_causal,  # already-causal records sort last
            -len(record.reversing_exceptions),
            -sum(1 for effect in record.effects if effect.excludes_zero),
            -record.support.distinct_policy_instances,
            -record.support.sample_size,
            record.record_id,
        )

    ordered = tuple(sorted(records, key=key))
    return ordered if limit is None else ordered[:limit]


__all__ = [
    "STRATEGY_RECORD_VERSION",
    "Effect",
    "Exception_",
    "Scope",
    "StrategyRecord",
    "StrategyRecordError",
    "Support",
    "rank_for_experiments",
]
