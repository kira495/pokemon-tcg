from __future__ import annotations

import pytest

from pokemon_tcg_ai.evidence.authority import (
    AuthorityLevel,
    EvidenceContractError,
    EvidenceKind,
    EvidenceUse,
    authority_level,
    authorize,
    justifies_promotion,
    require_authority,
    tier_ceiling,
)
from pokemon_tcg_ai.evidence.tiers import EvidenceTier

REPLAY_KINDS = (
    EvidenceKind.REPLAY_BC,
    EvidenceKind.REPLAY_VALUE,
    EvidenceKind.REPLAY_AGGREGATE,
)


def test_every_kind_has_a_level_and_ceiling() -> None:
    for kind in EvidenceKind:
        assert isinstance(authority_level(kind), AuthorityLevel)
        assert isinstance(tier_ceiling(kind), EvidenceTier)


def test_every_pair_is_decided_with_a_reason() -> None:
    """No (kind, use) pair may be silently undecided or unexplained."""

    for kind in EvidenceKind:
        for use in EvidenceUse:
            verdict = authorize(kind, use)
            assert verdict.kind is kind
            assert verdict.use is use
            assert verdict.reason.strip(), f"{kind}/{use} has no reason"


@pytest.mark.parametrize("kind", REPLAY_KINDS)
def test_replay_evidence_cannot_define_correctness(kind: EvidenceKind) -> None:
    """The core rule: a recorded game shows a choice, not a correct choice."""

    verdict = authorize(kind, EvidenceUse.DEFINE_CORRECTNESS)
    assert not verdict.permitted
    with pytest.raises(EvidenceContractError):
        require_authority(kind, EvidenceUse.DEFINE_CORRECTNESS)


@pytest.mark.parametrize("kind", REPLAY_KINDS)
def test_replay_evidence_cannot_justify_promotion(kind: EvidenceKind) -> None:
    assert not authorize(kind, EvidenceUse.JUSTIFY_PROMOTION).permitted


@pytest.mark.parametrize("kind", REPLAY_KINDS)
def test_replay_evidence_never_reaches_the_causal_rung(kind: EvidenceKind) -> None:
    """More observations never turn an association into a cause."""

    assert not tier_ceiling(kind).is_causal


def test_only_semantic_cases_define_correctness() -> None:
    allowed = {
        kind
        for kind in EvidenceKind
        if authorize(kind, EvidenceUse.DEFINE_CORRECTNESS).permitted
    }
    assert allowed == {EvidenceKind.SEMANTIC_CASE}


def test_shadow_localizes_but_does_not_judge() -> None:
    """Shadowing shows our heuristic diverged, not that it was wrong."""

    assert authorize(
        EvidenceKind.HEURISTIC_SHADOW, EvidenceUse.LOCALIZE_DEFECT
    ).permitted
    assert not authorize(
        EvidenceKind.HEURISTIC_SHADOW, EvidenceUse.DEFINE_CORRECTNESS
    ).permitted
    assert not authorize(
        EvidenceKind.HEURISTIC_SHADOW, EvidenceUse.JUSTIFY_PROMOTION
    ).permitted


def test_shadow_may_not_feed_a_prior() -> None:
    """Training on our own current output is a feedback loop."""

    assert not authorize(
        EvidenceKind.HEURISTIC_SHADOW, EvidenceUse.CALIBRATE_PRIOR
    ).permitted


def test_promotion_requires_controlled_evidence() -> None:
    stacked = [
        EvidenceKind.REPLAY_BC,
        EvidenceKind.REPLAY_VALUE,
        EvidenceKind.REPLAY_AGGREGATE,
        EvidenceKind.HEURISTIC_SHADOW,
        EvidenceKind.LIVE_SEARCH_TRACE,
    ]
    verdict = justifies_promotion(stacked)
    assert not verdict.permitted
    assert "experiment" in verdict.reason


@pytest.mark.parametrize(
    "kind",
    [
        EvidenceKind.ARENA_OUTCOME,
        EvidenceKind.COUNTERFACTUAL_EXPERIMENT,
        EvidenceKind.SEMANTIC_CASE,
    ],
)
def test_controlled_or_adjudicated_evidence_carries_promotion(
    kind: EvidenceKind,
) -> None:
    assert justifies_promotion([EvidenceKind.REPLAY_BC, kind]).permitted


def test_promotion_with_no_evidence_is_refused() -> None:
    assert not justifies_promotion([]).permitted


def test_authorization_require_is_silent_when_permitted() -> None:
    require_authority(EvidenceKind.REPLAY_BC, EvidenceUse.PRIORITIZE_REVIEW)
