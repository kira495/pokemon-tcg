from __future__ import annotations

import pytest

from pokemon_tcg_ai.evidence.authority import EvidenceKind
from pokemon_tcg_ai.evidence.strategy_record import (
    Effect,
    Exception_,
    Scope,
    StrategyRecord,
    StrategyRecordError,
    Support,
    rank_for_experiments,
)
from pokemon_tcg_ai.evidence.tiers import EvidenceTier


def _scope() -> Scope:
    return Scope(
        required_roles=("gust",),
        deck_conditions=("has_bench_attacker",),
        opponent_conditions=("active_unlikely_to_survive_reply",),
        phases=("turn",),
        prompt_contexts=("MAIN/MAIN",),
    )


def _record(**overrides) -> StrategyRecord:
    kwargs = dict(
        record_id="sr-1",
        claim="Attach to the bench attacker when the active will not survive.",
        context_predicate="attacker_ready and bench_attacker_viable",
        preferred_action="attach_to_bench_attacker",
        alternatives=("attach_to_active",),
        scope=_scope(),
        support=Support(
            sample_size=800,
            distinct_policy_instances=40,
            expert_fraction=0.7,
            consensus_rate=0.66,
        ),
        supporting_evidence=(EvidenceKind.REPLAY_BC,),
        tier=EvidenceTier.DESCRIPTIVE,
    )
    kwargs.update(overrides)
    return StrategyRecord(**kwargs)


def test_record_fingerprints_and_serializes() -> None:
    record = _record()
    assert len(record.fingerprint) == 64
    assert record.to_data()["preferred_action"] == "attach_to_bench_attacker"


def test_claim_needs_alternatives() -> None:
    with pytest.raises(StrategyRecordError, match="alternatives"):
        _record(alternatives=())


def test_preferred_action_cannot_also_be_an_alternative() -> None:
    with pytest.raises(StrategyRecordError, match="must not also be listed"):
        _record(alternatives=("attach_to_bench_attacker",))


def test_record_needs_supporting_evidence() -> None:
    with pytest.raises(StrategyRecordError, match="supporting evidence"):
        _record(supporting_evidence=())


def test_cannot_claim_a_rung_the_evidence_cannot_reach() -> None:
    """The load-bearing invariant: replays never yield a causal claim."""

    with pytest.raises(StrategyRecordError, match="reaches at most"):
        _record(
            supporting_evidence=(EvidenceKind.REPLAY_BC, EvidenceKind.REPLAY_VALUE),
            tier=EvidenceTier.SIMULATOR_VALIDATED,
        )


def test_controlled_evidence_unlocks_the_causal_rung() -> None:
    record = _record(
        supporting_evidence=(
            EvidenceKind.REPLAY_BC,
            EvidenceKind.COUNTERFACTUAL_EXPERIMENT,
        ),
        tier=EvidenceTier.SIMULATOR_VALIDATED,
    )
    assert record.is_actionable


def test_observational_records_are_not_actionable() -> None:
    assert not _record(tier=EvidenceTier.HELD_OUT_PREDICTIVE).is_actionable


def test_scope_rejects_deck_identity_conditioning() -> None:
    """A pattern must be encoded through mechanics, not a deck label."""

    for bad in ("deck_name == 'Festival Lead'", "archetype_id:12", "deck_fingerprint=ab"):
        with pytest.raises(StrategyRecordError, match="must be structural"):
            Scope(deck_conditions=(bad,))


def test_support_counts_are_validated() -> None:
    with pytest.raises(StrategyRecordError, match="non-negative"):
        Support(sample_size=-1, distinct_policy_instances=0)
    with pytest.raises(StrategyRecordError, match="cannot exceed"):
        Support(sample_size=5, distinct_policy_instances=6)
    with pytest.raises(StrategyRecordError, match=r"\[0, 1\]"):
        Support(sample_size=5, distinct_policy_instances=1, expert_fraction=1.5)


def test_effect_interval_must_contain_its_estimate() -> None:
    with pytest.raises(StrategyRecordError, match="ci_low must not exceed"):
        Effect(metric="win_rate", delta=0.0, ci_low=0.2, ci_high=0.1)
    with pytest.raises(StrategyRecordError, match="inside its confidence interval"):
        Effect(metric="win_rate", delta=0.5, ci_low=0.0, ci_high=0.1)


def test_effect_reports_whether_it_excludes_zero() -> None:
    assert Effect(metric="w", delta=0.05, ci_low=0.01, ci_high=0.09).excludes_zero
    assert not Effect(metric="w", delta=0.01, ci_low=-0.02, ci_high=0.04).excludes_zero


def test_reversing_exceptions_are_surfaced() -> None:
    record = _record(
        exceptions=(
            Exception_(context="opponent has gust", observed="washes out"),
            Exception_(
                context="single-prize attacker", observed="inverts", reverses=True
            ),
        )
    )
    assert len(record.exceptions) == 2
    assert len(record.reversing_exceptions) == 1


def test_ranking_prefers_testable_claims_with_known_reversals() -> None:
    plain = _record(record_id="plain")
    reversing = _record(
        record_id="reversing",
        exceptions=(Exception_(context="c", observed="inverts", reverses=True),),
    )
    already_causal = _record(
        record_id="causal",
        supporting_evidence=(EvidenceKind.COUNTERFACTUAL_EXPERIMENT,),
        tier=EvidenceTier.SIMULATOR_VALIDATED,
        exceptions=(Exception_(context="c", observed="inverts", reverses=True),),
    )
    ordered = rank_for_experiments([plain, already_causal, reversing])
    assert [record.record_id for record in ordered] == [
        "reversing",
        "plain",
        "causal",
    ]
    assert rank_for_experiments([plain, reversing], limit=1)[0].record_id == "reversing"
