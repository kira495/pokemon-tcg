from __future__ import annotations

from pokemon_tcg_ai.card_db import build_card_definition_index
from pokemon_tcg_ai.effects.ir import (
    ActivationSpec,
    EffectSource,
    NoOpNode,
    SemanticEffect,
    TriggerKind,
)
from pokemon_tcg_ai.heuristics.candidates import (
    CandidateGenerationConfig,
    CandidateGenerationMode,
    candidate_id,
    generate_candidates,
    measure_candidate_recall,
    prompt_fingerprint,
    retain_role_diverse,
)
from pokemon_tcg_ai.heuristics.contracts import (
    DECK_PROFILE_SCHEMA_VERSION,
    DeckEvolutionGraph,
    DeckProfile,
    MechanicRole,
    MechanicRoleEvidence,
    RolePolarity,
    SemanticSupport,
)
from pokemon_tcg_ai.links import build_definition_link_index
from pokemon_tcg_ai.models import (
    AttackDefinition,
    CardDefinition,
    EnergyType,
    PokemonStage,
)
from pokemon_tcg_ai.observation import parse_observation


def _effect(card_id: int, attack_id: int, component_index: int = 0):
    return SemanticEffect(
        source=EffectSource(
            card_id=card_id,
            card_name="Source",
            component_kind="attack",
            component_name="Strike",
            component_index=component_index,
            attack_id=attack_id,
        ),
        activation=ActivationSpec(
            trigger=TriggerKind.ATTACK_RESOLUTION,
        ),
        body=NoOpNode(reason="test"),
        raw_text="",
        compiler_version="test",
    )


def _pokemon(
    card_id: int,
    name: str,
    *,
    attacks: tuple[AttackDefinition, ...] = (),
) -> CardDefinition:
    return CardDefinition(
        card_id=card_id,
        name=name,
        stage_label="Basic Pokemon",
        rule="",
        category="Pokemon",
        previous_stage="",
        hp=100,
        card_type="R",
        weakness="",
        resistance="",
        retreat=1,
        attacks=attacks,
        pokemon_stage_value=PokemonStage.BASIC,
        cabt_identity_fingerprint="test-catalog",
    )


def _card(card_id: int, serial: int, player: int = 0) -> dict:
    return {"id": card_id, "serial": serial, "playerIndex": player}


def _in_play(card_id: int, serial: int, player: int = 0) -> dict:
    return {
        **_card(card_id, serial, player),
        "hp": 100,
        "maxHp": 100,
        "appearThisTurn": False,
        "energies": [],
        "energyCards": [],
        "tools": [],
        "preEvolution": [],
    }


def _player(
    *,
    active: list[dict | None] | None = None,
    hand: list[dict | None] | None = None,
) -> dict:
    return {
        "active": active or [],
        "bench": [],
        "benchMax": 5,
        "hand": hand,
        "handCount": len(hand or ()),
        "deckCount": 30,
        "discard": [],
        "prize": [None] * 6,
        "poisoned": False,
        "burned": False,
        "asleep": False,
        "paralyzed": False,
        "confused": False,
    }


def _observation(
    *,
    select_type: int,
    context: int,
    minimum: int,
    maximum: int,
    options: list[dict],
    hand: list[dict | None] | None = None,
    action_count: int = 0,
) -> dict:
    return {
        "current": {
            "turn": 2,
            "turnActionCount": action_count,
            "yourIndex": 0,
            "firstPlayer": 0,
            "supporterPlayed": False,
            "stadiumPlayed": False,
            "energyAttached": False,
            "retreated": False,
            "result": -1,
            "stadium": [],
            "looking": None,
            "players": [
                _player(
                    active=[_in_play(100, 1)],
                    hand=hand,
                ),
                _player(active=[_in_play(200, 2, 1)], hand=None),
            ],
        },
        "select": {
            "type": select_type,
            "context": context,
            "minCount": minimum,
            "maxCount": maximum,
            "remainDamageCounter": 0,
            "remainEnergyCost": 0,
            "contextCard": None,
            "effect": None,
            "deck": None,
            "option": options,
        },
    }


def _definitions():
    effect = _effect(100, 11)
    attack = AttackDefinition(
        name="Strike",
        cost="{C}",
        damage="30",
        effect="",
        attack_id=11,
        card_id=100,
        component_index=0,
        cost_types=(EnergyType.COLORLESS,),
        base_damage=30,
        semantic_effects=(effect,),
    )
    cards = {
        100: _pokemon(100, "Source", attacks=(attack,)),
        200: _pokemon(200, "Target"),
        300: _pokemon(300, "Hand A"),
        301: _pokemon(301, "Hand B"),
        302: _pokemon(302, "Hand C"),
        303: _pokemon(303, "Hand D"),
    }
    card_index = build_card_definition_index(cards)
    return cards, build_definition_link_index(card_index), effect


def _parse(raw: dict):
    _, links, _ = _definitions()
    return parse_observation(raw, definition_index=links)


def _discard_prompt(*, count: int = 3, action_count: int = 0):
    hand = [_card(300 + index, 10 + index) for index in range(count)]
    return _parse(
        _observation(
            select_type=1,
            context=8,
            minimum=0,
            maximum=2,
            options=[
                {
                    "type": 3,
                    "area": 2,
                    "index": index,
                    "playerIndex": 0,
                }
                for index in range(count)
            ],
            hand=hand,
            action_count=action_count,
        )
    )


def _profile(effect: SemanticEffect) -> DeckProfile:
    cards, _, _ = _definitions()
    reference = effect.source.component_reference
    assert reference is not None
    evidence = MechanicRoleEvidence(
        role=MechanicRole.ATTACK_DAMAGE,
        source_component=reference,
        effect_ids=(effect.effect_id,),
        semantic_status=SemanticSupport.EXACT,
        confidence=1.0,
        polarity=RolePolarity.BENEFICIAL,
        ontology_version="test-ontology",
    )
    return DeckProfile(
        schema_version=DECK_PROFILE_SCHEMA_VERSION,
        deck_fingerprint="deck",
        profile_fingerprint="profile",
        definition_fingerprint="definitions",
        ontology_version="test-ontology",
        card_counts={100: 1},
        cards=(cards[100],),
        evolution_graph=DeckEvolutionGraph(
            edges=(),
            paths_by_target={100: ((100,),)},
        ),
        attack_blueprints=(),
        role_evidence=(evidence,),
        capability_sources=(),
        energy_supply=(),
        search_access=(),
        recovery_access=(),
        prize_liabilities=(),
        unknown_capabilities=(),
    )


def test_prompt_and_candidate_fingerprints_preserve_prompt_and_tuple_identity():
    parsed = _discard_prompt()
    same = _discard_prompt()
    later = _discard_prompt(action_count=1)

    fingerprint = prompt_fingerprint(parsed)
    assert fingerprint == prompt_fingerprint(same)
    assert fingerprint != prompt_fingerprint(later)
    assert candidate_id(fingerprint, (0, 1)) != candidate_id(
        fingerprint,
        (1, 0),
    )


def test_small_prompt_enumerates_every_ordered_legal_tuple_including_empty():
    parsed = _discard_prompt()
    result = generate_candidates(
        parsed,
        config=CandidateGenerationConfig(exhaustive_threshold=10),
    )

    assert result.report.mode == CandidateGenerationMode.EXHAUSTIVE
    assert result.report.legal_selection_count == 10
    assert {candidate.selected_indices for candidate in result.candidates} == {
        (),
        (0,),
        (1,),
        (2,),
        (0, 1),
        (0, 2),
        (1, 0),
        (1, 2),
        (2, 0),
        (2, 1),
    }
    prompt = parsed.actionable_prompt
    assert prompt is not None
    assert all(
        not prompt.validate_selection(candidate.selected_indices)
        for candidate in result.candidates
    )
    assert result.fallback_candidate.selected_indices == (0,)


def test_large_prompt_uses_bounded_proposals_and_offline_drop_report():
    parsed = _discard_prompt(count=4)
    result = generate_candidates(
        parsed,
        config=CandidateGenerationConfig(
            exhaustive_threshold=2,
            proposal_limit=5,
            offline_exhaustive=True,
        ),
    )

    assert result.report.mode == CandidateGenerationMode.BOUNDED
    assert result.report.legal_selection_count == 17
    # The proposal limit is soft for coverage: every option must appear in
    # at least one candidate, so the bound is limit + one per option.
    assert len(result.candidates) <= 5 + 4
    covered = {
        index
        for candidate in result.candidates
        for index in candidate.selected_indices
    }
    assert covered == {0, 1, 2, 3}
    assert len(result.report.dropped) == (
        result.report.legal_selection_count - len(result.candidates)
    )
    assert result.report.fallback_candidate_id in {
        candidate.candidate_id for candidate in result.candidates
    }
    assert all(
        drop.reason == "not_retained_by_bounded_generation"
        for drop in result.report.dropped
    )


def test_bounded_mode_covers_every_option_on_wide_prompts():
    """Options past the proposal limit still reach candidate construction."""
    parsed = _discard_prompt(count=20)
    result = generate_candidates(
        parsed,
        config=CandidateGenerationConfig(
            exhaustive_threshold=2,
            proposal_limit=8,
        ),
    )

    assert result.report.mode == CandidateGenerationMode.BOUNDED
    covered = {
        index
        for candidate in result.candidates
        for index in candidate.selected_indices
    }
    assert covered == set(range(20))


def test_prompt_specific_proposers_are_seeded_and_never_crowded_out():
    """The doc's step-2 proposal functions inject exact selection tuples."""
    parsed = _discard_prompt(count=20)

    def joint_pair_proposer(observation):
        assert observation is parsed
        return (((7, 13), "joint_discard_preserves_evolution"),)

    result = generate_candidates(
        parsed,
        config=CandidateGenerationConfig(
            exhaustive_threshold=2,
            proposal_limit=4,
            proposers=(joint_pair_proposer,),
        ),
    )

    seeded = next(
        candidate
        for candidate in result.candidates
        if candidate.selected_indices == (7, 13)
    )
    assert (
        "proposer:joint_discard_preserves_evolution"
        in seeded.generation_reasons
    )


def test_invalid_proposer_selections_are_skipped_not_fatal():
    parsed = _discard_prompt(count=20)

    def broken_proposer(_observation):
        return (
            ((99, 100), "out_of_range"),
            ((5, 5), "duplicate"),
            ((11,), "valid_single"),
        )

    result = generate_candidates(
        parsed,
        config=CandidateGenerationConfig(
            exhaustive_threshold=2,
            proposal_limit=4,
            proposers=(broken_proposer,),
        ),
    )

    selections = {
        candidate.selected_indices for candidate in result.candidates
    }
    assert (99, 100) not in selections
    assert (5, 5) not in selections
    assert (11,) in selections


def test_neutral_links_supply_roles_effect_ids_and_stable_subjects():
    _, _, effect = _definitions()
    parsed = _parse(
        _observation(
            select_type=0,
            context=0,
            minimum=1,
            maximum=1,
            options=[{"type": 13, "attackId": 11}],
        )
    )
    result = generate_candidates(parsed, deck_profile=_profile(effect))
    candidate = result.candidates[0]

    assert "option:attack" in candidate.role_tags
    assert MechanicRole.ATTACK_DAMAGE.value in candidate.role_tags
    assert candidate.semantic_effect_ids == (effect.effect_id,)
    assert candidate.source_components == (
        effect.source.component_reference,
    )
    assert candidate.subject_references[0].card_id == 100
    assert candidate.subject_references[0].serial == 1
    assert not candidate.unknown_semantics


def test_unknown_candidates_and_each_role_survive_soft_role_diverse_limit():
    parsed = _parse(
        _observation(
            select_type=0,
            context=0,
            minimum=1,
            maximum=1,
            options=[
                {"type": 13, "attackId": 11},
                {"type": 13, "attackId": 999},
                {"type": 14},
            ],
        )
    )
    generated = generate_candidates(parsed)
    unknown = next(
        candidate
        for candidate in generated.candidates
        if candidate.selected_indices == (1,)
    )
    retained, report = retain_role_diverse(
        generated.candidates,
        limit=1,
        fallback_candidate_id=generated.report.fallback_candidate_id,
    )

    assert unknown.unknown_semantics
    assert unknown.candidate_id in report.protected_candidate_ids
    assert unknown.candidate_id in {
        candidate.candidate_id for candidate in retained
    }
    assert {"option:attack", "option:end"}.issubset(report.covered_roles)
    assert report.effective_count > report.requested_limit


def test_offline_recall_report_distinguishes_retained_and_dropped_optima():
    result = generate_candidates(
        _discard_prompt(count=4),
        config=CandidateGenerationConfig(
            exhaustive_threshold=2,
            proposal_limit=4,
            offline_exhaustive=True,
        ),
    )
    dropped_best = result.report.dropped[-1].candidate_id

    missed = measure_candidate_recall(
        result,
        optimal_candidate_ids=(dropped_best,),
    )
    retained = measure_candidate_recall(
        result,
        optimal_candidate_ids=(result.report.fallback_candidate_id,),
    )

    assert not missed.any_optimal_retained
    assert missed.optimal_fraction_retained == 0.0
    assert retained.any_optimal_retained
    assert retained.optimal_fraction_retained == 1.0
