from __future__ import annotations

from dataclasses import replace

from pokemon_tcg_ai.card_db import build_card_definition_index
from pokemon_tcg_ai.heuristics.candidates import generate_candidates
from pokemon_tcg_ai.heuristics.contracts import (
    DECK_PROFILE_SCHEMA_VERSION,
    DeckEvolutionGraph,
    DeckProfile,
    MechanicRole,
)
from pokemon_tcg_ai.heuristics.knowledge import (
    CardSetQuery,
    EnergyResourceQuery,
    QuantityBasis,
)
from pokemon_tcg_ai.heuristics.planners import (
    DEFAULT_PLANNERS,
    DiscardResource,
    DiscardPlanner,
    PlannerContext,
    acquisition_impact,
    annotate_candidate,
    discard_obligation_impact,
)
from pokemon_tcg_ai.heuristics.plans import (
    Consumption,
    GoalProofAuthority,
    ObligationStatus,
    Plan,
    PlanKind,
    PlanStatus,
    ReachabilityDependency,
    ReachabilityRoute,
    ReachabilityStatus,
    Requirement,
    RequirementReachability,
    RequirementUse,
    SemanticDeadline,
    build_obligations,
    create_goal_certificate,
)
from pokemon_tcg_ai.heuristics.strategic_state import build_strategic_state
from pokemon_tcg_ai.links import build_definition_link_index
from pokemon_tcg_ai.models import (
    AttackDefinition,
    CardDefinition,
    EnergyType,
    PlayerIndex,
    PokemonStage,
    Zone,
)
from pokemon_tcg_ai.observation import parse_observation


def _pokemon(
    card_id: int,
    *,
    stage: PokemonStage = PokemonStage.BASIC,
    evolves_from: str = "",
    retreat: int = 1,
    damage: int = 50,
) -> CardDefinition:
    labels = {
        PokemonStage.BASIC: "Basic Pokemon",
        PokemonStage.STAGE_1: "Stage 1 Pokemon",
        PokemonStage.STAGE_2: "Stage 2 Pokemon",
    }
    return CardDefinition(
        card_id=card_id,
        name=f"Pokemon {card_id}",
        stage_label=labels[stage],
        rule="",
        category="Pokemon",
        previous_stage=evolves_from,
        hp=160,
        card_type="R",
        weakness="",
        resistance="",
        retreat=retreat,
        attacks=(
            AttackDefinition(
                name="Attack",
                cost="{C}",
                damage=str(damage),
                effect="",
                attack_id=card_id * 10,
                card_id=card_id,
                cost_types=(EnergyType.COLORLESS,),
                base_damage=damage,
            ),
        ),
        pokemon_stage_value=stage,
        evolves_from=evolves_from,
        cabt_identity_fingerprint="test-catalog",
    )


def _trainer(card_id: int, stage_label: str) -> CardDefinition:
    return CardDefinition(
        card_id=card_id,
        name=f"Trainer {card_id}",
        stage_label=stage_label,
        rule="",
        category="Trainer",
        previous_stage="",
        hp=None,
        card_type="",
        weakness="",
        resistance="",
        retreat=None,
        cabt_identity_fingerprint="test-catalog",
    )


def _energy() -> CardDefinition:
    return CardDefinition(
        card_id=300,
        name="Energy",
        stage_label="Basic Energy",
        rule="",
        category="Energy",
        previous_stage="",
        hp=None,
        card_type="R",
        weakness="",
        resistance="",
        retreat=None,
        cabt_identity_fingerprint="test-catalog",
    )


def _definitions():
    cards = {
        100: _pokemon(100, retreat=2),
        101: _pokemon(101, retreat=0, damage=120),
        102: _pokemon(
            102,
            stage=PokemonStage.STAGE_1,
            evolves_from="Pokemon 100",
            damage=140,
        ),
        200: _pokemon(200),
        201: _pokemon(201, retreat=3),
        300: _energy(),
        400: _trainer(400, "Item"),
        401: _trainer(401, "Pokemon Tool"),
        402: _trainer(402, "Stadium"),
        500: _trainer(500, "Item"),
    }
    index = build_card_definition_index(cards)
    return cards, index, build_definition_link_index(index)


def _profile(cards: dict[int, CardDefinition]) -> DeckProfile:
    return DeckProfile(
        schema_version=DECK_PROFILE_SCHEMA_VERSION,
        deck_fingerprint="phase6-deck",
        profile_fingerprint="phase6-profile",
        definition_fingerprint="phase6-definitions",
        ontology_version="test-ontology",
        card_counts={
            100: 1,
            101: 2,
            102: 1,
            300: 2,
            400: 1,
            401: 1,
            402: 1,
            500: 1,
        },
        cards=tuple(
            definition
            for card_id, definition in cards.items()
            if card_id < 200 or card_id >= 300
        ),
        evolution_graph=DeckEvolutionGraph(
            edges=(),
            paths_by_target={
                100: ((100,),),
                101: ((101,),),
                102: ((100, 102),),
            },
        ),
        attack_blueprints=(),
        role_evidence=(),
        capability_sources=(),
        energy_supply=(),
        search_access=(),
        recovery_access=(),
        prize_liabilities=(),
        unknown_capabilities=(),
    )


def _card(card_id: int, serial: int, player: int = 0) -> dict:
    return {"id": card_id, "serial": serial, "playerIndex": player}


def _in_play(
    card_id: int,
    serial: int,
    *,
    player: int = 0,
    energy_count: int = 0,
) -> dict:
    return {
        **_card(card_id, serial, player),
        "hp": 160,
        "maxHp": 160,
        "appearThisTurn": False,
        "energies": [0] * energy_count,
        "energyCards": [
            _card(300, serial * 100 + index, player)
            for index in range(energy_count)
        ],
        "tools": [],
        "preEvolution": [],
    }


def _player(
    *,
    active: list[dict | None],
    bench: list[dict | None],
    hand: list[dict | None] | None,
    discard: list[dict | None] | None = None,
) -> dict:
    return {
        "active": active,
        "bench": bench,
        "benchMax": 5,
        "hand": hand,
        "handCount": len(hand or ()),
        "deckCount": 30,
        "discard": discard or [],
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
    options: list[dict],
    hand: list[dict | None] | None = None,
    discard: list[dict | None] | None = None,
    minimum: int = 1,
    maximum: int = 1,
) -> dict:
    return {
        "current": {
            "turn": 2,
            "turnActionCount": 1,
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
                    active=[_in_play(100, 1, energy_count=1)],
                    bench=[_in_play(101, 2)],
                    hand=hand or [],
                    discard=discard,
                ),
                _player(
                    active=[_in_play(200, 3, player=1)],
                    bench=[
                        _in_play(
                            201,
                            4,
                            player=1,
                            energy_count=2,
                        )
                    ],
                    hand=None,
                ),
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


def _context(raw: dict):
    cards, index, links = _definitions()
    parsed = parse_observation(raw, definition_index=links)
    state = build_strategic_state(
        parsed,
        definitions=index,
        controlled_deck_profile=_profile(cards),
        root_player=PlayerIndex.PLAYER_0,
    )
    return parsed, PlannerContext(strategic_state=state, definitions=cards)


def _tagged(candidate, *roles: MechanicRole):
    return replace(
        candidate,
        role_tags=(
            *candidate.role_tags,
            *(role.value for role in roles),
        ),
    )


def _discard_resource(
    card_id: int,
    serial: int,
    *,
    zone: Zone = Zone.HAND,
) -> DiscardResource:
    return DiscardResource(
        card_id=card_id,
        serial=serial,
        player_index=0,
        zone=zone,
    )


def _route_discard_context(
    provider_serials: tuple[int, ...],
    *,
    reserved_serials: tuple[int, ...] | None = None,
    reservation_slack: int = 0,
):
    raw = _observation(
        select_type=1,
        context=8,
        hand=[_card(500, serial) for serial in provider_serials],
        options=[
            {
                "type": 3,
                "area": 2,
                "index": index,
                "playerIndex": 0,
            }
            for index, _ in enumerate(provider_serials)
        ],
    )
    _, base = _context(raw)
    dependencies = tuple(
        ReachabilityDependency(
            provider_id=f"card:500:serial:{serial}",
            route=ReachabilityRoute.TUTOR_SELECTION,
            source_zone=Zone.HAND,
            guaranteed_quantity=1,
            possible_quantity=1,
        )
        for serial in provider_serials
    )
    requirement = Requirement(
        requirement_id="requirement:routed-target",
        resource_query=CardSetQuery(
            card_ids=frozenset({400}),
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.DECK}),
        ),
        quantity=1,
        location_or_state_constraint="acquire the target through an exact route",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        reusable_or_consumed=Consumption.CONSUMED,
        reachability=RequirementReachability(
            status=ReachabilityStatus.GUARANTEED_BY_DEADLINE,
            deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
            required_quantity=1,
            guaranteed_quantity=len(dependencies),
            possible_quantity=len(dependencies),
            routes=(ReachabilityRoute.TUTOR_SELECTION,),
            route_dependencies=dependencies,
            evidence=("exact_tutor_provider",),
        ),
    )
    plan = Plan(
        plan_id="plan:routed-target",
        kind=PlanKind.ATTACK_THIS_TURN,
        actor=PlayerIndex.PLAYER_0,
        target_entities=("own_board",),
        goal_predicate="acquire a routed target",
        deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
        requirements=(requirement,),
        alternative_groups=(),
        expected_prizes=1,
        failure_consequence="target route fails",
        confidence=1.0,
        evidence=("test",),
        status=PlanStatus.FEASIBLE,
    )
    obligations = build_obligations((plan,), base.ledger)
    certificates = ()
    if reserved_serials is not None:
        certificates = (
            create_goal_certificate(
                plan,
                obligations,
                authority=GoalProofAuthority.CABT_COMPLETE_LINE,
                semantic_actions_remaining=1,
                evidence=("cabt_complete_line",),
                slack_by_requirement={
                    requirement.requirement_id: reservation_slack
                },
                consumed_requirement_ids=(requirement.requirement_id,),
                reserved_resource_ids=tuple(
                    f"card:500:serial:{serial}"
                    for serial in reserved_serials
                ),
            ),
        )
    return (
        PlannerContext(
            strategic_state=replace(
                base.strategic_state,
                plans=(plan,),
                obligations=obligations,
            ),
            definitions=base.definitions,
            goal_certificates=certificates,
        ),
        obligations[0],
        plan,
    )


def test_discarding_sole_exact_route_provider_damages_obligation():
    context, obligation, plan = _route_discard_context((10,))

    impact = discard_obligation_impact(
        context,
        (_discard_resource(500, 10),),
    )

    assert impact.damaged == (obligation.obligation_id,)
    assert impact.preserved == ()
    assert impact.plans_disabled == (plan.plan_id,)


def test_redundant_exact_route_provider_preserves_obligation():
    context, obligation, _ = _route_discard_context((10, 11))

    impact = discard_obligation_impact(
        context,
        (_discard_resource(500, 10),),
    )

    assert impact.preserved == (obligation.obligation_id,)
    assert impact.damaged == ()
    assert impact.plans_disabled == ()


def test_discard_honors_only_explicit_goal_certificate_reservations():
    reserved, obligation, plan = _route_discard_context(
        (10, 11),
        reserved_serials=(10,),
    )
    unreserved, _, _ = _route_discard_context(
        (10, 11),
        reserved_serials=(),
    )

    reserved_impact = discard_obligation_impact(
        reserved,
        (_discard_resource(500, 10),),
    )
    unreserved_impact = discard_obligation_impact(
        unreserved,
        (_discard_resource(500, 10),),
    )

    assert reserved_impact.damaged == (obligation.obligation_id,)
    assert reserved_impact.plans_disabled == (plan.plan_id,)
    assert unreserved_impact.preserved == (obligation.obligation_id,)
    assert unreserved_impact.damaged == ()


def test_same_definition_different_serial_does_not_hit_reservation():
    context, obligation, _ = _route_discard_context(
        (10, 11),
        reserved_serials=(10,),
    )

    impact = discard_obligation_impact(
        context,
        (_discard_resource(500, 11),),
    )

    assert impact.preserved == (obligation.obligation_id,)
    assert impact.damaged == ()
    assert impact.plans_disabled == ()


def test_dependency_source_zone_must_match_exact_discard_source():
    context, obligation, _ = _route_discard_context((10,))

    impact = discard_obligation_impact(
        context,
        (_discard_resource(500, 10, zone=Zone.DECK),),
    )

    assert impact.preserved == (obligation.obligation_id,)
    assert impact.damaged == ()


def test_hand_discard_does_not_subtract_deck_only_resource_count():
    raw = _observation(
        select_type=1,
        context=8,
        hand=[_card(500, 10)],
        options=[
            {"type": 3, "area": 2, "index": 0, "playerIndex": 0}
        ],
    )
    _, base = _context(raw)
    requirement = Requirement(
        requirement_id="requirement:deck-only",
        resource_query=CardSetQuery(
            card_ids=frozenset({500}),
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.DECK}),
        ),
        quantity=1,
        location_or_state_constraint="retain the deck copy",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        reusable_or_consumed=Consumption.CONSUMED,
    )
    plan = Plan(
        plan_id="plan:deck-only",
        kind=PlanKind.ATTACK_THIS_TURN,
        actor=PlayerIndex.PLAYER_0,
        target_entities=("own_board",),
        goal_predicate="retain a deck-only target",
        deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
        requirements=(requirement,),
        alternative_groups=(),
        expected_prizes=1,
        failure_consequence="deck target disappears",
        confidence=1.0,
        evidence=("test",),
        status=PlanStatus.FEASIBLE,
    )
    obligations = build_obligations((plan,), base.ledger)
    context = PlannerContext(
        strategic_state=replace(
            base.strategic_state,
            plans=(plan,),
            obligations=obligations,
        ),
        definitions=base.definitions,
    )

    exact = discard_obligation_impact(
        context,
        (_discard_resource(500, 10, zone=Zone.HAND),),
    )
    legacy_definition_only = discard_obligation_impact(context, (500,))

    assert exact.preserved == (obligations[0].obligation_id,)
    assert exact.damaged == ()
    assert legacy_definition_only.preserved == (
        obligations[0].obligation_id,
    )


def test_explicit_reservation_hit_within_slack_only_reduces_flexibility():
    context, obligation, _ = _route_discard_context(
        (10, 11),
        reserved_serials=(10,),
        reservation_slack=1,
    )

    impact = discard_obligation_impact(
        context,
        (_discard_resource(500, 10),),
    )

    assert impact.preserved == (obligation.obligation_id,)
    assert impact.damaged == ()
    assert impact.plans_disabled == ()
    assert impact.unique_loss_value > 0.0


def test_multi_requirement_reservation_binding_damages_only_bound_obligation():
    raw = _observation(
        select_type=1,
        context=8,
        hand=[_card(500, 10), _card(401, 20)],
        options=[
            {"type": 3, "area": 2, "index": 0, "playerIndex": 0},
            {"type": 3, "area": 2, "index": 1, "playerIndex": 0},
        ],
    )
    _, base = _context(raw)

    def requirement(
        requirement_id: str,
        target_card_id: int,
        provider_card_id: int,
        serial: int,
    ) -> Requirement:
        return Requirement(
            requirement_id=requirement_id,
            resource_query=CardSetQuery(
                card_ids=frozenset({target_card_id}),
                owner=PlayerIndex.PLAYER_0,
                allowed_zones=frozenset({Zone.DECK}),
            ),
            quantity=1,
            location_or_state_constraint="use one exact provider",
            deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
            reusable_or_consumed=Consumption.CONSUMED,
            reachability=RequirementReachability(
                status=ReachabilityStatus.GUARANTEED_BY_DEADLINE,
                deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
                required_quantity=1,
                guaranteed_quantity=1,
                possible_quantity=1,
                routes=(ReachabilityRoute.TUTOR_SELECTION,),
                route_dependencies=(
                    ReachabilityDependency(
                        provider_id=(
                            f"card:{provider_card_id}:serial:{serial}"
                        ),
                        route=ReachabilityRoute.TUTOR_SELECTION,
                        source_zone=Zone.HAND,
                        guaranteed_quantity=1,
                        possible_quantity=1,
                    ),
                ),
                evidence=("exact_provider",),
            ),
        )

    first = requirement("requirement:first", 400, 500, 10)
    second = requirement("requirement:second", 402, 401, 20)
    plan = Plan(
        plan_id="plan:two-bound-reservations",
        kind=PlanKind.ATTACK_THIS_TURN,
        actor=PlayerIndex.PLAYER_0,
        target_entities=("own_board",),
        goal_predicate="satisfy two separately bound requirements",
        deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
        requirements=(first, second),
        alternative_groups=(),
        expected_prizes=1,
        failure_consequence="the route fails",
        confidence=1.0,
        evidence=("test",),
        status=PlanStatus.FEASIBLE,
    )
    obligations = build_obligations((plan,), base.ledger)
    certificate = create_goal_certificate(
        plan,
        obligations,
        authority=GoalProofAuthority.CABT_COMPLETE_LINE,
        semantic_actions_remaining=1,
        evidence=("cabt_complete_line",),
        consumed_requirement_ids=(
            first.requirement_id,
            second.requirement_id,
        ),
        reservation_bindings=(
            (first.requirement_id, "card:500:serial:10"),
            (second.requirement_id, "card:401:serial:20"),
        ),
    )
    context = PlannerContext(
        strategic_state=replace(
            base.strategic_state,
            plans=(plan,),
            obligations=obligations,
        ),
        definitions=base.definitions,
        goal_certificates=(certificate,),
    )

    impact = discard_obligation_impact(
        context,
        (_discard_resource(500, 10),),
    )
    first_obligation = next(
        item
        for item in obligations
        if item.requirement_id == first.requirement_id
    )
    second_obligation = next(
        item
        for item in obligations
        if item.requirement_id == second.requirement_id
    )

    assert impact.damaged == (first_obligation.obligation_id,)
    assert impact.preserved == (second_obligation.obligation_id,)
    assert second_obligation.obligation_id not in impact.damaged
    assert impact.plans_disabled == (plan.plan_id,)


def test_joint_discard_protects_unique_obligation_satisfier():
    raw = _observation(
        select_type=1,
        context=8,
        minimum=2,
        maximum=2,
        hand=[
            _card(500, 10),
            _card(300, 11),
            _card(300, 12),
        ],
        options=[
            {
                "type": 3,
                "area": 2,
                "index": index,
                "playerIndex": 0,
            }
            for index in range(3)
        ],
    )
    parsed, context = _context(raw)
    query = CardSetQuery(
        card_ids=frozenset({500}),
        owner=PlayerIndex.PLAYER_0,
        allowed_zones=frozenset(
            {Zone.HAND, Zone.DECK, Zone.PRIZE, Zone.UNKNOWN}
        ),
    )
    requirement = Requirement(
        requirement_id="requirement:unique",
        resource_query=query,
        quantity=1,
        location_or_state_constraint="retain the only plan resource",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        reusable_or_consumed=Consumption.CONSUMED,
    )
    plan = Plan(
        plan_id="plan:unique",
        kind=PlanKind.ATTACK_THIS_TURN,
        actor=PlayerIndex.PLAYER_0,
        target_entities=("own_board",),
        goal_predicate="retain unique resource",
        deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
        requirements=(requirement,),
        alternative_groups=(),
        expected_prizes=1,
        failure_consequence="lose attack route",
        confidence=1.0,
        evidence=("test",),
        status=PlanStatus.FEASIBLE,
    )
    obligations = build_obligations(
        (plan,),
        context.strategic_state.resource_ledger,
    )
    context = PlannerContext(
        strategic_state=replace(
            context.strategic_state,
            plans=(plan,),
            obligations=obligations,
        ),
        definitions=context.definitions,
    )
    generated = generate_candidates(parsed)
    damaging = next(
        candidate
        for candidate in generated.candidates
        if candidate.selected_indices == (0, 1)
    )
    redundant = next(
        candidate
        for candidate in generated.candidates
        if candidate.selected_indices == (1, 2)
    )

    damaging_annotation = annotate_candidate(
        context,
        damaging,
        (DiscardPlanner(),),
    )
    redundant_annotation = annotate_candidate(
        context,
        redundant,
        (DiscardPlanner(),),
    )

    assert "unique_obligation_resource_at_risk" in (
        damaging_annotation.role_tags
    )
    assert damaging_annotation.obligations_damaged
    assert damaging_annotation.component_values["resource_flexibility"] < 0
    assert "obligation_preserving_discard" in redundant_annotation.role_tags
    assert not redundant_annotation.obligations_damaged
    assert redundant_annotation.component_values["resource_flexibility"] > 0
    prompt = parsed.actionable_prompt
    assert prompt is not None
    assert not prompt.validate_selection(damaging.selected_indices)
    assert not prompt.validate_selection(redundant.selected_indices)


def test_root_card_choices_ignore_opponent_only_obligations():
    raw = _observation(
        select_type=1,
        context=7,
        hand=[_card(500, 10)],
        options=[
            {
                "type": 3,
                "area": 2,
                "index": 0,
                "playerIndex": 0,
            }
        ],
    )
    _, context = _context(raw)
    requirement = Requirement(
        requirement_id="requirement:opponent-only",
        resource_query=CardSetQuery(
            card_ids=frozenset({500}),
            owner=PlayerIndex.PLAYER_1,
            allowed_zones=frozenset({Zone.HAND, Zone.DECK}),
        ),
        quantity=1,
        location_or_state_constraint="opponent route",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        reusable_or_consumed=Consumption.CONSUMED,
        use=RequirementUse.ACQUIRE_TO_HAND,
    )
    opponent_plan = Plan(
        plan_id="plan:opponent-only",
        kind=PlanKind.ATTACK_THIS_TURN,
        actor=PlayerIndex.PLAYER_1,
        target_entities=("opponent_board",),
        goal_predicate="opponent route",
        deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
        requirements=(requirement,),
        alternative_groups=(),
        expected_prizes=1,
        failure_consequence="opponent route fails",
        confidence=1.0,
        evidence=("test",),
        status=PlanStatus.FEASIBLE,
    )
    obligations = build_obligations(
        (opponent_plan,),
        context.strategic_state.resource_ledger,
    )
    isolated = PlannerContext(
        strategic_state=replace(
            context.strategic_state,
            plans=(opponent_plan,),
            obligations=obligations,
        ),
        definitions=context.definitions,
    )

    acquired = acquisition_impact(isolated, (500,))
    discarded = discard_obligation_impact(isolated, (500,))

    assert acquired.completed == ()
    assert acquired.plans_enabled == ()
    assert discarded.completed == ()
    assert discarded.preserved == ()
    assert discarded.damaged == ()
    assert discarded.plans_enabled == ()
    assert discarded.plans_disabled == ()


def test_acquisition_requires_the_full_requirement_quantity():
    raw = _observation(
        select_type=1,
        context=7,
        hand=[_card(500, 10), _card(500, 11)],
        options=[
            {
                "type": 3,
                "area": 2,
                "index": index,
                "playerIndex": 0,
            }
            for index in range(2)
        ],
    )
    _, context = _context(raw)
    requirement = Requirement(
        requirement_id="requirement:two-copies",
        resource_query=CardSetQuery(
            card_ids=frozenset({500}),
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.HAND, Zone.DECK}),
        ),
        quantity=2,
        location_or_state_constraint="acquire two route components",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        reusable_or_consumed=Consumption.CONSUMED,
        use=RequirementUse.ACQUIRE_TO_HAND,
    )
    plan = Plan(
        plan_id="plan:two-copies",
        kind=PlanKind.ATTACK_THIS_TURN,
        actor=PlayerIndex.PLAYER_0,
        target_entities=("own_board",),
        goal_predicate="acquire two route components",
        deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
        requirements=(requirement,),
        alternative_groups=(),
        expected_prizes=1,
        failure_consequence="route remains incomplete",
        confidence=1.0,
        evidence=("test",),
        status=PlanStatus.FEASIBLE,
    )
    obligations = build_obligations(
        (plan,),
        context.strategic_state.resource_ledger,
    )
    context = PlannerContext(
        strategic_state=replace(
            context.strategic_state,
            plans=(plan,),
            obligations=obligations,
        ),
        definitions=context.definitions,
    )

    partial = acquisition_impact(context, (500,))
    complete = acquisition_impact(context, (500, 500))

    assert partial.completed == ()
    assert partial.advanced == (obligations[0].obligation_id,)
    assert partial.plans_enabled == ()
    assert complete.completed == (obligations[0].obligation_id,)
    assert complete.advanced == ()
    assert complete.plans_enabled == (plan.plan_id,)


def test_low_confidence_requirement_stays_unknown_with_visible_supply():
    raw = _observation(
        select_type=1,
        context=24,
        hand=[_card(500, 10)],
        options=[
            {
                "type": 3,
                "area": 2,
                "index": 0,
                "playerIndex": 0,
            }
        ],
    )
    _, context = _context(raw)
    requirement = Requirement(
        requirement_id="requirement:uncertain-visible",
        resource_query=CardSetQuery(
            card_ids=frozenset({500}),
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.HAND}),
        ),
        quantity=1,
        location_or_state_constraint="semantics remain uncertain",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        reusable_or_consumed=Consumption.CONSUMED,
        confidence=0.5,
    )
    plan = Plan(
        plan_id="plan:uncertain-visible",
        kind=PlanKind.ATTACK_THIS_TURN,
        actor=PlayerIndex.PLAYER_0,
        target_entities=("own_board",),
        goal_predicate="use uncertain resource",
        deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
        requirements=(requirement,),
        alternative_groups=(),
        expected_prizes=1,
        failure_consequence="uncertain route fails",
        confidence=0.5,
        evidence=("test",),
        status=PlanStatus.UNKNOWN,
    )

    obligations = build_obligations(
        (plan,),
        context.strategic_state.resource_ledger,
    )

    assert obligations[0].status == ObligationStatus.UNKNOWN
    assert obligations[0].confidence == 0.5


def test_one_completed_requirement_does_not_enable_incomplete_plan():
    raw = _observation(
        select_type=1,
        context=7,
        hand=[_card(500, 10)],
        options=[
            {
                "type": 3,
                "area": 2,
                "index": 0,
                "playerIndex": 0,
            }
        ],
    )
    _, context = _context(raw)
    acquired_requirement = Requirement(
        requirement_id="requirement:acquired",
        resource_query=CardSetQuery(
            card_ids=frozenset({500}),
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.DECK}),
        ),
        quantity=1,
        location_or_state_constraint="acquire the route card",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        reusable_or_consumed=Consumption.CONSUMED,
        use=RequirementUse.ACQUIRE_TO_HAND,
    )
    remaining_requirement = Requirement(
        requirement_id="requirement:still-missing",
        resource_query=CardSetQuery(
            card_ids=frozenset({400}),
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.DISCARD}),
        ),
        quantity=1,
        location_or_state_constraint="another route card remains missing",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        reusable_or_consumed=Consumption.CONSUMED,
    )
    plan = Plan(
        plan_id="plan:two-distinct-requirements",
        kind=PlanKind.ATTACK_THIS_TURN,
        actor=PlayerIndex.PLAYER_0,
        target_entities=("own_board",),
        goal_predicate="complete both route requirements",
        deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
        requirements=(acquired_requirement, remaining_requirement),
        alternative_groups=(),
        expected_prizes=1,
        failure_consequence="route remains incomplete",
        confidence=1.0,
        evidence=("test",),
        status=PlanStatus.FEASIBLE,
    )
    obligations = build_obligations(
        (plan,),
        context.strategic_state.resource_ledger,
    )
    context = PlannerContext(
        strategic_state=replace(
            context.strategic_state,
            plans=(plan,),
            obligations=obligations,
        ),
        definitions=context.definitions,
    )

    impact = acquisition_impact(context, (500,))

    acquired_obligation = next(
        obligation
        for obligation in obligations
        if obligation.requirement_id == acquired_requirement.requirement_id
    )
    assert impact.completed == (acquired_obligation.obligation_id,)
    assert impact.plans_enabled == ()


def test_colorless_energy_query_accepts_typed_energy_acquisition():
    raw = _observation(
        select_type=1,
        context=7,
        hand=[_card(300, 10)],
        options=[
            {
                "type": 3,
                "area": 2,
                "index": 0,
                "playerIndex": 0,
            }
        ],
    )
    _, context = _context(raw)
    requirement = Requirement(
        requirement_id="requirement:any-energy-for-colorless",
        resource_query=EnergyResourceQuery(
            energy_types=frozenset({EnergyType.COLORLESS}),
            quantity_basis=QuantityBasis.PHYSICAL_CARDS,
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.DECK}),
        ),
        quantity=1,
        location_or_state_constraint="pay one Colorless unit",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        reusable_or_consumed=Consumption.CONSUMED,
        use=RequirementUse.ACQUIRE_TO_HAND,
    )
    plan = Plan(
        plan_id="plan:colorless-energy",
        kind=PlanKind.ATTACK_THIS_TURN,
        actor=PlayerIndex.PLAYER_0,
        target_entities=("own_board",),
        goal_predicate="supply one Colorless unit",
        deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
        requirements=(requirement,),
        alternative_groups=(),
        expected_prizes=1,
        failure_consequence="attack remains unpaid",
        confidence=1.0,
        evidence=("test",),
        status=PlanStatus.FEASIBLE,
    )
    obligations = build_obligations(
        (plan,),
        context.strategic_state.resource_ledger,
    )
    context = PlannerContext(
        strategic_state=replace(
            context.strategic_state,
            plans=(plan,),
            obligations=obligations,
        ),
        definitions=context.definitions,
    )

    impact = acquisition_impact(context, (300,))

    assert impact.completed == (obligations[0].obligation_id,)
    assert impact.plans_enabled == (plan.plan_id,)


def test_tutor_and_gust_expose_obligation_and_prize_route_roles():
    tutor_raw = _observation(
        select_type=1,
        context=24,
        hand=[_card(500, 10)],
        options=[
            {
                "type": 3,
                "area": 2,
                "index": 0,
                "playerIndex": 0,
            }
        ],
    )
    tutor_parsed, tutor_context = _context(tutor_raw)
    tutor_candidate = _tagged(
        generate_candidates(tutor_parsed).candidates[0],
        MechanicRole.TUTOR,
    )
    tutor_annotation = annotate_candidate(
        tutor_context,
        tutor_candidate,
        DEFAULT_PLANNERS,
    )

    gust_raw = _observation(
        select_type=1,
        context=3,
        options=[
            {
                "type": 3,
                "area": 5,
                "index": 0,
                "playerIndex": 1,
            }
        ],
    )
    gust_parsed, gust_context = _context(gust_raw)
    gust_candidate = _tagged(
        generate_candidates(gust_parsed).candidates[0],
        MechanicRole.GUST,
    )
    gust_annotation = annotate_candidate(
        gust_context,
        gust_candidate,
        DEFAULT_PLANNERS,
    )

    assert "tutor_target" in tutor_annotation.role_tags
    assert "resource_flexibility" in tutor_annotation.component_values
    assert "gust" in gust_annotation.role_tags
    assert "energy_denial" in gust_annotation.role_tags
    assert "opponent_threat_denial" in gust_annotation.component_values


def test_bench_evolution_and_movement_families_emit_distinct_roles():
    bench_raw = _observation(
        select_type=0,
        context=0,
        hand=[_card(101, 10)],
        options=[{"type": 7, "index": 0}],
    )
    bench_parsed, bench_context = _context(bench_raw)
    bench_annotation = annotate_candidate(
        bench_context,
        generate_candidates(bench_parsed).candidates[0],
        DEFAULT_PLANNERS,
    )

    evolution_raw = _observation(
        select_type=0,
        context=0,
        hand=[_card(102, 10)],
        options=[
            {
                "type": 9,
                "area": 2,
                "index": 0,
                "inPlayArea": 4,
                "inPlayIndex": 0,
            }
        ],
    )
    evolution_parsed, evolution_context = _context(evolution_raw)
    evolution_annotation = annotate_candidate(
        evolution_context,
        generate_candidates(evolution_parsed).candidates[0],
        DEFAULT_PLANNERS,
    )

    movement_raw = _observation(
        select_type=0,
        context=0,
        options=[{"type": 12}],
    )
    movement_parsed, movement_context = _context(movement_raw)
    movement_annotation = annotate_candidate(
        movement_context,
        generate_candidates(movement_parsed).candidates[0],
        DEFAULT_PLANNERS,
    )

    assert "bench_development" in bench_annotation.role_tags
    assert "board_redundancy" in bench_annotation.component_values
    assert (
        bench_annotation.component_values["prize_liability"]
        < 0
    )
    assert "evolution" in evolution_annotation.role_tags
    assert "next_attack_readiness" in evolution_annotation.component_values
    assert "movement" in movement_annotation.role_tags
    assert "mobility" in movement_annotation.component_values


def test_recovery_tool_stadium_and_disruption_cover_phase6_roles():
    recovery_raw = _observation(
        select_type=1,
        context=7,
        discard=[_card(500, 10)],
        options=[
            {
                "type": 3,
                "area": 3,
                "index": 0,
                "playerIndex": 0,
            }
        ],
    )
    recovery_parsed, recovery_context = _context(recovery_raw)
    recovery_annotation = annotate_candidate(
        recovery_context,
        generate_candidates(recovery_parsed).candidates[0],
        DEFAULT_PLANNERS,
    )

    tool_raw = _observation(
        select_type=0,
        context=0,
        hand=[_card(401, 10)],
        options=[{"type": 7, "index": 0}],
    )
    tool_parsed, tool_context = _context(tool_raw)
    tool_annotation = annotate_candidate(
        tool_context,
        generate_candidates(tool_parsed).candidates[0],
        DEFAULT_PLANNERS,
    )

    stadium_raw = _observation(
        select_type=0,
        context=0,
        hand=[_card(402, 10)],
        options=[{"type": 7, "index": 0}],
    )
    stadium_parsed, stadium_context = _context(stadium_raw)
    stadium_annotation = annotate_candidate(
        stadium_context,
        generate_candidates(stadium_parsed).candidates[0],
        DEFAULT_PLANNERS,
    )

    disruption_raw = _observation(
        select_type=0,
        context=0,
        hand=[_card(400, 10)],
        options=[{"type": 7, "index": 0}],
    )
    disruption_parsed, disruption_context = _context(disruption_raw)
    disruption_candidate = _tagged(
        generate_candidates(disruption_parsed).candidates[0],
        MechanicRole.RESOURCE_DENIAL,
    )
    disruption_annotation = annotate_candidate(
        disruption_context,
        disruption_candidate,
        DEFAULT_PLANNERS,
    )

    assert "recovery" in recovery_annotation.role_tags
    assert "tool" in tool_annotation.role_tags
    assert "stadium" in stadium_annotation.role_tags
    assert "disruption" in disruption_annotation.role_tags
    assert "resource_denial" in disruption_annotation.role_tags
    assert (
        disruption_annotation.component_values["opponent_threat_denial"]
        > 0
    )
