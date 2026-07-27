"""Relational pipelines with typed cross-clause dataflow."""

from __future__ import annotations

import re
from typing import Any

from ..effect_ir import (
    Binding,
    ChoiceNode,
    ChoiceOption,
    ChooseNode,
    Chooser,
    ConditionalNode,
    CostGateNode,
    EntityKind,
    EntityQuery,
    InstallRuleNode,
    InstallTriggerNode,
    InvokeReferencedEffectNode,
    Lifetime,
    LifetimeAnchor,
    Literal,
    NoOpNode,
    Operation,
    OperationKind,
    OptionalNode,
    PerformNode,
    Predicate,
    RuleKind,
    RuleSpec,
    SampleRandomNode,
    SequenceNode,
    SimultaneousNode,
    SourceLocation,
    TargetSpec,
    TemporalWindow,
    ValueExpr,
    ValueType,
    VarRef,
    EventKind,
    EventPattern,
    ForEachNode,
    replace_refs,
)
from .shared import (
    ExactParse,
    _int,
    _bool,
    _str,
    _perform,
    _sequence,
    _slug,
    _count_expr,
    _entity,
    _ENERGY_TYPES,
    _card_filter,
    _source_zone,
    _target_phrase,
    _quantity_for_each,
    _pokemon_descriptor_traits,
)

def _parse_bound_pipeline_structures(text: str) -> ExactParse | None:
    """Parse multi-clause pipelines whose later values depend on earlier results."""

    search_bench = re.fullmatch(
        r"Search your deck for a (?P<filter>.+?), put it onto your Bench, and "
        r"shuffle your deck\. If you put a Pokemon onto your Bench in this "
        r"way, move an? (?P<attachment>.+?) from this Pokemon to "
        r"(?:that|the new Benched) Pokemon\.",
        text,
        re.I,
    )
    if search_bench:
        searched = Binding("searched_bench_card", ValueType.ENTITY_SET, may_be_empty=True)
        benched = Binding("new_benched_pokemon", ValueType.POKEMON, may_be_empty=True)
        searched_ref = VarRef(searched.name, searched.value_type)
        benched_ref = VarRef(benched.name, benched.value_type)
        return ExactParse(
            "search_bench_then_move_attachment",
            _sequence(
                _perform(
                    OperationKind.LOOK_AT_CARDS,
                    source="self_deck",
                    amount=_int(1),
                    parameters=(("filter", _card_filter(search_bench.group("filter"))),),
                    bind=searched,
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_deck",
                    destination="self_bench",
                    target=searched_ref,
                    bind=benched,
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target="self_deck"),
                ConditionalNode(
                    Predicate("binding_is_nonempty", (benched_ref,)),
                    _perform(
                        OperationKind.MOVE_ATTACHMENT,
                        source="source_pokemon_attachments",
                        destination=benched_ref,
                        amount=_int(1),
                        parameters=(
                            (
                                "filter",
                                _card_filter(search_bench.group("attachment")),
                            ),
                            ("minimum", _int(1)),
                            ("maximum", _int(1)),
                        ),
                    ),
                ),
            ),
        )

    return_then_search = re.fullmatch(
        r"Reveal up to (?P<count>\d+) (?P<returned>.+?) from your hand and put "
        r"them into your deck\. If you put any cards into your deck in this "
        r"way, search your deck for up to that many (?P<searched>.+?), reveal "
        r"them, and put them into your hand\. Then, shuffle your deck\.",
        text,
        re.I,
    )
    if return_then_search:
        returned = Binding("returned_cards", ValueType.ENTITY_SET, may_be_empty=True)
        replacements = Binding(
            "replacement_cards",
            ValueType.ENTITY_SET,
            may_be_empty=True,
        )
        returned_ref = VarRef(returned.name, returned.value_type)
        replacements_ref = VarRef(replacements.name, replacements.value_type)
        returned_count = ValueExpr("cardinality", ValueType.INT, (returned_ref,))
        return ExactParse(
            "return_then_search_bound_count",
            _sequence(
                _perform(
                    OperationKind.REVEAL_CARDS,
                    target="self_hand",
                    amount=ValueExpr(
                        "chosen_count_up_to",
                        ValueType.INT,
                        (_int(int(return_then_search.group("count"))),),
                    ),
                    parameters=(
                        (
                            "filter",
                            _card_filter(return_then_search.group("returned")),
                        ),
                    ),
                    bind=returned,
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_hand",
                    destination="self_deck",
                    target=returned_ref,
                ),
                ConditionalNode(
                    Predicate("greater_than", (returned_count, _int(0))),
                    _sequence(
                        _perform(
                            OperationKind.LOOK_AT_CARDS,
                            source="self_deck",
                            amount=ValueExpr(
                                "chosen_count",
                                ValueType.INT,
                                (_int(0), returned_count),
                            ),
                            parameters=(
                                (
                                    "filter",
                                    _card_filter(
                                        return_then_search.group("searched")
                                    ),
                                ),
                            ),
                            bind=replacements,
                        ),
                        _perform(
                            OperationKind.REVEAL_CARDS,
                            target=replacements_ref,
                        ),
                        _perform(
                            OperationKind.MOVE_CARDS,
                            source="self_deck",
                            destination="self_hand",
                            target=replacements_ref,
                        ),
                    ),
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target="self_deck"),
            ),
        )

    looked_split = re.fullmatch(
        r"Look at the top (?P<look>\d+) cards of your deck\. Reveal up to "
        r"(?P<take>\d+) (?P<filter>.+?) you find there and put them into your "
        r"hand\. (?:(?:Put|Place) the other cards on the bottom of your deck "
        r"in any order|Discard the other cards)\.",
        text,
        re.I,
    )
    if looked_split:
        looked = Binding("looked_cards", ValueType.ENTITY_SET)
        selected = Binding("selected_looked_cards", ValueType.ENTITY_SET, may_be_empty=True)
        looked_ref = VarRef(looked.name, looked.value_type)
        selected_ref = VarRef(selected.name, selected.value_type)
        remainder = ValueExpr(
            "set_difference",
            ValueType.ENTITY_SET,
            (looked_ref, selected_ref),
        )
        discard_remainder = text.lower().endswith("discard the other cards.")
        return ExactParse(
            "look_select_and_split_remainder",
            _sequence(
                _perform(
                    OperationKind.LOOK_AT_CARDS,
                    source="self_deck_top",
                    amount=_int(int(looked_split.group("look"))),
                    bind=looked,
                ),
                _perform(
                    OperationKind.REVEAL_CARDS,
                    source=looked_ref,
                    target=TargetSpec(
                        Chooser.SELF,
                        0,
                        int(looked_split.group("take")),
                        _card_filter(looked_split.group("filter")),
                    ),
                    amount=ValueExpr(
                        "chosen_count",
                        ValueType.INT,
                        (_int(0), _int(int(looked_split.group("take")))),
                    ),
                    bind=selected,
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_deck_top",
                    destination="self_hand",
                    target=selected_ref,
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_deck_top",
                    destination=(
                        "self_discard"
                        if discard_remainder
                        else "self_deck_bottom"
                    ),
                    target=remainder,
                    parameters=(
                        ("order", _str("any")),
                    )
                    if not discard_remainder
                    else (),
                ),
            ),
        )

    discard_then_draw = re.fullmatch(
        r"Discard any number of cards from your hand\. Then, draw "
        r"(?:(?:that many cards)|(?:the same number of cards you discarded))\.",
        text,
        re.I,
    )
    if discard_then_draw:
        discarded = Binding("discarded_hand_cards", ValueType.ENTITY_SET, may_be_empty=True)
        discarded_ref = VarRef(discarded.name, discarded.value_type)
        return ExactParse(
            "discard_then_draw_bound_count",
            _sequence(
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_hand",
                    destination="self_discard",
                    amount=ValueExpr(
                        "chosen_count",
                        ValueType.INT,
                        (_int(0), _str("unbounded")),
                    ),
                    bind=discarded,
                ),
                _perform(
                    OperationKind.DRAW_CARDS,
                    target="self_player",
                    amount=ValueExpr(
                        "cardinality",
                        ValueType.INT,
                        (discarded_ref,),
                    ),
                    parameters=(("destination", _str("self_hand")),),
                ),
            ),
        )

    heads_twice = re.fullmatch(
        r"Flip (?P<count>\d+) coins\. This attack does (?P<damage>\d+) damage "
        r"for each heads\. Then, draw a card for each heads\.",
        text,
        re.I,
    )
    if heads_twice:
        result = Binding("coin_result", ValueType.STRUCTURED_RESULT)
        result_ref = VarRef(result.name, result.value_type)
        heads = ValueExpr(
            "random_result_field",
            ValueType.INT,
            (result_ref, _str("heads")),
        )
        return ExactParse(
            "coin_heads_reused_by_damage_and_draw",
            _sequence(
                SampleRandomNode(
                    "coin_flips",
                    result,
                    (("count", _int(int(heads_twice.group("count")))),),
                ),
                _perform(
                    OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                    target="opponent_active",
                    amount=ValueExpr(
                        "multiply",
                        ValueType.INT,
                        (_int(int(heads_twice.group("damage"))), heads),
                    ),
                ),
                _perform(
                    OperationKind.DRAW_CARDS,
                    target="self_player",
                    amount=heads,
                    parameters=(("destination", _str("self_hand")),),
                ),
            ),
        )

    move_between_choices = re.fullmatch(
        r"Choose 1 of your Pokemon\. Then, choose another of your Pokemon\. "
        r"Move up to (?P<count>\d+) damage counters from the first Pokemon to "
        r"the second Pokemon\.",
        text,
        re.I,
    )
    if move_between_choices:
        first = Binding("first_chosen_pokemon", ValueType.POKEMON)
        second = Binding("second_chosen_pokemon", ValueType.POKEMON)
        first_ref = VarRef(first.name, first.value_type)
        second_ref = VarRef(second.name, second.value_type)
        pokemon_query = _entity(
            EntityKind.POKEMON,
            owner="self",
            zones=("in_play",),
        )
        return ExactParse(
            "choose_distinct_pokemon_then_move_counters",
            _sequence(
                ChooseNode(first, TargetSpec(Chooser.SELF, 1, 1, pokemon_query)),
                ChooseNode(
                    second,
                    TargetSpec(
                        Chooser.SELF,
                        1,
                        1,
                        _entity(
                            EntityKind.POKEMON,
                            owner="self",
                            zones=("in_play",),
                            constraints=(
                                Predicate(
                                    "not_equal",
                                    ("candidate", first_ref),
                                ),
                            ),
                        ),
                    ),
                ),
                _perform(
                    OperationKind.MOVE_DAMAGE_COUNTERS,
                    source=first_ref,
                    destination=second_ref,
                    amount=ValueExpr(
                        "chosen_count_up_to",
                        ValueType.INT,
                        (_int(int(move_between_choices.group("count"))),),
                    ),
                    parameters=(
                        ("minimum", _int(0)),
                        (
                            "maximum",
                            _int(int(move_between_choices.group("count"))),
                        ),
                    ),
                ),
            ),
        )

    double_evolution = re.fullmatch(
        r"Once during each player's turn, that player may choose 1 of their "
        r"Basic Pokemon, search their deck for a Stage 1 Pokemon that evolves "
        r"from it, and evolve it\. If that Pokemon evolved in this way, that "
        r"player may search their deck for a Stage 2 Pokemon that evolves from "
        r"it and evolve it again\. Then, that player shuffles their deck\.",
        text,
        re.I,
    )
    if double_evolution:
        target = Binding("evolution_target", ValueType.POKEMON)
        stage_one = Binding("stage_one_card", ValueType.CARD, may_be_empty=True)
        evolved = Binding("stage_one_evolved_pokemon", ValueType.POKEMON, may_be_empty=True)
        stage_two = Binding("stage_two_card", ValueType.CARD, may_be_empty=True)
        target_ref = VarRef(target.name, target.value_type)
        stage_one_ref = VarRef(stage_one.name, stage_one.value_type)
        evolved_ref = VarRef(evolved.name, evolved.value_type)
        stage_two_ref = VarRef(stage_two.name, stage_two.value_type)
        return ExactParse(
            "each_player_bound_double_evolution",
            InstallTriggerNode(
                EventPattern(EventKind.CUSTOM, actor="each_player", cause="turn_window"),
                OptionalNode(
                    Chooser.SELF,
                    _sequence(
                        ChooseNode(
                            target,
                            TargetSpec(
                                Chooser.SELF,
                                1,
                                1,
                                _entity(
                                    EntityKind.POKEMON,
                                    owner="self",
                                    zones=("in_play",),
                                    traits=("stage:basic",),
                                ),
                            ),
                        ),
                        _perform(
                            OperationKind.LOOK_AT_CARDS,
                            source="self_deck",
                            amount=_int(1),
                            parameters=(
                                (
                                    "filter",
                                    _entity(
                                        EntityKind.CARD,
                                        owner="self",
                                        zones=("deck",),
                                        traits=("category:pokemon", "stage:stage_1"),
                                        constraints=(
                                            Predicate("evolves_from", (target_ref,)),
                                        ),
                                    ),
                                ),
                            ),
                            bind=stage_one,
                        ),
                        _perform(
                            OperationKind.EVOLVE,
                            target=target_ref,
                            source=stage_one_ref,
                            bind=evolved,
                        ),
                        ConditionalNode(
                            Predicate("binding_is_nonempty", (evolved_ref,)),
                            OptionalNode(
                                Chooser.SELF,
                                _sequence(
                                    _perform(
                                        OperationKind.LOOK_AT_CARDS,
                                        source="self_deck",
                                        amount=_int(1),
                                        parameters=(
                                            (
                                                "filter",
                                                _entity(
                                                    EntityKind.CARD,
                                                    owner="self",
                                                    zones=("deck",),
                                                    traits=(
                                                        "category:pokemon",
                                                        "stage:stage_2",
                                                    ),
                                                    constraints=(
                                                        Predicate(
                                                            "evolves_from",
                                                            (evolved_ref,),
                                                        ),
                                                    ),
                                                ),
                                            ),
                                        ),
                                        bind=stage_two,
                                    ),
                                    _perform(
                                        OperationKind.EVOLVE,
                                        target=evolved_ref,
                                        source=stage_two_ref,
                                    ),
                                ),
                            ),
                        ),
                        _perform(OperationKind.SHUFFLE_ZONE, target="self_deck"),
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
                occurrence="once_per_player_turn",
            ),
        )

    both_benches = re.fullmatch(
        r"This attack does (?P<damage>\d+) damage for each of your Benched "
        r"Pokemon and each of your opponent's Benched Pokemon\.",
        text,
        re.I,
    )
    if both_benches:
        self_count = ValueExpr(
            "entity_count",
            ValueType.INT,
            (
                _entity(
                    EntityKind.POKEMON,
                    owner="self",
                    zones=("bench",),
                ),
            ),
        )
        opponent_count = ValueExpr(
            "entity_count",
            ValueType.INT,
            (
                _entity(
                    EntityKind.POKEMON,
                    owner="opponent",
                    zones=("bench",),
                ),
            ),
        )
        return ExactParse(
            "damage_for_both_bench_counts",
            _perform(
                OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                target="opponent_active",
                amount=ValueExpr(
                    "multiply",
                    ValueType.INT,
                    (
                        _int(int(both_benches.group("damage"))),
                        ValueExpr(
                            "add",
                            ValueType.INT,
                            (self_count, opponent_count),
                        ),
                    ),
                ),
            ),
        )

    self_hand_refresh = re.fullmatch(
        r"Count the cards in your hand, shuffle your hand into your deck, then "
        r"draw that many cards\.",
        text,
        re.I,
    )
    if self_hand_refresh:
        returned = Binding("returned_hand_cards", ValueType.ENTITY_SET, may_be_empty=True)
        returned_ref = VarRef(returned.name, returned.value_type)
        return ExactParse(
            "self_hand_refresh_bound_count",
            _sequence(
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_hand",
                    destination="self_deck",
                    amount=ValueExpr(
                        "all_cards_in_zone",
                        ValueType.INT,
                        ("self_hand",),
                    ),
                    parameters=(("order", _str("shuffled")),),
                    bind=returned,
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target="self_deck"),
                _perform(
                    OperationKind.DRAW_CARDS,
                    target="self_player",
                    amount=ValueExpr(
                        "cardinality",
                        ValueType.INT,
                        (returned_ref,),
                    ),
                    parameters=(("destination", _str("self_hand")),),
                ),
            ),
        )

    each_hand_refresh = re.fullmatch(
        r"Each player shuffles their hand into their deck, then draws the same "
        r"number of cards they shuffled\.",
        text,
        re.I,
    )
    if each_hand_refresh:
        player = Binding("current_player", ValueType.PLAYER)
        returned = Binding("current_player_returned_hand", ValueType.ENTITY_SET, may_be_empty=True)
        player_ref = VarRef(player.name, player.value_type)
        returned_ref = VarRef(returned.name, returned.value_type)
        return ExactParse(
            "each_player_independent_hand_refresh",
            ForEachNode(
                ValueExpr("all_players", ValueType.ENTITY_SET, ()),
                player,
                _sequence(
                    _perform(
                        OperationKind.MOVE_CARDS,
                        source=ValueExpr(
                            "player_zone",
                            ValueType.STRING,
                            (player_ref, _str("hand")),
                        ),
                        destination=ValueExpr(
                            "player_zone",
                            ValueType.STRING,
                            (player_ref, _str("deck")),
                        ),
                        amount=ValueExpr(
                            "all_cards_in_player_zone",
                            ValueType.INT,
                            (player_ref, _str("hand")),
                        ),
                        parameters=(("order", _str("shuffled")),),
                        bind=returned,
                    ),
                    _perform(
                        OperationKind.DRAW_CARDS,
                        target=player_ref,
                        amount=ValueExpr(
                            "cardinality",
                            ValueType.INT,
                            (returned_ref,),
                        ),
                    ),
                ),
            ),
        )
    return None

def _parse_event_payload_structures(text: str) -> ExactParse | None:
    """Bind the entity carried by an event and reuse it in the consequence."""

    damaged_target = re.fullmatch(
        r"Whenever (?P<subject>.+?) is damaged by an attack, heal "
        r"(?P<amount>\d+) damage from that Pokemon\.",
        text,
        re.I,
    )
    if damaged_target:
        subject = _target_phrase(damaged_target.group("subject"))
        if subject is None:
            return None
        event_subject = Binding("event_damaged_pokemon", ValueType.POKEMON)
        event_subject_ref = VarRef(event_subject.name, event_subject.value_type)
        return ExactParse(
            "damage_event_subject_heal",
            InstallTriggerNode(
                EventPattern(
                    EventKind.DAMAGE,
                    actor="opponent_attacker",
                    subject=subject,
                    cause="attack",
                ),
                _perform(
                    OperationKind.HEAL,
                    target=event_subject_ref,
                    amount=_int(int(damaged_target.group("amount"))),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
                trigger_bindings=(event_subject,),
            ),
        )

    retaliation = re.fullmatch(
        r"When this Pokemon takes damage from an opponent's attack, put "
        r"(?P<count>\d+) damage counters on the Pokemon that attacked\.",
        text,
        re.I,
    )
    if retaliation:
        attacker = Binding("event_attacking_pokemon", ValueType.POKEMON)
        attacker_ref = VarRef(attacker.name, attacker.value_type)
        return ExactParse(
            "damage_event_attacker_retaliation",
            InstallTriggerNode(
                EventPattern(
                    EventKind.DAMAGE,
                    actor="opponent_attacker",
                    subject="source_pokemon",
                    cause="attack",
                ),
                _perform(
                    OperationKind.PLACE_DAMAGE_COUNTERS,
                    target=attacker_ref,
                    amount=_int(int(retaliation.group("count"))),
                    parameters=(
                        ("counter_mode", _str("place")),
                        ("distribution", _str("per_target")),
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
                trigger_bindings=(attacker,),
            ),
        )

    attachment_event = re.fullmatch(
        r"Whenever your opponent attaches an? (?P<filter>.+?) from their hand "
        r"to their Active Pokemon, put (?P<count>\d+) damage counters on that "
        r"Pokemon\.",
        text,
        re.I,
    )
    if attachment_event:
        attached_to = Binding("attachment_event_pokemon", ValueType.POKEMON)
        attached_to_ref = VarRef(attached_to.name, attached_to.value_type)
        return ExactParse(
            "opponent_attachment_event_subject",
            InstallTriggerNode(
                EventPattern(
                    EventKind.CARD_MOVED,
                    actor="opponent_player",
                    subject=_card_filter(attachment_event.group("filter")),
                    source="opponent_hand",
                    object=_entity(
                        EntityKind.POKEMON,
                        owner="opponent",
                        zones=("active",),
                    ),
                    cause="attach",
                ),
                _perform(
                    OperationKind.PLACE_DAMAGE_COUNTERS,
                    target=attached_to_ref,
                    amount=_int(int(attachment_event.group("count"))),
                    parameters=(
                        ("counter_mode", _str("place")),
                        ("distribution", _str("per_target")),
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
                trigger_bindings=(attached_to,),
            ),
        )

    movement_event = re.fullmatch(
        r"When your Active Pokemon moves to your Bench, heal all damage from "
        r"that Pokemon\.",
        text,
        re.I,
    )
    if movement_event:
        moved = Binding("moved_active_pokemon", ValueType.POKEMON)
        moved_ref = VarRef(moved.name, moved.value_type)
        return ExactParse(
            "movement_event_subject_heal",
            InstallTriggerNode(
                EventPattern(
                    EventKind.CARD_MOVED,
                    subject=_entity(
                        EntityKind.POKEMON,
                        owner="self",
                        zones=("active",),
                    ),
                    source="self_active",
                    object="self_bench",
                ),
                _perform(
                    OperationKind.HEAL,
                    target=moved_ref,
                    amount=ValueExpr("all_damage", ValueType.INT, (moved_ref,)),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
                trigger_bindings=(moved,),
            ),
        )

    knockout_attachments = re.fullmatch(
        r"When (?P<subject>.+?) is Knocked Out by damage from an attack, put "
        r"all cards that were attached to that Pokemon into your hand\.",
        text,
        re.I,
    )
    if knockout_attachments:
        subject = _target_phrase(knockout_attachments.group("subject"))
        if subject is None:
            return None
        knocked_out = Binding("knocked_out_pokemon", ValueType.POKEMON)
        knocked_out_ref = VarRef(knocked_out.name, knocked_out.value_type)
        return ExactParse(
            "knockout_event_attachment_recovery",
            InstallTriggerNode(
                EventPattern(
                    EventKind.KNOCK_OUT,
                    subject=subject,
                    cause="attack_damage",
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source=ValueExpr(
                        "attachments_of",
                        ValueType.ENTITY_SET,
                        (knocked_out_ref,),
                    ),
                    destination="self_hand",
                    amount=ValueExpr("all_matching", ValueType.INT, ()),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
                trigger_bindings=(knocked_out,),
            ),
        )

    played_card = re.fullmatch(
        r"Whenever your opponent plays an? (?P<filter>.+?) from their hand, "
        r"discard that card instead of resolving its effects\.",
        text,
        re.I,
    )
    if played_card:
        card = Binding("opponent_played_card", ValueType.CARD)
        card_ref = VarRef(card.name, card.value_type)
        return ExactParse(
            "opponent_played_card_replacement",
            InstallTriggerNode(
                EventPattern(
                    EventKind.CARD_PLAYED,
                    actor="opponent_player",
                    subject=_card_filter(played_card.group("filter")),
                    source="opponent_hand",
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="opponent_hand",
                    destination="opponent_discard",
                    target=card_ref,
                    amount=_int(1),
                    parameters=(("replaces", _str("resolve_card_effects")),),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
                trigger_bindings=(card,),
            ),
        )

    evolution_event = re.fullmatch(
        r"Whenever 1 of a player's Pokemon evolves, heal (?P<amount>\d+) "
        r"damage from that Pokemon\.",
        text,
        re.I,
    )
    if evolution_event:
        evolved = Binding("event_evolved_pokemon", ValueType.POKEMON)
        evolved_ref = VarRef(evolved.name, evolved.value_type)
        return ExactParse(
            "evolution_event_subject_heal",
            InstallTriggerNode(
                EventPattern(
                    EventKind.CUSTOM,
                    actor="either_player",
                    subject=_entity(
                        EntityKind.POKEMON,
                        owner="both",
                        zones=("in_play",),
                    ),
                    cause="evolution",
                ),
                _perform(
                    OperationKind.HEAL,
                    target=evolved_ref,
                    amount=_int(int(evolution_event.group("amount"))),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
                trigger_bindings=(evolved,),
            ),
        )

    attacker_attachment = re.fullmatch(
        r"If the Pokemon this card is attached to is damaged by an attack, "
        r"discard an? (?P<filter>.+?) attached to the Attacking Pokemon\.",
        text,
        re.I,
    )
    if attacker_attachment:
        attacker = Binding("event_attacking_pokemon", ValueType.POKEMON)
        attacker_ref = VarRef(attacker.name, attacker.value_type)
        return ExactParse(
            "damage_event_attacker_attachment_discard",
            InstallTriggerNode(
                EventPattern(
                    EventKind.DAMAGE,
                    actor="opponent_attacker",
                    subject="attached_pokemon",
                    cause="attack",
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source=ValueExpr(
                        "attachments_of",
                        ValueType.ENTITY_SET,
                        (attacker_ref,),
                    ),
                    destination="opponent_discard",
                    amount=_int(1),
                    parameters=(
                        (
                            "filter",
                            _card_filter(attacker_attachment.group("filter")),
                        ),
                        ("selection", _str("choose")),
                        ("minimum", _int(1)),
                        ("maximum", _int(1)),
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
                trigger_bindings=(attacker,),
            ),
        )
    return None

def _parse_nested_random_and_failure_structures(text: str) -> ExactParse | None:
    """Preserve nested random partitions, optional payments, and reused choices."""

    three_outcomes = re.fullmatch(
        r"Flip (?P<count>\d+) coins\. If both are heads, draw "
        r"(?P<both>\d+) cards\. If exactly 1 is heads, draw (?P<one>\d+) "
        r"cards\. If neither is heads, draw a card\.",
        text,
        re.I,
    )
    if three_outcomes:
        result = Binding("coin_result", ValueType.STRUCTURED_RESULT)
        result_ref = VarRef(result.name, result.value_type)
        heads = ValueExpr(
            "random_result_field",
            ValueType.INT,
            (result_ref, _str("heads")),
        )
        draw_one = _perform(
            OperationKind.DRAW_CARDS,
            target="self_player",
            amount=_int(1),
            parameters=(("destination", _str("self_hand")),),
        )
        draw_exactly_one = _perform(
            OperationKind.DRAW_CARDS,
            target="self_player",
            amount=_int(int(three_outcomes.group("one"))),
            parameters=(("destination", _str("self_hand")),),
        )
        draw_both = _perform(
            OperationKind.DRAW_CARDS,
            target="self_player",
            amount=_int(int(three_outcomes.group("both"))),
            parameters=(("destination", _str("self_hand")),),
        )
        return ExactParse(
            "coin_count_three_way_partition",
            _sequence(
                SampleRandomNode(
                    "coin_flips",
                    result,
                    (("count", _int(int(three_outcomes.group("count")))),),
                ),
                ConditionalNode(
                    Predicate(
                        "compare",
                        (
                            heads,
                            _str("="),
                            _int(int(three_outcomes.group("count"))),
                        ),
                    ),
                    draw_both,
                    ConditionalNode(
                        Predicate("compare", (heads, _str("="), _int(1))),
                        draw_exactly_one,
                        draw_one,
                    ),
                ),
            ),
        )

    until_tails = re.fullmatch(
        r"Flip a coin until you get tails\. This attack does "
        r"(?P<damage>\d+) damage for each heads you flipped\.",
        text,
        re.I,
    )
    if until_tails:
        result = Binding("coin_result", ValueType.STRUCTURED_RESULT)
        result_ref = VarRef(result.name, result.value_type)
        return ExactParse(
            "flip_until_tails_scaled_damage",
            _sequence(
                SampleRandomNode("flip_until_tails", result),
                _perform(
                    OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                    target="opponent_active",
                    amount=ValueExpr(
                        "multiply",
                        ValueType.INT,
                        (
                            _int(int(until_tails.group("damage"))),
                            ValueExpr(
                                "random_result_field",
                                ValueType.INT,
                                (result_ref, _str("heads")),
                            ),
                        ),
                    ),
                ),
            ),
        )

    two_energy_cost = re.fullmatch(
        r"Discard an? (?P<first>.+?) and an? (?P<second>.+?) from this "
        r"Pokemon\. If you can't discard both cards, this attack does nothing\.",
        text,
        re.I,
    )
    if two_energy_cost:
        def discard_attachment(raw_filter: str) -> PerformNode:
            return _perform(
                OperationKind.MOVE_CARDS,
                source="source_pokemon_attachments",
                destination="self_discard",
                amount=_int(1),
                parameters=(
                    ("filter", _card_filter(raw_filter)),
                    ("minimum", _int(1)),
                    ("maximum", _int(1)),
                ),
            )

        return ExactParse(
            "two_distinct_attachment_costs",
            CostGateNode(
                costs=(
                    discard_attachment(two_energy_cost.group("first")),
                    discard_attachment(two_energy_cost.group("second")),
                ),
                effect=NoOpNode("the attack resolves after both costs are paid"),
            ),
        )

    second_optional = re.fullmatch(
        r"You may discard a card from your hand\. Then, you may discard an? "
        r"(?P<filter>.+?) from your Active Pokemon\. If you discarded an? "
        r".+? in this way, draw (?P<draw>\d+) cards\.",
        text,
        re.I,
    )
    if second_optional:
        first = Binding("first_optional_discard", ValueType.ENTITY_SET, may_be_empty=True)
        second = Binding("second_optional_discard", ValueType.ENTITY_SET, may_be_empty=True)
        second_ref = VarRef(second.name, second.value_type)
        return ExactParse(
            "second_optional_result_gates_draw",
            _sequence(
                OptionalNode(
                    Chooser.SELF,
                    _perform(
                        OperationKind.MOVE_CARDS,
                        source="self_hand",
                        destination="self_discard",
                        amount=_int(1),
                        bind=first,
                    ),
                ),
                OptionalNode(
                    Chooser.SELF,
                    _perform(
                        OperationKind.MOVE_CARDS,
                        source="self_active_attachments",
                        destination="self_discard",
                        amount=_int(1),
                        parameters=(
                            (
                                "filter",
                                _card_filter(second_optional.group("filter")),
                            ),
                        ),
                        bind=second,
                    ),
                ),
                ConditionalNode(
                    Predicate(
                        "greater_than",
                        (
                            ValueExpr(
                                "cardinality",
                                ValueType.INT,
                                (second_ref,),
                            ),
                            _int(0),
                        ),
                    ),
                    _perform(
                        OperationKind.DRAW_CARDS,
                        target="self_player",
                        amount=_int(int(second_optional.group("draw"))),
                        parameters=(("destination", _str("self_hand")),),
                    ),
                ),
            ),
        )

    prediction = re.fullmatch(
        r"Your opponent chooses heads or tails\. Then, flip a coin\. If the "
        r"result matches their choice, you draw (?P<self_draw>\d+) cards\. "
        r"Otherwise, your opponent draws (?P<opponent_draw>\d+) cards\.",
        text,
        re.I,
    )
    if prediction:
        choice = Binding("opponent_prediction", ValueType.STRING)
        coin = Binding("coin_result", ValueType.STRUCTURED_RESULT)
        choice_ref = VarRef(choice.name, choice.value_type)
        coin_ref = VarRef(coin.name, coin.value_type)
        return ExactParse(
            "opponent_prediction_coin_branch",
            _sequence(
                ChoiceNode(
                    Chooser.OPPONENT,
                    1,
                    1,
                    (
                        ChoiceOption("heads", NoOpNode("choose heads")),
                        ChoiceOption("tails", NoOpNode("choose tails")),
                    ),
                    bind=choice,
                ),
                SampleRandomNode(
                    "coin_flips",
                    coin,
                    (("count", _int(1)),),
                ),
                ConditionalNode(
                    Predicate(
                        "equals",
                        (
                            ValueExpr(
                                "random_result_field",
                                ValueType.STRING,
                                (coin_ref, _str("face")),
                            ),
                            choice_ref,
                        ),
                    ),
                    _perform(
                        OperationKind.DRAW_CARDS,
                        target="self_player",
                        amount=_int(int(prediction.group("self_draw"))),
                        parameters=(("destination", _str("self_hand")),),
                    ),
                    _perform(
                        OperationKind.DRAW_CARDS,
                        target="opponent_player",
                        amount=_int(int(prediction.group("opponent_draw"))),
                        parameters=(("destination", _str("opponent_hand")),),
                    ),
                ),
            ),
        )

    random_target = re.fullmatch(
        r"Choose 1 of your opponent's Benched Pokemon at random\. Put "
        r"(?P<count>\d+) damage counters on it\. Then, switch it with your "
        r"opponent's Active Pokemon\.",
        text,
        re.I,
    )
    if random_target:
        selected = Binding("random_benched_pokemon", ValueType.POKEMON)
        selected_ref = VarRef(selected.name, selected.value_type)
        return ExactParse(
            "random_target_reused_by_counters_and_switch",
            _sequence(
                ChooseNode(
                    selected,
                    TargetSpec(
                        Chooser.RANDOM,
                        1,
                        1,
                        _entity(
                            EntityKind.POKEMON,
                            owner="opponent",
                            zones=("bench",),
                        ),
                    ),
                ),
                _perform(
                    OperationKind.PLACE_DAMAGE_COUNTERS,
                    target=selected_ref,
                    amount=_int(int(random_target.group("count"))),
                    parameters=(
                        ("counter_mode", _str("place")),
                        ("distribution", _str("per_target")),
                    ),
                ),
                _perform(
                    OperationKind.SWITCH,
                    target=selected_ref,
                    source="opponent_bench",
                    destination="opponent_active",
                    amount=_int(1),
                    parameters=(
                        ("player", _str("opponent")),
                        ("chooser", _str("random")),
                    ),
                ),
            ),
        )
    return None

def _parse_temporal_replacement_structures(text: str) -> ExactParse | None:
    """Parse one-shot windows, captured delayed targets, and conditional statics."""

    next_damage = re.fullmatch(
        r"During your opponent's next turn, the next time this Pokemon would "
        r"be damaged by an attack, prevent that damage\.",
        text,
        re.I,
    )
    if next_damage:
        event = EventPattern(
            EventKind.DAMAGE,
            actor="opponent_attacker",
            subject="source_pokemon",
            cause="attack",
        )
        return ExactParse(
            "next_damage_event_only_shield",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.PREVENT_EVENT,
                    subject="source_pokemon",
                    event_pattern=event,
                    parameters=(("occurrence", _str("next_matching_event")),),
                ),
                Lifetime(
                    TemporalWindow.OPPONENT_NEXT_TURN,
                    LifetimeAnchor.GAME_STATE,
                    Predicate("until_first_matching_event", (event,)),
                ),
            ),
        )

    delayed_heal = re.fullmatch(
        r"Choose 1 of your Pokemon\. At the end of your next turn, heal all "
        r"damage from that Pokemon\.",
        text,
        re.I,
    )
    if delayed_heal:
        chosen = Binding("delayed_heal_target", ValueType.POKEMON)
        chosen_ref = VarRef(chosen.name, chosen.value_type)
        return ExactParse(
            "captured_target_delayed_heal",
            _sequence(
                ChooseNode(
                    chosen,
                    TargetSpec(
                        Chooser.SELF,
                        1,
                        1,
                        _entity(
                            EntityKind.POKEMON,
                            owner="self",
                            zones=("in_play",),
                        ),
                    ),
                ),
                InstallTriggerNode(
                    EventPattern(EventKind.TURN_END, actor="self_player"),
                    _perform(
                        OperationKind.HEAL,
                        target=chosen_ref,
                        amount=ValueExpr(
                            "all_damage",
                            ValueType.INT,
                            (chosen_ref,),
                        ),
                    ),
                    Lifetime(
                        TemporalWindow.YOUR_NEXT_TURN,
                        LifetimeAnchor.GAME_STATE,
                    ),
                    occurrence="next_matching_event",
                    captured_bindings=(("target", chosen_ref),),
                ),
            ),
        )

    retreat_lock = re.fullmatch(
        r"During your opponent's next turn, the Defending Pokemon can't "
        r"retreat, even if it moves to the Bench\.",
        text,
        re.I,
    )
    if retreat_lock:
        return ExactParse(
            "identity_preserving_retreat_lock",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.RESTRICT_ACTION,
                    subject="defending_pokemon",
                    parameters=(
                        ("action", _str("retreat")),
                        ("tracks_identity_across_zones", _bool(True)),
                    ),
                ),
                Lifetime(
                    TemporalWindow.OPPONENT_NEXT_TURN,
                    LifetimeAnchor.TARGET,
                ),
            ),
        )

    prize_reduction = re.fullmatch(
        r"If this Pokemon is Knocked Out by damage from an attack, your "
        r"opponent takes (?P<count>\d+) fewer Prize cards? for that Knock Out\.",
        text,
        re.I,
    )
    if prize_reduction:
        return ExactParse(
            "source_knockout_prize_reduction",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.MODIFY_PROPERTY,
                    subject="opponent_player",
                    event_pattern=EventPattern(
                        EventKind.KNOCK_OUT,
                        subject="source_pokemon",
                        cause="attack_damage",
                    ),
                    property_name="prize_cards_taken",
                    value=ValueExpr(
                        "modify",
                        ValueType.INT,
                        (
                            _str("fewer"),
                            _int(int(prize_reduction.group("count"))),
                        ),
                    ),
                    parameters=(("prize_zone", _str("opponent_prizes")),),
                ),
                Lifetime(
                    TemporalWindow.WHILE_SOURCE_IN_PLAY,
                    LifetimeAnchor.SOURCE,
                ),
            ),
        )

    leaving_tool = re.fullmatch(
        r"When this card leaves play, discard all (?P<filter>.+?) from the "
        r"Pokemon this card was attached to\.",
        text,
        re.I,
    )
    if leaving_tool:
        former_host = Binding("former_attached_pokemon", ValueType.POKEMON)
        former_host_ref = VarRef(former_host.name, former_host.value_type)
        return ExactParse(
            "leaving_attachment_uses_former_host",
            InstallTriggerNode(
                EventPattern(
                    EventKind.CARD_MOVED,
                    subject="source_card",
                    source="pokemon_attachment",
                    object="out_of_play",
                    cause="leaves_play",
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source=ValueExpr(
                        "attachments_of",
                        ValueType.ENTITY_SET,
                        (former_host_ref,),
                    ),
                    destination="self_discard",
                    amount=ValueExpr("all_matching", ValueType.INT, ()),
                    parameters=(
                        ("filter", _card_filter(leaving_tool.group("filter"))),
                        ("attachment_zone", _str("self_attachments")),
                    ),
                ),
                Lifetime(
                    TemporalWindow.WHILE_SOURCE_IN_PLAY,
                    LifetimeAnchor.ATTACHMENT,
                ),
                occurrence="next_matching_event",
                trigger_bindings=(former_host,),
            ),
        )

    attach_then_discard = re.fullmatch(
        r"When you attach this card from your hand to 1 of your Pokemon, at the "
        r"end of that turn, discard this card\.",
        text,
        re.I,
    )
    if attach_then_discard:
        return ExactParse(
            "attach_installs_turn_end_self_discard",
            InstallTriggerNode(
                EventPattern(EventKind.TURN_END, actor="self_player"),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="pokemon_attachment",
                    destination="self_discard",
                    target="source_card",
                    amount=_int(1),
                ),
                Lifetime(
                    TemporalWindow.CURRENT_TURN,
                    LifetimeAnchor.GAME_STATE,
                ),
                occurrence="next_matching_event",
            ),
        )

    current_turn_bonus = re.fullmatch(
        r"Until the end of this turn, attacks used by your Pokemon do "
        r"(?P<amount>\d+) more damage\.",
        text,
        re.I,
    )
    if current_turn_bonus:
        return ExactParse(
            "current_turn_attack_damage_bonus",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.MODIFY_PROPERTY,
                    subject=_entity(
                        EntityKind.POKEMON,
                        owner="self",
                        zones=("in_play",),
                    ),
                    property_name="attack_damage",
                    value=ValueExpr(
                        "add",
                        ValueType.INT,
                        (_int(int(current_turn_bonus.group("amount"))),),
                    ),
                ),
                Lifetime(
                    TemporalWindow.CURRENT_TURN,
                    LifetimeAnchor.GAME_STATE,
                ),
            ),
        )

    conditional_bonus = re.fullmatch(
        r"As long as your Active Pokemon has an? (?P<filter>.+?) attached, its "
        r"attacks do (?P<amount>\d+) more damage\.",
        text,
        re.I,
    )
    if conditional_bonus:
        condition = Predicate(
            "attachment_count",
            (
                "self_active",
                _str(_slug(conditional_bonus.group("filter"))),
                _str(">"),
                _int(0),
            ),
        )
        return ExactParse(
            "conditional_active_attack_bonus",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.MODIFY_PROPERTY,
                    subject="self_active",
                    property_name="attack_damage",
                    value=ValueExpr(
                        "add",
                        ValueType.INT,
                        (_int(int(conditional_bonus.group("amount"))),),
                    ),
                    parameters=(("requires", condition),),
                ),
                Lifetime(
                    TemporalWindow.WHILE_CONDITION_HOLDS,
                    LifetimeAnchor.TARGET,
                    Predicate("not", (condition,)),
                ),
            ),
        )
    return None

__all__ = ('_parse_bound_pipeline_structures', '_parse_event_payload_structures', '_parse_nested_random_and_failure_structures', '_parse_temporal_replacement_structures')
