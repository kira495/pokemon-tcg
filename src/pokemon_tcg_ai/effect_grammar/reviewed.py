"""Reviewed complex templates that do not fit atomic grammar."""

from __future__ import annotations

import re
from typing import Any, Callable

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
    ENERGY_TYPES,
    _card_filter,
    _source_zone,
    _target_phrase,
    _quantity_for_each,
    _pokemon_descriptor_traits,
)
from .registry import (
    callable_registry_fingerprint,
    callable_registry_manifest,
)

def _parse_reviewed_00_reveal_opponent_deck_bench_basics(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Reveal the top (?P<count>\d+) cards of your opponent's deck\. You may "
        r"choose any number of Basic Pokemon you find there and put those "
        r"Pokemon onto their Bench\. Your opponent shuffles the other cards "
        r"back into their deck\.",
        text,
        re.I,
    ):
        count = int(re.search(r"top (\d+)", text, re.I).group(1))
        binding = Binding("revealed_deck_cards", ValueType.ENTITY_SET)
        return ExactParse(
            "reveal_opponent_deck_bench_basics",
            _sequence(
                _perform(
                    OperationKind.REVEAL_CARDS,
                    target="opponent_deck_top",
                    amount=_int(count),
                    bind=binding,
                ),
                OptionalNode(
                    Chooser.SELF,
                    _perform(
                        OperationKind.MOVE_CARDS,
                        source="opponent_deck_top",
                        destination="opponent_bench",
                        amount=ValueExpr("all_matching", ValueType.INT, ()),
                        parameters=(
                            ("chooser", _str("self")),
                            ("filter", _card_filter("Basic Pokemon")),
                            ("minimum", _int(0)),
                        ),
                    ),
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="opponent_deck_top",
                    destination="opponent_deck",
                    target=VarRef(binding.name, binding.value_type),
                    parameters=(("remainder", _bool(True)),),
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target="opponent_deck"),
            ),
        )
    return None


def _parse_reviewed_01_repeated_choice_damage_volley(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Choose 1 of your opponent's Pokemon 6 times\. \(You can choose the "
        r"same Pokemon more than once\.\) For each time you chose a Pokemon, do "
        r"20 damage to it\. This damage isn't affected by Weakness or "
        r"Resistance\.",
        text,
        re.I,
    ):
        target_binding = Binding("volley_target", ValueType.POKEMON)
        return ExactParse(
            "repeated_choice_damage_volley",
            ForEachNode(
                ValueExpr("repeat", ValueType.INT, (_int(6),)),
                Binding("volley_index", ValueType.INT),
                _sequence(
                    ChooseNode(
                        target_binding,
                        TargetSpec(
                            Chooser.SELF,
                            1,
                            1,
                            _entity(
                                EntityKind.POKEMON, owner="opponent", zones=("in_play",)
                            ),
                            distinct=False,
                        ),
                    ),
                    _perform(
                        OperationKind.DEAL_EFFECT_DAMAGE,
                        target=VarRef(target_binding.name, target_binding.value_type),
                        amount=_int(20),
                        parameters=(
                            ("apply_weakness", _bool(False)),
                            ("apply_resistance", _bool(False)),
                        ),
                    ),
                ),
            ),
        )
    return None


def _parse_reviewed_02_tera_expanded_bench(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Each player who has any Tera Pokemon in play can have up to 8 Pokemon "
        r"on their Bench\.\s*If a player no longer has any Tera Pokemon in "
        r"play, that player discards Pokemon from their Bench until they have "
        r"5\. When this card leaves play, both players discard Pokemon from "
        r"their Bench until they have 5, and the player who played this card "
        r"discards first\.",
        text,
        re.I | re.S,
    ):
        def shrink_bench(cause: str) -> Any:
            return InstallTriggerNode(
                EventPattern(EventKind.CUSTOM, cause=cause),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="in_play_bench",
                    destination="owner_discard",
                    amount=ValueExpr(
                        "pokemon_over_bench_size", ValueType.INT, (_int(5),)
                    ),
                    parameters=(("owner_discards_first", _str("card_owner")),),
                ),
                Lifetime(TemporalWindow.REST_OF_GAME, LifetimeAnchor.GAME_STATE),
            )
        return ExactParse(
            "tera_expanded_bench",
            _sequence(
                InstallRuleNode(
                    RuleSpec(
                        RuleKind.MODIFY_PROPERTY,
                        subject="each_player",
                        property_name="bench_size",
                        value=_int(8),
                        parameters=(("requires", _str("tera_pokemon_in_play")),),
                    ),
                    Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
                ),
                shrink_bench("player_lost_all_tera_pokemon"),
                shrink_bench("this_card_leaves_play"),
            ),
        )
    return None


def _parse_reviewed_03_boomerang_energy_reattach(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"If this card is discarded by an effect of an attack used by the "
        r"Pokemon this card is attached to, attach this card from your discard "
        r"pile to that Pokemon after attacking\.",
        text,
        re.I,
    ):
        return ExactParse(
            "boomerang_energy_reattach",
            InstallTriggerNode(
                EventPattern(
                    EventKind.CARD_MOVED,
                    subject="source_card",
                    object="self_discard",
                    cause="attack_effect_of_attached_pokemon",
                ),
                _perform(
                    OperationKind.ATTACH_CARD,
                    source="self_discard",
                    target="previously_referenced_pokemon",
                    amount=_int(1),
                    parameters=(
                        ("cards", _str("source_card")),
                        ("timing", _str("after_attack")),
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.ATTACHMENT),
            ),
        )
    return None


def _parse_reviewed_04_setup_active_placement(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"If this Pokemon is in your hand when you are setting up to play, you "
        r"may put it face down in the Active Spot\.",
        text,
        re.I,
    ):
        return ExactParse(
            "setup_active_placement",
            ConditionalNode(
                Predicate(
                    "in_zone_during",
                    ("source_card", _str("self_hand"), _str("setup")),
                ),
                OptionalNode(
                    Chooser.SELF,
                    _perform(
                        OperationKind.MOVE_CARDS,
                        source="self_hand",
                        destination="self_active",
                        target="source_card",
                        amount=_int(1),
                        parameters=(
                            ("face_down", _bool(True)),
                            ("timing", _str("setup")),
                        ),
                    ),
                ),
            ),
        )
    return None


def _parse_reviewed_05_grant_tool_attack(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"The Mega Zygarde \{ex\} this card is attached to can use the attack "
        r"on this card\. \(You still need the necessary Energy to use this "
        r"attack\.\)",
        text,
        re.I,
    ):
        return ExactParse(
            "grant_tool_attack",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.GRANT_CAPABILITY,
                    subject="attached_pokemon",
                    property_name="usable_attacks",
                    value=_str("attacks_printed_on_source_card"),
                    parameters=(
                        ("host_filter", _str("mega_zygarde_ex")),
                        ("pay_costs", _bool(True)),
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.ATTACHMENT),
            ),
        )
    return None


def _parse_reviewed_06_attach_discard_energy_up_to_opponent_energy(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Choose Basic \{L\} Energy cards from your discard pile up to the "
        r"amount of Energy attached to all of your opponent's Pokemon and "
        r"attach them to your \{L\} Pokemon in any way you like\.",
        text,
        re.I,
    ):
        return ExactParse(
            "attach_discard_energy_up_to_opponent_energy",
            _perform(
                OperationKind.ATTACH_CARD,
                source="self_discard",
                target=_entity(
                    EntityKind.POKEMON,
                    owner="self",
                    zones=("in_play",),
                    traits=("pokemon_type:lightning",),
                ),
                amount=ValueExpr(
                    "attached_energy_count", ValueType.INT, ("all_opponent_pokemon",)
                ),
                parameters=(
                    ("filter", _card_filter("Basic {L} Energy cards")),
                    ("minimum", _int(0)),
                    ("distribution", _str("any_way")),
                ),
            ),
        )
    return None


def _parse_reviewed_07_look_top_reorder_or_bottom(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Look at the top 3 cards of your deck and put them back in any order, "
        r"or shuffle them and put them on the bottom of your deck\.",
        text,
        re.I,
    ):
        binding = Binding("looked_at_cards", ValueType.ENTITY_SET)
        return ExactParse(
            "look_top_reorder_or_bottom",
            _sequence(
                PerformNode(
                    Operation(
                        kind=OperationKind.LOOK_AT_CARDS,
                        source="self_deck_top",
                        amount=_int(3),
                    ),
                    bind=binding,
                ),
                ChoiceNode(
                    Chooser.SELF,
                    1,
                    1,
                    (
                        ChoiceOption(
                            "reorder_top",
                            _perform(
                                OperationKind.REORDER_ZONE,
                                target="self_deck_top",
                                amount=_int(3),
                                parameters=(("chooser", _str("self")),),
                            ),
                        ),
                        ChoiceOption(
                            "shuffle_to_bottom",
                            _perform(
                                OperationKind.MOVE_CARDS,
                                source="self_deck_top",
                                destination="self_deck_bottom",
                                target=VarRef(binding.name, binding.value_type),
                                parameters=(("order", _str("shuffled")),),
                            ),
                        ),
                    ),
                ),
            ),
        )
    return None


def _parse_reviewed_08_confusion_persists_through_evolution(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Confused Pokemon \(both yours and your opponent's\) don't recover "
        r"from that Special Condition when they evolve or devolve\.",
        text,
        re.I,
    ):
        return ExactParse(
            "confusion_persists_through_evolution",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.PREVENT_EVENT,
                    subject=_entity(
                        EntityKind.POKEMON,
                        owner="both",
                        zones=("in_play",),
                        traits=("status:confused",),
                    ),
                    event_pattern=EventPattern(
                        EventKind.CUSTOM, cause="status_recovery_on_evolution"
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    return None


def _parse_reviewed_09_eevee_flexible_evolution(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"This Pokemon can evolve into any Pokemon \{ex\} that evolves from "
        r"Eevee if you play it from your hand onto this Pokemon\. \(This "
        r"Pokemon can't evolve during your first turn or the turn you play "
        r"it\.\)",
        text,
        re.I,
    ):
        return ExactParse(
            "eevee_flexible_evolution",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.GRANT_CAPABILITY,
                    subject="source_pokemon",
                    property_name="evolves_into",
                    value=_entity(
                        EntityKind.CARD,
                        traits=("category:pokemon", "rule_box:ex"),
                        constraints=(
                            Predicate("evolves_from_name", (_str("eevee"),)),
                        ),
                    ),
                    parameters=(("play_source", _str("self_hand")),),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    return None


def _parse_reviewed_10_energized_pokemon_status_immunity(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Each Pokemon that has any Energy attached \(both yours and your "
        r"opponent's\) recovers from all Special Conditions and can't be "
        r"affected by any Special Conditions\.",
        text,
        re.I,
    ):
        subject = _entity(
            EntityKind.POKEMON,
            owner="both",
            zones=("in_play",),
            constraints=(
                Predicate(
                    "attachment_count",
                    ("candidate", _str("energy"), _str(">"), _int(0)),
                ),
            ),
        )
        return ExactParse(
            "energized_pokemon_status_immunity",
            SimultaneousNode(
                (
                    _perform(
                        OperationKind.REMOVE_STATUS,
                        target=subject,
                        parameters=(("status", _str("all")),),
                    ),
                    InstallRuleNode(
                        RuleSpec(
                            RuleKind.PREVENT_EVENT,
                            subject=subject,
                            event_pattern=EventPattern(
                                EventKind.CUSTOM, cause="apply_special_condition"
                            ),
                        ),
                        Lifetime(
                            TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE
                        ),
                    ),
                )
            ),
        )
    return None


def _parse_reviewed_11_coin_gated_damage_prevention(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"If this Pokemon has any \{D\} Energy attached and is damaged by an "
        r"attack, flip a coin\. If heads, prevent that damage\.",
        text,
        re.I,
    ):
        coin = Binding("coin_result", ValueType.STRUCTURED_RESULT)
        return ExactParse(
            "coin_gated_damage_prevention",
            InstallTriggerNode(
                EventPattern(
                    EventKind.DAMAGE,
                    subject="source_pokemon",
                    cause="attack",
                    filters=(
                        Predicate(
                            "attachment_count",
                            (
                                "source_pokemon",
                                _str("darkness_energy"),
                                _str(">"),
                                _int(0),
                            ),
                        ),
                    ),
                ),
                _sequence(
                    SampleRandomNode("coin_flips", coin, (("count", _int(1)),)),
                    ConditionalNode(
                        Predicate(
                            "coin_result_is",
                            (VarRef(coin.name, coin.value_type), _str("heads")),
                        ),
                        InstallRuleNode(
                            RuleSpec(
                                RuleKind.PREVENT_EVENT,
                                subject="source_pokemon",
                                event_pattern=EventPattern(
                                    EventKind.DAMAGE,
                                    subject="source_pokemon",
                                    cause="triggering_attack",
                                ),
                            ),
                            Lifetime(TemporalWindow.IMMEDIATE, LifetimeAnchor.GAME_STATE),
                        ),
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    return None


def _parse_reviewed_12_grass_rapid_evolution(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Each player's \{G\} Pokemon can evolve into \{G\} Pokemon during the "
        r"turn they play those Pokemon, except during their first turn\.",
        text,
        re.I,
    ):
        return ExactParse(
            "grass_rapid_evolution",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.GRANT_CAPABILITY,
                    subject=_entity(
                        EntityKind.POKEMON,
                        owner="both",
                        zones=("in_play",),
                        traits=("pokemon_type:grass",),
                    ),
                    property_name="evolve_without_wait",
                    value=_bool(True),
                    parameters=(
                        ("evolution_filter", _str("pokemon_type:grass")),
                        ("except_first_turn", _bool(True)),
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    return None


def _parse_reviewed_13_both_active_retreat_cost_increase(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"As long as the Pokemon this card is attached to is in the Active "
        r"Spot, the Retreat Cost of both Active Pokemon is \{C\} more\.",
        text,
        re.I,
    ):
        return ExactParse(
            "both_active_retreat_cost_increase",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.MODIFY_PROPERTY,
                    subject="both_active_pokemon",
                    property_name="retreat_cost",
                    value=ValueExpr("add_colorless_units", ValueType.INT, (_int(1),)),
                ),
                Lifetime(
                    TemporalWindow.WHILE_CONDITION_HOLDS,
                    LifetimeAnchor.ATTACHMENT,
                    Predicate("in_zone", ("attached_pokemon", _str("active_spot"))),
                ),
            ),
        )
    return None


def _parse_reviewed_14_both_players_discard_to_hand_size(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Each player discards cards from their hand until they have 5 cards "
        r"in their hand\. Your opponent discards first\. \(If a player has 5 or "
        r"fewer cards in their hand, they do not discard\.\)",
        text,
        re.I,
    ):
        def discard_to_five(owner: str) -> Any:
            return _perform(
                OperationKind.MOVE_CARDS,
                source=f"{owner}_hand",
                destination=f"{owner}_discard",
                amount=ValueExpr(
                    "cards_over_hand_size",
                    ValueType.INT,
                    (_str("opponent" if owner == "opponent" else "self"), _int(5)),
                ),
                parameters=(("chooser", _str(owner)),),
            )
        return ExactParse(
            "both_players_discard_to_hand_size",
            _sequence(discard_to_five("opponent"), discard_to_five("self")),
        )
    return None


def _parse_reviewed_15_coin_flip_asymmetric_refresh(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Each player shuffles their hand into their deck\. Then, flip a "
        r"coin\. If heads, you draw 5 cards, and your opponent draws 3 cards\. "
        r"If tails, you draw 3 cards, and your opponent draws 5 cards\.",
        text,
        re.I,
    ):
        coin = Binding("coin_result", ValueType.STRUCTURED_RESULT)
        def shuffle_in(owner: str) -> Any:
            return _sequence(
                _perform(
                    OperationKind.MOVE_CARDS,
                    source=f"{owner}_hand",
                    destination=f"{owner}_deck",
                    amount=ValueExpr(
                        "all_cards_in_zone", ValueType.INT, (f"{owner}_hand",)
                    ),
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target=f"{owner}_deck"),
            )
        def draws(self_count: int, opponent_count: int) -> Any:
            return SimultaneousNode(
                (
                    _perform(
                        OperationKind.DRAW_CARDS,
                        target="self_player",
                        amount=_int(self_count),
                    ),
                    _perform(
                        OperationKind.DRAW_CARDS,
                        target="opponent_player",
                        amount=_int(opponent_count),
                    ),
                )
            )
        return ExactParse(
            "coin_flip_asymmetric_refresh",
            _sequence(
                SimultaneousNode((shuffle_in("self"), shuffle_in("opponent"))),
                SampleRandomNode("coin_flips", coin, (("count", _int(1)),)),
                ConditionalNode(
                    Predicate(
                        "coin_result_is",
                        (VarRef(coin.name, coin.value_type), _str("heads")),
                    ),
                    draws(5, 3),
                    draws(3, 5),
                ),
            ),
        )
    return None


def _parse_reviewed_16_both_players_bottom_hand_flip_draw(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Each player shuffles their hand and puts it on the bottom of their "
        r"deck\. If either player put any cards on the bottom of their deck in "
        r"this way, each player flips a coin\. If heads, that player draws 6 "
        r"cards\. If tails, they draw 3 cards\.",
        text,
        re.I,
    ):
        def hand_to_bottom(owner: str) -> Any:
            return _perform(
                OperationKind.MOVE_CARDS,
                source=f"{owner}_hand",
                destination=f"{owner}_deck_bottom",
                amount=ValueExpr(
                    "all_cards_in_zone", ValueType.INT, (f"{owner}_hand",)
                ),
                parameters=(("order", _str("shuffled")),),
            )
        player = Binding("iterated_player", ValueType.PLAYER)
        player_coin = Binding("player_coin_result", ValueType.STRUCTURED_RESULT)
        per_player = ForEachNode(
            _entity(EntityKind.PLAYER, owner="both"),
            player,
            _sequence(
                SampleRandomNode(
                    "coin_flips",
                    player_coin,
                    (
                        ("count", _int(1)),
                        ("flipper", VarRef(player.name, player.value_type)),
                    ),
                ),
                ConditionalNode(
                    Predicate(
                        "coin_result_is",
                        (VarRef(player_coin.name, player_coin.value_type), _str("heads")),
                    ),
                    _perform(
                        OperationKind.DRAW_CARDS,
                        target=VarRef(player.name, player.value_type),
                        amount=_int(6),
                    ),
                    _perform(
                        OperationKind.DRAW_CARDS,
                        target=VarRef(player.name, player.value_type),
                        amount=_int(3),
                    ),
                ),
            ),
        )
        return ExactParse(
            "both_players_bottom_hand_flip_draw",
            _sequence(
                SimultaneousNode((hand_to_bottom("self"), hand_to_bottom("opponent"))),
                ConditionalNode(
                    Predicate(
                        "previous_effect_marker", (_str("put_cards_on_deck_bottom"),)
                    ),
                    per_player,
                ),
            ),
        )
    return None


def _parse_reviewed_17_heavy_baton_energy_salvage(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"If the Pokemon this card is attached to has a Retreat Cost of "
        r"exactly 4, is in the Active Spot, and is Knocked Out by damage from "
        r"an attack from your opponent's Pokemon, move up to 3 Basic Energy "
        r"cards from that Pokemon to your Benched Pokemon in any way you "
        r"like\.",
        text,
        re.I,
    ):
        return ExactParse(
            "heavy_baton_energy_salvage",
            InstallTriggerNode(
                EventPattern(
                    EventKind.KNOCK_OUT,
                    subject="attached_pokemon",
                    cause="attack_damage",
                    filters=(
                        Predicate(
                            "compare",
                            (
                                ValueExpr(
                                    "retreat_cost_units",
                                    ValueType.INT,
                                    ("attached_pokemon",),
                                ),
                                _str("="),
                                _int(4),
                            ),
                        ),
                        Predicate("in_zone", ("attached_pokemon", _str("active_spot"))),
                    ),
                ),
                _perform(
                    OperationKind.MOVE_ATTACHMENT,
                    source="attached_pokemon",
                    destination=_entity(EntityKind.POKEMON, owner="self", zones=("bench",)),
                    amount=ValueExpr("chosen_count_up_to", ValueType.INT, (_int(3),)),
                    parameters=(
                        ("filter", _card_filter("Basic Energy cards")),
                        ("distribution", _str("any_way")),
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.ATTACHMENT),
            ),
        )
    return None


def _parse_reviewed_18_water_energy_salvage(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"When 1 of your \{W\} Pokemon is Knocked Out by damage from an attack "
        r"from your opponent's Pokemon, you may put all Basic \{W\} Energy "
        r"attached to that Pokemon into your hand instead of the discard "
        r"pile\.",
        text,
        re.I,
    ):
        return ExactParse(
            "water_energy_salvage",
            InstallTriggerNode(
                EventPattern(
                    EventKind.KNOCK_OUT,
                    subject=_entity(
                        EntityKind.POKEMON,
                        owner="self",
                        zones=("in_play",),
                        traits=("pokemon_type:water",),
                    ),
                    cause="attack_damage",
                ),
                OptionalNode(
                    Chooser.SELF,
                    _perform(
                        OperationKind.MOVE_CARDS,
                        source="previously_referenced_pokemon_attachments",
                        destination="self_hand",
                        amount=ValueExpr("all_matching", ValueType.INT, ()),
                        parameters=(
                            ("filter", _card_filter("Basic {W} Energy cards")),
                            ("replaces", _str("discard_on_knockout")),
                        ),
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    return None


def _parse_reviewed_19_knockout_lowest_hp_pokemon(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Choose a Pokemon in play \(yours or your opponent's\) that has the "
        r"least HP remaining, except for this Pokemon, and it is Knocked "
        r"Out\.",
        text,
        re.I,
    ):
        binding = Binding("lowest_hp_pokemon", ValueType.POKEMON)
        return ExactParse(
            "knockout_lowest_hp_pokemon",
            _sequence(
                ChooseNode(
                    binding,
                    TargetSpec(
                        Chooser.SELF,
                        1,
                        1,
                        _entity(
                            EntityKind.POKEMON,
                            owner="both",
                            zones=("in_play",),
                            constraints=(
                                Predicate("has_least_remaining_hp", ("candidate",)),
                                Predicate(
                                    "not",
                                    (Predicate("is_source_pokemon", ("candidate",)),),
                                ),
                            ),
                        ),
                    ),
                ),
                _perform(
                    OperationKind.KNOCK_OUT,
                    target=VarRef(binding.name, binding.value_type),
                ),
            ),
        )
    return None


def _parse_reviewed_20_opponent_chooses_prizes_or_draw(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Ask your opponent if each player may take a Prize card\. If yes, "
        r"each player takes a Prize card\. If no, you draw 4 cards\.",
        text,
        re.I,
    ):
        return ExactParse(
            "opponent_chooses_prizes_or_draw",
            ChoiceNode(
                Chooser.OPPONENT,
                1,
                1,
                (
                    ChoiceOption(
                        "yes_both_take_prize",
                        SimultaneousNode(
                            (
                                _perform(
                                    OperationKind.TAKE_PRIZE_CARDS,
                                    target="self_player",
                                    amount=_int(1),
                                ),
                                _perform(
                                    OperationKind.TAKE_PRIZE_CARDS,
                                    target="opponent_player",
                                    amount=_int(1),
                                ),
                            )
                        ),
                    ),
                    ChoiceOption(
                        "no_you_draw",
                        _perform(
                            OperationKind.DRAW_CARDS,
                            target="self_player",
                            amount=_int(4),
                        ),
                    ),
                ),
            ),
        )
    return None


def _parse_reviewed_21_dual_mill_scaled_damage(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Discard the top card of each player's deck\. This attack does 140 "
        r"more damage for each Energy card discarded in this way\.",
        text,
        re.I,
    ):
        self_mill = Binding("self_milled_card", ValueType.CARD)
        opponent_mill = Binding("opponent_milled_card", ValueType.CARD)
        return ExactParse(
            "dual_mill_scaled_damage",
            _sequence(
                SimultaneousNode(
                    (
                        PerformNode(
                            Operation(
                                kind=OperationKind.MOVE_CARDS,
                                source="self_deck_top",
                                destination="self_discard",
                                amount=_int(1),
                            ),
                            bind=self_mill,
                        ),
                        PerformNode(
                            Operation(
                                kind=OperationKind.MOVE_CARDS,
                                source="opponent_deck_top",
                                destination="opponent_discard",
                                amount=_int(1),
                            ),
                            bind=opponent_mill,
                        ),
                    )
                ),
                _perform(
                    OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                    target="opponent_active",
                    amount=ValueExpr(
                        "modify_printed_attack_damage",
                        ValueType.INT,
                        (
                            _str("more"),
                            ValueExpr(
                                "multiply",
                                ValueType.INT,
                                (
                                    _int(140),
                                    ValueExpr(
                                        "matching_card_count",
                                        ValueType.INT,
                                        (
                                            VarRef(self_mill.name, self_mill.value_type),
                                            VarRef(
                                                opponent_mill.name,
                                                opponent_mill.value_type,
                                            ),
                                            _card_filter("Energy cards"),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )
    return None


def _parse_reviewed_22_opponent_hand_refresh_same_size(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Your opponent counts the cards in their hand, shuffles those cards, "
        r"and puts them on the bottom of their deck\. If they do, they draw "
        r"that many cards\.",
        text,
        re.I,
    ):
        returned = Binding("returned_cards", ValueType.ENTITY_SET, may_be_empty=True)
        return ExactParse(
            "opponent_hand_refresh_same_size",
            _sequence(
                PerformNode(
                    Operation(
                        kind=OperationKind.MOVE_CARDS,
                        source="opponent_hand",
                        destination="opponent_deck_bottom",
                        amount=ValueExpr(
                            "all_cards_in_zone", ValueType.INT, ("opponent_hand",)
                        ),
                        parameters=(("order", _str("shuffled")),),
                    ),
                    bind=returned,
                ),
                ConditionalNode(
                    Predicate("previous_effect_marker", (_str("they_do"),)),
                    _perform(
                        OperationKind.DRAW_CARDS,
                        target="opponent_player",
                        amount=ValueExpr(
                            "cardinality",
                            ValueType.INT,
                            (VarRef(returned.name, returned.value_type),),
                        ),
                    ),
                ),
            ),
        )
    return None


def _parse_reviewed_23_each_player_costed_psychic_draw(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Once during each player's turn, that player may discard an Energy "
        r"card from their hand in order to draw cards until they have as many "
        r"cards in their hand as they have \{P\} Pokemon in play\.",
        text,
        re.I,
    ):
        return ExactParse(
            "each_player_costed_psychic_draw",
            InstallTriggerNode(
                EventPattern(
                    EventKind.CUSTOM, actor="each_player", cause="turn_window"
                ),
                OptionalNode(
                    Chooser.SELF,
                    CostGateNode(
                        costs=(
                            _perform(
                                OperationKind.MOVE_CARDS,
                                source="self_hand",
                                destination="self_discard",
                                amount=_int(1),
                                parameters=(
                                    ("filter", _card_filter("Energy card")),
                                ),
                            ),
                        ),
                        effect=_perform(
                            OperationKind.DRAW_CARDS,
                            target="self_player",
                            amount=ValueExpr(
                                "cards_until_hand_size",
                                ValueType.INT,
                                (
                                    ValueExpr(
                                        "entity_count",
                                        ValueType.INT,
                                        (
                                            _entity(
                                                EntityKind.POKEMON,
                                                owner="self",
                                                zones=("in_play",),
                                                traits=("pokemon_type:psychic",),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
                occurrence="once_per_player_turn",
            ),
        )
    return None


def _parse_reviewed_24_mill_and_invoke_card(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Discard the top card of your deck, and if that card is a "
        r"(?P<kind>Supporter card|Pokemon that doesn't have a Rule Box), "
        r"(?P<use>use the effect of that card as the effect of this attack|"
        r"choose 1 of its attacks and use it as this attack)\."
        r"(?: \(Pokemon \{ex\}[^)]*\))?",
        text,
        re.I,
    ):
        kind = re.search(
            r"if that card is a (Supporter card|Pokemon that doesn't have a Rule Box)",
            text,
            re.I,
        ).group(1)
        is_supporter = kind.lower().startswith("supporter")
        milled = Binding("milled_card", ValueType.CARD)
        condition = (
            Predicate(
                "card_matches_filter",
                (
                    VarRef(milled.name, milled.value_type),
                    _card_filter("Supporter card"),
                ),
            )
            if is_supporter
            else Predicate(
                "card_matches_filter",
                (
                    VarRef(milled.name, milled.value_type),
                    _card_filter("Pokemon that doesn't have a Rule Box"),
                ),
            )
        )
        if is_supporter:
            invoke: Any = InvokeReferencedEffectNode(
                VarRef(milled.name, milled.value_type),
                mode="use_effect_as_current_attack",
                cost_policy="ignore_referenced_attack_energy_cost",
                source_context_policy="current_attacker",
            )
        else:
            chosen = Binding("chosen_attack", ValueType.ATTACK)
            invoke = _sequence(
                ChooseNode(
                    chosen,
                    TargetSpec(
                        Chooser.SELF,
                        1,
                        1,
                        _entity(
                            EntityKind.ATTACK,
                            constraints=(
                                Predicate(
                                    "attack_of_card",
                                    (VarRef(milled.name, milled.value_type),),
                                ),
                            ),
                        ),
                    ),
                ),
                InvokeReferencedEffectNode(
                    VarRef(chosen.name, chosen.value_type),
                    mode="use_as_current_attack",
                    cost_policy="ignore_referenced_attack_energy_cost",
                    source_context_policy="current_attacker",
                ),
            )
        return ExactParse(
            "mill_and_invoke_card",
            _sequence(
                PerformNode(
                    Operation(
                        kind=OperationKind.MOVE_CARDS,
                        source="self_deck_top",
                        destination="self_discard",
                        amount=_int(1),
                    ),
                    bind=milled,
                ),
                ConditionalNode(condition, invoke),
            ),
        )
    return None


def _parse_reviewed_25_recycle_prize_cards(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Count your Prize cards, shuffle them, and put them on the bottom of "
        r"your deck\. Then, take that many cards from the top of your deck and "
        r"put them face down as your Prize cards\.",
        text,
        re.I,
    ):
        return ExactParse(
            "recycle_prize_cards",
            _sequence(
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_prizes",
                    destination="self_deck_bottom",
                    amount=ValueExpr(
                        "all_cards_in_zone", ValueType.INT, ("self_prizes",)
                    ),
                    parameters=(("order", _str("shuffled")),),
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_deck_top",
                    destination="self_prizes",
                    amount=ValueExpr("previous_effect_count", ValueType.INT, ()),
                    parameters=(("face_down", _bool(True)),),
                ),
            ),
        )
    return None


def _parse_reviewed_26_use_pre_evolution_attacks(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Each of your evolved Pokemon can use any attack from its previous "
        r"Evolutions\. \(You still need the necessary Energy to use each "
        r"attack\.\)",
        text,
        re.I,
    ):
        return ExactParse(
            "use_pre_evolution_attacks",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.GRANT_CAPABILITY,
                    subject=_entity(
                        EntityKind.POKEMON,
                        owner="self",
                        zones=("in_play",),
                        traits=("stage:evolution",),
                    ),
                    property_name="usable_attacks",
                    value=_str("attacks_of_previous_evolutions"),
                    parameters=(("pay_costs", _bool(True)),),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    return None


def _parse_reviewed_27_rotom_double_tools(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Each of your Pokemon that has \"Rotom\" in its name may have up to 2 "
        r"Pokemon Tool cards attached\. If this Ability goes away, discard "
        r"Pokemon Tools from those Pokemon until only 1 remains on each\.",
        text,
        re.I,
    ):
        rotom_query = _entity(
            EntityKind.POKEMON,
            owner="self",
            zones=("in_play",),
            constraints=(Predicate("name_contains", (_str("Rotom"),)),),
        )
        return ExactParse(
            "rotom_double_tools",
            _sequence(
                InstallRuleNode(
                    RuleSpec(
                        RuleKind.MODIFY_PROPERTY,
                        subject=rotom_query,
                        property_name="tool_capacity",
                        value=_int(2),
                    ),
                    Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
                ),
                InstallTriggerNode(
                    EventPattern(EventKind.CUSTOM, cause="this_ability_removed"),
                    _perform(
                        OperationKind.MOVE_CARDS,
                        source="in_play_attachments",
                        destination="self_discard",
                        target=rotom_query,
                        amount=ValueExpr(
                            "tools_over_capacity", ValueType.INT, (_int(1),)
                        ),
                        parameters=(("filter", _card_filter("Pokemon Tool cards")),),
                    ),
                    Lifetime(TemporalWindow.REST_OF_GAME, LifetimeAnchor.GAME_STATE),
                    occurrence="next_matching_event",
                ),
            ),
        )
    return None


def _parse_reviewed_28_shuffle_unchosen_bench_into_deck(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"If you do, shuffle all of your opponent's Benched Pokemon that you "
        r"didn't choose, and all cards attached to those Pokemon, into their "
        r"deck\.",
        text,
        re.I,
    ):
        return ExactParse(
            "shuffle_unchosen_bench_into_deck",
            ConditionalNode(
                Predicate("previous_optional_effect_performed", ()),
                _sequence(
                    _perform(
                        OperationKind.MOVE_CARDS,
                        source="opponent_in_play",
                        destination="opponent_deck",
                        target=_entity(
                            EntityKind.POKEMON,
                            owner="opponent",
                            zones=("bench",),
                            constraints=(
                                Predicate(
                                    "not",
                                    (
                                        Predicate(
                                            "in_set",
                                            (
                                                "candidate",
                                                VarRef(
                                                    "chosen_pokemon",
                                                    ValueType.ENTITY_SET,
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                        amount=ValueExpr(
                            "target_and_all_attachments", ValueType.INT, ()
                        ),
                    ),
                    _perform(OperationKind.SHUFFLE_ZONE, target="opponent_deck"),
                ),
            ),
        )
    return None


def _parse_reviewed_29_tera_attack_cost_reduction(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"When the Tera Pokemon this card is attached to uses an attack, that "
        r"attack costs 1 Energy less\. \(The Energy can be of any type\.\)",
        text,
        re.I,
    ):
        return ExactParse(
            "tera_attack_cost_reduction",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.MODIFY_PROPERTY,
                    subject="attached_pokemon",
                    property_name="attack_energy_cost",
                    value=ValueExpr(
                        "modify", ValueType.INT, (_str("less"), _int(1))
                    ),
                    parameters=(("host_filter", _str("trait:tera")),),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.ATTACHMENT),
            ),
        )
    return None


def _parse_reviewed_30_survival_brace(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"If the Pokemon this card is attached to has full HP and would be "
        r"Knocked Out by damage from an attack from your opponent's Pokemon, "
        r"it is not Knocked Out, and its remaining HP becomes 10\. Then, "
        r"discard this card\.",
        text,
        re.I,
    ):
        brace_event = EventPattern(
            EventKind.KNOCK_OUT,
            subject="attached_pokemon",
            cause="attack_damage",
            filters=(
                Predicate(
                    "remaining_hp_equals_max_hp",
                    ("attached_pokemon",),
                ),
            ),
        )
        return ExactParse(
            "survival_brace",
            _sequence(
                InstallRuleNode(
                    RuleSpec(
                        RuleKind.REPLACE_EVENT,
                        subject="attached_pokemon",
                        event_pattern=brace_event,
                        parameters=(
                            ("prevent_knockout", _bool(True)),
                            ("set_remaining_hp", _int(10)),
                        ),
                    ),
                    Lifetime(
                        TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.ATTACHMENT
                    ),
                ),
                InstallTriggerNode(
                    brace_event,
                    _perform(
                        OperationKind.MOVE_CARDS,
                        source="self_in_play",
                        destination="self_discard",
                        target="source_card",
                        amount=_int(1),
                    ),
                    Lifetime(
                        TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.ATTACHMENT
                    ),
                    occurrence="next_matching_event",
                ),
            ),
        )
    return None


def _parse_reviewed_31_bother_bot_prize_swap(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Turn 1 of your opponent's face-down Prize cards face up and choose a "
        r"random card from your opponent's hand\. Your opponent reveals that "
        r"card\. You may have your opponent switch those cards\. \(That Prize "
        r"card remains face up for the rest of the game\.\)",
        text,
        re.I,
    ):
        random_card = Binding("random_hand_card", ValueType.CARD)
        return ExactParse(
            "bother_bot_prize_swap",
            _sequence(
                _perform(
                    OperationKind.REVEAL_CARDS,
                    target="opponent_prizes",
                    amount=_int(1),
                    parameters=(("permanent", _bool(True)),),
                ),
                SampleRandomNode(
                    "uniform_card_from_zone",
                    random_card,
                    (("zone", _str("opponent_hand")),),
                ),
                _perform(
                    OperationKind.REVEAL_CARDS,
                    target=VarRef(random_card.name, random_card.value_type),
                ),
                OptionalNode(
                    Chooser.SELF,
                    _perform(
                        OperationKind.MOVE_CARDS,
                        source="opponent_hand",
                        destination="opponent_prizes",
                        target=VarRef(random_card.name, random_card.value_type),
                        amount=_int(1),
                        parameters=(("mode", _str("swap_with_revealed_prize")),),
                    ),
                ),
            ),
        )
    return None


def _parse_reviewed_32_compound_clause(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    glued = re.fullmatch(
        r"(?P<first>This attack does .+?\. \(Don't apply Weakness and "
        r"Resistance for Benched Pokemon\.\))\s*(?P<rest>[A-Z].+)",
        text,
    )
    if glued:
        first = parse_clause(glued.group("first"), source)
        rest = parse_clause(glued.group("rest"), source)
        if first is not None and rest is not None:
            return ExactParse(
                "compound_clause", _sequence(first.body, rest.body)
            )
    return None


def _parse_reviewed_33_reveal_hand_cards_scaled_damage(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    match = re.fullmatch(
        r"Reveal any number of (?P<names>.+?) from your hand, and this attack "
        r"does (?P<amount>\d+) damage for each card you revealed in this way\.",
        text,
        re.I,
    )
    if match:
        binding = Binding("revealed_cards", ValueType.ENTITY_SET, may_be_empty=True)
        return ExactParse(
            "reveal_hand_cards_scaled_damage",
            _sequence(
                _perform(
                    OperationKind.REVEAL_CARDS,
                    target="self_hand",
                    amount=ValueExpr(
                        "chosen_count", ValueType.INT, (_int(0), _str("unbounded"))
                    ),
                    parameters=(("filter", _card_filter(match.group("names"))),),
                    bind=binding,
                ),
                _perform(
                    OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                    target="opponent_active",
                    amount=ValueExpr(
                        "multiply",
                        ValueType.INT,
                        (
                            _int(int(match.group("amount"))),
                            ValueExpr(
                                "cardinality",
                                ValueType.INT,
                                (VarRef(binding.name, binding.value_type),),
                            ),
                        ),
                    ),
                ),
            ),
        )
    return None


def _parse_reviewed_34_type_resist_berry(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    match = re.fullmatch(
        r"If the Pokemon this card is attached to is damaged by an attack from "
        r"your opponent's (?P<sym>\{[A-Z]\}) Pokemon, it takes (?P<amount>\d+) "
        r"less damage \(after applying Weakness and Resistance\), and discard "
        r"this card\.",
        text,
        re.I,
    )
    if match:
        energy_type = ENERGY_TYPES.get(
            match.group("sym").strip("{}").upper(), match.group("sym").strip("{}")
        )
        berry_event = EventPattern(
            EventKind.DAMAGE,
            subject="attached_pokemon",
            cause="attack",
            filters=(
                Predicate(
                    "attacker_matches",
                    (_str(f"pokemon_type:{energy_type}"),),
                ),
            ),
        )
        return ExactParse(
            "type_resist_berry",
            _sequence(
                InstallRuleNode(
                    RuleSpec(
                        RuleKind.MODIFY_PROPERTY,
                        subject="attached_pokemon",
                        event_pattern=berry_event,
                        property_name="incoming_attack_damage",
                        value=ValueExpr(
                            "subtract",
                            ValueType.INT,
                            (_int(int(match.group("amount"))),),
                        ),
                    ),
                    Lifetime(
                        TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.ATTACHMENT
                    ),
                ),
                InstallTriggerNode(
                    berry_event,
                    _perform(
                        OperationKind.MOVE_CARDS,
                        source="self_in_play",
                        destination="self_discard",
                        target="source_card",
                        amount=_int(1),
                    ),
                    Lifetime(
                        TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.ATTACHMENT
                    ),
                    occurrence="next_matching_event",
                ),
            ),
        )
    return None


def _parse_reviewed_35_copy_attack_from_opponent_deck(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Reveal the top 10 cards of your opponent's deck\. You may choose an "
        r"attack from a Pokemon you find there and use it as this attack\. "
        r"Shuffle the revealed cards into your opponent's deck\.",
        text,
        re.I,
    ):
        revealed = Binding("revealed_deck_cards", ValueType.ENTITY_SET)
        return ExactParse(
            "copy_attack_from_opponent_deck",
            _sequence(
                _perform(
                    OperationKind.REVEAL_CARDS,
                    target="opponent_deck_top",
                    amount=_int(10),
                    bind=revealed,
                ),
                OptionalNode(
                    Chooser.SELF,
                    InvokeReferencedEffectNode(
                        ValueExpr(
                            "chosen_attack_from_cards",
                            ValueType.ATTACK,
                            (VarRef(revealed.name, revealed.value_type),),
                        ),
                        mode="use_as_current_attack",
                        cost_policy="ignore_referenced_attack_energy_cost",
                        source_context_policy="current_attacker",
                    ),
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="opponent_deck_top",
                    destination="opponent_deck",
                    target=VarRef(revealed.name, revealed.value_type),
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target="opponent_deck"),
            ),
        )
    return None


def _parse_reviewed_36_discard_attached_tools(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Choose up to 2 Pokemon Tools attached to Pokemon \(yours or your "
        r"opponent's\) and discard them\.",
        text,
        re.I,
    ):
        binding = Binding("chosen_tools", ValueType.ENTITY_SET, may_be_empty=True)
        return ExactParse(
            "discard_attached_tools",
            _sequence(
                ChooseNode(
                    binding,
                    TargetSpec(
                        Chooser.SELF,
                        0,
                        2,
                        _entity(
                            EntityKind.ATTACHMENT,
                            owner="both",
                            traits=("category:pokemon_tool",),
                        ),
                    ),
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="in_play_attachments",
                    destination="owner_discard",
                    target=VarRef(binding.name, binding.value_type),
                ),
            ),
        )
    return None


def _parse_reviewed_37_bonus_prize_on_knockout(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"When your opponent's Active Pokemon is Knocked Out, flip a coin\. If "
        r"heads, take 1 more Prize card\. The effect of (?P<name>.+?) doesn't "
        r"stack\.",
        text,
        re.I,
    ):
        name = re.search(r"The effect of (.+?) doesn't stack", text, re.I).group(1)
        coin = Binding("coin_result", ValueType.STRUCTURED_RESULT)
        return ExactParse(
            "bonus_prize_on_knockout",
            _sequence(
                InstallTriggerNode(
                    EventPattern(EventKind.KNOCK_OUT, subject="opponent_active"),
                    _sequence(
                        SampleRandomNode("coin_flips", coin, (("count", _int(1)),)),
                        ConditionalNode(
                            Predicate(
                                "coin_result_is",
                                (VarRef(coin.name, coin.value_type), _str("heads")),
                            ),
                            _perform(
                                OperationKind.TAKE_PRIZE_CARDS,
                                target="self_player",
                                amount=_int(1),
                                parameters=(("mode", _str("additional")),),
                            ),
                        ),
                    ),
                    Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
                ),
                InstallRuleNode(
                    RuleSpec(
                        RuleKind.CONTEXTUAL_OVERRIDE,
                        subject=_str(_slug(name)),
                        property_name="stacking_policy",
                        value=_str("non_stacking"),
                    ),
                    Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
                ),
            ),
        )
    return None


def _parse_reviewed_38_amplified_poison_checkup(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"As long as this Pokemon is in the Active Spot, put 5 more damage "
        r"counters on your opponent's Poisoned Pokemon during Pokemon "
        r"Checkup\.",
        text,
        re.I,
    ):
        return ExactParse(
            "amplified_poison_checkup",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.MODIFY_PROPERTY,
                    subject=_entity(
                        EntityKind.POKEMON,
                        owner="opponent",
                        zones=("in_play",),
                        traits=("status:poisoned",),
                    ),
                    property_name="poison_checkup_counters",
                    value=ValueExpr("add", ValueType.INT, (_int(5),)),
                ),
                Lifetime(
                    TemporalWindow.WHILE_CONDITION_HOLDS,
                    LifetimeAnchor.SOURCE,
                    Predicate("in_zone", ("source_pokemon", _str("self_active"))),
                ),
            ),
        )
    return None


def _parse_reviewed_39_rare_candy_skip_evolution(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"If you have a Stage 2 card in your hand that evolves from that "
        r"Pokemon, put that card onto the Basic Pokemon to evolve it, skipping "
        r"the Stage 1\.",
        text,
        re.I,
    ):
        return ExactParse(
            "rare_candy_skip_evolution",
            ConditionalNode(
                Predicate(
                    "compare",
                    (
                        ValueExpr(
                            "card_count",
                            ValueType.INT,
                            (
                                _str("self"),
                                _str("hand"),
                                _entity(
                                    EntityKind.CARD,
                                    traits=("category:pokemon", "stage:stage_2"),
                                    constraints=(
                                        Predicate(
                                            "evolves_from",
                                            (VarRef("chosen_pokemon", ValueType.ANY),),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                        _str(">"),
                        _int(0),
                    ),
                ),
                _perform(
                    OperationKind.EVOLVE,
                    target=VarRef("chosen_pokemon", ValueType.ANY),
                    source="self_hand",
                    parameters=(("skip_stage", _str("stage_1")),),
                ),
            ),
        )
    return None


def _parse_reviewed_40_ogerpon_mask_swap(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Choose a Pokemon \{ex\} in your discard pile that has [“\"]Ogerpon[”\"] "
        r"in its name, and switch it with 1 of your Pokemon \{ex\} in play that "
        r"has [“\"]Ogerpon[”\"] in its name\.",
        text,
        re.I,
    ):
        binding = Binding("discard_ogerpon", ValueType.CARD)
        return ExactParse(
            "ogerpon_mask_swap",
            _sequence(
                ChooseNode(
                    binding,
                    TargetSpec(
                        Chooser.SELF,
                        1,
                        1,
                        _entity(
                            EntityKind.CARD,
                            owner="self",
                            zones=("discard",),
                            traits=("category:pokemon", "rule_box:ex"),
                            constraints=(
                                Predicate("name_contains", (_str("Ogerpon"),)),
                            ),
                        ),
                    ),
                ),
                _perform(
                    OperationKind.SWITCH,
                    target=TargetSpec(
                        Chooser.SELF,
                        1,
                        1,
                        _entity(
                            EntityKind.POKEMON,
                            owner="self",
                            zones=("in_play",),
                            traits=("rule_box:ex",),
                            constraints=(
                                Predicate("name_contains", (_str("Ogerpon"),)),
                            ),
                        ),
                    ),
                    source=VarRef(binding.name, binding.value_type),
                    parameters=(("mode", _str("replace_in_place")), ("player", _str("self"))),
                ),
            ),
        )
    return None


def _parse_reviewed_41_search_one_of_each_kind(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Search your deck for a Pokemon, a Supporter card, and a Basic Energy "
        r"card, reveal them, and put them into your hand\.",
        text,
        re.I,
    ):
        binding = Binding("searched_cards", ValueType.ENTITY_SET, may_be_empty=True)
        return ExactParse(
            "search_one_of_each_kind",
            _sequence(
                PerformNode(
                    Operation(
                        kind=OperationKind.LOOK_AT_CARDS,
                        source="self_deck",
                        amount=_int(3),
                        parameters=(
                            ("filter_each", _card_filter("Pokemon")),
                            ("filter_each_2", _card_filter("Supporter card")),
                            ("filter_each_3", _card_filter("Basic Energy card")),
                            ("selection", _str("one_of_each")),
                        ),
                    ),
                    bind=binding,
                ),
                _perform(
                    OperationKind.REVEAL_CARDS,
                    target=VarRef(binding.name, binding.value_type),
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_deck",
                    destination="self_hand",
                    target=VarRef(binding.name, binding.value_type),
                ),
            ),
        )
    return None


def _parse_reviewed_42_pre_draw_optional_discard(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Before drawing cards, you may discard any number of cards from your "
        r"hand\. \(If you can't draw any cards in this way, you can't use this "
        r"card\.\)",
        text,
        re.I,
    ):
        return ExactParse(
            "pre_draw_optional_discard",
            OptionalNode(
                Chooser.SELF,
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_hand",
                    destination="self_discard",
                    amount=ValueExpr("chosen_count_up_to", ValueType.INT, (_str("unbounded"),)),
                    parameters=(("timing", _str("before_draw")),),
                ),
            ),
        )
    return None


def _parse_reviewed_43_grand_tree_double_evolution(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    if re.fullmatch(
        r"Once during each player's turn, that player may search their deck "
        r"for a Stage 1 Pokemon that evolves from 1 of their Basic Pokemon and "
        r"put it onto that Pokemon to evolve it\. If that Pokemon was evolved "
        r"in this way, that player may search their deck for a Stage 2 Pokemon "
        r"that evolves from that Pokemon and put it onto that Pokemon to "
        r"evolve it\. Then, that player shuffles their deck\. \(Players can't "
        r"evolve a Basic Pokemon during their first turn or a Basic Pokemon "
        r"that was put into play this turn\.\)",
        text,
        re.I,
    ):
        stage_one = Binding("stage_one_card", ValueType.CARD)
        evolution_target = Binding("evolution_target", ValueType.POKEMON)
        evolved_pokemon = Binding(
            "stage_one_evolved_pokemon",
            ValueType.POKEMON,
            may_be_empty=True,
        )
        stage_two = Binding("stage_two_card", ValueType.CARD)
        target_ref = VarRef(evolution_target.name, evolution_target.value_type)
        evolved_ref = VarRef(evolved_pokemon.name, evolved_pokemon.value_type)
        eligible_basic = _entity(
            EntityKind.POKEMON,
            owner="self",
            zones=("in_play",),
            traits=("stage:basic",),
            constraints=(
                Predicate("acting_player_not_first_turn", ()),
                Predicate("not_put_into_play_this_turn", ("candidate",)),
            ),
        )
        return ExactParse(
            "grand_tree_double_evolution",
            InstallTriggerNode(
                EventPattern(
                    EventKind.CUSTOM, actor="each_player", cause="turn_window"
                ),
                OptionalNode(
                    Chooser.SELF,
                    _sequence(
                        PerformNode(
                            Operation(
                                kind=OperationKind.LOOK_AT_CARDS,
                                source="self_deck",
                                amount=_int(1),
                                parameters=(
                                    (
                                        "filter",
                                        _entity(
                                            EntityKind.CARD,
                                            traits=(
                                                "category:pokemon",
                                                "stage:stage_1",
                                            ),
                                                    constraints=(
                                                        Predicate(
                                                            "evolves_from_any",
                                                            (eligible_basic,),
                                                        ),
                                                    ),
                                                ),
                                    ),
                                ),
                            ),
                            bind=stage_one,
                        ),
                        ChooseNode(
                            evolution_target,
                            TargetSpec(
                                Chooser.SELF,
                                1,
                                1,
                                _entity(
                                    EntityKind.POKEMON,
                                    owner="self",
                                    zones=("in_play",),
                                    traits=("stage:basic",),
                                    constraints=eligible_basic.constraints
                                    + (
                                        Predicate(
                                            "evolves_into",
                                            (
                                                "candidate",
                                                VarRef(
                                                    stage_one.name,
                                                    stage_one.value_type,
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                        _perform(
                            OperationKind.EVOLVE,
                            target=target_ref,
                            source=VarRef(stage_one.name, stage_one.value_type),
                            bind=evolved_pokemon,
                        ),
                        ConditionalNode(
                            Predicate("binding_is_nonempty", (evolved_ref,)),
                            OptionalNode(
                                Chooser.SELF,
                                _sequence(
                                    PerformNode(
                                        Operation(
                                            kind=OperationKind.LOOK_AT_CARDS,
                                            source="self_deck",
                                            amount=_int(1),
                                            parameters=(
                                                (
                                                    "filter",
                                                    _entity(
                                                        EntityKind.CARD,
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
                                    ),
                                        bind=stage_two,
                                    ),
                                    _perform(
                                        OperationKind.EVOLVE,
                                        target=evolved_ref,
                                        source=VarRef(
                                            stage_two.name, stage_two.value_type
                                        ),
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
    return None


ReviewedTemplateParser = Callable[
    [str, SourceLocation, Any],
    ExactParse | None,
]
REVIEWED_TEMPLATE_REGISTRY: tuple[ReviewedTemplateParser, ...] = (
    _parse_reviewed_00_reveal_opponent_deck_bench_basics,
    _parse_reviewed_01_repeated_choice_damage_volley,
    _parse_reviewed_02_tera_expanded_bench,
    _parse_reviewed_03_boomerang_energy_reattach,
    _parse_reviewed_04_setup_active_placement,
    _parse_reviewed_05_grant_tool_attack,
    _parse_reviewed_06_attach_discard_energy_up_to_opponent_energy,
    _parse_reviewed_07_look_top_reorder_or_bottom,
    _parse_reviewed_08_confusion_persists_through_evolution,
    _parse_reviewed_09_eevee_flexible_evolution,
    _parse_reviewed_10_energized_pokemon_status_immunity,
    _parse_reviewed_11_coin_gated_damage_prevention,
    _parse_reviewed_12_grass_rapid_evolution,
    _parse_reviewed_13_both_active_retreat_cost_increase,
    _parse_reviewed_14_both_players_discard_to_hand_size,
    _parse_reviewed_15_coin_flip_asymmetric_refresh,
    _parse_reviewed_16_both_players_bottom_hand_flip_draw,
    _parse_reviewed_17_heavy_baton_energy_salvage,
    _parse_reviewed_18_water_energy_salvage,
    _parse_reviewed_19_knockout_lowest_hp_pokemon,
    _parse_reviewed_20_opponent_chooses_prizes_or_draw,
    _parse_reviewed_21_dual_mill_scaled_damage,
    _parse_reviewed_22_opponent_hand_refresh_same_size,
    _parse_reviewed_23_each_player_costed_psychic_draw,
    _parse_reviewed_24_mill_and_invoke_card,
    _parse_reviewed_25_recycle_prize_cards,
    _parse_reviewed_26_use_pre_evolution_attacks,
    _parse_reviewed_27_rotom_double_tools,
    _parse_reviewed_28_shuffle_unchosen_bench_into_deck,
    _parse_reviewed_29_tera_attack_cost_reduction,
    _parse_reviewed_30_survival_brace,
    _parse_reviewed_31_bother_bot_prize_swap,
    _parse_reviewed_32_compound_clause,
    _parse_reviewed_33_reveal_hand_cards_scaled_damage,
    _parse_reviewed_34_type_resist_berry,
    _parse_reviewed_35_copy_attack_from_opponent_deck,
    _parse_reviewed_36_discard_attached_tools,
    _parse_reviewed_37_bonus_prize_on_knockout,
    _parse_reviewed_38_amplified_poison_checkup,
    _parse_reviewed_39_rare_candy_skip_evolution,
    _parse_reviewed_40_ogerpon_mask_swap,
    _parse_reviewed_41_search_one_of_each_kind,
    _parse_reviewed_42_pre_draw_optional_discard,
    _parse_reviewed_43_grand_tree_double_evolution,
)
REVIEWED_TEMPLATE_REGISTRY_MANIFEST = callable_registry_manifest(
    REVIEWED_TEMPLATE_REGISTRY
)
REVIEWED_TEMPLATE_REGISTRY_FINGERPRINT = callable_registry_fingerprint(
    REVIEWED_TEMPLATE_REGISTRY
)


def parse_reviewed_card_templates(
    text: str,
    source: SourceLocation,
    parse_clause: Any,
) -> ExactParse | None:
    """Run reviewed one-off templates in explicit precedence order."""

    for parser in REVIEWED_TEMPLATE_REGISTRY:
        parsed = parser(text, source, parse_clause)
        if parsed is not None:
            return parsed
    return None


__all__ = (
    "REVIEWED_TEMPLATE_REGISTRY",
    "REVIEWED_TEMPLATE_REGISTRY_FINGERPRINT",
    "REVIEWED_TEMPLATE_REGISTRY_MANIFEST",
    "parse_reviewed_card_templates",
)
