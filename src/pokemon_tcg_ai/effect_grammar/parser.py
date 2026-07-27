"""Corpus-oriented exact grammar for printed Pokémon card effects.

This module is deliberately separate from the lexical high-recall detector.
Every successful parse here must account for the complete matched clause with
typed IR values.  Returning ``None`` means "not parsed"; callers must never
promote lexical family guesses to exact coverage.
"""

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
    ENERGY_TYPES,
    _card_filter,
    _combination_filter,
    _source_zone,
    _target_phrase,
    _quantity_for_each,
    _pokemon_descriptor_traits,
)
from .atomic import (
    _damage_node,
    _parse_damage,
    _parse_status,
    _parse_draw,
    _parse_heal,
    _parse_discard,
    _parse_switch,
    _parse_search,
    _parse_search_attach,
    _parse_search_to_discard,
    _amount_semantics,
    _parse_attach,
    _parse_move_energy,
    _parse_damage_counters,
    _parse_damage_counters_inner,
    _parse_card_movement,
    _parse_look_and_reorder,
    _parse_copy_attack,
    _parse_prize,
)
from .conditions import (
    _CONDITION_SUBJECTS,
    _STATUS_NAMES,
    _condition_subject,
    _count_comparison,
    _attachment_filter_slug,
    _subject_predicate,
    _parse_condition_generic,
    _parse_condition,
)
from .relational import (
    _parse_bound_pipeline_structures,
    _parse_event_payload_structures,
    _parse_nested_random_and_failure_structures,
    _parse_temporal_replacement_structures,
)
from .reviewed import parse_reviewed_card_templates
from .registry import (
    ClauseParserSpec,
    parser_registry_fingerprint,
    validate_parser_registry,
)


def _parse_activation_declaration(text: str, source: SourceLocation) -> ExactParse | None:
    if re.fullmatch(
        r"(?:Once|As often as you like) during your turn(?:, when .+?)?, "
        r"you may use this Ability\.",
        text,
        re.I,
    ):
        return ExactParse(
            "activation_declaration",
            NoOpNode("activation and usage are represented by ActivationSpec"),
        )
    match = re.fullmatch(
        r"Once during your turn, you may (?P<effect>.+)",
        text,
        re.I,
    )
    if match:
        nested_text = match.group("effect")
        nested_text = nested_text[0].upper() + nested_text[1:]
        nested = parse_exact_clause(nested_text, source)
        if nested is None:
            return None
        return ExactParse(
            "once_per_turn_optional_effect",
            OptionalNode(Chooser.SELF, nested.body),
        )
    match = re.fullmatch(
        r"As often as you like during your turn, you may (?P<effect>.+)",
        text,
        re.I,
    )
    if match:
        nested_text = match.group("effect")
        nested_text = nested_text[0].upper() + nested_text[1:]
        nested = parse_exact_clause(nested_text, source)
        if nested is None:
            return None
        return ExactParse(
            "repeatable_turn_optional_effect",
            OptionalNode(Chooser.SELF, nested.body),
        )
    return None


def _parse_triggered_body(text: str, source: SourceLocation) -> ExactParse | None:
    match = re.fullmatch(
        r"When you play this Pokemon from your hand "
        r"(?:onto your Bench|to evolve 1 of your Pokemon) during your turn, "
        r"(?P<optional>you may )?(?P<effect>.+)",
        text,
        re.I,
    )
    if match:
        nested_text = match.group("effect")
        nested_text = nested_text[0].upper() + nested_text[1:]
        nested = parse_exact_clause(nested_text, source)
        if nested is None:
            return None
        if match.group("optional"):
            return ExactParse(
                "on_play_optional_effect",
                OptionalNode(Chooser.SELF, nested.body),
            )
        return ExactParse("on_play_effect", nested.body)
    match = re.fullmatch(
        r"(?:When|After) you attach this card from your hand to (?P<target>.+?), "
        r"(?P<effect>.+)",
        text,
        re.I,
    )
    if match:
        nested_text = match.group("effect")
        nested_text = nested_text[0].upper() + nested_text[1:]
        nested = parse_exact_clause(nested_text, source)
        if nested is None:
            return None
        host_traits, host_constraints = _pokemon_descriptor_traits(
            re.sub(r"\s*pokemon$", "", match.group("target").lower())
        )
        return ExactParse(
            "on_attach_effect",
            InstallTriggerNode(
                EventPattern(
                    EventKind.CARD_MOVED,
                    actor="self_player",
                    subject="source_card",
                    source="self_hand",
                    object=_entity(
                        EntityKind.POKEMON,
                        owner="self",
                        traits=tuple(host_traits),
                        constraints=tuple(host_constraints),
                    ),
                ),
                nested.body,
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    match = re.fullmatch(
        r"When this Pokemon moves from the Active Spot to (?:your|the) Bench, "
        r"(?P<effect>.+)",
        text,
        re.I,
    )
    if match:
        nested_text = match.group("effect")
        nested_text = nested_text[0].upper() + nested_text[1:]
        nested = parse_exact_clause(nested_text, source)
        if nested is None:
            return None
        # ActivationSpec owns the event for an Ability.  Keeping the payload
        # here avoids installing the same trigger a second time.
        return ExactParse("active_to_bench_triggered_effect", nested.body)
    match = re.fullmatch(
        r"During Pokemon Checkup, (?P<effect>.+)",
        text,
        re.I,
    )
    if match:
        nested_text = match.group("effect")
        nested_text = nested_text[0].upper() + nested_text[1:]
        nested = parse_exact_clause(nested_text, source)
        if nested is None:
            return None
        return ExactParse("checkup_triggered_effect", nested.body)
    match = re.fullmatch(
        r"Whenever your opponent plays (?P<filter>.+?) from their hand, "
        r"(?P<effect>.+)",
        text,
        re.I,
    )
    if match:
        nested_text = match.group("effect")
        nested_text = nested_text[0].upper() + nested_text[1:]
        nested = parse_exact_clause(nested_text, source)
        if nested is None:
            return None
        return ExactParse("opponent_card_play_trigger", nested.body)
    return None


def _parse_basic_state_rules(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"(?P<subject>Your Basic Pokemon in play|This Pokemon|That Pokemon|It|"
        r"All of your Pokemon that have .+? attached|"
        r".+? in play \(both yours and your opponent's\)) "
        r"(?P<rule>have no Retreat Cost|has no Retreat Cost|can't attack|"
        r"can't be Asleep)\.",
        text,
        re.I,
    )
    if match:
        subject_lower = match.group("subject").lower()
        subject = (
            "source_pokemon"
            if subject_lower in {"this pokemon", "it"}
            else "previously_referenced_pokemon"
            if subject_lower == "that pokemon"
            else _entity(
                EntityKind.POKEMON,
                owner="both",
                zones=("in_play",),
                traits=("stage:basic",),
            )
            if subject_lower == "each basic pokemon in play"
            else _str(_slug(match.group("subject")))
        )
        rule = match.group("rule").lower()
        if "retreat cost" in rule:
            kind = RuleKind.MODIFY_PROPERTY
            property_name = "retreat_cost"
            value: Any = _int(0)
            parameters: tuple[tuple[str, Any], ...] = ()
        elif "asleep" in rule:
            kind = RuleKind.PREVENT_EVENT
            property_name = ""
            value = None
            parameters = (("status", _str("asleep")),)
        else:
            kind = RuleKind.RESTRICT_ACTION
            property_name = ""
            value = None
            parameters = (("action", _str("attack")),)
        return ExactParse(
            "basic_state_rule",
            InstallRuleNode(
                RuleSpec(
                    kind,
                    subject=subject,
                    property_name=property_name,
                    value=value,
                    parameters=parameters,
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    match = re.fullmatch(
        r"As long as this Pokemon is in play, it is (?P<types>.+?) type\.",
        text,
        re.I,
    )
    if match:
        types = tuple(
            _str(_slug(item))
            for item in re.split(r"\s+and\s+", match.group("types"))
        )
        return ExactParse(
            "type_override",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.MODIFY_PROPERTY,
                    subject="source_pokemon",
                    property_name="pokemon_types",
                    value=ValueExpr("set", ValueType.ENTITY_SET, types),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    return None


def _parse_opponent_discard(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Your opponent discards (?P<count>\d+|a) cards? from their hand\.",
        text,
        re.I,
    )
    if not match:
        return None
    count = 1 if match.group("count").lower() == "a" else int(match.group("count"))
    return ExactParse(
        "opponent_discards_hand",
        _perform(
            OperationKind.MOVE_CARDS,
            source="opponent_hand",
            destination="opponent_discard",
            amount=_int(count),
            parameters=(("chooser", _str("opponent")),),
        ),
    )


def _parse_misc_card_rules(text: str) -> ExactParse | None:
    if re.fullmatch(
        r"You can use this (?:card|attack) only (?:if|when) [^.]+\.", text, re.I
    ):
        return ExactParse(
            "activation_prerequisite_declaration",
            NoOpNode("prerequisite and activation cost are represented by ActivationSpec"),
        )
    turn_order = re.fullmatch(
        r"If you go (?P<order>first|second), (?:you (?:can|can't|may)|"
        r"this Pokemon (?:can|can't)) "
        r"use (?:this attack|this card|attacks) during your first turn\.",
        text,
        re.I,
    )
    if turn_order:
        went_first = Predicate("player_went_first", ("self_player",))
        predicate = (
            went_first
            if turn_order.group("order").lower() == "first"
            else Predicate("not", (went_first,))
        )
        return ExactParse(
            "attack_turn_prerequisite_declaration",
            ConditionalNode(
                predicate,
                NoOpNode("turn prerequisite is represented by ActivationSpec"),
            ),
        )
    match = re.fullmatch(
        r"Play this card as if it were a (?P<hp>\d+)-HP Basic (?P<type>\{[A-Z]\}) Pokemon\.",
        text,
        re.I,
    )
    if match:
        return ExactParse(
            "card_as_basic_pokemon",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.CONTEXTUAL_OVERRIDE,
                    subject="source_card",
                    property_name="represented_as",
                    value=_str("basic_pokemon"),
                    parameters=(
                        ("hp", _int(int(match.group("hp")))),
                        ("pokemon_type", _str(_slug(match.group("type")))),
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    if re.fullmatch(
        r"This card can't be affected by any Special Conditions and can't retreat\.",
        text,
        re.I,
    ):
        return ExactParse(
            "card_special_condition_and_retreat_immunity",
            SimultaneousNode(
                (
                    InstallRuleNode(
                        RuleSpec(
                            RuleKind.PREVENT_EVENT,
                            subject="source_card_as_pokemon",
                            event_pattern=EventPattern(
                                EventKind.CUSTOM,
                                subject="source_card_as_pokemon",
                                cause="apply_special_condition",
                            ),
                        ),
                        Lifetime(
                            TemporalWindow.WHILE_SOURCE_IN_PLAY,
                            LifetimeAnchor.SOURCE,
                        ),
                    ),
                    InstallRuleNode(
                        RuleSpec(
                            RuleKind.RESTRICT_ACTION,
                            subject="source_card_as_pokemon",
                            parameters=(("action", _str("retreat")),),
                        ),
                        Lifetime(
                            TemporalWindow.WHILE_SOURCE_IN_PLAY,
                            LifetimeAnchor.SOURCE,
                        ),
                    ),
                )
            ),
        )
    if re.fullmatch(
        r"At any time during your turn, you may discard this card from play\.",
        text,
        re.I,
    ):
        return ExactParse(
            "optional_discard_source_card_from_play",
            OptionalNode(
                Chooser.SELF,
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_in_play",
                    destination="self_discard",
                    target="source_card",
                    amount=_int(1),
                ),
            ),
        )
    match = re.fullmatch(r"Discard a Stadium in play\.", text, re.I)
    if match:
        return ExactParse(
            "discard_stadium",
            _perform(
                OperationKind.MOVE_CARDS,
                source="stadium_zone",
                destination="owner_discard",
                amount=_int(1),
                parameters=(("filter", _card_filter("Stadium card")),),
            ),
        )
    if re.fullmatch(r"(?:Then, )?[Dd]iscard that Stadium\.", text):
        return ExactParse(
            "discard_previously_referenced_stadium",
            _perform(
                OperationKind.MOVE_CARDS,
                source="stadium_zone",
                destination="owner_discard",
                target="previously_referenced_stadium",
                amount=_int(1),
            ),
        )
    match = re.fullmatch(
        r"The effect of (?P<name>.+?) doesn't stack\.",
        text,
        re.I,
    )
    if match:
        return ExactParse(
            "non_stacking_effect",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.CONTEXTUAL_OVERRIDE,
                    subject=_str(_slug(match.group("name"))),
                    property_name="stacking_policy",
                    value=_str("non_stacking"),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    return None


def _parse_misc_operations(text: str, source: SourceLocation) -> ExactParse | None:
    if re.fullmatch(
        r"Double the number of damage counters on each of your opponent's Pokemon\.",
        text,
        re.I,
    ):
        target = _entity(
            EntityKind.POKEMON,
            owner="opponent",
            zones=("in_play",),
        )
        return ExactParse(
            "double_damage_counters",
            _perform(
                OperationKind.PLACE_DAMAGE_COUNTERS,
                target=target,
                amount=ValueExpr(
                    "current_damage_counter_count_per_target",
                    ValueType.INT,
                    (target,),
                ),
                parameters=(("counter_mode", _str("additional")),),
            ),
        )
    match = re.fullmatch(r"Knock Out (?P<target>.+?)\.", text, re.I)
    if match:
        target = _target_phrase(match.group("target"))
        if target is None:
            return None
        return ExactParse(
            "direct_knockout",
            _perform(OperationKind.KNOCK_OUT, target=target),
        )
    match = re.fullmatch(r"(?P<target>.+?) is Knocked Out\.", text, re.I)
    if match:
        target = _target_phrase(match.group("target"))
        if target is None:
            return None
        return ExactParse(
            "direct_knockout_passive_wording",
            _perform(OperationKind.KNOCK_OUT, target=target),
        )
    match = re.fullmatch(
        r"(?P<target>This Pokemon|.+? Pokemon) recovers? from all "
        r"Special Conditions\.",
        text,
        re.I,
    )
    if match is None:
        match = re.fullmatch(
            r"Remove all Special Conditions from "
            r"(?P<remove_target>This Pokemon|.+? Pokemon)\.",
            text,
            re.I,
        )
    if match:
        target = _target_phrase(
            match.groupdict().get("target") or match.groupdict().get("remove_target")
        )
        if target is None:
            return None
        return ExactParse(
            "remove_all_special_conditions",
            _perform(
                OperationKind.REMOVE_STATUS,
                target=target,
                parameters=(("status", _str("all")),),
            ),
        )
    match = re.fullmatch(
        r"Discard your hand and draw (?P<count>\d+) cards\.",
        text,
        re.I,
    )
    if match:
        return ExactParse(
            "discard_hand_then_draw",
            _sequence(
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_hand",
                    destination="self_discard",
                    amount=ValueExpr("all_cards_in_zone", ValueType.INT, ("self_hand",)),
                ),
                _perform(
                    OperationKind.DRAW_CARDS,
                    target="self_player",
                    amount=_int(int(match.group("count"))),
                ),
            ),
        )
    if re.fullmatch(r"Discard your hand\.", text, re.I):
        return ExactParse(
            "discard_self_hand",
            _perform(
                OperationKind.MOVE_CARDS,
                source="self_hand",
                destination="self_discard",
                amount=ValueExpr(
                    "all_cards_in_zone",
                    ValueType.INT,
                    ("self_hand",),
                ),
            ),
        )
    match = re.fullmatch(
        r"Draw (?:a card|cards) for each (?P<per>.+?)\.",
        text,
        re.I,
    )
    if match:
        count = _quantity_for_each(match.group("per"))
        if count is None:
            return None
        return ExactParse(
            "draw_for_each",
            _perform(
                OperationKind.DRAW_CARDS,
                target="self_player",
                amount=count,
            ),
        )
    match = re.fullmatch(
        r"During Pokemon Checkup, (?P<effect>.+)",
        text,
        re.I,
    )
    if match:
        nested_text = match.group("effect")
        nested_text = nested_text[0].upper() + nested_text[1:]
        nested = parse_exact_clause(nested_text, source)
        if nested is None:
            return None
        return ExactParse("checkup_effect", nested.body)
    if re.fullmatch(r"Your turn ends\.", text, re.I):
        return ExactParse(
            "end_self_turn",
            _perform(OperationKind.END_TURN, target="self_player"),
        )
    match = re.fullmatch(
        r"For each heads, discard the top card of your opponent's deck\.",
        text,
        re.I,
    )
    if match:
        return ExactParse(
            "discard_opponent_deck_per_heads",
            _perform(
                OperationKind.MOVE_CARDS,
                source="opponent_deck_top",
                destination="opponent_discard",
                amount=ValueExpr(
                    "random_result_field",
                    ValueType.INT,
                    (
                        VarRef("coin_result", ValueType.STRUCTURED_RESULT),
                        _str("heads"),
                    ),
                ),
            ),
        )
    return None


def _parse_optional_sequence(text: str, source: SourceLocation) -> ExactParse | None:
    match = re.fullmatch(
        r"You may (?P<first>.+?)\. If you do, (?P<second>.+)",
        text,
        re.I,
    )
    if match:
        first_text = match.group("first")
        first_text = first_text[0].upper() + first_text[1:] + "."
        second_text = match.group("second")
        second_text = second_text[0].upper() + second_text[1:]
        first = parse_exact_clause(first_text, source)
        second = parse_exact_clause(second_text, source)
        if first is None or second is None:
            return None
        return ExactParse(
            "optional_then_effect",
            OptionalNode(
                Chooser.SELF,
                _sequence(
                    first.body,
                    ConditionalNode(
                        Predicate("previous_optional_effect_performed", ()),
                        second.body,
                    ),
                ),
            ),
        )
    match = re.fullmatch(
        r"Once during your turn, you may (?P<first>.+?)\. "
        r"If you use this Ability, (?P<second>.+)",
        text,
        re.I,
    )
    if match:
        first_text = match.group("first")
        first_text = first_text[0].upper() + first_text[1:] + "."
        second_text = match.group("second")
        second_text = second_text[0].upper() + second_text[1:]
        first = parse_exact_clause(first_text, source)
        second = parse_exact_clause(second_text, source)
        if first is None or second is None:
            return None
        return ExactParse(
            "once_per_turn_optional_with_consequence",
            OptionalNode(Chooser.SELF, _sequence(first.body, second.body)),
        )
    match = re.fullmatch(r"Do (?P<amount>\d+) more damage\.", text, re.I)
    if match:
        return ExactParse(
            "optional_damage_increase_payload",
            _perform(
                OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                target="opponent_active",
                amount=ValueExpr(
                    "modify_printed_attack_damage",
                    ValueType.INT,
                    (_str("more"), _int(int(match.group("amount")))),
                ),
            ),
        )
    return None


def _parse_energy_provision_and_properties(text: str) -> ExactParse | None:
    combo = re.fullmatch(
        r"(?:As long as this card is attached to a Pokemon, it|This card|It) "
        r"provides (?P<count>\d+) in any combination of "
        r"(?P<first>\{[A-Z]\}) Energy and (?P<second>\{[A-Z]\}) Energy\.",
        text,
        re.I,
    )
    if combo:
        first_type = ENERGY_TYPES.get(
            combo.group("first").strip("{}").upper(), combo.group("first")
        )
        second_type = ENERGY_TYPES.get(
            combo.group("second").strip("{}").upper(), combo.group("second")
        )
        return ExactParse(
            "special_energy_provision",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.MODIFY_PROPERTY,
                    subject="source_energy_card",
                    property_name="energy_provided",
                    value=ValueExpr(
                        "energy_units_combination",
                        ValueType.STRUCTURED_RESULT,
                        (
                            _str(first_type),
                            _str(second_type),
                            _int(int(combo.group("count"))),
                        ),
                    ),
                ),
                Lifetime(
                    TemporalWindow.WHILE_CONDITION_HOLDS,
                    LifetimeAnchor.ATTACHMENT,
                    Predicate("is_attached", ("source_card",)),
                ),
            ),
        )
    match = re.fullmatch(
        r"(?:As long as this card is attached to a Pokemon, it|This card|It) "
        r"provides (?P<energy>every type of Energy|(?:\{[A-Z]\})+ Energy)"
        r"(?: but provides only (?P<count>\d+) Energy at a time| instead)?\.",
        text,
        re.I,
    )
    if match:
        symbols = re.findall(r"\{[A-Z]\}", match.group("energy"), re.I)
        count = int(match.group("count") or max(len(symbols), 1))
        energy = (
            "all_types"
            if match.group("energy").lower().startswith("every")
            else _slug(match.group("energy"))
        )
        return ExactParse(
            "special_energy_provision",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.MODIFY_PROPERTY,
                    subject="source_energy_card",
                    property_name="energy_provided",
                    value=ValueExpr(
                        "energy_units",
                        ValueType.STRUCTURED_RESULT,
                        (_str(energy), _int(count)),
                    ),
                ),
                Lifetime(
                    TemporalWindow.WHILE_CONDITION_HOLDS,
                    LifetimeAnchor.ATTACHMENT,
                    Predicate("is_attached", ("source_card",)),
                ),
            ),
        )
    match = re.fullmatch(
        r"(?P<subject>All of your .+? Pokemon|Each Basic Pokemon in play|"
        r"The \{[A-Z]\} Pokemon this card is attached to|This Pokemon|"
        r"The .+? this card is attached to|Each .+? in play|"
        r"All of your Pokemon in play) "
        r"(?:\(both yours and your opponent's\) )?"
        r"(?:get|gets) (?P<sign>[+-])(?P<amount>\d+) HP"
        r"(?: for each (?P<per>.+?))?\.",
        text,
        re.I,
    )
    if match:
        amount: Any = _int(int(match.group("amount")))
        if match.group("per"):
            count = _quantity_for_each(match.group("per"))
            if count is None:
                return None
            amount = ValueExpr("multiply", ValueType.INT, (amount, count))
        subject = (
            "source_pokemon"
            if match.group("subject").lower() == "this pokemon"
            else _str(_slug(match.group("subject")))
        )
        return ExactParse(
            "hp_modifier",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.MODIFY_PROPERTY,
                    subject=subject,
                    property_name="maximum_hp",
                    value=ValueExpr(
                        "add" if match.group("sign") == "+" else "subtract",
                        ValueType.INT,
                        (amount,),
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    match = re.fullmatch(
        r"As long as this card is attached to a Pokemon, that Pokemon's "
        r"Retreat Cost is (?P<units>\d+) less\.",
        text,
        re.I,
    )
    if match:
        return ExactParse(
            "retreat_cost_reduction",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.MODIFY_PROPERTY,
                    subject="attached_pokemon",
                    property_name="retreat_cost",
                    value=ValueExpr(
                        "subtract_colorless_units",
                        ValueType.INT,
                        (_int(int(match.group("units"))),),
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.ATTACHMENT),
            ),
        )
    match = re.fullmatch(
        r"The Retreat Cost of (?P<subject>.+?) is (?P<cost>(?:\{[A-Z]\})+) less\.",
        text,
        re.I,
    )
    if match:
        units = len(re.findall(r"\{[A-Z]\}", match.group("cost")))
        return ExactParse(
            "retreat_cost_reduction",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.MODIFY_PROPERTY,
                    subject=_str(_slug(match.group("subject"))),
                    property_name="retreat_cost",
                    value=ValueExpr("subtract_colorless_units", ValueType.INT, (_int(units),)),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    return None


def _parse_corpus_control_rules(text: str) -> ExactParse | None:
    if re.fullmatch(
        r"During your opponent's next turn, if the Defending Pokemon tries to "
        r"use an attack, your opponent flips a coin\. If tails, that attack "
        r"doesn't happen\.",
        text,
        re.I,
    ):
        coin = Binding("attack_gate_coin", ValueType.STRUCTURED_RESULT)
        return ExactParse(
            "coin_gate_defending_attack",
            InstallTriggerNode(
                EventPattern(
                    EventKind.ATTACK_RESOLUTION,
                    actor="defending_pokemon",
                ),
                _sequence(
                    SampleRandomNode(
                        "coin_flips",
                        coin,
                        (
                            ("count", _int(1)),
                            ("flipper", _str("opponent")),
                        ),
                    ),
                    ConditionalNode(
                        Predicate(
                            "coin_result_is",
                            (VarRef(coin.name, coin.value_type), _str("tails")),
                        ),
                        InstallRuleNode(
                            RuleSpec(
                                RuleKind.PREVENT_EVENT,
                                subject="triggering_attack",
                                event_pattern=EventPattern(
                                    EventKind.ATTACK_RESOLUTION,
                                    actor="defending_pokemon",
                                ),
                            ),
                            Lifetime(
                                TemporalWindow.IMMEDIATE,
                                LifetimeAnchor.GAME_STATE,
                            ),
                        ),
                    ),
                ),
                Lifetime(
                    TemporalWindow.OPPONENT_NEXT_TURN,
                    LifetimeAnchor.GAME_STATE,
                ),
            ),
        )
    match = re.fullmatch(
        r"If Festival Grounds is in play, this Pokemon may use an attack it has "
        r"twice(?: in succession)?\. If the first attack Knocks Out your "
        r"opponent's Active Pokemon, you may (?:use an attack|attack) again after "
        r"your opponent chooses a new Active Pokemon\.",
        text,
        re.I,
    )
    if match:
        return ExactParse(
            "festival_lead_double_attack",
            ConditionalNode(
                Predicate(
                    "named_stadium_in_play",
                    (_str("festival_grounds"),),
                ),
                InstallRuleNode(
                    RuleSpec(
                        RuleKind.GRANT_CAPABILITY,
                        subject="source_pokemon",
                        property_name="attacks_per_turn",
                        value=_int(2),
                        parameters=(
                            ("second_attack_requires_first_attack_ko", _bool(True)),
                            ("first_attack_ko_subject", _str("opponent_active")),
                            ("retarget_after_ko", _bool(True)),
                            (
                                "new_active_selection",
                                TargetSpec(
                                    Chooser.OPPONENT,
                                    1,
                                    1,
                                    _entity(
                                        EntityKind.POKEMON,
                                        owner="opponent",
                                        zones=("bench",),
                                    ),
                                ),
                            ),
                        ),
                    ),
                    Lifetime(
                        TemporalWindow.WHILE_CONDITION_HOLDS,
                        LifetimeAnchor.SOURCE,
                        Predicate(
                            "named_stadium_in_play",
                            (_str("festival_grounds"),),
                        ),
                    ),
                ),
            ),
        )
    if re.fullmatch(
        r"If this Pokemon has full HP and would be Knocked Out by damage from "
        r"an attack, it is not Knocked Out, and its remaining HP becomes 10\.",
        text,
        re.I,
    ):
        return ExactParse(
            "sturdy_survive_at_ten_hp",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.REPLACE_EVENT,
                    subject="source_pokemon",
                    event_pattern=EventPattern(
                        EventKind.KNOCK_OUT,
                        subject="source_pokemon",
                        cause="attack_damage",
                        filters=(
                            Predicate(
                                "remaining_hp_equals_max_hp",
                                ("source_pokemon",),
                            ),
                        ),
                    ),
                    parameters=(
                        ("prevent_knockout", _bool(True)),
                        ("set_remaining_hp", _int(10)),
                    ),
                ),
                Lifetime(
                    TemporalWindow.WHILE_SOURCE_IN_PLAY,
                    LifetimeAnchor.SOURCE,
                ),
            ),
        )
    if re.fullmatch(
        r"If this Pokemon has no Energy attached, it has no Retreat Cost\.",
        text,
        re.I,
    ):
        return ExactParse(
            "no_energy_no_retreat_cost",
            ConditionalNode(
                Predicate(
                    "attachment_count",
                    (
                        "source_pokemon",
                        _str("category_energy"),
                        _str("="),
                        _int(0),
                    ),
                ),
                InstallRuleNode(
                    RuleSpec(
                        RuleKind.MODIFY_PROPERTY,
                        subject="source_pokemon",
                        property_name="retreat_cost",
                        value=_int(0),
                    ),
                    Lifetime(
                        TemporalWindow.WHILE_CONDITION_HOLDS,
                        LifetimeAnchor.SOURCE,
                        Predicate(
                            "attachment_count",
                            (
                                "source_pokemon",
                                _str("category_energy"),
                                _str("="),
                                _int(0),
                            ),
                        ),
                    ),
                ),
            ),
        )
    match = re.fullmatch(
        r"If this Pokemon is in the Active Spot and is damaged by an attack from "
        r"your opponent's Pokemon \(even if this Pokemon is Knocked Out\), the "
        r"Attacking Pokemon is now (?P<status>Burned|Poisoned|Confused)\.",
        text,
        re.I,
    )
    if match:
        return ExactParse(
            "retaliatory_special_condition",
            _perform(
                OperationKind.APPLY_STATUS,
                target=VarRef("attacking_pokemon", ValueType.POKEMON),
                parameters=(("status", _str(match.group("status").lower())),),
            ),
        )
    if re.fullmatch(
        r"Pokemon in play \(both yours and your opponent's\) lose any Ability "
        r"that requires the Pokemon using it to Knock Out itself\.",
        text,
        re.I,
    ):
        return ExactParse(
            "remove_self_knockout_abilities",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.REMOVE_CAPABILITY,
                    subject=_entity(
                        EntityKind.POKEMON,
                        owner="both",
                        zones=("in_play",),
                    ),
                    parameters=(
                        ("capability", _str("ability")),
                        ("filter", _str("requires_source_self_knockout")),
                    ),
                ),
                Lifetime(
                    TemporalWindow.WHILE_SOURCE_IN_PLAY,
                    LifetimeAnchor.SOURCE,
                ),
            ),
        )
    return None


def _parse_choose_and_reorder(text: str) -> ExactParse | None:
    if re.fullmatch(
        r"Search your deck for 2 cards, shuffle your deck, then put those cards "
        r"on top of it in any order\.",
        text,
        re.I,
    ):
        binding = Binding("searched_cards", ValueType.ENTITY_SET)
        return ExactParse(
            "search_then_stack_deck_top",
            _sequence(
                _perform(
                    OperationKind.LOOK_AT_CARDS,
                    source="self_deck",
                    amount=_int(2),
                    parameters=(("filter", _card_filter("cards")),),
                    bind=binding,
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target="self_deck"),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_deck",
                    destination="self_deck_top",
                    target=VarRef(binding.name, binding.value_type),
                    amount=_int(2),
                    parameters=(("ordered_by", _str("self")),),
                ),
            ),
        )
    if re.fullmatch(
        r"Your opponent reveals their hand, and you discard a card you find there\.",
        text,
        re.I,
    ):
        return ExactParse(
            "reveal_hand_and_discard_selected",
            _sequence(
                _perform(OperationKind.REVEAL_CARDS, target="opponent_hand"),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="opponent_hand",
                    destination="opponent_discard",
                    amount=_int(1),
                    parameters=(
                        ("chooser", _str("self")),
                        ("filter", _card_filter("card")),
                    ),
                ),
            ),
        )
    if re.fullmatch(
        r"Choose 1 of your opponent's Active Pokemon's attacks\. During your "
        r"opponent's next turn, that Pokemon can't use that attack\.",
        text,
        re.I,
    ):
        binding = Binding("chosen_attack", ValueType.ATTACK)
        return ExactParse(
            "disable_chosen_defending_attack",
            _sequence(
                ChooseNode(
                    binding,
                    TargetSpec(
                        Chooser.SELF,
                        1,
                        1,
                        _entity(
                            EntityKind.ATTACK,
                            owner="opponent",
                            traits=("source:active_pokemon",),
                        ),
                    ),
                ),
                InstallRuleNode(
                    RuleSpec(
                        RuleKind.RESTRICT_ACTION,
                        subject="defending_pokemon",
                        parameters=(
                            ("action", _str("use_attack")),
                            ("attack", VarRef(binding.name, binding.value_type)),
                        ),
                    ),
                    Lifetime(
                        TemporalWindow.OPPONENT_NEXT_TURN,
                        LifetimeAnchor.GAME_STATE,
                    ),
                ),
            ),
        )
    return None


def _parse_cost_or_combined_discard(text: str, source: SourceLocation) -> ExactParse | None:
    match = re.fullmatch(
        r"Discard (?P<count>\d+|a|an) (?P<filter>.+?) from (?P<zone>.+?)\. "
        r"If you can't(?: discard (?:all )?\d+(?: cards)?(?: in this way)?)?, "
        r"this attack does nothing\.",
        text,
        re.I,
    )
    if match:
        discard = _parse_discard(
            f"Discard {match.group('count')} {match.group('filter')} "
            f"from {match.group('zone')}."
        )
        if discard is None:
            return None
        return ExactParse(
            "mandatory_attack_cost",
            CostGateNode(
                costs=(discard.body,),
                effect=NoOpNode("attack continues only when the printed cost is paid"),
            ),
        )
    match = re.fullmatch(
        r"Discard (?P<count>all|\d+|a|an) (?P<filter>.+?) from (?P<zone>.+?),? "
        r"and (?P<effect>.+)",
        text,
        re.I,
    )
    if match:
        discard = _parse_discard(
            f"Discard {match.group('count')} {match.group('filter')} "
            f"from {match.group('zone')}."
        )
        nested_text = match.group("effect")
        nested_text = nested_text[0].upper() + nested_text[1:]
        nested = parse_exact_clause(nested_text, source)
        if discard is None or nested is None:
            return None
        return ExactParse(
            "discard_then_effect",
            _sequence(discard.body, nested.body),
        )
    return None




def _parse_conditional_damage(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"If (?P<condition>.+?), this attack does (?P<amount>\d+) more damage\.",
        text,
        re.I,
    )
    if not match:
        return None
    predicate = _parse_condition(match.group("condition"))
    if predicate is None:
        return None
    body = _perform(
        OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
        target="opponent_active",
        amount=ValueExpr(
            "modify_printed_attack_damage",
            ValueType.INT,
            (_str("more"), _int(int(match.group("amount")))),
        ),
    )
    return ExactParse("conditional_damage_modifier", ConditionalNode(predicate, body))


def _parse_generic_conditional(text: str, source: SourceLocation) -> ExactParse | None:
    match = re.fullmatch(r"(?:Then, )?[Ii]f (?P<condition>.+?), (?P<effect>.+)", text)
    if not match:
        return None
    predicate = _parse_condition(match.group("condition"))
    if predicate is None:
        return None
    nested_text = match.group("effect")
    # Trailing "(If you can't ..., you can't use this card.)" and rule-box
    # reminder notes are annotations; drop them before parsing the payload.
    nested_text = re.sub(
        r"\s*\(If you can't [^)]*\)$", "", nested_text
    )
    nested_text = re.sub(
        r"\s*\(Pokemon \{ex\}[^)]*\)$", "", nested_text
    )
    replacement = False
    stripped = re.sub(r" instead([.!?])$", r"\1", nested_text)
    if stripped != nested_text:
        replacement = True
        nested_text = stripped
    if (
        nested_text.lower() in {"discard it.", "discard that stadium."}
        and "stadium" in match.group("condition").lower()
    ):
        nested_text = "Discard a Stadium in play."
    if re.match(r"it(?:'s| is| has| gets| takes| can| can't| provides)\b", nested_text, re.I):
        marker_subject = re.fullmatch(
            r"you attached energy to (?P<subj>[^,]+?) in this way",
            match.group("condition"),
            re.I,
        )
        subject_phrase = re.match(
            r"(?P<subj>.+?) (?:is|isn't|has|have|already has)\b",
            match.group("condition"),
            re.I,
        )
        if marker_subject is not None:
            nested_text = re.sub(
                r"^it", marker_subject.group("subj"), nested_text, count=1, flags=re.I
            )
        elif subject_phrase and _condition_subject(subject_phrase.group("subj")) is not None:
            nested_text = re.sub(
                r"^it", subject_phrase.group("subj"), nested_text, count=1, flags=re.I
            )
    nested_text = nested_text[0].upper() + nested_text[1:]
    nested = parse_exact_clause(nested_text, source)
    if nested is None:
        return None
    body = nested.body
    if replacement and isinstance(body, PerformNode):
        body = PerformNode(
            Operation(
                kind=body.operation.kind,
                target=body.operation.target,
                amount=body.operation.amount,
                source=body.operation.source,
                destination=body.operation.destination,
                parameters=body.operation.parameters
                + (("replaces", _str("previous_effect")),),
            ),
            bind=body.bind,
        )
    return ExactParse(
        "conditional_replacement_effect" if replacement else "conditional_effect",
        ConditionalNode(predicate, body),
    )


def _parse_prevention_and_reduction(text: str) -> ExactParse | None:
    value = text
    window = TemporalWindow.WHILE_SOURCE_IN_PLAY
    anchor = LifetimeAnchor.SOURCE
    prefix = re.match(r"During your opponent's next turn, (?P<body>.+)", value, re.I)
    if prefix:
        value = prefix.group("body")
        window = TemporalWindow.OPPONENT_NEXT_TURN
        anchor = LifetimeAnchor.GAME_STATE
    condition: Predicate | None = None
    match = re.fullmatch(
        r"As long as this Pokemon is (?P<place>on your Bench|in the Active Spot), "
        r"(?P<body>.+)",
        value,
        re.I,
    )
    if match:
        place = "self_bench" if "bench" in match.group("place").lower() else "self_active"
        condition = Predicate("in_zone", ("source_pokemon", _str(place)))
        value = match.group("body")
    else:
        generic_prefix = re.fullmatch(
            r"As long as (?P<cond>.+?), (?P<body>[a-z{].+|All .+|This .+|The .+|"
            r"Pokemon .+|Prevent .+)",
            value,
            re.I,
        )
        if generic_prefix:
            candidate = _parse_condition(generic_prefix.group("cond"))
            if candidate is not None:
                condition = candidate
                value = generic_prefix.group("body")
                window = TemporalWindow.WHILE_CONDITION_HOLDS
    match = re.fullmatch(
        r"(?P<subject>This Pokemon|all of your .+? Pokemon|"
        r"all of your Pokemon that have .+? attached|"
        r"The .+? this card is attached to|"
        r".+? \(both yours and your opponent's\)|"
        r"\{[A-Z]\} Pokemon|.+? Pokemon) takes? "
        r"(?P<amount>\d+) less damage from attacks"
        r"(?: from (?P<attacker>.+?))? "
        r"\(after applying Weakness and Resistance\)\."
        r"(?: \(This includes new Pokemon that come into play\.\))?",
        value,
        re.I,
    )
    if match:
        subject_raw = match.group("subject")
        if "." in subject_raw:
            return None
        subject_lower = subject_raw.lower()
        subject: Any
        if subject_lower == "this pokemon":
            subject = "source_pokemon"
        elif re.fullmatch(r"the .+? this card is attached to", subject_lower):
            subject = "attached_pokemon"
        else:
            subject = _target_phrase(subject_raw)
        if subject is None and subject_lower.startswith(
            "all of your pokemon that have "
        ):
            attachment = re.search(
                r"have (.+?) attached$",
                subject_raw,
                re.I,
            )
            subject = _entity(
                EntityKind.POKEMON,
                owner="self",
                zones=("in_play",),
                constraints=(
                    Predicate(
                        "has_attachment",
                        (_str(_slug(attachment.group(1) if attachment else "card")),),
                    ),
                ),
            )
        if subject is None:
            subject = _str(_slug(subject_raw))
        filters: tuple[Predicate, ...] = ()
        if match.group("attacker"):
            filters = (
                Predicate("attacker_matches", (_str(_slug(match.group("attacker"))),)),
            )
        return ExactParse(
            "reduce_incoming_attack_damage",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.MODIFY_PROPERTY,
                    subject=subject,
                    event_pattern=EventPattern(EventKind.DAMAGE, filters=filters),
                    property_name="incoming_attack_damage",
                    value=ValueExpr(
                        "subtract",
                        ValueType.INT,
                        (_int(int(match.group("amount"))),),
                    ),
                ),
                Lifetime(window, anchor, condition),
            ),
        )
    match = re.fullmatch(
        r"Prevent all (?P<scope>damage|effects|damage from and effects of attacks|"
        r"damage done) (?P<rest>.+)",
        value,
        re.I,
    )
    if match:
        rest = match.group("rest").rstrip(".")
        if "." in re.sub(r"\([^)]*\)", "", rest).strip().rstrip("."):
            # The lazy tail swallowed a sentence boundary (a trailing
            # parenthetical note after the period is fine).
            return None
        subject: Any = "source_pokemon"
        subject_match = re.search(
            r"done to (this Pokemon|your Benched Pokemon|that Pokemon)", rest, re.I
        )
        if subject_match and subject_match.group(1).lower() == "your benched pokemon":
            subject = _entity(EntityKind.POKEMON, owner="self", zones=("bench",))
        elif subject_match and subject_match.group(1).lower() == "that pokemon":
            subject = VarRef("chosen_pokemon", ValueType.ANY)
        filters: list[Predicate] = []
        attacker = re.search(r"attacks? from (.+?)(?: done to|$)", rest, re.I)
        if attacker:
            filters.append(
                Predicate("attacker_matches", (_str(_slug(attacker.group(1))),))
            )
        event_kind = EventKind.DAMAGE if "damage" in match.group("scope").lower() else EventKind.CUSTOM
        cause = "played_card_effect" if "that card" in rest.lower() else "attack"
        return ExactParse(
            "prevent_attack_outcome",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.PREVENT_EVENT,
                    subject=subject,
                    event_pattern=EventPattern(
                        event_kind,
                        subject=subject,
                        cause=cause,
                        filters=tuple(filters),
                    ),
                    parameters=(("scope", _str(_slug(match.group("scope")))),),
                ),
                Lifetime(window, anchor, condition),
            ),
        )
    return None


def _parse_attack_modifier_rule(text: str) -> ExactParse | None:
    value = text
    window = TemporalWindow.WHILE_SOURCE_IN_PLAY
    anchor = LifetimeAnchor.SOURCE
    termination: Predicate | None = None
    prefixes = (
        (
            r"During your opponent's next turn, (?P<body>.+)",
            TemporalWindow.OPPONENT_NEXT_TURN,
            LifetimeAnchor.GAME_STATE,
        ),
        (
            r"During this turn, (?P<body>.+)",
            TemporalWindow.CURRENT_TURN,
            LifetimeAnchor.GAME_STATE,
        ),
        (
            r"During your next turn, (?P<body>.+)",
            TemporalWindow.YOUR_NEXT_TURN,
            LifetimeAnchor.GAME_STATE,
        ),
    )
    for pattern, candidate_window, candidate_anchor in prefixes:
        prefix = re.fullmatch(pattern, value, re.I)
        if prefix:
            value = prefix.group("body")
            window = candidate_window
            anchor = candidate_anchor
            break
    active_prefix = re.fullmatch(
        r"As long as this Pokemon is (?P<place>in the Active Spot|in play), "
        r"(?P<body>.+)",
        value,
        re.I,
    )
    if active_prefix:
        value = active_prefix.group("body")
        termination = (
            Predicate("in_zone", ("source_pokemon", _str("self_active")))
            if active_prefix.group("place").lower() == "in the active spot"
            else Predicate("in_play", ("source_pokemon",))
        )
    rewritten = re.fullmatch(
        r"[Tt]he attacks (?:it|this Pokemon) uses (?P<rest>.+)", value
    )
    if rewritten:
        value = "Attacks used by this Pokemon " + rewritten.group("rest")
    attack_name: str | None = None
    named = re.fullmatch(r"(?P<name>[A-Z][A-Za-z'’ -]+?) used by (?P<rest>.+)", value)
    if named and not named.group("name").lower().startswith("attack"):
        attack_name = _slug(named.group("name"))
        value = "Attacks used by " + named.group("rest")
    match = re.fullmatch(
        r"Attacks? used by (?P<subject>.+?) (?P<verb>do|does|cost|costs) "
        r"(?P<amount>\d+|\{[A-Z]\}) (?P<direction>more|less)"
        r"(?: (?P<property>damage to .+?|damage))?"
        r"(?: for each (?P<per>.+?))?"
        r"(?: \(before applying Weakness and Resistance\))?\.",
        value,
        re.I,
    )
    if not match:
        return None
    if "." in match.group("subject"):
        return None
    raw_amount = match.group("amount")
    amount: Any = (
        _int(int(raw_amount))
        if raw_amount.isdigit()
        else _int(1)
    )
    if match.group("per"):
        count = _quantity_for_each(match.group("per"))
        if count is None:
            return None
        amount = ValueExpr("multiply", ValueType.INT, (amount, count))
    property_name = (
        "attack_energy_cost"
        if match.group("verb").lower() in {"cost", "costs"}
        else "outgoing_attack_damage"
    )
    subject_lower = match.group("subject").lower().replace("’", "'")
    known_subjects = {
        "the defending pokemon": "defending_pokemon",
        "this pokemon": "source_pokemon",
        "the pokemon this card is attached to": "attached_pokemon",
    }
    subject_value: Any = (
        known_subjects[subject_lower]
        if subject_lower in known_subjects
        else _str(_slug(match.group("subject")))
    )
    parameters: tuple[tuple[str, Any], ...] = (
        ("energy_type", _str(_slug(raw_amount)) if not raw_amount.isdigit() else _str("")),
        ("damage_target", _str(_slug(match.group("property") or ""))),
    )
    if attack_name:
        parameters = parameters + (("attack_name", _str(attack_name)),)
    return ExactParse(
        "attack_property_modifier",
        InstallRuleNode(
            RuleSpec(
                RuleKind.MODIFY_PROPERTY,
                subject=subject_value,
                property_name=property_name,
                value=ValueExpr(
                    "modify",
                    ValueType.INT,
                    (_str(match.group("direction").lower()), amount),
                ),
                parameters=parameters,
            ),
            Lifetime(window, anchor, termination),
        ),
    )


def _parse_restriction_rules(text: str) -> ExactParse | None:
    value = text
    window = TemporalWindow.WHILE_SOURCE_IN_PLAY
    anchor = LifetimeAnchor.SOURCE
    termination: Predicate | None = None
    prefix = re.fullmatch(
        r"During your opponent's next turn, (?P<body>.+)",
        value,
        re.I,
    )
    if prefix:
        value = prefix.group("body")
        window = TemporalWindow.OPPONENT_NEXT_TURN
        anchor = LifetimeAnchor.GAME_STATE
    active = re.fullmatch(
        r"As long as this Pokemon is (?P<place>in the Active Spot|on your Bench), "
        r"(?P<body>.+)",
        value,
        re.I,
    )
    if active:
        value = active.group("body")
        value = value[0].upper() + value[1:]
        place = (
            "self_active"
            if "active" in active.group("place").lower()
            else "self_bench"
        )
        termination = Predicate("in_zone", ("source_pokemon", _str(place)))
    match = re.fullmatch(
        r"(?:they|your opponent) can't play (?P<any>any )?(?P<cards>.+?) "
        r"from their hand"
        r"(?P<next_turn> during their next turn)?"
        r"(?P<evolve> to evolve their Pokemon)?"
        r"(?:, except for (?P<exception>.+?))?\.",
        value,
        re.I,
    )
    if match:
        if match.group("next_turn"):
            window = TemporalWindow.OPPONENT_NEXT_TURN
            anchor = LifetimeAnchor.GAME_STATE
        hand_filter = _card_filter(match.group("cards"))
        hand_filter = EntityQuery(
            hand_filter.entity_kind,
            "opponent",
            ("hand",),
            hand_filter.traits,
            hand_filter.constraints,
        )
        parameters: tuple[tuple[str, Any], ...] = (
            ("action", _str("play_card_from_hand")),
            ("filter", hand_filter),
        )
        if not match.group("any"):
            parameters = parameters + (
                (
                    "card_category",
                    _str(
                        _slug(
                            re.sub(
                                r"^(?:a|an)\s+|\s+cards?$",
                                "",
                                match.group("cards"),
                                count=0,
                                flags=re.I,
                            )
                        )
                    ),
                ),
            )
        if match.group("evolve"):
            parameters = parameters + (("purpose", _str("evolve")),)
        if match.group("exception"):
            parameters = parameters + (
                ("exception", _str(_slug(match.group("exception")))),
            )
        return ExactParse(
            "restrict_cards_played_from_hand",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.RESTRICT_ACTION,
                    subject="opponent_player",
                    parameters=parameters,
                ),
                Lifetime(window, anchor, termination),
            ),
        )
    match = re.fullmatch(
        r"(?P<subject>Pokemon that have \d+ or less Energy attached) can't use "
        r"attacks\.(?: \(This includes new Pokemon that come into play\.\))?",
        value,
        re.I,
    )
    if match:
        threshold = re.search(r"(\d+) or less", match.group("subject"))
        return ExactParse(
            "restrict_attacks_by_energy_count",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.RESTRICT_ACTION,
                    subject=_entity(
                        EntityKind.POKEMON,
                        owner="both",
                        zones=("in_play",),
                        constraints=(
                            Predicate(
                                "attachment_count",
                                (
                                    "candidate",
                                    _str("energy"),
                                    _str("<="),
                                    _int(int(threshold.group(1)) if threshold else 0),
                                ),
                            ),
                        ),
                    ),
                    parameters=(("action", _str("attack")),),
                ),
                Lifetime(window, anchor, termination),
            ),
        )
    match = re.fullmatch(
        r"(?P<subject>.+?) (?:has|have) no Abilities"
        r"(?:, except for (?P<exception>.+?))?\.(?: \(Pokemon \{ex\}[^)]*\))?",
        value,
        re.I,
    )
    if match:
        if "." in match.group("subject"):
            return None
        parameters: list[tuple[str, Any]] = ([
            ("capability", _str("ability")),
        ])
        if match.group("exception"):
            parameters.append(("exception", _str(_slug(match.group("exception")))))
        return ExactParse(
            "remove_abilities",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.REMOVE_CAPABILITY,
                    subject=_str(_slug(match.group("subject"))),
                    parameters=tuple(parameters),
                ),
                Lifetime(window, anchor, termination),
            ),
        )
    match = re.fullmatch(
        r"(?P<subject>This Pokemon|the Defending Pokemon) has no Weakness\.",
        value,
        re.I,
    )
    if match:
        return ExactParse(
            "remove_weakness",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.MODIFY_PROPERTY,
                    subject=(
                        "source_pokemon"
                        if match.group("subject").lower() == "this pokemon"
                        else "defending_pokemon"
                    ),
                    property_name="weakness",
                    value=_str("none"),
                ),
                Lifetime(window, anchor, termination),
            ),
        )
    return None


def _parse_delayed_effect(text: str, source: SourceLocation) -> ExactParse | None:
    self_turn = re.fullmatch(
        r"At the end of your turn(?: \(after your attack\))?, "
        r"(?:if (?P<cond>.+?), )?(?P<effect>.+)",
        text,
        re.I,
    )
    if self_turn:
        predicate: Predicate | None = None
        if self_turn.group("cond"):
            predicate = _parse_condition(self_turn.group("cond"))
            if predicate is None:
                return None
        nested_text = self_turn.group("effect")
        nested_text = nested_text[0].upper() + nested_text[1:]
        nested = parse_exact_clause(nested_text, source)
        if nested is None:
            return None
        body = nested.body
        if predicate is not None:
            body = ConditionalNode(predicate, body)
        return ExactParse(
            "self_turn_end_trigger",
            InstallTriggerNode(
                EventPattern(EventKind.TURN_END, actor="self_player"),
                body,
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    match = re.fullmatch(
        r"At the end of your opponent's next turn, (?P<effect>.+)",
        text,
        re.I,
    )
    if not match:
        current = re.fullmatch(
            r"At the end of this turn, (?P<effect>.+)",
            text,
            re.I,
        )
        if not current:
            return None
        nested_text = current.group("effect")
        nested_text = nested_text[0].upper() + nested_text[1:]
        nested = parse_exact_clause(nested_text, source)
        if nested is None:
            return None
        return ExactParse(
            "delayed_current_turn_end_effect",
            InstallTriggerNode(
                EventPattern(EventKind.TURN_END, actor="self_player"),
                nested.body,
                Lifetime(
                    TemporalWindow.CURRENT_TURN,
                    LifetimeAnchor.GAME_STATE,
                ),
                occurrence="next_matching_event",
            ),
        )
    nested_text = match.group("effect")
    nested_text = nested_text[0].upper() + nested_text[1:]
    if re.fullmatch(r"the Defending Pokemon will be Knocked Out\.", nested_text, re.I):
        nested = ExactParse(
            "delayed_knockout",
            _perform(OperationKind.KNOCK_OUT, target="defending_pokemon"),
        )
    else:
        nested = parse_exact_clause(nested_text, source)
    if nested is None:
        return None
    return ExactParse(
        "delayed_opponent_turn_end_effect",
        InstallTriggerNode(
            EventPattern(EventKind.TURN_END, actor="opponent_player"),
            nested.body,
            Lifetime(TemporalWindow.OPPONENT_NEXT_TURN, LifetimeAnchor.GAME_STATE),
            occurrence="next_matching_event",
        ),
    )


def _parse_search_evolution(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Search your deck for a card that (?P<no_ability>has no Abilities and )?"
        r"evolves from (?P<base>this Pokemon|that Pokemon|1 of your Pokemon),? "
        r"and put it onto (?:this|that|the Basic) Pokemon to evolve it\."
        r"(?P<shuffle> Then, shuffle your deck\.)?",
        text,
        re.I,
    )
    if not match:
        return None
    base_raw = match.group("base").lower()
    if base_raw == "this pokemon":
        evolve_target: Any = "source_pokemon"
    elif base_raw == "that pokemon":
        evolve_target = "previously_referenced_pokemon"
    else:
        evolve_target = TargetSpec(
            Chooser.SELF,
            1,
            1,
            _entity(EntityKind.POKEMON, owner="self", zones=("in_play",)),
        )
    constraints: list[Predicate] = [Predicate("evolves_from", (evolve_target,))]
    if match.group("no_ability"):
        constraints.append(
            Predicate("not", (Predicate("has_capability", ("candidate", _str("ability"))),))
        )
    binding = Binding("evolution_card", ValueType.CARD)
    return ExactParse(
        "search_and_evolve_source",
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
                            traits=("category:pokemon",),
                            constraints=tuple(constraints),
                        ),
                    ),
                ),
                bind=binding,
            ),
            _perform(
                OperationKind.EVOLVE,
                target=evolve_target,
                source=VarRef(binding.name, binding.value_type),
            ),
            _perform(OperationKind.SHUFFLE_ZONE, target="self_deck")
            if match.group("shuffle")
            else None,
        ),
    )


def _parse_random_hand_shuffle(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Choose a random card from your opponent's hand(?:, |\. )"
        r"(?:and )?your opponent reveals that card and shuffles it into their deck\.",
        text,
        re.I,
    )
    if not match:
        return None
    binding = Binding("random_hand_card", ValueType.CARD)
    return ExactParse(
        "random_opponent_hand_card_to_deck",
        _sequence(
            SampleRandomNode(
                "uniform_card_from_zone",
                binding,
                (("zone", _str("opponent_hand")),),
            ),
            _perform(
                OperationKind.REVEAL_CARDS,
                target=VarRef(binding.name, binding.value_type),
            ),
            _perform(
                OperationKind.MOVE_CARDS,
                source="opponent_hand",
                destination="opponent_deck",
                target=VarRef(binding.name, binding.value_type),
                amount=_int(1),
            ),
            _perform(OperationKind.SHUFFLE_ZONE, target="opponent_deck"),
        ),
    )


def _parse_before_damage_optional(text: str, source: SourceLocation) -> ExactParse | None:
    match = re.fullmatch(
        r"Before doing damage, you may (?P<effect>.+)", text, re.I
    )
    if match is None:
        return None
    effect_text = match.group("effect")
    effect_text = effect_text[0].upper() + effect_text[1:]
    nested = parse_exact_clause(effect_text, source)
    if nested is None:
        return None
    return ExactParse(
        "pre_damage_optional_effect",
        OptionalNode(Chooser.SELF, nested.body),
    )


def _parse_before_damage_discard(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Before doing damage, discard all (?P<filter>.+?) from "
        r"your opponent's Active Pokemon\.",
        text,
        re.I,
    )
    if not match:
        return None
    return ExactParse(
        "pre_damage_discard_attachments",
        _perform(
            OperationKind.MOVE_CARDS,
            source="opponent_active_attachments",
            destination="opponent_discard",
            amount=ValueExpr("all_matching", ValueType.INT, ()),
            parameters=(
                ("filter", _card_filter(match.group("filter"))),
                ("timing", _str("before_primary_attack_damage")),
            ),
        ),
    )


def _parse_damage_taken_modifier(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"During your next turn, the Defending Pokemon takes (?P<amount>\d+) "
        r"more damage from attacks \(after applying Weakness and Resistance\)\.",
        text,
        re.I,
    )
    if not match:
        return None
    return ExactParse(
        "next_turn_incoming_damage_increase",
        InstallRuleNode(
            RuleSpec(
                RuleKind.MODIFY_PROPERTY,
                subject="defending_pokemon",
                event_pattern=EventPattern(EventKind.DAMAGE, cause="attack"),
                property_name="incoming_attack_damage",
                value=ValueExpr(
                    "add",
                    ValueType.INT,
                    (_int(int(match.group("amount"))),),
                ),
            ),
            Lifetime(TemporalWindow.YOUR_NEXT_TURN, LifetimeAnchor.GAME_STATE),
        ),
    )


def _parse_discard_scaled_damage(text: str) -> ExactParse | None:
    optional = text.lower().startswith("you may ")
    value = text[8:] if optional else text
    if optional:
        value = value[0].upper() + value[1:]
    match = re.fullmatch(
        r"Discard (?P<count>all|up to \d+|\d+|any amount of|any number of) "
        r"(?P<filter>.+?) from (?P<source>.+?)[.,](?: and)? "
        r"[Tt]his attack (?P<also>also )?does (?P<amount>\d+) (?P<more>more )?damage"
        r"(?: to (?P<target>.+?))? for each (?:card|Energy card) you discarded "
        r"in this way\.(?P<wr_note>\s*\(Don't apply Weakness and Resistance for Benched Pokemon\.\))?",
        value,
        re.I,
    )
    if not match:
        return None
    source_zone = _source_zone(match.group("source"))
    target = _target_phrase(match.group("target")) if match.group("target") else "opponent_active"
    if source_zone is None or target is None:
        return None
    amount, minimum, maximum = _amount_semantics(match.group("count"))
    binding = Binding("discarded_cards", ValueType.ENTITY_SET, may_be_empty=minimum == 0)
    discard = _perform(
        OperationKind.MOVE_CARDS,
        source=source_zone,
        destination=(
            "opponent_discard" if str(source_zone).startswith("opponent") else "self_discard"
        ),
        amount=amount,
        parameters=(
            ("filter", _card_filter(match.group("filter"))),
            ("minimum", _int(minimum)),
            ("maximum", _int(maximum) if maximum is not None else _str("unbounded")),
        ),
        bind=binding,
    )
    damage: Any = ValueExpr(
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
    )
    if match.group("more"):
        damage = ValueExpr(
            "modify_printed_attack_damage",
            ValueType.INT,
            (_str("more"), damage),
        )
    apply_modifiers = (
        "benched" not in (match.group("target") or "").lower()
        and not match.group("wr_note")
    )
    if minimum == 0 and not optional:
        # "Discard up to N ..." is an elective payment.
        discard = OptionalNode(Chooser.SELF, discard)
    body = _sequence(
        discard,
        _perform(
            OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE
            if match.group("target") is None
            else OperationKind.DEAL_EFFECT_DAMAGE,
            target=target,
            amount=damage,
            parameters=(
                ("apply_weakness", _bool(apply_modifiers)),
                ("apply_resistance", _bool(apply_modifiers)),
            ),
        ),
    )
    return ExactParse(
        "discard_then_scaled_damage_optional" if optional else "discard_then_scaled_damage",
        OptionalNode(Chooser.SELF, body) if optional else body,
    )


def _parse_mill_scaled_damage(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Discard the top (?P<count>\d+) cards of your deck, and this attack "
        r"does (?P<amount>\d+) (?P<more>more )?damage for each (?P<filter>.+?) "
        r"that you discarded in this way\.",
        text,
        re.I,
    )
    if not match:
        return None
    binding = Binding("milled_cards", ValueType.ENTITY_SET, may_be_empty=False)
    filtered_count = ValueExpr(
        "matching_card_count",
        ValueType.INT,
        (
            VarRef(binding.name, binding.value_type),
            _card_filter(match.group("filter")),
        ),
    )
    amount: Any = ValueExpr(
        "multiply",
        ValueType.INT,
        (_int(int(match.group("amount"))), filtered_count),
    )
    if match.group("more"):
        amount = ValueExpr(
            "modify_printed_attack_damage",
            ValueType.INT,
            (_str("more"), amount),
        )
    return ExactParse(
        "mill_then_scaled_damage",
        _sequence(
            _perform(
                OperationKind.MOVE_CARDS,
                source="self_deck_top",
                destination="self_discard",
                amount=_int(int(match.group("count"))),
                bind=binding,
            ),
            _perform(
                OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                target="opponent_active",
                amount=amount,
            ),
        ),
    )


def _parse_simple_rules(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"During your next turn, this Pokemon can't (?:use )?(?P<action>attacks|attack|"
        r"[A-Za-z0-9 '’-]+)\.",
        text,
        re.I,
    )
    if match:
        action = match.group("action")
        parameter = (
            ("action", _str("attack"))
            if action.lower() in {"attack", "attacks"}
            else ("attack_name", _str(action))
        )
        return ExactParse(
            "next_turn_attack_restriction",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.RESTRICT_ACTION,
                    subject="source_pokemon",
                    parameters=(parameter,),
                ),
                Lifetime(TemporalWindow.YOUR_NEXT_TURN, LifetimeAnchor.GAME_STATE),
            ),
        )
    match = re.fullmatch(
        r"During your opponent's next turn, "
        r"(?P<subject>the Defending Pokemon|that Pokemon|this Pokemon) "
        r"can't (?P<action>retreat|use attacks|attack)\.",
        text,
        re.I,
    )
    if match:
        action = match.group("action").lower()
        return ExactParse(
            "opponent_next_turn_restriction",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.RESTRICT_ACTION,
                    subject=(
                        "source_pokemon"
                        if match.group("subject").lower() == "this pokemon"
                        else "defending_pokemon"
                    ),
                    parameters=(
                        (
                            "action",
                            _str(
                                "attack"
                                if action in {"attack", "use attacks"}
                                else action
                            ),
                        ),
                    ),
                ),
                Lifetime(TemporalWindow.OPPONENT_NEXT_TURN, LifetimeAnchor.GAME_STATE),
            ),
        )
    match = re.fullmatch(
        r"This attack's damage isn't affected by (?P<ignored>.+?)\.", text, re.I
    )
    if match:
        ignored = _slug(match.group("ignored"))
        return ExactParse(
            "damage_resolution_override",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.CONTEXTUAL_OVERRIDE,
                    subject="current_attack_damage",
                    property_name="damage_calculation_ignores",
                    value=_str(ignored),
                ),
                Lifetime(TemporalWindow.IMMEDIATE, LifetimeAnchor.GAME_STATE),
            ),
        )
    return None


def _parse_coin(text: str, source: SourceLocation) -> ExactParse | None:
    match = re.fullmatch(
        r"For each of your opponent's Pokemon, flip a coin\. If heads, "
        r"this attack does (?P<amount>\d+) damage to that Pokemon\. "
        r"\(Don't apply Weakness and Resistance for Benched Pokemon\.\)",
        text,
        re.I,
    )
    if match:
        target_binding = Binding("iterated_pokemon", ValueType.POKEMON)
        coin_binding = Binding("coin_result", ValueType.STRUCTURED_RESULT)
        return ExactParse(
            "coin_damage_for_each_opponent_pokemon",
            ForEachNode(
                _entity(EntityKind.POKEMON, owner="opponent", zones=("in_play",)),
                target_binding,
                _sequence(
                    SampleRandomNode(
                        "coin_flips",
                        coin_binding,
                        (("count", _int(1)),),
                    ),
                    ConditionalNode(
                        Predicate(
                            "coin_result_is",
                            (
                                VarRef(coin_binding.name, coin_binding.value_type),
                                _str("heads"),
                            ),
                        ),
                        _perform(
                            OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                            target=VarRef(
                                target_binding.name,
                                target_binding.value_type,
                            ),
                            amount=_int(int(match.group("amount"))),
                            parameters=(
                                ("apply_weakness", _bool(False)),
                                ("apply_resistance", _bool(False)),
                            ),
                        ),
                    ),
                ),
            ),
        )
    match = re.fullmatch(
        r"Flip a coin\. If (?P<face>heads|tails), (?P<effect>.+)",
        text,
        re.I,
    )
    if match:
        nested = parse_exact_clause(match.group("effect"), source)
        if nested is None:
            return None
        binding = Binding("coin_result", ValueType.STRUCTURED_RESULT)
        return ExactParse(
            "coin_conditional",
            _sequence(
                SampleRandomNode("coin_flips", binding, (("count", _int(1)),)),
                ConditionalNode(
                    Predicate(
                        "coin_result_is",
                        (
                            VarRef(binding.name, binding.value_type),
                            _str(match.group("face").lower()),
                        ),
                    ),
                    nested.body,
                ),
            ),
        )
    match = re.fullmatch(
        r"Flip (?P<count>\d+) coins?\. This attack does (?P<amount>\d+) "
        r"(?P<qualifier>more )?damage for each heads\.",
        text,
        re.I,
    )
    if match:
        binding = Binding("coin_result", ValueType.STRUCTURED_RESULT)
        amount: Any = ValueExpr(
            "multiply",
            ValueType.INT,
            (
                _int(int(match.group("amount"))),
                VarRef(binding.name, binding.value_type, "heads"),
            ),
        )
        if match.group("qualifier"):
            amount = ValueExpr(
                "modify_printed_attack_damage",
                ValueType.INT,
                (_str("more"), amount),
            )
        return ExactParse(
            "coin_damage",
            _sequence(
                SampleRandomNode(
                    "coin_flips",
                    binding,
                    (("count", _int(int(match.group("count")))),),
                ),
                _perform(
                    OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                    target="opponent_active",
                    amount=amount,
                ),
            ),
        )
    match = re.fullmatch(
        r"Flip a coin until you get tails\. This attack does (?P<amount>\d+) "
        r"(?P<qualifier>more )?damage for each heads\.",
        text,
        re.I,
    )
    if match:
        binding = Binding("coin_result", ValueType.STRUCTURED_RESULT)
        amount: Any = ValueExpr(
            "multiply",
            ValueType.INT,
            (
                _int(int(match.group("amount"))),
                VarRef(binding.name, binding.value_type, "heads"),
            ),
        )
        if match.group("qualifier"):
            amount = ValueExpr(
                "modify_printed_attack_damage",
                ValueType.INT,
                (_str("more"), amount),
            )
        return ExactParse(
            "flip_until_tails_damage",
            _sequence(
                SampleRandomNode("flip_until_tails", binding),
                _perform(
                    OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                    target="opponent_active",
                    amount=amount,
                ),
            ),
        )
    match = re.fullmatch(r"(?:Then, )?[Ff]lip (?P<count>a|\d+) coins?\.", text)
    if match:
        count = 1 if match.group("count").lower() == "a" else int(match.group("count"))
        return ExactParse(
            "sample_coin_flips",
            SampleRandomNode(
                "coin_flips",
                Binding("coin_result", ValueType.STRUCTURED_RESULT),
                (("count", _int(count)),),
            ),
        )
    match = re.fullmatch(
        r"(?:(?P<actor>Your opponent) )?[Ff]lips? a coin for each (?P<per>.+?)\.",
        text,
        re.I,
    )
    if match:
        count = _quantity_for_each(match.group("per"))
        if count is None:
            return None
        return ExactParse(
            "sample_coin_per_entity",
            SampleRandomNode(
                "coin_flips",
                Binding("coin_result", ValueType.STRUCTURED_RESULT),
                (
                    ("count", count),
                    (
                        "flipper",
                        _str("opponent" if match.group("actor") else "self"),
                    ),
                ),
            ),
        )
    if re.fullmatch(r"Flip a coin until you get tails\.", text, re.I):
        return ExactParse(
            "sample_until_tails",
            SampleRandomNode(
                "flip_until_tails",
                Binding("coin_result", ValueType.STRUCTURED_RESULT),
            ),
        )
    return None


def _parse_prize_penalty(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"(?:that player|your opponent) takes? (?P<count>\d+) fewer Prize cards?\.?",
        text,
        re.I,
    )
    if match:
        return ExactParse(
            "knockout_prize_penalty",
            _perform(
                OperationKind.SET_PRIZE_CARDS,
                target="opponent_player",
                amount=ValueExpr(
                    "modify",
                    ValueType.INT,
                    (_str("fewer"), _int(int(match.group("count")))),
                ),
                parameters=(
                    ("context", _str("knockout_prize_award")),
                    ("prize_zone", _str("opponent_prizes")),
                ),
            ),
        )
    if re.fullmatch(
        r"your opponent can't take any Prize cards for it\.?", text, re.I
    ):
        return ExactParse(
            "knockout_prize_denial",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.PREVENT_EVENT,
                    subject="opponent_player",
                    event_pattern=EventPattern(
                        EventKind.CUSTOM,
                        actor="opponent_player",
                        cause="take_prize_for_knockout",
                    ),
                ),
                Lifetime(TemporalWindow.IMMEDIATE, LifetimeAnchor.GAME_STATE),
            ),
        )
    return None


def _parse_damage_response_trigger(text: str, source: SourceLocation) -> ExactParse | None:
    value = text
    window = TemporalWindow.WHILE_SOURCE_IN_PLAY
    anchor = LifetimeAnchor.SOURCE
    prefix = re.fullmatch(
        r"During your opponent's next turn, if (?P<rest>.+)", value, re.I
    )
    current_turn = re.fullmatch(
        r"During this turn, if (?P<rest>.+)", value, re.I
    )
    if prefix:
        window = TemporalWindow.OPPONENT_NEXT_TURN
        anchor = LifetimeAnchor.GAME_STATE
        rest = prefix.group("rest")
    elif current_turn:
        window = TemporalWindow.CURRENT_TURN
        anchor = LifetimeAnchor.GAME_STATE
        rest = current_turn.group("rest")
    else:
        head = re.fullmatch(r"(?:If|When|Whenever) (?P<rest>.+)", value, re.I)
        if head is None:
            return None
        rest = head.group("rest")
    match = re.fullmatch(
        r"(?P<subject>.+?)(?P<active> is in the Active Spot and)?(?: is| would be)? "
        r"(?P<event>damaged by an attack|Knocked Out by damage from an attack|"
        r"Knocked Out by damage from this attack)"
        r"(?P<attacker> from your opponent's [^,(]*?| used by [^,(]*?)?"
        r"(?:,? \(even if [^)]*\))?, "
        r"(?:and if (?P<extra>.+?), )?(?P<effect>.+)",
        rest,
        re.I,
    )
    if match is None:
        return None
    subject = _condition_subject(match.group("subject"))
    if subject is None:
        subject = _target_phrase(match.group("subject"))
    if subject is None:
        return None
    extra_predicate: Predicate | None = None
    if match.group("extra"):
        extra_predicate = _parse_condition(match.group("extra"))
        if extra_predicate is None:
            return None
    effect_text = match.group("effect")
    effect_text = effect_text[0].upper() + effect_text[1:]
    nested = _parse_prize_penalty(effect_text)
    if nested is None and re.fullmatch(
        r"put it into your hand instead of the discard pile\."
        r"(?: \(Discard all attached cards\.\))?",
        effect_text,
        re.I,
    ):
        nested = ExactParse(
            "knockout_destination_hand",
            _sequence(
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_in_play",
                    destination="self_hand",
                    target="source_pokemon",
                    amount=_int(1),
                    parameters=(("replaces", _str("discard_on_knockout")),),
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="source_pokemon_attachments",
                    destination="self_discard",
                    amount=ValueExpr("all_matching", ValueType.INT, ()),
                ),
            ),
        )
    if nested is None:
        nested = parse_exact_clause(effect_text, source)
    if nested is None:
        return None
    if extra_predicate is not None:
        nested = ExactParse(nested.rule, ConditionalNode(extra_predicate, nested.body))
    event_kind = (
        EventKind.DAMAGE
        if match.group("event").lower().startswith("damaged")
        else EventKind.KNOCK_OUT
    )
    event_cause = (
        "this_attack"
        if "this attack" in match.group("event").lower()
        else "attack" if event_kind == EventKind.DAMAGE else "attack_damage"
    )
    filters: list[Predicate] = []
    if match.group("active"):
        filters.append(Predicate("in_zone", ("event_subject", _str("active_spot"))))
    attacker = (match.group("attacker") or "").strip()
    if attacker:
        filters.append(Predicate("attacker_matches", (_str(_slug(attacker)),)))
    return ExactParse(
        "damage_response_trigger"
        if event_kind == EventKind.DAMAGE
        else "knockout_response_trigger",
        InstallTriggerNode(
            EventPattern(
                event_kind,
                subject=subject,
                cause=event_cause,
                filters=tuple(filters),
            ),
            nested.body,
            Lifetime(window, anchor),
        ),
    )


def _parse_once_per_turn_conditional(text: str, source: SourceLocation) -> ExactParse | None:
    match = re.fullmatch(
        r"(?P<freq>Once|As often as you like) during your (?P<first>first )?turn, "
        r"(?:if (?P<cond>.+?), )?you may (?P<effect>.+)",
        text,
        re.I,
    )
    if match is None:
        return None
    if match.group("cond") is None and match.group("first") is None:
        return None
    predicate: Predicate | None = None
    if match.group("cond") is not None:
        predicate = _parse_condition(match.group("cond"))
        if predicate is None:
            return None
    effect_text = match.group("effect")
    cost_form = re.fullmatch(
        r"(?P<cost>.+?) in order to use this Ability\.(?: (?P<rest>.+))?",
        effect_text,
        re.I,
    )
    if cost_form is not None:
        cost_text = cost_form.group("cost")
        cost_text = cost_text[0].upper() + cost_text[1:] + "."
        cost = parse_exact_clause(cost_text, source)
        if cost is None:
            return None
        rest_body: Any = NoOpNode("ability body is declared separately")
        if cost_form.group("rest"):
            rest = parse_exact_clause(cost_form.group("rest"), source)
            if rest is None:
                return None
            rest_body = rest.body
        body: Any = OptionalNode(
            Chooser.SELF, CostGateNode(costs=(cost.body,), effect=rest_body)
        )
        if predicate is not None:
            body = ConditionalNode(predicate, body)
        return ExactParse("once_per_turn_costed_ability", body)
    declaration = re.fullmatch(
        r"use this Ability\.(?: (?P<body>.+))?", effect_text, re.I
    )
    if declaration is not None and declaration.group("body"):
        nested = parse_exact_clause(declaration.group("body"), source)
        if nested is None:
            return None
        body = OptionalNode(Chooser.SELF, nested.body)
        rule = "conditional_activation_with_body"
    elif declaration is not None:
        body = NoOpNode("activation and usage are represented by ActivationSpec")
        rule = "conditional_activation_declaration"
    else:
        effect_text = effect_text[0].upper() + effect_text[1:]
        nested = parse_exact_clause(effect_text, source)
        if nested is None:
            return None
        body = OptionalNode(Chooser.SELF, nested.body)
        rule = (
            "first_turn_optional_effect"
            if match.group("first") and predicate is None
            else "once_per_turn_conditional_effect"
        )
    if predicate is not None:
        body = ConditionalNode(predicate, body)
    return ExactParse(rule, body)


def _parse_choose_pokemon(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Choose (?P<count>up to \d+|\d+) of your (?P<opp>opponent's )?"
        r"(?P<benched>Benched )?(?P<desc>[^.]*?)Pokemon(?: in play)?\.",
        text,
        re.I,
    )
    if match is None:
        return None
    minimum, maximum = _count_expr(match.group("count"))
    traits, constraints = _pokemon_descriptor_traits(match.group("desc").strip())
    query = _entity(
        EntityKind.POKEMON,
        owner="opponent" if match.group("opp") else "self",
        zones=("bench",) if match.group("benched") else ("in_play",),
        traits=tuple(traits),
        constraints=tuple(constraints),
    )
    single = minimum == 1 and maximum == 1
    binding = Binding(
        "chosen_pokemon",
        ValueType.POKEMON if single else ValueType.ENTITY_SET,
        may_be_empty=minimum == 0,
    )
    return ExactParse(
        "choose_pokemon",
        ChooseNode(binding, TargetSpec(Chooser.SELF, minimum, maximum, query)),
    )


def _parse_for_each_heads(text: str, source: SourceLocation) -> ExactParse | None:
    match = re.fullmatch(r"For each heads, (?P<effect>.+)", text, re.I)
    if match is None:
        return None
    effect_text = match.group("effect")
    effect_text = effect_text[0].upper() + effect_text[1:]
    nested = parse_exact_clause(effect_text, source)
    if nested is None:
        return None
    return ExactParse(
        "for_each_heads_effect",
        ForEachNode(
            ValueExpr(
                "random_result_field",
                ValueType.INT,
                (VarRef("coin_result", ValueType.STRUCTURED_RESULT), _str("heads")),
            ),
            Binding("heads_instance", ValueType.INT),
            nested.body,
        ),
    )


def _parse_make_status(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Make (?P<target>.+?) (?P<status>Burned|Poisoned|Asleep|Confused|Paralyzed)\.",
        text,
        re.I,
    )
    if match is None:
        return None
    target = _target_phrase(match.group("target"))
    if target is None:
        return None
    return ExactParse(
        "apply_special_condition",
        _perform(
            OperationKind.APPLY_STATUS,
            target=target,
            parameters=(("status", _str(match.group("status").lower())),),
        ),
    )


def _parse_ability_cost(text: str, source: SourceLocation) -> ExactParse | None:
    match = re.fullmatch(
        r"You must (?P<cost>.+?) in order to use this Ability\.(?: (?P<rest>.+))?",
        text,
        re.I,
    )
    if match is None:
        return None
    cost_text = match.group("cost")
    cost_text = cost_text[0].upper() + cost_text[1:] + "."
    cost = parse_exact_clause(cost_text, source)
    if cost is None:
        return None
    rest_body = None
    if match.group("rest"):
        rest = parse_exact_clause(match.group("rest"), source)
        if rest is None:
            return None
        rest_body = rest.body
    return ExactParse(
        "ability_activation_cost",
        CostGateNode(
            costs=(cost.body,),
            effect=rest_body
            if rest_body is not None
            else NoOpNode("ability body is declared separately"),
        ),
    )


def _parse_usage_limit(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"You can't use more than 1 (?P<name>.+?) Ability (?:during your|each) turn\.",
        text,
        re.I,
    )
    if match is None:
        match = re.fullmatch(
            r"You can't use more than 1 Ability that has [“\"](?P<name>.+?)[”\"] "
            r"in its name each turn\.",
            text,
            re.I,
        )
    if match is None:
        return None
    return ExactParse(
        "named_ability_usage_limit",
        InstallRuleNode(
            RuleSpec(
                RuleKind.RESTRICT_ACTION,
                subject="self_player",
                parameters=(
                    ("action", _str("use_ability")),
                    ("ability_name", _str(_slug(match.group("name")))),
                    ("max_per_turn", _int(1)),
                ),
            ),
            Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
        ),
    )


def _parse_reveal_hand_ops(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Your opponent reveals their hand, and (?P<op>.+)", text, re.I
    )
    if match is None:
        return None
    reveal = _perform(OperationKind.REVEAL_CARDS, target="opponent_hand")
    op = match.group("op")
    discard = re.fullmatch(
        r"you discard (?P<count>a|an|up to \d+|\d+) (?P<filter>.+?) you find there\.",
        op,
        re.I,
    )
    if discard:
        amount, minimum, maximum = _amount_semantics(discard.group("count"))
        return ExactParse(
            "reveal_hand_and_discard_matching",
            _sequence(
                reveal,
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="opponent_hand",
                    destination="opponent_discard",
                    amount=amount,
                    parameters=(
                        ("chooser", _str("self")),
                        ("filter", _card_filter(discard.group("filter"))),
                        ("minimum", _int(minimum)),
                        (
                            "maximum",
                            _int(maximum) if maximum is not None else _str("unbounded"),
                        ),
                    ),
                ),
            ),
        )
    bottom = re.fullmatch(
        r"you choose (?:a|an) (?P<filter>.+?) you find there and put it on the "
        r"bottom of their deck\.",
        op,
        re.I,
    )
    if bottom:
        return ExactParse(
            "reveal_hand_and_bottom_deck_card",
            _sequence(
                reveal,
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="opponent_hand",
                    destination="opponent_deck_bottom",
                    amount=_int(1),
                    parameters=(
                        ("chooser", _str("self")),
                        ("filter", _card_filter(bottom.group("filter"))),
                    ),
                ),
            ),
        )
    scaled = re.fullmatch(
        r"this attack does (?P<amount>\d+) damage for each (?P<filter>.+?) "
        r"you find there\.",
        op,
        re.I,
    )
    if scaled:
        return ExactParse(
            "reveal_hand_scaled_damage",
            _sequence(
                reveal,
                _perform(
                    OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                    target="opponent_active",
                    amount=ValueExpr(
                        "multiply",
                        ValueType.INT,
                        (
                            _int(int(scaled.group("amount"))),
                            ValueExpr(
                                "card_count",
                                ValueType.INT,
                                (
                                    _str("opponent"),
                                    _str("hand"),
                                    _card_filter(scaled.group("filter")),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )
    bench = re.fullmatch(
        r"you put a (?P<filter>.+?) that you find there onto your opponent's Bench\.",
        op,
        re.I,
    )
    if bench:
        return ExactParse(
            "reveal_hand_and_bench_matching",
            _sequence(
                reveal,
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="opponent_hand",
                    destination="opponent_bench",
                    amount=_int(1),
                    parameters=(
                        ("chooser", _str("self")),
                        ("filter", _card_filter(bench.group("filter"))),
                    ),
                ),
            ),
        )
    return None


def _parse_look_top_ops(text: str) -> ExactParse | None:
    binding = Binding("looked_at_cards", ValueType.ENTITY_SET)
    looked_ref = VarRef(binding.name, binding.value_type)
    comma_form = re.fullmatch(
        r"Look at the top (?P<count>\d+) cards of your deck, reveal "
        r"(?P<what>a .+?|an .+?) you find there, and put it into your hand\.",
        text,
        re.I,
    )
    if comma_form:
        return ExactParse(
            "look_deck_reveal_take",
            _sequence(
                PerformNode(
                    Operation(
                        kind=OperationKind.LOOK_AT_CARDS,
                        source="self_deck_top",
                        amount=_int(int(comma_form.group("count"))),
                    ),
                    bind=binding,
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_deck_top",
                    destination="self_hand",
                    amount=_int(1),
                    parameters=(
                        ("filter", _card_filter(comma_form.group("what"))),
                        ("reveal", _bool(True)),
                        ("minimum", _int(0)),
                    ),
                ),
            ),
        )
    take_form = re.fullmatch(
        r"Look at the top (?P<count>\d+) cards of your deck and put "
        r"(?P<take>\d+|up to \d+) of them into your hand\.",
        text,
        re.I,
    )
    if take_form:
        take_min, take_max = _count_expr(take_form.group("take"))
        return ExactParse(
            "look_deck_take",
            _sequence(
                PerformNode(
                    Operation(
                        kind=OperationKind.LOOK_AT_CARDS,
                        source="self_deck_top",
                        amount=_int(int(take_form.group("count"))),
                    ),
                    bind=binding,
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_deck_top",
                    destination="self_hand",
                    amount=_int(take_max)
                    if take_min == take_max and take_max is not None
                    else ValueExpr(
                        "chosen_count",
                        ValueType.INT,
                        (
                            _int(take_min),
                            _int(take_max) if take_max is not None else _str("unbounded"),
                        ),
                    ),
                    parameters=(("chooser", _str("self")),),
                ),
            ),
        )
    bench_form = re.fullmatch(
        r"Look at the top (?P<count>\d+) cards of your deck and put "
        r"(?P<what>a .+?|an .+?) you find there onto your Bench\."
        r"(?P<rest> Shuffle the other cards and put them on the bottom of "
        r"your deck\.)?",
        text,
        re.I,
    )
    if bench_form:
        remainder_nodes = (
            (
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_deck_top",
                    destination="self_deck_bottom",
                    target=looked_ref,
                    parameters=(("remainder", _bool(True)), ("order", _str("shuffled"))),
                ),
            )
            if bench_form.group("rest")
            else ()
        )
        return ExactParse(
            "look_deck_bench_matching",
            _sequence(
                PerformNode(
                    Operation(
                        kind=OperationKind.LOOK_AT_CARDS,
                        source="self_deck_top",
                        amount=_int(int(bench_form.group("count"))),
                    ),
                    bind=binding,
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_deck_top",
                    destination="self_bench",
                    amount=_int(1),
                    parameters=(
                        ("filter", _card_filter(bench_form.group("what"))),
                        ("minimum", _int(0)),
                    ),
                ),
                *remainder_nodes,
            ),
        )
    match = re.fullmatch(
        r"Look at the (?P<where>top|bottom) (?P<count>\d+) cards of your deck\. "
        r"You may reveal (?P<count2>up to \d+ in any combination of |a |an |"
        r"any number of )?(?P<what>.+?) you find there and put (?:it|them) into "
        r"your hand\. Shuffle the other cards back into your deck\.",
        text,
        re.I,
    )
    if match:
        count_raw = (match.group("count2") or "a").strip()
        combination = "in any combination of" in count_raw
        if combination:
            limit = re.search(r"\d+", count_raw)
            minimum, maximum = 0, int(limit.group()) if limit else None
            card_query: EntityQuery = _combination_filter(match.group("what"))
        else:
            minimum, maximum = _count_expr(
                "any number" if count_raw == "any number of" else count_raw
            )
            minimum = 0
            card_query = _card_filter(match.group("what"))
        source_zone = f"self_deck_{match.group('where').lower()}"
        return ExactParse(
            "look_deck_reveal_take",
            _sequence(
                PerformNode(
                    Operation(
                        kind=OperationKind.LOOK_AT_CARDS,
                        source=source_zone,
                        amount=_int(int(match.group("count"))),
                    ),
                    bind=binding,
                ),
                OptionalNode(
                    Chooser.SELF,
                    _sequence(
                        _perform(
                            OperationKind.REVEAL_CARDS,
                            target=source_zone,
                            parameters=(("filter", card_query),),
                        ),
                        _perform(
                            OperationKind.MOVE_CARDS,
                            source=source_zone,
                            destination="self_hand",
                            amount=ValueExpr(
                                "chosen_count",
                                ValueType.INT,
                                (
                                    _int(minimum),
                                    _int(maximum)
                                    if maximum is not None
                                    else _str("unbounded"),
                                ),
                            ),
                            parameters=(("filter", card_query),),
                        ),
                    ),
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source=source_zone,
                    destination="self_deck",
                    target=looked_ref,
                    parameters=(("remainder", _bool(True)),),
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target="self_deck"),
            ),
        )
    match = re.fullmatch(
        r"Look at the top (?P<count>\d+) cards of your deck and attach "
        r"(?P<count2>any number of |a |an )?(?P<what>.+?) you find there to "
        r"(?P<target>.+?)(?: in any way you like)?\."
        r"(?P<rest> Shuffle the other cards (?:back into your deck|and put them "
        r"on the bottom of your deck)\.)?",
        text,
        re.I,
    )
    if match:
        target = _target_phrase(match.group("target"))
        if target is None:
            return None
        remainder_nodes: tuple[Any, ...] = ()
        rest = (match.group("rest") or "").lower()
        if rest:
            destination = (
                "self_deck" if "back into your deck" in rest else "self_deck_bottom"
            )
            remainder_nodes = (
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_deck_top",
                    destination=destination,
                    target=looked_ref,
                    parameters=(("remainder", _bool(True)),),
                ),
            )
            if destination == "self_deck":
                remainder_nodes = remainder_nodes + (
                    _perform(OperationKind.SHUFFLE_ZONE, target="self_deck"),
                )
        return ExactParse(
            "look_deck_attach",
            _sequence(
                PerformNode(
                    Operation(
                        kind=OperationKind.LOOK_AT_CARDS,
                        source="self_deck_top",
                        amount=_int(int(match.group("count"))),
                    ),
                    bind=binding,
                ),
                _perform(
                    OperationKind.ATTACH_CARD,
                    source="self_deck_top",
                    target=target,
                    parameters=(("filter", _card_filter(match.group("what"))),),
                ),
                *remainder_nodes,
            ),
        )
    match = re.fullmatch(
        r"Look at the top (?P<count>\d+) cards of your deck\. You may put any "
        r"number of (?P<what>.+?) you find there onto your Bench\. Shuffle the "
        r"other cards back into your deck\.",
        text,
        re.I,
    )
    if match:
        return ExactParse(
            "look_deck_bench_pokemon",
            _sequence(
                PerformNode(
                    Operation(
                        kind=OperationKind.LOOK_AT_CARDS,
                        source="self_deck_top",
                        amount=_int(int(match.group("count"))),
                    ),
                    bind=binding,
                ),
                OptionalNode(
                    Chooser.SELF,
                    _perform(
                        OperationKind.MOVE_CARDS,
                        source="self_deck_top",
                        destination="self_bench",
                        amount=ValueExpr("all_matching", ValueType.INT, ()),
                        parameters=(("filter", _card_filter(match.group("what"))),),
                    ),
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_deck_top",
                    destination="self_deck",
                    target=looked_ref,
                    parameters=(("remainder", _bool(True)),),
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target="self_deck"),
            ),
        )
    match = re.fullmatch(
        r"Look at the top (?P<count>\d+) cards of your deck and put "
        r"(?P<take>\d+) of them into your hand\. Discard the other cards\.",
        text,
        re.I,
    )
    if match:
        return ExactParse(
            "look_deck_take_discard_rest",
            _sequence(
                PerformNode(
                    Operation(
                        kind=OperationKind.LOOK_AT_CARDS,
                        source="self_deck_top",
                        amount=_int(int(match.group("count"))),
                    ),
                    bind=binding,
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_deck_top",
                    destination="self_hand",
                    amount=_int(int(match.group("take"))),
                    parameters=(("chooser", _str("self")),),
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_deck_top",
                    destination="self_discard",
                    target=looked_ref,
                    parameters=(("remainder", _bool(True)),),
                ),
            ),
        )
    if re.fullmatch(
        r"(?:Then, )?[Ss]huffle those (?:Energy )?cards into your deck\.", text
    ):
        return ExactParse(
            "shuffle_referenced_cards_into_deck",
            _sequence(
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_discard",
                    destination="self_deck",
                    target="previously_referenced_cards",
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target="self_deck"),
            ),
        )
    match = re.fullmatch(
        r"Look at the top (?P<count>\d+) cards of your deck\.", text, re.I
    )
    if match:
        return ExactParse(
            "look_deck_top",
            PerformNode(
                Operation(
                    kind=OperationKind.LOOK_AT_CARDS,
                    source="self_deck_top",
                    amount=_int(int(match.group("count"))),
                ),
                bind=binding,
            ),
        )
    if re.fullmatch(
        r"You may look at the top card of your deck\.", text, re.I
    ):
        single = Binding("looked_at_card", ValueType.CARD)
        return ExactParse(
            "optional_look_deck_top_card",
            OptionalNode(
                Chooser.SELF,
                PerformNode(
                    Operation(
                        kind=OperationKind.LOOK_AT_CARDS,
                        source="self_deck_top",
                        amount=_int(1),
                    ),
                    bind=single,
                ),
            ),
        )
    if re.fullmatch(r"(?:Then, )?[Yy]ou may discard that card\.", text):
        return ExactParse(
            "optional_discard_looked_card",
            OptionalNode(
                Chooser.SELF,
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_deck_top",
                    destination="self_discard",
                    target=VarRef("looked_at_card", ValueType.ANY),
                    amount=_int(1),
                ),
            ),
        )
    match = re.fullmatch(
        r"Reveal up to (?P<count>\d+) (?P<filter>.+?) you find there and put "
        r"them into your hand\.",
        text,
        re.I,
    )
    if match:
        revealed = Binding("revealed_cards", ValueType.ENTITY_SET, may_be_empty=True)
        return ExactParse(
            "reveal_looked_subset_to_hand",
            _sequence(
                PerformNode(
                    Operation(
                        kind=OperationKind.REVEAL_CARDS,
                        target=looked_ref,
                        amount=ValueExpr(
                            "chosen_count",
                            ValueType.INT,
                            (_int(0), _int(int(match.group("count")))),
                        ),
                        parameters=(("filter", _card_filter(match.group("filter"))),),
                    ),
                    bind=revealed,
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_deck_top",
                    destination="self_hand",
                    target=VarRef(revealed.name, revealed.value_type),
                ),
            ),
        )
    if re.fullmatch(
        r"Shuffle the other cards (?:back )?into your deck\.", text, re.I
    ):
        return ExactParse(
            "return_other_looked_cards",
            _sequence(
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="looked_at_cards_remainder",
                    destination="self_deck",
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target="self_deck"),
            ),
        )
    return None


def _parse_place_counters_scaled(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Put up to (?P<count>\d+) damage counters on this Pokemon\. This attack "
        r"does (?P<amount>\d+) damage for each damage counter you placed in this "
        r"way\.",
        text,
        re.I,
    )
    if match is None:
        return None
    binding = Binding("placed_counters", ValueType.INT)
    return ExactParse(
        "place_counters_then_scaled_damage",
        _sequence(
            OptionalNode(
                Chooser.SELF,
                _perform(
                    OperationKind.PLACE_DAMAGE_COUNTERS,
                    target="source_pokemon",
                    amount=ValueExpr(
                        "chosen_count_up_to",
                        ValueType.INT,
                        (_int(int(match.group("count"))),),
                    ),
                    bind=binding,
                ),
            ),
            _perform(
                OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                target="opponent_active",
                amount=ValueExpr(
                    "multiply",
                    ValueType.INT,
                    (
                        _int(int(match.group("amount"))),
                        VarRef(binding.name, binding.value_type),
                    ),
                ),
            ),
        ),
    )


def _parse_evolve_grant(text: str) -> ExactParse | None:
    value = text
    condition: Predicate | None = None
    prefix = re.fullmatch(
        r"As long as this Pokemon is in the Active Spot, (?P<body>.+)", value, re.I
    )
    if prefix:
        condition = Predicate("in_zone", ("source_pokemon", _str("self_active")))
        value = prefix.group("body")
        value = value[0].upper() + value[1:]
    if not re.fullmatch(
        r"(?:It|This Pokemon) can evolve during your first turn or the turn you "
        r"play it\.",
        value,
        re.I,
    ):
        return None
    rule = InstallRuleNode(
        RuleSpec(
            RuleKind.GRANT_CAPABILITY,
            subject="source_pokemon",
            property_name="evolve_without_wait",
            value=_bool(True),
        ),
        Lifetime(
            TemporalWindow.WHILE_CONDITION_HOLDS
            if condition is not None
            else TemporalWindow.WHILE_SOURCE_IN_PLAY,
            LifetimeAnchor.SOURCE,
            condition,
        ),
    )
    return ExactParse("evolve_without_wait_grant", rule)


def _parse_attack_cost_rules(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"this attack can be used for (?P<cost>(?:\{[A-Z]\})+)\.", text, re.I
    )
    if match:
        return ExactParse(
            "attack_cost_override",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.CONTEXTUAL_OVERRIDE,
                    subject="current_attack",
                    property_name="attack_cost_override",
                    value=_str(_slug(match.group("cost"))),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    match = re.fullmatch(
        r"this Pokemon can use the (?P<name>.+?) attack for (?P<cost>(?:\{[A-Z]\})+)\.",
        text,
        re.I,
    )
    if match:
        return ExactParse(
            "attack_cost_override",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.GRANT_CAPABILITY,
                    subject="source_pokemon",
                    property_name="usable_attacks",
                    value=_str(_slug(match.group("name"))),
                    parameters=(("cost_override", _str(_slug(match.group("cost")))),),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    match = re.fullmatch(
        r"ignore all (?P<sym>\{[A-Z]\} )?Energy in (?:this attack's cost|the "
        r"costs? of attacks used by this Pokemon)\.",
        text,
        re.I,
    )
    if match:
        return ExactParse(
            "attack_cost_reduction_override",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.CONTEXTUAL_OVERRIDE,
                    subject="source_pokemon",
                    property_name="attack_cost_ignores",
                    value=_str(_slug(match.group("sym") or "all_energy")),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    return None


def _parse_base_damage_override(text: str) -> ExactParse | None:
    value = text
    window = TemporalWindow.IMMEDIATE
    prefix = re.fullmatch(r"During your next turn, (?P<body>.+)", value, re.I)
    if prefix:
        window = TemporalWindow.YOUR_NEXT_TURN
        value = prefix.group("body")
    match = re.fullmatch(
        r"(?:this attack's|this Pokemon's (?P<name>.+?) attack's) base damage is "
        r"(?P<amount>\d+)\.",
        value,
        re.I,
    )
    if match is None:
        return None
    parameters: tuple[tuple[str, Any], ...] = ()
    if match.group("name"):
        parameters = (("attack_name", _str(_slug(match.group("name")))),)
    return ExactParse(
        "base_damage_override",
        InstallRuleNode(
            RuleSpec(
                RuleKind.CONTEXTUAL_OVERRIDE,
                subject="current_attack_damage"
                if window == TemporalWindow.IMMEDIATE
                else "source_pokemon",
                property_name="base_damage",
                value=_int(int(match.group("amount"))),
                parameters=parameters,
            ),
            Lifetime(window, LifetimeAnchor.GAME_STATE),
        ),
    )


def _parse_misc_new_rules(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"The Weakness of each of your opponent's (?P<desc>.*?)Pokemon in play is "
        r"now (?P<sym>\{[A-Z]\})\.(?: \(Apply Weakness as ×2\.\))?",
        text,
        re.I,
    )
    if match:
        traits, constraints = _pokemon_descriptor_traits(match.group("desc").strip())
        energy_type = ENERGY_TYPES.get(
            match.group("sym").strip("{}").upper(), match.group("sym").strip("{}")
        )
        return ExactParse(
            "weakness_override",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.MODIFY_PROPERTY,
                    subject=_entity(
                        EntityKind.POKEMON,
                        owner="opponent",
                        zones=("in_play",),
                        traits=tuple(traits),
                        constraints=tuple(constraints),
                    ),
                    property_name="weakness",
                    value=_str(energy_type),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    match = re.fullmatch(
        r"This Pokemon can't use (?P<name>.+?) again until it leaves the Active "
        r"Spot\.",
        text,
        re.I,
    )
    if match:
        return ExactParse(
            "attack_lockout_until_leaving_active",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.RESTRICT_ACTION,
                    subject="source_pokemon",
                    parameters=(("attack_name", _str(_slug(match.group("name")))),),
                ),
                Lifetime(
                    TemporalWindow.WHILE_CONDITION_HOLDS,
                    LifetimeAnchor.SOURCE,
                    Predicate("in_zone", ("source_pokemon", _str("self_active"))),
                ),
            ),
        )
    match = re.fullmatch(
        r"(?:Discard random cards from your opponent's hand|Your opponent "
        r"discards cards from their hand) until they have (?P<count>\d+) cards "
        r"in their hand\.",
        text,
        re.I,
    )
    if match:
        random_discard = text.lower().startswith("discard random")
        return ExactParse(
            "discard_opponent_hand_to_size",
            _perform(
                OperationKind.MOVE_CARDS,
                source="opponent_hand",
                destination="opponent_discard",
                amount=ValueExpr(
                    "cards_over_hand_size",
                    ValueType.INT,
                    (_str("opponent"), _int(int(match.group("count")))),
                ),
                parameters=(
                    ("selection", _str("random" if random_discard else "choose")),
                    ("chooser", _str("opponent")),
                ),
            ),
        )
    if re.fullmatch(
        r"Your opponent shuffles their hand and puts it on the bottom of their "
        r"deck\.",
        text,
        re.I,
    ):
        return ExactParse(
            "opponent_hand_to_deck_bottom",
            _perform(
                OperationKind.MOVE_CARDS,
                source="opponent_hand",
                destination="opponent_deck_bottom",
                amount=ValueExpr("all_cards_in_zone", ValueType.INT, ("opponent_hand",)),
                parameters=(("order", _str("shuffled")),),
            ),
        )
    if re.fullmatch(r"Shuffle your hand into your deck\.", text, re.I):
        return ExactParse(
            "shuffle_hand_into_deck",
            _sequence(
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_hand",
                    destination="self_deck",
                    amount=ValueExpr("all_cards_in_zone", ValueType.INT, ("self_hand",)),
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target="self_deck"),
            ),
        )
    if re.fullmatch(
        r"Each player shuffles their hand (?P<dest>into their deck|and puts it "
        r"on the bottom of their deck)\.",
        text,
        re.I,
    ):
        bottom = "bottom" in text.lower()
        def refresh(owner: str) -> Any:
            move = _perform(
                OperationKind.MOVE_CARDS,
                source=f"{owner}_hand",
                destination=f"{owner}_deck_bottom" if bottom else f"{owner}_deck",
                amount=ValueExpr(
                    "all_cards_in_zone", ValueType.INT, (f"{owner}_hand",)
                ),
                parameters=(("order", _str("shuffled")),) if bottom else (),
            )
            if bottom:
                return move
            return _sequence(
                move, _perform(OperationKind.SHUFFLE_ZONE, target=f"{owner}_deck")
            )
        return ExactParse(
            "both_players_shuffle_hand_into_deck",
            SimultaneousNode((refresh("self"), refresh("opponent"))),
        )
    match = re.fullmatch(
        r"Each player shuffles their hand into their deck and draws "
        r"(?P<count>\d+) cards\.",
        text,
        re.I,
    )
    if match:
        count = int(match.group("count"))
        def player_nodes(owner: str) -> Any:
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
                _perform(
                    OperationKind.DRAW_CARDS,
                    target=f"{owner}_player",
                    amount=_int(count),
                ),
            )
        return ExactParse(
            "both_players_shuffle_hand_draw",
            SimultaneousNode((player_nodes("self"), player_nodes("opponent"))),
        )
    match = re.fullmatch(
        r"Your opponent chooses (?P<count>\d+) cards from their hand and "
        r"shuffles those cards into their deck\.",
        text,
        re.I,
    )
    if match:
        return ExactParse(
            "opponent_shuffles_chosen_cards_into_deck",
            _sequence(
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="opponent_hand",
                    destination="opponent_deck",
                    amount=_int(int(match.group("count"))),
                    parameters=(("chooser", _str("opponent")),),
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target="opponent_deck"),
            ),
        )
    match = re.fullmatch(
        r"Shuffle up to (?P<count>\d+) (?P<filter>.+?) from your discard pile "
        r"into your deck\.",
        text,
        re.I,
    )
    if match:
        amount, minimum, maximum = _amount_semantics(f"up to {match.group('count')}")
        return ExactParse(
            "recycle_discard_into_deck",
            _sequence(
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_discard",
                    destination="self_deck",
                    amount=amount,
                    parameters=(
                        ("filter", _card_filter(match.group("filter"))),
                        ("minimum", _int(minimum)),
                        (
                            "maximum",
                            _int(maximum) if maximum is not None else _str("unbounded"),
                        ),
                    ),
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target="self_deck"),
            ),
        )
    return None


def _parse_for_each_pokemon(text: str, source: SourceLocation) -> ExactParse | None:
    match = re.fullmatch(
        r"For each (?:of (?P<group>those Pokemon|your Benched Pokemon)|"
        r"(?P<chosen>Pokemon you chose)), (?P<effect>.+)",
        text,
        re.I,
    )
    if match is None:
        return None
    effect_text = match.group("effect")
    effect_text = effect_text[0].upper() + effect_text[1:]
    nested = parse_exact_clause(effect_text, source)
    if nested is None:
        return None
    group = (match.group("group") or "").lower()
    collection: Any = (
        VarRef("chosen_pokemon", ValueType.ENTITY_SET)
        if match.group("chosen") or group == "those pokemon"
        else _entity(EntityKind.POKEMON, owner="self", zones=("bench",))
    )
    iterated = Binding("iterated_pokemon", ValueType.POKEMON)
    body = replace_refs(
        nested.body,
        {"previously_referenced_pokemon": VarRef(iterated.name, iterated.value_type)},
    )
    return ExactParse(
        "for_each_pokemon_effect",
        ForEachNode(collection, iterated, body),
    )


def _parse_discard_with_attachments(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Discard (?P<target>your opponent's Active Pokemon|the Defending Pokemon) "
        r"and all attached cards\.",
        text,
        re.I,
    )
    if match is None:
        return None
    target = _target_phrase(match.group("target"))
    if target is None:
        return None
    return ExactParse(
        "discard_opponent_pokemon_with_attachments",
        _perform(
            OperationKind.MOVE_CARDS,
            source=target,
            destination="opponent_discard",
            target=target,
            amount=ValueExpr("target_and_all_attachments", ValueType.INT, ()),
        ),
    )


def _parse_heal_and_recover(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Heal (?P<amount>\d+) damage and remove (?:a|all) Special Conditions? "
        r"from (?P<target>.+?)\.",
        text,
        re.I,
    )
    if match is None:
        return None
    target = _target_phrase(match.group("target"))
    if target is None:
        return None
    return ExactParse(
        "heal_and_remove_special_condition",
        _sequence(
            _perform(
                OperationKind.HEAL,
                target=target,
                amount=_int(int(match.group("amount"))),
            ),
            _perform(
                OperationKind.REMOVE_STATUS,
                target=target,
                parameters=(
                    ("status", _str("all" if "all" in text.lower() else "chosen")),
                ),
            ),
        ),
    )


def _parse_counters_equal_to_damage(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"(?:Put|Place) damage counters on (?P<target>.+?) equal to the damage "
        r"done to this Pokemon\.",
        text,
        re.I,
    )
    if match is None:
        return None
    target = _target_phrase(match.group("target"))
    if target is None:
        return None
    return ExactParse(
        "place_counters_equal_to_damage_taken",
        _perform(
            OperationKind.PLACE_DAMAGE_COUNTERS,
            target=target,
            amount=ValueExpr(
                "damage_dealt_to", ValueType.INT, ("source_pokemon",)
            ),
        ),
    )


def _parse_named_attack_next_turn_bonus(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"During your next turn, this Pokemon's (?P<name>.+?) attack does "
        r"(?P<amount>\d+) more damage"
        r"(?: \(before applying Weakness and Resistance\))?\.",
        text,
        re.I,
    )
    if match is None:
        return None
    return ExactParse(
        "named_attack_next_turn_bonus",
        InstallRuleNode(
            RuleSpec(
                RuleKind.MODIFY_PROPERTY,
                subject="source_pokemon",
                property_name="outgoing_attack_damage",
                value=ValueExpr(
                    "modify",
                    ValueType.INT,
                    (_str("more"), _int(int(match.group("amount")))),
                ),
                parameters=(("attack_name", _str(_slug(match.group("name")))),),
            ),
            Lifetime(TemporalWindow.YOUR_NEXT_TURN, LifetimeAnchor.GAME_STATE),
        ),
    )


def _parse_self_card_ops(text: str) -> ExactParse | None:
    if re.fullmatch(
        r"Discard this card(?: from the Pokemon it is attached to)?\.",
        text,
        re.I,
    ):
        return ExactParse(
            "discard_source_card",
            _perform(
                OperationKind.MOVE_CARDS,
                source="self_in_play",
                destination="self_discard",
                target="source_card",
                amount=_int(1),
            ),
        )
    if re.fullmatch(r"Put this card into your deck\.", text, re.I):
        return ExactParse(
            "return_source_card_to_deck",
            _perform(
                OperationKind.MOVE_CARDS,
                source="self_in_play",
                destination="self_deck",
                target="source_card",
                amount=_int(1),
            ),
        )
    if re.fullmatch(r"Put this Pokemon onto your Bench\.", text, re.I):
        return ExactParse(
            "bench_source_from_hand",
            _perform(
                OperationKind.MOVE_CARDS,
                source="self_hand",
                destination="self_bench",
                target="source_card",
                amount=_int(1),
            ),
        )
    if re.fullmatch(r"Discard it at the end of your turn\.", text, re.I):
        return ExactParse(
            "discard_source_card_at_turn_end",
            InstallTriggerNode(
                EventPattern(EventKind.TURN_END, actor="self_player"),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_in_play",
                    destination="self_discard",
                    target="source_card",
                    amount=_int(1),
                ),
                Lifetime(TemporalWindow.CURRENT_TURN, LifetimeAnchor.GAME_STATE),
                occurrence="next_matching_event",
            ),
        )
    if re.fullmatch(
        r"This card can't be put into your hand(?: or deck)? from the discard "
        r"pile\.",
        text,
        re.I,
    ):
        return ExactParse(
            "no_recovery_from_discard",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.PREVENT_EVENT,
                    subject="source_card",
                    event_pattern=EventPattern(
                        EventKind.CARD_MOVED,
                        subject="source_card",
                        source="self_discard",
                        object="self_hand"
                        if " or deck" not in text.lower()
                        else "self_hand_or_deck",
                    ),
                ),
                Lifetime(TemporalWindow.REST_OF_GAME, LifetimeAnchor.GAME_STATE),
            ),
        )
    match = re.fullmatch(
        r"This card can only be attached to (?:a |an )?(?P<what>[^.]+?)\.", text, re.I
    )
    if match:
        traits, constraints = _pokemon_descriptor_traits(match.group("what"))
        return ExactParse(
            "attachment_target_restriction",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.RESTRICT_ACTION,
                    subject="source_card",
                    parameters=(
                        ("action", _str("attach")),
                        (
                            "allowed_target",
                            _entity(
                                EntityKind.POKEMON,
                                traits=tuple(traits),
                                constraints=tuple(constraints),
                            ),
                        ),
                    ),
                ),
                Lifetime(TemporalWindow.REST_OF_GAME, LifetimeAnchor.SOURCE),
            ),
        )
    match = re.fullmatch(
        r"This effect of your (?P<name>.+?) only works once per game\.", text, re.I
    )
    if match:
        return ExactParse(
            "once_per_game_limit",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.RESTRICT_ACTION,
                    subject="source_card",
                    parameters=(
                        ("effect_name", _str(_slug(match.group("name")))),
                        ("max_per_game", _int(1)),
                    ),
                ),
                Lifetime(TemporalWindow.REST_OF_GAME, LifetimeAnchor.GAME_STATE),
            ),
        )
    match = re.fullmatch(
        r"Put this Pokemon into play only with the effect of (?P<name>[^.]+?)\.",
        text,
        re.I,
    )
    if match:
        return ExactParse(
            "play_restriction_named_effect",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.RESTRICT_ACTION,
                    subject="source_card",
                    parameters=(
                        ("action", _str("put_into_play")),
                        ("required_effect", _str(_slug(match.group("name")))),
                    ),
                ),
                Lifetime(TemporalWindow.REST_OF_GAME, LifetimeAnchor.SOURCE),
            ),
        )
    return None


def _parse_hand_deck_ops(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Put (?P<count>an?|\d+) cards? from your hand on "
        r"(?P<where>top|the bottom) of your deck(?: in any order)?\.",
        text,
        re.I,
    )
    if match:
        amount, _, _ = _amount_semantics(match.group("count"))
        return ExactParse(
            "hand_cards_to_deck",
            _perform(
                OperationKind.MOVE_CARDS,
                source="self_hand",
                destination="self_deck_top"
                if match.group("where").lower() == "top"
                else "self_deck_bottom",
                amount=amount,
                parameters=(("chooser", _str("self")),),
            ),
        )
    if re.fullmatch(
        r"Switch a card from your hand with the top card of your deck\.", text, re.I
    ):
        return ExactParse(
            "swap_hand_card_with_deck_top",
            _sequence(
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_hand",
                    destination="self_deck_top",
                    amount=_int(1),
                    parameters=(("chooser", _str("self")),),
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_deck_top",
                    destination="self_hand",
                    amount=_int(1),
                    parameters=(("position", _str("previous_top_card")),),
                ),
            ),
        )
    match = re.fullmatch(
        r"Reveal up to (?P<count>\d+) (?P<filter>.+?) in your hand and put them "
        r"into your deck\.",
        text,
        re.I,
    )
    if match:
        amount, minimum, maximum = _amount_semantics(f"up to {match.group('count')}")
        binding = Binding("revealed_cards", ValueType.ENTITY_SET, may_be_empty=True)
        return ExactParse(
            "reveal_hand_cards_into_deck",
            _sequence(
                _perform(
                    OperationKind.REVEAL_CARDS,
                    target="self_hand",
                    amount=amount,
                    parameters=(("filter", _card_filter(match.group("filter"))),),
                    bind=binding,
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_hand",
                    destination="self_deck",
                    target=VarRef(binding.name, binding.value_type),
                ),
            ),
        )
    match = re.fullmatch(
        r"Have your opponent shuffle their hand into their deck and draw "
        r"(?P<count>\d+) cards\.",
        text,
        re.I,
    )
    if match:
        return ExactParse(
            "opponent_shuffle_hand_draw",
            _sequence(
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="opponent_hand",
                    destination="opponent_deck",
                    amount=ValueExpr(
                        "all_cards_in_zone", ValueType.INT, ("opponent_hand",)
                    ),
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target="opponent_deck"),
                _perform(
                    OperationKind.DRAW_CARDS,
                    target="opponent_player",
                    amount=_int(int(match.group("count"))),
                ),
            ),
        )
    match = re.fullmatch(
        r"Have each player draw (?P<count>a|\d+) cards?\.", text, re.I
    )
    if match:
        count = 1 if match.group("count").lower() == "a" else int(match.group("count"))
        return ExactParse(
            "both_players_draw",
            SimultaneousNode(
                (
                    _perform(
                        OperationKind.DRAW_CARDS, target="self_player", amount=_int(count)
                    ),
                    _perform(
                        OperationKind.DRAW_CARDS,
                        target="opponent_player",
                        amount=_int(count),
                    ),
                )
            ),
        )
    match = re.fullmatch(
        r"Discard the top (?:(?P<count>\d+) )?cards? of "
        r"(?P<owner>your|your opponent's) deck\.",
        text,
        re.I,
    )
    if match:
        owner = "self" if match.group("owner").lower() == "your" else "opponent"
        # Mirrors the reviewed `discard_top_deck` full template so both parse
        # paths produce identical IR.
        return ExactParse(
            "discard_top_deck",
            _perform(
                OperationKind.MOVE_CARDS,
                source=f"{owner}_deck_top",
                destination=f"{owner}_discard",
                amount=_int(int(match.group("count") or 1)),
                parameters=(("reason", _str("discard_top_deck")),),
            ),
        )
    if re.fullmatch(r"Discard the bottom card of your deck\.", text, re.I):
        return ExactParse(
            "discard_self_deck_bottom",
            _perform(
                OperationKind.MOVE_CARDS,
                source="self_deck_bottom",
                destination="self_discard",
                amount=_int(1),
            ),
        )
    match = re.fullmatch(
        r"Discard (?P<count>\d+) more cards in this way\.", text, re.I
    )
    if match:
        return ExactParse(
            "repeat_previous_discard",
            _perform(
                OperationKind.MOVE_CARDS,
                source="previous_discard_source",
                destination="previous_discard_destination",
                amount=_int(int(match.group("count"))),
                parameters=(("mode", _str("additional")),),
            ),
        )
    match = re.fullmatch(
        r"Put the other cards? on the bottom of your deck\.", text, re.I
    )
    if match:
        return ExactParse(
            "other_looked_cards_to_deck_bottom",
            _perform(
                OperationKind.MOVE_CARDS,
                source="looked_at_cards_remainder",
                destination="self_deck_bottom",
            ),
        )
    return None


def _parse_energy_shuffle_ops(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Shuffle (?P<count>all|\d+) Energy attached to this Pokemon into your "
        r"deck\.",
        text,
        re.I,
    )
    if match:
        amount, _, _ = _amount_semantics(match.group("count"))
        return ExactParse(
            "shuffle_attached_energy_into_deck",
            _sequence(
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="source_pokemon_attachments",
                    destination="self_deck",
                    amount=amount,
                    parameters=(("filter", _card_filter("Energy card")),),
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target="self_deck"),
            ),
        )
    if re.fullmatch(r"Attach the other to 1 of your Pokemon\.", text, re.I):
        return ExactParse(
            "attach_remaining_revealed_card",
            _perform(
                OperationKind.ATTACH_CARD,
                source="previously_revealed_cards",
                target=TargetSpec(
                    Chooser.SELF,
                    1,
                    1,
                    _entity(EntityKind.POKEMON, owner="self", zones=("in_play",)),
                ),
                amount=_int(1),
                parameters=(("selection", _str("remaining")),),
            ),
        )
    return None


def _parse_random_choice_ops(text: str) -> ExactParse | None:
    if re.fullmatch(r"Choose a random card from your opponent's hand\.", text, re.I):
        return ExactParse(
            "choose_random_opponent_hand_card",
            SampleRandomNode(
                "uniform_card_from_zone",
                Binding("random_hand_card", ValueType.CARD),
                (("zone", _str("opponent_hand")),),
            ),
        )
    match = re.fullmatch(
        r"Your opponent reveals (?:that card|those cards) and shuffles "
        r"(?:it|them) into their deck\.",
        text,
        re.I,
    )
    if match:
        chosen = VarRef("random_hand_card", ValueType.ANY)
        return ExactParse(
            "reveal_and_shuffle_chosen_into_deck",
            _sequence(
                _perform(OperationKind.REVEAL_CARDS, target=chosen),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="opponent_hand",
                    destination="opponent_deck",
                    target=chosen,
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target="opponent_deck"),
            ),
        )
    match = re.fullmatch(
        r"Choose (?P<options>a Special Condition|"
        r"(?:Burned|Confused|Poisoned|Asleep|Paralyzed)"
        r"(?:, (?:Burned|Confused|Poisoned|Asleep|Paralyzed))*"
        r"(?:,? or (?:Burned|Confused|Poisoned|Asleep|Paralyzed))?)\.",
        text,
        re.I,
    )
    if match:
        options_raw = match.group("options")
        if options_raw.lower() == "a special condition":
            statuses = list(_STATUS_NAMES)
        else:
            statuses = [
                status.lower()
                for status in re.split(r",\s*(?:or\s+)?|\s+or\s+", options_raw)
                if status.strip()
            ]
        return ExactParse(
            "choose_special_condition",
            ChooseNode(
                Binding("chosen_special_condition", ValueType.EFFECT),
                TargetSpec(
                    Chooser.SELF,
                    1,
                    1,
                    _entity(
                        EntityKind.EFFECT,
                        traits=tuple(
                            f"special_condition:{status}" for status in statuses
                        ),
                    ),
                ),
            ),
        )
    if re.fullmatch(
        r"Your opponent's Active Pokemon is now affected by that Special "
        r"Condition\.",
        text,
        re.I,
    ):
        return ExactParse(
            "apply_chosen_special_condition",
            _perform(
                OperationKind.APPLY_STATUS,
                target="opponent_active",
                parameters=(
                    ("status", VarRef("chosen_special_condition", ValueType.EFFECT)),
                ),
            ),
        )
    return None


def _parse_attack_meta_ops(text: str) -> ExactParse | None:
    if re.fullmatch(r"This attack can't be used\.", text, re.I):
        return ExactParse(
            "attack_forbidden",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.PREVENT_EVENT,
                    subject="current_attack",
                    event_pattern=EventPattern(EventKind.ATTACK_RESOLUTION),
                ),
                Lifetime(TemporalWindow.IMMEDIATE, LifetimeAnchor.GAME_STATE),
            ),
        )
    if re.fullmatch(r"This attack does that much more damage\.", text, re.I):
        return ExactParse(
            "damage_bonus_equal_to_damage_taken",
            _perform(
                OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                target="opponent_active",
                amount=ValueExpr(
                    "modify_printed_attack_damage",
                    ValueType.INT,
                    (
                        _str("more"),
                        ValueExpr(
                            "damage_taken_last_turn",
                            ValueType.INT,
                            ("source_pokemon",),
                        ),
                    ),
                ),
            ),
        )
    if re.fullmatch(r"You win this game\.", text, re.I):
        return ExactParse(
            "win_game",
            _perform(OperationKind.WIN_GAME, target="self_player"),
        )
    match = re.fullmatch(
        r"(?:its|the Defending Pokemon's) Retreat Cost is "
        r"(?P<cost>(?:\{[A-Z]\})+) more\.",
        text,
        re.I,
    )
    if match:
        units = len(re.findall(r"\{[A-Z]\}", match.group("cost")))
        return ExactParse(
            "retreat_cost_increase",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.MODIFY_PROPERTY,
                    subject="defending_pokemon",
                    property_name="retreat_cost",
                    value=ValueExpr(
                        "add_colorless_units", ValueType.INT, (_int(units),)
                    ),
                ),
                Lifetime(TemporalWindow.OPPONENT_NEXT_TURN, LifetimeAnchor.GAME_STATE),
            ),
        )
    if re.fullmatch(
        r"Heal from this Pokemon the same amount of damage you did to your "
        r"opponent's Active Pokemon\.",
        text,
        re.I,
    ):
        return ExactParse(
            "heal_equal_to_damage_dealt",
            _perform(
                OperationKind.HEAL,
                target="source_pokemon",
                amount=ValueExpr(
                    "damage_dealt_by_attack", ValueType.INT, ("opponent_active",)
                ),
            ),
        )
    match = re.fullmatch(
        r"This Pokemon can't attack unless (?P<cond>.+?)\.", text, re.I
    )
    if match:
        predicate = _parse_condition(match.group("cond"))
        if predicate is None:
            return None
        return ExactParse(
            "conditional_attack_restriction",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.RESTRICT_ACTION,
                    subject="source_pokemon",
                    parameters=(
                        ("action", _str("attack")),
                        ("unless", predicate),
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    return None


def _parse_post_reveal_ops(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Discard (?P<count>all|up to \d+|\d+|a|an) (?P<filter>.+?) you find "
        r"there\.",
        text,
        re.I,
    )
    if match:
        amount, minimum, maximum = _amount_semantics(match.group("count"))
        return ExactParse(
            "discard_matching_from_revealed_hand",
            _perform(
                OperationKind.MOVE_CARDS,
                source="opponent_hand",
                destination="opponent_discard",
                amount=amount,
                parameters=(
                    ("chooser", _str("self")),
                    ("filter", _combination_filter(match.group("filter"))),
                    ("minimum", _int(minimum)),
                    (
                        "maximum",
                        _int(maximum) if maximum is not None else _str("unbounded"),
                    ),
                ),
            ),
        )
    match = re.fullmatch(
        r"This attack does (?P<amount>\d+) damage for each (?P<filter>.+?) you "
        r"find there\.",
        text,
        re.I,
    )
    if match:
        return ExactParse(
            "scaled_damage_from_revealed_hand",
            _perform(
                OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                target="opponent_active",
                amount=ValueExpr(
                    "multiply",
                    ValueType.INT,
                    (
                        _int(int(match.group("amount"))),
                        ValueExpr(
                            "card_count",
                            ValueType.INT,
                            (
                                _str("opponent"),
                                _str("hand"),
                                _card_filter(match.group("filter")),
                            ),
                        ),
                    ),
                ),
            ),
        )
    match = re.fullmatch(
        r"Have your opponent reveal their hand and you put any number of "
        r"(?P<filter>.+?) you find there onto their Bench\.",
        text,
        re.I,
    )
    if match:
        return ExactParse(
            "reveal_hand_and_bench_matching",
            _sequence(
                _perform(OperationKind.REVEAL_CARDS, target="opponent_hand"),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="opponent_hand",
                    destination="opponent_bench",
                    amount=ValueExpr("all_matching", ValueType.INT, ()),
                    parameters=(
                        ("chooser", _str("self")),
                        ("filter", _card_filter(match.group("filter"))),
                        ("minimum", _int(0)),
                    ),
                ),
            ),
        )
    return None


def _parse_decl_notes(text: str) -> ExactParse | None:
    if re.fullmatch(
        r"Effects of those attacks still happen\.|Damage is not an effect\.",
        text,
        re.I,
    ):
        return ExactParse(
            "outcome_scope_clarification",
            NoOpNode("clarifies the outcome category excluded from prevention"),
        )
    if re.fullmatch(
        r"You can't use this card (?:during your first turn|during your first "
        r"turn or .+?)\.",
        text,
        re.I,
    ):
        return ExactParse(
            "activation_prerequisite_declaration",
            NoOpNode("prerequisite and activation cost are represented by ActivationSpec"),
        )
    if re.fullmatch(r"You can use this card on [^.]+\.", text, re.I):
        return ExactParse(
            "activation_target_declaration",
            NoOpNode("legal targets are represented by ActivationSpec"),
        )
    if re.fullmatch(r"You may also use this Ability if [^.]+\.", text, re.I):
        return ExactParse(
            "additional_activation_window_declaration",
            NoOpNode("additional trigger window is represented by ActivationSpec"),
        )
    if re.fullmatch(
        r"Any attached cards, damage counters, Special Conditions, turns in "
        r"play, and any other effects remain on the new Pokemon\.",
        text,
        re.I,
    ):
        return ExactParse(
            "switch_state_carryover",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.CONTEXTUAL_OVERRIDE,
                    subject="pending_switch",
                    property_name="carry_over_state",
                    value=_bool(True),
                ),
                Lifetime(TemporalWindow.IMMEDIATE, LifetimeAnchor.GAME_STATE),
            ),
        )
    return None


def _parse_global_rules_extra(text: str) -> ExactParse | None:
    if re.fullmatch(
        r"Pokemon Tools attached to each Pokemon \(both yours and your "
        r"opponent's\) have no effect\.",
        text,
        re.I,
    ):
        return ExactParse(
            "disable_pokemon_tools",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.REMOVE_CAPABILITY,
                    subject=_entity(EntityKind.ATTACHMENT, owner="both"),
                    parameters=(
                        ("capability", _str("tool_effect")),
                        ("filter", _str("category:pokemon_tool")),
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    if re.fullmatch(
        r"Your opponent's Pokemon in play and all attached cards can't be put "
        r"into your opponent's hand\.",
        text,
        re.I,
    ):
        return ExactParse(
            "prevent_opponent_recall_to_hand",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.PREVENT_EVENT,
                    subject=_entity(EntityKind.POKEMON, owner="opponent", zones=("in_play",)),
                    event_pattern=EventPattern(
                        EventKind.CARD_MOVED, object="opponent_hand"
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    match = re.fullmatch(
        r"Each Basic (?P<sym>\{[A-Z]\}) Energy attached to (?:all of )?your "
        r"Pokemon provides (?P<units>(?:\{[A-Z]\})+) Energy\.",
        text,
        re.I,
    )
    if match:
        units = re.findall(r"\{([A-Z])\}", match.group("units"), re.I)
        energy_type = ENERGY_TYPES.get(
            match.group("sym").strip("{}").upper(), match.group("sym").strip("{}")
        )
        return ExactParse(
            "attached_energy_provision_boost",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.MODIFY_PROPERTY,
                    subject=_entity(
                        EntityKind.ATTACHMENT,
                        owner="self",
                        traits=(f"energy_type:{energy_type}", "energy_class:basic"),
                    ),
                    property_name="energy_provided",
                    value=ValueExpr(
                        "energy_units",
                        ValueType.STRUCTURED_RESULT,
                        (_str(energy_type), _int(len(units))),
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )
    if re.fullmatch(
        r"Look at 1 of your opponent's face-down Prize cards\.", text, re.I
    ):
        return ExactParse(
            "look_at_opponent_prize",
            _perform(
                OperationKind.LOOK_AT_CARDS,
                source="opponent_prizes",
                amount=_int(1),
            ),
        )
    return None


def _event_scope_hints(event_phrase: str) -> tuple[Any, Any]:
    """Extract endpoint scopes printed inside a trigger's event phrase."""

    lower = event_phrase.lower().replace("pokémon", "pokemon").replace("’", "'")
    event_source: Any = None
    if "from your hand" in lower:
        event_source = "self_hand"
    elif "from their hand" in lower:
        event_source = "opponent_hand"
    elif "from your bench" in lower:
        event_source = "self_bench"
    elif "from the active spot" in lower:
        event_source = "self_active"
    event_object: Any = None
    tail = re.search(r"\bto (?P<obj>[^,]+)$", lower)
    zone_names = {
        "your bench": "self_bench",
        "the bench": "self_bench",
        "the active spot": "self_active",
        "their bench": "opponent_bench",
    }
    if tail and tail.group("obj").strip() in zone_names:
        event_object = zone_names[tail.group("obj").strip()]
    elif tail:
        event_object = _target_phrase(tail.group("obj"))
    elif "to the active spot" in lower:
        event_object = "self_active"
    return event_source, event_object


def _parse_whenever_trigger(text: str, source: SourceLocation) -> ExactParse | None:
    value = text
    window = TemporalWindow.WHILE_SOURCE_IN_PLAY
    anchor = LifetimeAnchor.SOURCE
    condition: Predicate | None = None
    prefix = re.fullmatch(
        r"During your opponent's next turn, (?P<body>[Ww]henever .+)", value
    )
    if prefix:
        window = TemporalWindow.OPPONENT_NEXT_TURN
        anchor = LifetimeAnchor.GAME_STATE
        value = prefix.group("body")
    else:
        active = re.fullmatch(
            r"As long as this Pokemon is in the Active Spot, "
            r"(?P<body>[Ww]henever .+)",
            value,
        )
        if active:
            condition = Predicate("in_zone", ("source_pokemon", _str("self_active")))
            window = TemporalWindow.WHILE_CONDITION_HOLDS
            value = active.group("body")
    match = re.fullmatch(
        r"[Ww]henever (?P<event>.+?), (?P<effect>.+)", value
    )
    if match is None:
        return None
    effect_text = match.group("effect")
    effect_text = effect_text[0].upper() + effect_text[1:]
    nested = parse_exact_clause(effect_text, source)
    if nested is None:
        return None
    event_source, event_object = _event_scope_hints(match.group("event"))
    return ExactParse(
        "whenever_event_trigger",
        InstallTriggerNode(
            EventPattern(
                EventKind.CUSTOM,
                cause=_slug(match.group("event")),
                source=event_source,
                object=event_object,
            ),
            nested.body,
            Lifetime(window, anchor, condition),
        ),
    )


def _parse_when_once_trigger(text: str, source: SourceLocation) -> ExactParse | None:
    match = re.fullmatch(
        r"Once during your turn, when (?P<event>.+?), "
        r"(?:if (?P<cond>.+?), )?you may (?P<effect>.+)",
        text,
        re.I,
    )
    if match is None:
        return None
    predicate: Predicate | None = None
    if match.group("cond"):
        predicate = _parse_condition(match.group("cond"))
        if predicate is None:
            return None
    effect_text = match.group("effect")
    if re.match(r"use this Ability\.", effect_text, re.I):
        # Declaration form: the activation window lives in ActivationSpec and
        # the body sentences parse individually — leave to sentence splitting.
        return None
    effect_text = effect_text[0].upper() + effect_text[1:]
    nested = parse_exact_clause(effect_text, source)
    if nested is None:
        return None
    body: Any = OptionalNode(Chooser.SELF, nested.body)
    if predicate is not None:
        body = ConditionalNode(predicate, body)
    event_source, event_object = _event_scope_hints(match.group("event"))
    return ExactParse(
        "once_per_turn_event_trigger",
        InstallTriggerNode(
            EventPattern(
                EventKind.CUSTOM,
                cause=_slug(match.group("event")),
                source=event_source,
                object=event_object,
            ),
            body,
            Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            occurrence="once_per_turn",
        ),
    )


_EACH_PLAYER_REWRITES = (
    ("that player shuffles their deck", "shuffle your deck"),
    ("that player ", "you "),
    ("their ", "your "),
    ("they have", "you have"),
    (" them", " them"),
)


def _parse_each_player_turn(text: str, source: SourceLocation) -> ExactParse | None:
    match = re.fullmatch(
        r"Once during each player's turn, (?:if (?P<cond>.+?), )?"
        r"(?:that player|they) may (?P<body>.+)",
        text,
        re.I,
    )
    if match is None:
        return None
    predicate: Predicate | None = None
    if match.group("cond"):
        cond_text = match.group("cond")
        for old, new in _EACH_PLAYER_REWRITES:
            cond_text = cond_text.replace(old, new)
        cond_text = cond_text.replace("they played", "you played")
        predicate = _parse_condition(cond_text)
        if predicate is None:
            return None
    body_text = match.group("body")
    for old, new in _EACH_PLAYER_REWRITES:
        body_text = body_text.replace(old, new)
    children: list[Any] = []
    for sentence in re.split(r"(?<=\.)\s+", body_text):
        sentence = sentence.strip()
        if not sentence:
            continue
        if re.fullmatch(
            r"If a player searches your deck in this way, your turn ends\.|"
            r"If a player searches their deck in this way, their turn ends\.",
            sentence,
            re.I,
        ):
            children.append(
                ConditionalNode(
                    Predicate("previous_effect_marker", (_str("searched_deck"),)),
                    _perform(OperationKind.END_TURN, target="self_player"),
                )
            )
            continue
        sentence = sentence[0].upper() + sentence[1:]
        nested = parse_exact_clause(sentence, source)
        if nested is None:
            return None
        children.append(nested.body)
    if not children:
        return None
    body: Any = children[0] if len(children) == 1 else SequenceNode(tuple(children))
    body = OptionalNode(Chooser.SELF, body)
    if predicate is not None:
        body = ConditionalNode(predicate, body)
    return ExactParse(
        "each_player_turn_action",
        _sequence(
            InstallRuleNode(
                RuleSpec(
                    RuleKind.GRANT_CAPABILITY,
                    subject="each_player",
                    property_name="turn_action",
                    value=_str("stadium_action"),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
            InstallTriggerNode(
                EventPattern(EventKind.CUSTOM, actor="each_player", cause="turn_window"),
                body,
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
                occurrence="once_per_player_turn",
            ),
        ),
    )


def _parse_choice_bullets(text: str, source: SourceLocation) -> ExactParse | None:
    match = re.fullmatch(
        r"Choose (?P<count>\d+):\s*(?P<options>(?:•[^•]+)+|[^•]+;\s*or [^•]+)",
        text.strip(),
        re.I,
    )
    if match is None:
        return None
    raw_options = match.group("options")
    if "•" in raw_options:
        pieces = raw_options.split("•")
    else:
        pieces = re.split(r";\s*(?:or )?", raw_options)
    options: list[ChoiceOption] = []
    for index, option_text in enumerate(pieces):
        option_text = option_text.strip()
        if not option_text:
            continue
        option_text = option_text[0].upper() + option_text[1:]
        if not option_text.endswith("."):
            option_text += "."
        nested = parse_exact_clause(option_text, source)
        if nested is None:
            return None
        options.append(ChoiceOption(f"option_{index}", nested.body))
    if not options:
        return None
    count = int(match.group("count"))
    return ExactParse(
        "choice_menu",
        ChoiceNode(Chooser.SELF, count, count, tuple(options)),
    )


def _parse_attach_each(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Attach (?P<filter>a [^.]+?|an [^.]+?) from your discard pile to each "
        r"of your (?P<desc>[^.]*?)Pokemon\.",
        text,
        re.I,
    )
    if match is None:
        return None
    traits, constraints = _pokemon_descriptor_traits(match.group("desc").strip())
    iterated = Binding("iterated_pokemon", ValueType.POKEMON)
    return ExactParse(
        "attach_to_each_matching_pokemon",
        ForEachNode(
            _entity(
                EntityKind.POKEMON,
                owner="self",
                zones=("in_play",),
                traits=tuple(traits),
                constraints=tuple(constraints),
            ),
            iterated,
            _perform(
                OperationKind.ATTACH_CARD,
                source="self_discard",
                target=VarRef(iterated.name, iterated.value_type),
                amount=_int(1),
                parameters=(("filter", _card_filter(match.group("filter"))),),
            ),
        ),
    )


def _parse_choose_and_attach_each(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Choose (?P<count>up to \d+|\d+) of your (?P<benched>Benched )?"
        r"(?P<desc>[^.]*?)Pokemon and attach (?P<filter>a .+?|an .+?) from your "
        r"discard pile to each of them\.",
        text,
        re.I,
    )
    if match is None:
        return None
    minimum, maximum = _count_expr(match.group("count"))
    traits, constraints = _pokemon_descriptor_traits(match.group("desc").strip())
    binding = Binding("chosen_pokemon", ValueType.ENTITY_SET, may_be_empty=minimum == 0)
    return ExactParse(
        "choose_pokemon_attach_each",
        _sequence(
            ChooseNode(
                binding,
                TargetSpec(
                    Chooser.SELF,
                    minimum,
                    maximum,
                    _entity(
                        EntityKind.POKEMON,
                        owner="self",
                        zones=("bench",) if match.group("benched") else ("in_play",),
                        traits=tuple(traits),
                        constraints=tuple(constraints),
                    ),
                ),
            ),
            _perform(
                OperationKind.ATTACH_CARD,
                source="self_discard",
                target=VarRef(binding.name, binding.value_type),
                amount=_int(1),
                parameters=(
                    ("filter", _card_filter(match.group("filter"))),
                    ("distribution", _str("per_target")),
                ),
            ),
        ),
    )


def _parse_choose_and_place_counters(text: str) -> ExactParse | None:
    damage_match = re.fullmatch(
        r"Choose (?:exactly )?(?P<count>\d+) of your opponent's "
        r"(?P<benched>Benched )?Pokemon\. This attack does "
        r"(?P<damage>\d+) damage to each of them\.",
        text,
        re.I,
    )
    if damage_match is not None:
        count = int(damage_match.group("count"))
        binding = Binding("chosen_pokemon", ValueType.ENTITY_SET)
        return ExactParse(
            "choose_pokemon_deal_damage_to_each",
            _sequence(
                ChooseNode(
                    binding,
                    TargetSpec(
                        Chooser.SELF,
                        count,
                        count,
                        _entity(
                            EntityKind.POKEMON,
                            owner="opponent",
                            zones=(
                                ("bench",)
                                if damage_match.group("benched")
                                else ("in_play",)
                            ),
                        ),
                    ),
                ),
                _perform(
                    OperationKind.DEAL_EFFECT_DAMAGE,
                    target=VarRef(binding.name, binding.value_type),
                    amount=_int(int(damage_match.group("damage"))),
                    parameters=(
                        ("distribution", _str("per_target")),
                        ("apply_weakness", _bool(False)),
                        ("apply_resistance", _bool(False)),
                    ),
                ),
            ),
        )
    match = re.fullmatch(
        r"Choose (?P<count>\d+) of your opponent's Pokemon and put "
        r"(?P<counters>\d+) damage counters on each of them\.",
        text,
        re.I,
    )
    if match is None:
        return None
    count = int(match.group("count"))
    binding = Binding("chosen_pokemon", ValueType.ENTITY_SET)
    return ExactParse(
        "choose_pokemon_place_counters",
        _sequence(
            ChooseNode(
                binding,
                TargetSpec(
                    Chooser.SELF,
                    count,
                    count,
                    _entity(EntityKind.POKEMON, owner="opponent", zones=("in_play",)),
                ),
            ),
            _perform(
                OperationKind.PLACE_DAMAGE_COUNTERS,
                target=VarRef(binding.name, binding.value_type),
                amount=_int(int(match.group("counters"))),
                parameters=(("distribution", _str("per_target")),),
            ),
        ),
    )


def _parse_devolve(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Devolve (?P<target>each of your opponent's evolved Pokemon|"
        r"1 of your opponent's evolved Pokemon|"
        r"1 of your evolved (?:\{[A-Z]\} )?Pokemon) by "
        r"(?:putting|shuffling) (?P<what>any number of Evolution cards|"
        r"the highest Stage Evolution card) on (?:it|them) into "
        r"(?P<dest>your hand|your opponent's hand|your opponent's deck)\."
        r"(?: \(That Pokemon can't evolve this turn\.\))?",
        text,
        re.I,
    )
    if match is None:
        return None
    target_raw = match.group("target").lower()
    target: Any
    if target_raw.startswith("each of your opponent's"):
        target = _entity(
            EntityKind.POKEMON,
            owner="opponent",
            zones=("in_play",),
            traits=("stage:evolution",),
        )
    else:
        owner = "opponent" if "opponent" in target_raw else "self"
        traits: list[str] = ["stage:evolution"]
        symbol = re.search(r"\{([a-z])\}", target_raw)
        if symbol:
            energy_type = ENERGY_TYPES.get(symbol.group(1).upper(), symbol.group(1))
            traits.append(f"pokemon_type:{energy_type}")
        chosen = Binding("devolved_pokemon", ValueType.POKEMON)
        target = VarRef(chosen.name, chosen.value_type)
    destinations = {
        "your hand": "self_hand",
        "your opponent's hand": "opponent_hand",
        "your opponent's deck": "opponent_deck",
    }
    destination = destinations[match.group("dest").lower()]
    scope = (
        "all_evolution_cards"
        if match.group("what").lower().startswith("any number")
        else "highest_stage_card"
    )
    node = _perform(
        OperationKind.DEVOLVE,
        target=target,
        destination=destination,
        parameters=(("cards_removed", _str(scope)),),
    )
    if isinstance(target, VarRef):
        node = _sequence(
            ChooseNode(
                chosen,
                TargetSpec(
                    Chooser.SELF,
                    1,
                    1,
                    _entity(
                        EntityKind.POKEMON,
                        owner=owner,
                        zones=("in_play",),
                        traits=tuple(traits),
                    ),
                ),
            ),
            node,
        )
    if destination == "opponent_deck":
        node = _sequence(
            node, _perform(OperationKind.SHUFFLE_ZONE, target="opponent_deck")
        )
    return ExactParse("devolve_pokemon", node)


def _parse_optional_cost_boost(text: str, source: SourceLocation) -> ExactParse | None:
    match = re.fullmatch(
        r"You may (?P<first>.+?) (?:and|to) "
        r"(?P<second>have this attack do (?P<amount>\d+) more damage|"
        r"make your opponent's Active Pokemon "
        r"(?P<status>Burned|Poisoned|Asleep|Confused|Paralyzed))\.",
        text,
        re.I,
    )
    if match is None:
        return None
    first_text = match.group("first")
    self_damage = re.fullmatch(
        r"have this Pokemon also do (?P<selfdmg>\d+) damage to itself",
        first_text,
        re.I,
    )
    if self_damage:
        first_text = (
            f"This Pokemon also does {self_damage.group('selfdmg')} damage to itself."
        )
    else:
        first_text = first_text[0].upper() + first_text[1:] + "."
    first = parse_exact_clause(first_text, source)
    if first is None:
        return None
    if match.group("amount"):
        second: Any = _perform(
            OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
            target="opponent_active",
            amount=ValueExpr(
                "modify_printed_attack_damage",
                ValueType.INT,
                (_str("more"), _int(int(match.group("amount")))),
            ),
        )
    else:
        second = _perform(
            OperationKind.APPLY_STATUS,
            target="opponent_active",
            parameters=(("status", _str(match.group("status").lower())),),
        )
    return ExactParse(
        "optional_cost_boost",
        OptionalNode(Chooser.SELF, _sequence(first.body, second)),
    )


def _parse_search_and_swap(text: str, source: SourceLocation) -> ExactParse | None:
    match = re.fullmatch(
        r"Search your deck for (?:a |an )?(?P<name>.+?) and switch it with this "
        r"Pokemon\.",
        text,
        re.I,
    )
    if match is None:
        return None
    binding = Binding("searched_replacement", ValueType.CARD)
    return ExactParse(
        "search_and_swap_with_source",
        _sequence(
            _perform(
                OperationKind.LOOK_AT_CARDS,
                source="self_deck",
                amount=_int(1),
                parameters=(("filter", _card_filter(match.group("name"))),),
                bind=binding,
            ),
            _perform(
                OperationKind.SWITCH,
                target=VarRef(binding.name, binding.value_type),
                source="source_pokemon",
                parameters=(("mode", _str("replace_in_place")), ("player", _str("self"))),
            ),
        ),
    )


def _parse_discard_hand_combined(text: str, source: SourceLocation) -> ExactParse | None:
    match = re.fullmatch(r"Discard your hand and (?P<effect>.+)", text, re.I)
    if match is None:
        return None
    nested_text = match.group("effect")
    nested_text = nested_text[0].upper() + nested_text[1:]
    nested = parse_exact_clause(nested_text, source)
    if nested is None:
        return None
    discard = _perform(
        OperationKind.MOVE_CARDS,
        source="self_hand",
        destination="self_discard",
        amount=ValueExpr("all_cards_in_zone", ValueType.INT, ("self_hand",)),
    )
    return ExactParse(
        "discard_hand_then_combined_effect", _sequence(discard, nested.body)
    )


def _parse_source_cleanup_ops(text: str) -> ExactParse | None:
    if re.fullmatch(
        r"Discard all cards from this Pokemon and put this Pokemon on top of "
        r"your deck\.",
        text,
        re.I,
    ):
        return ExactParse(
            "strip_source_and_stack_on_deck",
            _sequence(
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="source_pokemon_attachments",
                    destination="self_discard",
                    amount=ValueExpr("all_matching", ValueType.INT, ()),
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_in_play",
                    destination="self_deck_top",
                    target="source_pokemon",
                    amount=_int(1),
                ),
            ),
        )
    if re.fullmatch(
        r"This Pokemon is not Knocked Out, and its remaining HP becomes 10\.",
        text,
        re.I,
    ):
        return ExactParse(
            "survive_with_ten_hp",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.REPLACE_EVENT,
                    subject="source_pokemon",
                    event_pattern=EventPattern(
                        EventKind.KNOCK_OUT, subject="source_pokemon"
                    ),
                    parameters=(
                        ("prevent_knockout", _bool(True)),
                        ("set_remaining_hp", _int(10)),
                    ),
                ),
                Lifetime(TemporalWindow.IMMEDIATE, LifetimeAnchor.GAME_STATE),
            ),
        )
    if re.fullmatch(
        r"Shuffle the other cards and put them on the bottom of your deck\.",
        text,
        re.I,
    ):
        return ExactParse(
            "other_looked_cards_shuffled_to_bottom",
            _perform(
                OperationKind.MOVE_CARDS,
                source="looked_at_cards_remainder",
                destination="self_deck_bottom",
                parameters=(("order", _str("shuffled")),),
            ),
        )
    return None




def _parse_cost_gate_pairs(text: str, source: SourceLocation) -> ExactParse | None:
    """Two-sentence pay-off templates: a payment sentence gates a reward."""

    match = re.fullmatch(
        r"(?P<cost>Discard (?:a|an|\d+) [^.]*?from your hand)\. "
        r"If you do, (?P<effect>[^.]+\.)",
        text,
        re.I,
    )
    if match is None:
        match = re.fullmatch(
            r"(?P<cost>Put (?P<n>\d+) cards from your hand on the bottom of "
            r"your deck in any order)\. If you put \d+ cards on the bottom of "
            r"your deck in this way, (?P<effect>[^.]+\.)"
            r"(?:\s*\(If you can't [^)]*\))?",
            text,
            re.I,
        )
    if match is None:
        gated = re.fullmatch(
            r"(?P<cost>Discard (?P<n2>\d+) [^.]*?from your hand), and "
            r"(?P<effect>Knock Out [^.]+?)\. "
            r"If you can't discard \d+ cards in this way, this attack does "
            r"nothing\.",
            text,
            re.I,
        )
        if gated is None:
            return None
        cost_text = gated.group("cost") + "."
        effect_text = gated.group("effect") + "."
        cost = parse_exact_clause(cost_text, source)
        effect = parse_exact_clause(effect_text, source)
        if cost is None or effect is None:
            return None
        return ExactParse(
            "all_or_nothing_cost_gate",
            _sequence(
                CostGateNode(costs=(cost.body,), effect=effect.body),
                NoOpNode("attack does nothing when the printed cost cannot be paid"),
            ),
        )
    cost_text = match.group("cost") + "."
    effect_text = match.group("effect")
    effect_text = effect_text[0].upper() + effect_text[1:]
    cost = parse_exact_clause(cost_text, source)
    effect = parse_exact_clause(effect_text, source)
    if cost is None or effect is None:
        return None
    return ExactParse(
        "paid_effect_gate",
        CostGateNode(costs=(cost.body,), effect=effect.body),
    )




def _parse_explicit_reference_structures(text: str) -> ExactParse | None:
    """Resolve printed pronouns through bindings or repeated typed queries."""

    if re.fullmatch(
        r"Search your deck for a Basic Pokemon and put it onto your Bench\. "
        r"Then, shuffle your deck\. If you put any Pokemon onto your Bench "
        r"in this way, move an Energy from this Pokemon to the new Benched "
        r"Pokemon\.",
        text,
        re.I,
    ):
        searched = Binding(
            "searched_basic_pokemon",
            ValueType.ENTITY_SET,
            may_be_empty=True,
        )
        benched = Binding(
            "new_benched_pokemon",
            ValueType.POKEMON,
            may_be_empty=True,
        )
        searched_ref = VarRef(searched.name, searched.value_type)
        benched_ref = VarRef(benched.name, benched.value_type)
        return ExactParse(
            "search_bench_then_move_energy_to_bound_pokemon",
            _sequence(
                _perform(
                    OperationKind.LOOK_AT_CARDS,
                    source="self_deck",
                    amount=_int(1),
                    parameters=(("filter", _card_filter("Basic Pokemon")),),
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
                            ("filter", _card_filter("Energy")),
                            ("minimum", _int(1)),
                            ("maximum", _int(1)),
                        ),
                    ),
                ),
            ),
        )

    if re.fullmatch(
        r"Reveal up to 2 Pokemon in your hand and put them into your deck\. "
        r"If you do, search your deck for up to that many Pokemon, reveal "
        r"them, and put them into your hand\. Then, shuffle your deck\.",
        text,
        re.I,
    ):
        returned = Binding(
            "returned_pokemon_cards",
            ValueType.ENTITY_SET,
            may_be_empty=True,
        )
        searched = Binding(
            "replacement_pokemon_cards",
            ValueType.ENTITY_SET,
            may_be_empty=True,
        )
        returned_ref = VarRef(returned.name, returned.value_type)
        searched_ref = VarRef(searched.name, searched.value_type)
        returned_count = ValueExpr(
            "cardinality",
            ValueType.INT,
            (returned_ref,),
        )
        return ExactParse(
            "return_pokemon_then_search_same_bound_count",
            _sequence(
                _perform(
                    OperationKind.REVEAL_CARDS,
                    target="self_hand",
                    amount=ValueExpr(
                        "chosen_count_up_to",
                        ValueType.INT,
                        (_int(2),),
                    ),
                    parameters=(("filter", _card_filter("Pokemon")),),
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
                            parameters=(("filter", _card_filter("Pokemon")),),
                            bind=searched,
                        ),
                        _perform(
                            OperationKind.REVEAL_CARDS,
                            target=searched_ref,
                        ),
                        _perform(
                            OperationKind.MOVE_CARDS,
                            source="self_deck",
                            destination="self_hand",
                            target=searched_ref,
                        ),
                    ),
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target="self_deck"),
            ),
        )

    looked_then_take = re.fullmatch(
        r"Once during your turn, if this Pokemon is in the Active Spot, you "
        r"may look at the top (?P<count>\d+) cards of your deck, reveal a "
        r"(?P<filter>.+?) you find there, and put it into your hand\. Shuffle "
        r"the other cards back into your deck\.",
        text,
        re.I,
    )
    if looked_then_take:
        looked = Binding("looked_at_cards", ValueType.ENTITY_SET)
        selected = Binding(
            "selected_looked_at_card",
            ValueType.CARD,
            may_be_empty=True,
        )
        looked_ref = VarRef(looked.name, looked.value_type)
        selected_ref = VarRef(selected.name, selected.value_type)
        card_filter = _card_filter(looked_then_take.group("filter"))
        remainder = ValueExpr(
            "set_difference",
            ValueType.ENTITY_SET,
            (looked_ref, selected_ref),
        )
        return ExactParse(
            "look_select_and_return_remainder",
            ConditionalNode(
                Predicate("in_zone", ("source_pokemon", _str("self_active"))),
                OptionalNode(
                    Chooser.SELF,
                    _sequence(
                        PerformNode(
                            Operation(
                                kind=OperationKind.LOOK_AT_CARDS,
                                source="self_deck_top",
                                amount=_int(int(looked_then_take.group("count"))),
                            ),
                            bind=looked,
                        ),
                        PerformNode(
                            Operation(
                                kind=OperationKind.REVEAL_CARDS,
                                target=TargetSpec(
                                    Chooser.SELF,
                                    0,
                                    1,
                                    card_filter,
                                ),
                                source=looked_ref,
                                amount=_int(1),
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
                            destination="self_deck",
                            target=remainder,
                            parameters=(("order", _str("shuffled")),),
                        ),
                        _perform(OperationKind.SHUFFLE_ZONE, target="self_deck"),
                    ),
                ),
            ),
        )

    bench_then_bottom = re.fullmatch(
        r"Look at the top (?P<count>\d+) cards of your deck and put a "
        r"(?P<filter>.+?) you find there onto your Bench\. Shuffle the other "
        r"cards and put them on the bottom of your deck\. You can't use this "
        r"card during your first turn\.",
        text,
        re.I,
    )
    if bench_then_bottom:
        looked = Binding("looked_at_cards", ValueType.ENTITY_SET)
        selected = Binding(
            "selected_looked_at_pokemon",
            ValueType.CARD,
            may_be_empty=True,
        )
        looked_ref = VarRef(looked.name, looked.value_type)
        selected_ref = VarRef(selected.name, selected.value_type)
        remainder = ValueExpr(
            "set_difference",
            ValueType.ENTITY_SET,
            (looked_ref, selected_ref),
        )
        return ExactParse(
            "look_bench_and_bottom_remainder",
            _sequence(
                PerformNode(
                    Operation(
                        kind=OperationKind.LOOK_AT_CARDS,
                        source="self_deck_top",
                        amount=_int(int(bench_then_bottom.group("count"))),
                    ),
                    bind=looked,
                ),
                PerformNode(
                    Operation(
                        kind=OperationKind.MOVE_CARDS,
                        source="self_deck_top",
                        destination="self_bench",
                        target=TargetSpec(
                            Chooser.SELF,
                            0,
                            1,
                            _card_filter(bench_then_bottom.group("filter")),
                        ),
                        amount=_int(1),
                        parameters=(("candidates", looked_ref),),
                    ),
                    bind=selected,
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_deck_top",
                    destination="self_deck_bottom",
                    target=remainder,
                    parameters=(("order", _str("shuffled")),),
                ),
                NoOpNode(
                    "first-turn restriction is represented by ActivationSpec"
                ),
            ),
        )

    recycle_prizes = re.fullmatch(
        r"Count your Prize cards, shuffle them, and put them on the bottom of "
        r"your deck\. Then, take that many cards from the top of your deck and "
        r"put them face down as your Prize cards\.",
        text,
        re.I,
    )
    if recycle_prizes:
        recycled = Binding("recycled_prize_cards", ValueType.ENTITY_SET)
        recycled_ref = VarRef(recycled.name, recycled.value_type)
        return ExactParse(
            "recycle_prize_cards_with_bound_count",
            _sequence(
                PerformNode(
                    Operation(
                        kind=OperationKind.MOVE_CARDS,
                        source="self_prizes",
                        destination="self_deck_bottom",
                        amount=ValueExpr(
                            "all_cards_in_zone",
                            ValueType.INT,
                            ("self_prizes",),
                        ),
                        parameters=(("order", _str("shuffled")),),
                    ),
                    bind=recycled,
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_deck_top",
                    destination="self_prizes",
                    amount=ValueExpr(
                        "cardinality",
                        ValueType.INT,
                        (recycled_ref,),
                    ),
                    parameters=(("face_down", _bool(True)),),
                ),
            ),
        )

    scaled_shuffle = re.fullmatch(
        r"This attack does (?P<damage>\d+) damage for each (?P<filter>.+?) in "
        r"your discard pile\. Then, shuffle those cards into your deck\.",
        text,
        re.I,
    )
    if scaled_shuffle:
        card_filter = _card_filter(scaled_shuffle.group("filter"))
        matching_count = ValueExpr(
            "card_count",
            ValueType.INT,
            (_str("self"), _str("discard"), card_filter),
        )
        return ExactParse(
            "damage_then_shuffle_same_matching_cards",
            _sequence(
                _perform(
                    OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                    target="opponent_active",
                    amount=ValueExpr(
                        "multiply",
                        ValueType.INT,
                        (
                            _int(int(scaled_shuffle.group("damage"))),
                            matching_count,
                        ),
                    ),
                    parameters=(
                        ("apply_weakness", _bool(True)),
                        ("apply_resistance", _bool(True)),
                    ),
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_discard",
                    destination="self_deck",
                    target=card_filter,
                    amount=matching_count,
                    parameters=(("filter", card_filter),),
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target="self_deck"),
            ),
        )
    return None


def _parse_actor_sensitive_structures(
    text: str,
    source: SourceLocation,
) -> ExactParse | None:
    """Parse structures where actor, event, or branch identity is load-bearing."""

    opponent_prevention = re.fullmatch(
        r"Whenever your opponent plays (?P<card>.+?) from their hand, "
        r"prevent all (?P<scope>effects|damage) of that card done to this Pokemon\.",
        text,
        re.I,
    )
    if opponent_prevention:
        card_phrase = re.sub(
            r"^(?:a|an)\s+",
            "",
            opponent_prevention.group("card"),
            flags=re.I,
        )
        card_categories = tuple(
            category
            for category in ("item", "pokemon tool", "supporter", "stadium")
            if re.search(rf"\b{re.escape(category)}\b", card_phrase, re.I)
        )
        if len(card_categories) > 1:
            card_filter = _entity(
                EntityKind.CARD,
                traits=("category:trainer",),
                constraints=(
                    Predicate(
                        "or",
                        tuple(
                            Predicate(
                                "has_trait",
                                (
                                    "candidate",
                                    _str(
                                        f"category:{category.replace(' ', '_')}"
                                    ),
                                ),
                            )
                            for category in card_categories
                        ),
                    ),
                ),
            )
        else:
            card_filter = _card_filter(card_phrase)
        card_category = "_or_".join(card_categories) or _slug(
            re.sub(r"\s+cards?$", "", card_phrase, flags=re.I)
        )
        subject = "source_pokemon"
        return ExactParse(
            "opponent_card_play_prevention",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.PREVENT_EVENT,
                    subject=subject,
                    event_pattern=EventPattern(
                        EventKind.CUSTOM,
                        actor="opponent_player",
                        subject=subject,
                        source="opponent_hand",
                        object=card_filter,
                        cause="played_card_effect",
                        filters=(
                            Predicate(
                                "played_card_matches",
                                ("event_card", card_filter),
                            ),
                        ),
                    ),
                    parameters=(
                        ("scope", _str(_slug(opponent_prevention.group("scope")))),
                        ("card_category", _str(card_category)),
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            ),
        )

    prevent_knockout = re.fullmatch(
        r"If the Pokemon this card is attached to would be Knocked Out by "
        r"damage from an attack, prevent that Knock Out\.",
        text,
        re.I,
    )
    if prevent_knockout:
        subject = _entity(
            EntityKind.POKEMON,
            owner="self",
            zones=("in_play",),
            constraints=(
                Predicate("is_attachment_host", ("candidate", "source_card")),
            ),
        )
        return ExactParse(
            "prevent_attached_pokemon_knockout",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.PREVENT_EVENT,
                    subject=subject,
                    event_pattern=EventPattern(
                        EventKind.KNOCK_OUT,
                        subject=subject,
                        cause="attack_damage",
                    ),
                ),
                Lifetime(
                    TemporalWindow.WHILE_SOURCE_IN_PLAY,
                    LifetimeAnchor.ATTACHMENT,
                ),
            ),
        )

    turn_end_discard = re.fullmatch(
        r"At the end of your turn, discard this card from the Pokemon it is "
        r"attached to\.",
        text,
        re.I,
    )
    if turn_end_discard:
        return ExactParse(
            "attached_card_turn_end_discard",
            _perform(
                OperationKind.MOVE_CARDS,
                source="self_in_play",
                destination="self_discard",
                target="source_card",
                amount=_int(1),
            ),
        )

    hand_size = re.fullmatch(
        r"(?:Then, )?(?:(?P<opponent>Your opponent) discards|(?:you )?discard) "
        r"cards from (?P<possessive>their|your) hand until "
        r"(?P<subject>they|you) have (?:exactly )?(?P<count>\d+)"
        r"(?: cards (?:there|in (?:their|your) hand))?\.",
        text,
        re.I,
    )
    if hand_size:
        owner = "opponent" if hand_size.group("opponent") else "self"
        expected_words = (
            ("their", "they") if owner == "opponent" else ("your", "you")
        )
        if (
            hand_size.group("possessive").lower(),
            hand_size.group("subject").lower(),
        ) != expected_words:
            return None
        return ExactParse(
            f"{owner}_discard_to_hand_size",
            _perform(
                OperationKind.MOVE_CARDS,
                source=f"{owner}_hand",
                destination=f"{owner}_discard",
                amount=ValueExpr(
                    "cards_over_hand_size",
                    ValueType.INT,
                    (_str(owner), _int(int(hand_size.group("count")))),
                ),
                parameters=(
                    ("selection", _str("choose")),
                    ("chooser", _str(owner)),
                ),
            ),
        )

    coin_branches = re.fullmatch(
        r"Each player flips a coin\. A player who flips heads draws "
        r"(?P<heads>\d+) cards?; a player who flips tails draws "
        r"(?P<tails>\d+) cards?\.",
        text,
        re.I,
    )
    if coin_branches:
        player = Binding("iterated_player", ValueType.PLAYER)
        coin = Binding("player_coin_result", ValueType.STRUCTURED_RESULT)
        player_ref = VarRef(player.name, player.value_type)
        hand = ValueExpr(
            "zone_of_player",
            ValueType.STRING,
            (player_ref, _str("self_hand"), _str("opponent_hand")),
        )

        def player_draw(count: int) -> Any:
            return _perform(
                OperationKind.DRAW_CARDS,
                target=player_ref,
                amount=_int(count),
                parameters=(("destination", hand),),
            )

        return ExactParse(
            "each_player_independent_coin_draw",
            ForEachNode(
                _entity(EntityKind.PLAYER, owner="both"),
                player,
                _sequence(
                    SampleRandomNode(
                        "coin_flips",
                        coin,
                        (("count", _int(1)), ("flipper", player_ref)),
                    ),
                    ConditionalNode(
                        Predicate(
                            "coin_result_is",
                            (VarRef(coin.name, coin.value_type), _str("heads")),
                        ),
                        player_draw(int(coin_branches.group("heads"))),
                        player_draw(int(coin_branches.group("tails"))),
                    ),
                ),
                simultaneous=True,
            ),
        )

    yes_no = re.fullmatch(
        r"Ask your opponent to choose yes or no\. If yes, (?P<yes>.+?) "
        r"If no, (?P<no>.+)",
        text,
        re.I,
    )
    if yes_no:
        yes_text = yes_no.group("yes")
        no_text = yes_no.group("no")
        yes_text = yes_text[0].upper() + yes_text[1:]
        no_text = no_text[0].upper() + no_text[1:]
        yes_effect = parse_exact_clause(yes_text, source)
        no_effect = parse_exact_clause(no_text, source)
        if yes_effect is None or no_effect is None:
            return None
        answer = Binding("opponent_answer", ValueType.STRING)
        return ExactParse(
            "opponent_yes_no_branch",
            _sequence(
                ChoiceNode(
                    Chooser.OPPONENT,
                    1,
                    1,
                    (
                        ChoiceOption("yes", NoOpNode("selected yes")),
                        ChoiceOption("no", NoOpNode("selected no")),
                    ),
                    bind=answer,
                ),
                ConditionalNode(
                    Predicate(
                        "choice_result_is",
                        (VarRef(answer.name, answer.value_type), _str("yes")),
                    ),
                    yes_effect.body,
                    no_effect.body,
                ),
            ),
        )

    forced_switch = re.fullmatch(
        r"Move your opponent's Active Pokemon to their Bench\. Your opponent "
        r"chooses 1 of their Benched Pokemon as the new Active Pokemon\.",
        text,
        re.I,
    )
    if forced_switch:
        parsed = _parse_switch("Switch out your opponent's Active Pokemon.")
        if parsed is None:
            return None
        return ExactParse("opponent_selects_replacement_active", parsed.body)

    each_search = re.fullmatch(
        r"Each player searches their own deck for (?P<filter>.+?), reveals "
        r"(?:it|them), puts (?:it|them) into their hand, and shuffles their deck\.",
        text,
        re.I,
    )
    if each_search:
        player = Binding("iterated_player", ValueType.PLAYER)
        found = Binding("searched_card", ValueType.CARD)
        player_ref = VarRef(player.name, player.value_type)
        deck = ValueExpr(
            "zone_of_player",
            ValueType.STRING,
            (player_ref, _str("self_deck"), _str("opponent_deck")),
        )
        hand = ValueExpr(
            "zone_of_player",
            ValueType.STRING,
            (player_ref, _str("self_hand"), _str("opponent_hand")),
        )
        return ExactParse(
            "each_player_searches_own_deck",
            ForEachNode(
                _entity(EntityKind.PLAYER, owner="both"),
                player,
                _sequence(
                    PerformNode(
                        Operation(
                            kind=OperationKind.LOOK_AT_CARDS,
                            source=deck,
                            amount=_int(1),
                            parameters=(
                                ("filter", _card_filter(each_search.group("filter"))),
                            ),
                        ),
                        bind=found,
                    ),
                    _perform(
                        OperationKind.REVEAL_CARDS,
                        target=VarRef(found.name, found.value_type),
                    ),
                    _perform(
                        OperationKind.MOVE_CARDS,
                        source=deck,
                        destination=hand,
                        target=VarRef(found.name, found.value_type),
                    ),
                    _perform(OperationKind.SHUFFLE_ZONE, target=deck),
                ),
                simultaneous=True,
            ),
        )

    retreat = re.fullmatch(
        r"The Retreat Cost of both Active Pokemon is "
        r"(?P<units>\d+|(?:\{[A-Z]\})+) more\.",
        text,
        re.I,
    )
    if retreat:
        raw_units = retreat.group("units")
        units = (
            int(raw_units)
            if raw_units.isdigit()
            else len(re.findall(r"\{[A-Z]\}", raw_units))
        )

        def retreat_rule(subject: str) -> Any:
            return InstallRuleNode(
                RuleSpec(
                    RuleKind.MODIFY_PROPERTY,
                    subject=subject,
                    property_name="retreat_cost",
                    value=ValueExpr(
                        "add_colorless_units",
                        ValueType.INT,
                        (_int(units),),
                    ),
                ),
                Lifetime(TemporalWindow.WHILE_SOURCE_IN_PLAY, LifetimeAnchor.SOURCE),
            )

        return ExactParse(
            "both_active_retreat_cost_increase",
            SimultaneousNode(
                (retreat_rule("self_active"), retreat_rule("opponent_active"))
            ),
        )
    return None


def _parse_or_compound(text: str, source: SourceLocation) -> ExactParse | None:
    lower = text.lower()
    start = 0
    while True:
        index = lower.find(", or ", start)
        if index < 0:
            return None
        left_text = text[:index].rstrip(",") + "."
        right_text = text[index + len(", or "):]
        if right_text:
            right_text = right_text[0].upper() + right_text[1:]
        left = parse_exact_clause(left_text, source)
        right = parse_exact_clause(right_text, source) if right_text else None
        if left is not None and right is not None:
            return ExactParse(
                "either_or_clause",
                ChoiceNode(
                    Chooser.SELF,
                    1,
                    1,
                    (
                        ChoiceOption("option_0", left.body),
                        ChoiceOption("option_1", right.body),
                    ),
                ),
            )
        start = index + len(", or ")


def _parse_and_compound(text: str, source: SourceLocation) -> ExactParse | None:
    # A trailing bench-damage reminder belongs to the damage half of the
    # compound, wherever the split lands.
    note = ""
    note_match = re.search(
        r"\s*\(Don't apply Weakness and Resistance for Benched Pokemon\.\)$", text
    )
    if note_match:
        note = note_match.group(0)
        text = text[: note_match.start()]
    lower = text.lower()
    start = 0
    while True:
        index = lower.find(", and ", start)
        if index < 0:
            return None
        left_text = text[:index].rstrip(",") + "."
        right_text = text[index + len(", and "):]
        if right_text:
            right_text = right_text[0].upper() + right_text[1:]
        for left_candidate, right_candidate in (
            (left_text + note, right_text),
            (left_text, right_text + note if note else right_text),
        ):
            left = parse_exact_clause(left_candidate, source)
            right = (
                parse_exact_clause(right_candidate, source) if right_candidate else None
            )
            if left is not None and right is not None:
                return ExactParse(
                    "compound_clause", _sequence(left.body, right.body)
                )
            if not note:
                break
        start = index + len(", and ")


def parse_exact_clause(text: str, source: SourceLocation) -> ExactParse | None:
    """Parse one complete clause or tightly coupled multi-sentence template."""

    for parser_spec in CLAUSE_PARSER_REGISTRY:
        parsed = parser_spec.parse(text, source, parse_exact_clause)
        if parsed is not None:
            return parsed
    if re.fullmatch(
        r"(?:Then, )?shuffle your deck\.(?:\s*\(Pokemon \{ex\}[^)]*\))?", text, re.I
    ):
        return ExactParse(
            "shuffle_self_deck",
            _perform(OperationKind.SHUFFLE_ZONE, target="self_deck"),
        )
    if re.fullmatch(
        r"Your opponent chooses the new Active Pokemon\.", text, re.I
    ):
        return ExactParse(
            "opponent_chooses_new_active",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.CONTEXTUAL_OVERRIDE,
                    subject="pending_switch",
                    property_name="new_active_selection",
                    value=TargetSpec(
                        Chooser.OPPONENT,
                        1,
                        1,
                        _entity(EntityKind.POKEMON, owner="opponent", zones=("bench",)),
                    ),
                ),
                Lifetime(TemporalWindow.IMMEDIATE, LifetimeAnchor.GAME_STATE),
            ),
        )
    if re.fullmatch(r"Your opponent reveals their hand\.", text, re.I):
        return ExactParse(
            "reveal_opponent_hand",
            _perform(OperationKind.REVEAL_CARDS, target="opponent_hand"),
        )
    if re.fullmatch(r"Both Active Pokemon are Knocked Out\.", text, re.I):
        return ExactParse(
            "both_active_knockout",
            SimultaneousNode(
                (
                    _perform(OperationKind.KNOCK_OUT, target="self_active"),
                    _perform(OperationKind.KNOCK_OUT, target="opponent_active"),
                )
            ),
        )
    if re.fullmatch(r"If tails, this attack does nothing\.", text, re.I):
        return ExactParse("tails_no_op", NoOpNode("coin flip tails branch"))
    nothing = re.fullmatch(
        r"This attack does nothing\."
        r"(?P<wr_note>\s*\(Don't apply Weakness and Resistance for Benched Pokemon\.\))?",
        text,
        re.I,
    )
    if nothing:
        no_op = NoOpNode("printed effect makes attack do nothing")
        if nothing.group("wr_note"):
            return ExactParse(
                "attack_no_op",
                _sequence(
                    no_op,
                    InstallRuleNode(
                        RuleSpec(
                            RuleKind.CONTEXTUAL_OVERRIDE,
                            subject="current_attack_damage",
                            property_name="damage_calculation_ignores",
                            value=_str("weakness_and_resistance_for_benched"),
                        ),
                        Lifetime(TemporalWindow.IMMEDIATE, LifetimeAnchor.GAME_STATE),
                    ),
                ),
            )
        return ExactParse("attack_no_op", no_op)
    if re.fullmatch(
        r"If you can't(?: discard \d+ cards in this way)?, this attack does nothing\.",
        text,
        re.I,
    ):
        return ExactParse(
            "attack_nullify_on_unpaid_cost",
            InstallRuleNode(
                RuleSpec(
                    RuleKind.PREVENT_EVENT,
                    subject="current_attack",
                    event_pattern=EventPattern(EventKind.ATTACK_RESOLUTION),
                    parameters=(("when", _str("cost_unpaid")),),
                ),
                Lifetime(TemporalWindow.IMMEDIATE, LifetimeAnchor.GAME_STATE),
            ),
        )
    return None


CLAUSE_PARSER_REGISTRY: tuple[ClauseParserSpec, ...] = (
    ClauseParserSpec("bound_pipeline_structures", _parse_bound_pipeline_structures),
    ClauseParserSpec("event_payload_structures", _parse_event_payload_structures),
    ClauseParserSpec(
        "nested_random_and_failure_structures",
        _parse_nested_random_and_failure_structures,
    ),
    ClauseParserSpec(
        "temporal_replacement_structures",
        _parse_temporal_replacement_structures,
    ),
    ClauseParserSpec(
        "explicit_reference_structures",
        _parse_explicit_reference_structures,
    ),
    ClauseParserSpec(
        "actor_sensitive_structures",
        _parse_actor_sensitive_structures,
        pass_source=True,
    ),
    ClauseParserSpec(
        "optional_sequence",
        _parse_optional_sequence,
        pass_source=True,
    ),
    ClauseParserSpec(
        "triggered_body",
        _parse_triggered_body,
        pass_source=True,
    ),
    ClauseParserSpec("corpus_control_rules", _parse_corpus_control_rules),
    ClauseParserSpec("choose_and_reorder", _parse_choose_and_reorder),
    ClauseParserSpec(
        "activation_declaration",
        _parse_activation_declaration,
        pass_source=True,
    ),
    ClauseParserSpec("coin", _parse_coin, pass_source=True),
    ClauseParserSpec(
        "cost_or_combined_discard",
        _parse_cost_or_combined_discard,
        pass_source=True,
    ),
    ClauseParserSpec(
        "delayed_effect",
        _parse_delayed_effect,
        pass_source=True,
    ),
    ClauseParserSpec("mill_scaled_damage", _parse_mill_scaled_damage),
    ClauseParserSpec("discard_scaled_damage", _parse_discard_scaled_damage),
    ClauseParserSpec("conditional_damage", _parse_conditional_damage),
    ClauseParserSpec(
        "generic_conditional",
        _parse_generic_conditional,
        pass_source=True,
    ),
    ClauseParserSpec(
        "prevention_and_reduction",
        _parse_prevention_and_reduction,
    ),
    ClauseParserSpec("attack_modifier_rule", _parse_attack_modifier_rule),
    ClauseParserSpec("restriction_rules", _parse_restriction_rules),
    ClauseParserSpec(
        "damage_taken_modifier",
        _parse_damage_taken_modifier,
    ),
    ClauseParserSpec("damage", _parse_damage),
    ClauseParserSpec("status", _parse_status),
    ClauseParserSpec("draw", _parse_draw),
    ClauseParserSpec("heal", _parse_heal),
    ClauseParserSpec("search_attach", _parse_search_attach),
    ClauseParserSpec("search_to_discard", _parse_search_to_discard),
    ClauseParserSpec("search_evolution", _parse_search_evolution),
    ClauseParserSpec("attach_each", _parse_attach_each),
    ClauseParserSpec("attach", _parse_attach),
    ClauseParserSpec("move_energy", _parse_move_energy),
    ClauseParserSpec("damage_counters", _parse_damage_counters),
    ClauseParserSpec("card_movement", _parse_card_movement),
    ClauseParserSpec("look_and_reorder", _parse_look_and_reorder),
    ClauseParserSpec("copy_attack", _parse_copy_attack),
    ClauseParserSpec("prize", _parse_prize),
    ClauseParserSpec("basic_state_rules", _parse_basic_state_rules),
    ClauseParserSpec("opponent_discard", _parse_opponent_discard),
    ClauseParserSpec("random_hand_shuffle", _parse_random_hand_shuffle),
    ClauseParserSpec(
        "before_damage_optional",
        _parse_before_damage_optional,
        pass_source=True,
    ),
    ClauseParserSpec("before_damage_discard", _parse_before_damage_discard),
    ClauseParserSpec("misc_card_rules", _parse_misc_card_rules),
    ClauseParserSpec(
        "misc_operations",
        _parse_misc_operations,
        pass_source=True,
    ),
    ClauseParserSpec(
        "energy_provision_and_properties",
        _parse_energy_provision_and_properties,
    ),
    ClauseParserSpec("discard", _parse_discard),
    ClauseParserSpec("switch", _parse_switch),
    ClauseParserSpec("search", _parse_search),
    ClauseParserSpec("simple_rules", _parse_simple_rules),
    ClauseParserSpec(
        "damage_response_trigger",
        _parse_damage_response_trigger,
        pass_source=True,
    ),
    ClauseParserSpec(
        "once_per_turn_conditional",
        _parse_once_per_turn_conditional,
        pass_source=True,
    ),
    ClauseParserSpec("choose_pokemon", _parse_choose_pokemon),
    ClauseParserSpec(
        "for_each_heads",
        _parse_for_each_heads,
        pass_source=True,
    ),
    ClauseParserSpec("make_status", _parse_make_status),
    ClauseParserSpec(
        "ability_cost",
        _parse_ability_cost,
        pass_source=True,
    ),
    ClauseParserSpec("usage_limit", _parse_usage_limit),
    ClauseParserSpec("reveal_hand_ops", _parse_reveal_hand_ops),
    ClauseParserSpec("look_top_ops", _parse_look_top_ops),
    ClauseParserSpec("place_counters_scaled", _parse_place_counters_scaled),
    ClauseParserSpec("evolve_grant", _parse_evolve_grant),
    ClauseParserSpec("attack_cost_rules", _parse_attack_cost_rules),
    ClauseParserSpec("base_damage_override", _parse_base_damage_override),
    ClauseParserSpec("prize_penalty", _parse_prize_penalty),
    ClauseParserSpec("misc_new_rules", _parse_misc_new_rules),
    ClauseParserSpec(
        "for_each_pokemon",
        _parse_for_each_pokemon,
        pass_source=True,
    ),
    ClauseParserSpec(
        "discard_with_attachments",
        _parse_discard_with_attachments,
    ),
    ClauseParserSpec("heal_and_recover", _parse_heal_and_recover),
    ClauseParserSpec(
        "counters_equal_to_damage",
        _parse_counters_equal_to_damage,
    ),
    ClauseParserSpec(
        "named_attack_next_turn_bonus",
        _parse_named_attack_next_turn_bonus,
    ),
    ClauseParserSpec("self_card_ops", _parse_self_card_ops),
    ClauseParserSpec("hand_deck_ops", _parse_hand_deck_ops),
    ClauseParserSpec("energy_shuffle_ops", _parse_energy_shuffle_ops),
    ClauseParserSpec("random_choice_ops", _parse_random_choice_ops),
    ClauseParserSpec("attack_meta_ops", _parse_attack_meta_ops),
    ClauseParserSpec("post_reveal_ops", _parse_post_reveal_ops),
    ClauseParserSpec("declaration_notes", _parse_decl_notes),
    ClauseParserSpec("global_rules_extra", _parse_global_rules_extra),
    ClauseParserSpec(
        "whenever_trigger",
        _parse_whenever_trigger,
        pass_source=True,
    ),
    ClauseParserSpec(
        "when_once_trigger",
        _parse_when_once_trigger,
        pass_source=True,
    ),
    ClauseParserSpec(
        "each_player_turn",
        _parse_each_player_turn,
        pass_source=True,
    ),
    ClauseParserSpec(
        "choice_bullets",
        _parse_choice_bullets,
        pass_source=True,
    ),
    ClauseParserSpec(
        "choose_and_attach_each",
        _parse_choose_and_attach_each,
    ),
    ClauseParserSpec(
        "choose_and_place_counters",
        _parse_choose_and_place_counters,
    ),
    ClauseParserSpec("devolve", _parse_devolve),
    ClauseParserSpec(
        "optional_cost_boost",
        _parse_optional_cost_boost,
        pass_source=True,
    ),
    ClauseParserSpec(
        "search_and_swap",
        _parse_search_and_swap,
        pass_source=True,
    ),
    ClauseParserSpec(
        "discard_hand_combined",
        _parse_discard_hand_combined,
        pass_source=True,
    ),
    ClauseParserSpec("source_cleanup_ops", _parse_source_cleanup_ops),
    ClauseParserSpec(
        "reviewed_card_templates",
        parse_reviewed_card_templates,
        pass_source=True,
        pass_recursive_parser=True,
    ),
    ClauseParserSpec(
        "cost_gate_pairs",
        _parse_cost_gate_pairs,
        pass_source=True,
    ),
    ClauseParserSpec(
        "and_compound",
        _parse_and_compound,
        pass_source=True,
    ),
    ClauseParserSpec(
        "or_compound",
        _parse_or_compound,
        pass_source=True,
    ),
)
validate_parser_registry(CLAUSE_PARSER_REGISTRY)
CLAUSE_PARSER_REGISTRY_FINGERPRINT = parser_registry_fingerprint(
    CLAUSE_PARSER_REGISTRY
)


__all__ = [
    "CLAUSE_PARSER_REGISTRY",
    "CLAUSE_PARSER_REGISTRY_FINGERPRINT",
    "ExactParse",
    "parse_exact_clause",
]
