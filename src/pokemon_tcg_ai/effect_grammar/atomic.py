"""Atomic consequence and card-movement parsers."""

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
    _combination_filter,
    _source_zone,
    _target_phrase,
    _quantity_for_each,
    _pokemon_descriptor_traits,
)

def _damage_node(match: re.Match[str]) -> Any | None:
    amount = int(match.group("amount"))
    qualifier = (match.groupdict().get("qualifier") or "").lower()
    per = match.groupdict().get("per")
    target_raw = match.groupdict().get("target")
    target = _target_phrase(target_raw) if target_raw else "opponent_active"
    if target is None:
        return None
    amount_expr: Any = _int(amount)
    if per:
        count = _quantity_for_each(per)
        if count is None:
            return None
        amount_expr = ValueExpr("multiply", ValueType.INT, (_int(amount), count))
    if qualifier in {"more", "less"}:
        amount_expr = ValueExpr(
            "modify_printed_attack_damage",
            ValueType.INT,
            (_str(qualifier), amount_expr),
        )
    apply_modifiers = (
        "benched" not in (target_raw or "").lower()
        and not match.groupdict().get("wr_note")
    )
    # Supplementary "also does ..." damage resolves as effect damage; the
    # attack's main strike stays primary damage even with an explicit target.
    is_primary = not match.groupdict().get("also")
    return _perform(
        OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE
        if is_primary
        else OperationKind.DEAL_EFFECT_DAMAGE,
        target=target,
        amount=amount_expr,
        parameters=(
            ("apply_weakness", _bool(apply_modifiers)),
            ("apply_resistance", _bool(apply_modifiers)),
        ),
    )

_DAMAGE_RE = re.compile(
    r"^This attack (?P<also>also )?does (?P<amount>\d+) (?:(?P<qualifier>more|less) )?damage"
    r"(?: to (?P<target>.+?))?"
    r"(?: for each (?P<per>.+?))?"
    r"\.(?P<wr_note>\s*\(Don't apply Weakness and Resistance for Benched Pokemon\.\))?$",
    re.I,
)

def _parse_damage(text: str) -> ExactParse | None:
    match = _DAMAGE_RE.fullmatch(text)
    if match:
        node = _damage_node(match)
        if node is not None:
            return ExactParse("damage_expression", node)
    match = re.fullmatch(
        r"This Pokemon (?:also )?does (?P<amount>\d+) damage to itself"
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
        return ExactParse(
            "self_damage_expression",
            _perform(
                OperationKind.DEAL_EFFECT_DAMAGE,
                target="source_pokemon",
                amount=amount,
                parameters=(("damage_role", _str("self_damage")),),
            ),
        )
    return None

def _parse_status(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"(?P<target>Your opponent's Active Pokemon|This Pokemon|It|That Pokemon|"
        r"The new Active Pokemon|Their new Active Pokemon|The Attacking Pokemon|"
        r"The Defending Pokemon|Your Active Pokemon) is now "
        r"(?P<statuses>[A-Za-z]+(?: and [A-Za-z]+)*)\.",
        text,
        re.I,
    )
    if not match:
        return None
    target_lower = match.group("target").lower()
    target = {
        "your opponent's active pokemon": "opponent_active",
        "this pokemon": "source_pokemon",
        "it": "source_pokemon",
        "that pokemon": "previously_referenced_pokemon",
        "the new active pokemon": "new_opponent_active",
        "their new active pokemon": "new_opponent_active",
        "the attacking pokemon": "attacking_pokemon",
        "the defending pokemon": "defending_pokemon",
        "your active pokemon": "self_active",
    }[target_lower]
    statuses = re.split(r"\s+and\s+", match.group("statuses").lower())
    if any(
        status not in {"poisoned", "burned", "asleep", "paralyzed", "confused"}
        for status in statuses
    ):
        return None
    nodes = tuple(
        _perform(
            OperationKind.APPLY_STATUS,
            target=target,
            parameters=(("status", _str(status)),),
        )
        for status in statuses
    )
    return ExactParse(
        "apply_special_condition",
        nodes[0] if len(nodes) == 1 else SimultaneousNode(nodes),
    )

def _parse_draw(text: str) -> ExactParse | None:
    optional = False
    value = text
    if value.lower().startswith("you may "):
        optional = True
        value = value[8:]
    if value.lower().startswith("then, "):
        value = value[6:]
        value = value[0].upper() + value[1:]
    if re.match(r"You draw \d", value, re.I):
        value = value[4:]
        value = value[0].upper() + value[1:]
    match = re.fullmatch(r"Draw (?P<count>\d+) more cards?\.", value, re.I)
    if match:
        node = _perform(
            OperationKind.DRAW_CARDS,
            target="self_player",
            amount=_int(int(match.group("count"))),
            parameters=(("mode", _str("additional")),),
        )
        return ExactParse(
            "draw_additional_optional" if optional else "draw_additional",
            OptionalNode(Chooser.SELF, node) if optional else node,
        )
    match = re.fullmatch(r"Draw (?P<count>\d+|a) cards?\.", value, re.I)
    if match:
        count = 1 if match.group("count").lower() == "a" else int(match.group("count"))
        node = _perform(
            OperationKind.DRAW_CARDS,
            target="self_player",
            amount=_int(count),
            parameters=(("destination", _str("self_hand")),),
        )
        return ExactParse(
            "draw_fixed_optional" if optional else "draw_fixed",
            OptionalNode(Chooser.SELF, node) if optional else node,
        )
    match = re.fullmatch(
        r"Draw cards until you have (?P<count>\d+) cards in your hand\.", value, re.I
    )
    if match:
        node = _perform(
            OperationKind.DRAW_CARDS,
            target="self_player",
            amount=ValueExpr(
                "cards_until_hand_size",
                ValueType.INT,
                (_int(int(match.group("count"))),),
            ),
        )
        return ExactParse(
            "draw_to_hand_size_optional" if optional else "draw_to_hand_size",
            OptionalNode(Chooser.SELF, node) if optional else node,
        )
    match = re.fullmatch(
        r"(?:They|Your opponent) draws? (?P<count>\d+|a) cards?\.", value, re.I
    )
    if match:
        count = 1 if match.group("count").lower() == "a" else int(match.group("count"))
        node = _perform(
            OperationKind.DRAW_CARDS,
            target="opponent_player",
            amount=_int(count),
        )
        return ExactParse(
            "opponent_draws_optional" if optional else "opponent_draws",
            OptionalNode(Chooser.SELF, node) if optional else node,
        )
    match = re.fullmatch(r"Each player draws? (?P<count>\d+|a) cards?\.", value, re.I)
    if match:
        count = 1 if match.group("count").lower() == "a" else int(match.group("count"))
        node = SimultaneousNode(
            (
                _perform(
                    OperationKind.DRAW_CARDS,
                    target="self_player",
                    amount=_int(count),
                    parameters=(("destination", _str("self_hand")),),
                ),
                _perform(
                    OperationKind.DRAW_CARDS,
                    target="opponent_player",
                    amount=_int(count),
                    parameters=(("destination", _str("opponent_hand")),),
                ),
            )
        )
        return ExactParse(
            "both_players_draw_optional" if optional else "both_players_draw",
            OptionalNode(Chooser.SELF, node) if optional else node,
        )
    return None

def _parse_heal(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Heal (?P<amount>\d+|all) damage from (?P<target>.+?)\.", text, re.I
    )
    if not match:
        return None
    target = _target_phrase(match.group("target"))
    if target is None:
        return None
    amount: Any = (
        ValueExpr("all_damage", ValueType.INT, (target,))
        if match.group("amount").lower() == "all"
        else _int(int(match.group("amount")))
    )
    return ExactParse(
        "heal",
        _perform(OperationKind.HEAL, target=target, amount=amount),
    )

def _parse_discard(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Discard (?P<count>all|an?|up to \d+|\d+) "
        r"(?P<filter>.+?) (?:from|attached to) (?P<source>.+?)\.",
        text,
        re.I,
    )
    if not match:
        return None
    source = _source_zone(match.group("source"))
    if source is None:
        return None
    minimum, maximum = _count_expr(match.group("count"))
    amount: Any
    if maximum is None:
        amount = ValueExpr("all_matching", ValueType.INT, ())
    elif minimum == maximum:
        amount = _int(minimum)
    else:
        amount = ValueExpr("chosen_count_up_to", ValueType.INT, (_int(maximum),))
    random = "random" in match.group("filter").lower()
    card_filter = _card_filter(match.group("filter").replace("random ", ""))
    parameters: tuple[tuple[str, Any], ...] = (
        ("filter", card_filter),
        ("selection", _str("random" if random else "choose")),
        ("minimum", _int(minimum)),
        ("maximum", _int(maximum) if maximum is not None else _str("unbounded")),
    )
    if str(source).startswith("selected_"):
        parameters = parameters + (("chooser", _str("self")),)
    return ExactParse(
        "discard_from_zone",
        _perform(
            OperationKind.MOVE_CARDS,
            source=source,
            destination=(
                "opponent_discard" if "opponent" in str(source) else "self_discard"
            ),
            amount=amount,
            parameters=parameters,
        ),
    )

def _parse_switch(text: str) -> ExactParse | None:
    optional = text.lower().startswith("you may ")
    value = text[8:] if optional else text
    if re.fullmatch(
        r"Switch this Pokemon with 1 of your Benched Pokemon\.", value, re.I
    ):
        node = _perform(
            OperationKind.SWITCH,
            target=TargetSpec(
                Chooser.SELF,
                1,
                1,
                _entity(EntityKind.POKEMON, owner="self", zones=("bench",)),
            ),
            parameters=(("player", _str("self")),),
        )
    elif re.fullmatch(
        r"Switch (?:in 1 of your opponent's Benched Pokemon to the Active Spot|"
        r"out your opponent's Active Pokemon(?: to the Bench)?)"
        r"\.(?: \(Your opponent chooses the new Active Pokemon\.\))?",
        value,
        re.I,
    ):
        # "Switch out ..." lets the opponent pick the replacement; "Switch in
        # 1 of your opponent's Benched Pokemon" is chosen by the attacker.
        opponent_picks = (
            "switch out" in value.lower()
            or "your opponent chooses" in value.lower()
        )
        node = _perform(
            OperationKind.SWITCH,
            target=TargetSpec(
                Chooser.OPPONENT if opponent_picks else Chooser.SELF,
                1,
                1,
                _entity(EntityKind.POKEMON, owner="opponent", zones=("bench",)),
            ),
            parameters=(("player", _str("opponent")),),
        )
    elif (
        switch_active := re.fullmatch(
            r"Switch your Active (?P<qual>[^.]+? )?Pokemon with 1 of your Benched "
            r"(?P<qual2>[^.]+? )?Pokemon\.",
            value,
            re.I,
        )
    ) is not None:
        description = (switch_active.group("qual2") or "").strip()
        traits, constraints = _pokemon_descriptor_traits(description)
        node = _perform(
            OperationKind.SWITCH,
            target=TargetSpec(
                Chooser.SELF,
                1,
                1,
                _entity(
                    EntityKind.POKEMON,
                    owner="self",
                    zones=("bench",),
                    traits=tuple(traits),
                    constraints=tuple(constraints),
                ),
            ),
            parameters=(("player", _str("self")),),
        )
    elif (
        switch_in := re.fullmatch(
            r"Switch in 1 of your opponent's Benched (?P<desc>[^.]+? )Pokemon to the "
            r"Active Spot\.",
            value,
            re.I,
        )
    ) is not None:
        traits, constraints = _pokemon_descriptor_traits(switch_in.group("desc").strip())
        node = _perform(
            OperationKind.SWITCH,
            target=TargetSpec(
                Chooser.SELF,
                1,
                1,
                _entity(
                    EntityKind.POKEMON,
                    owner="opponent",
                    zones=("bench",),
                    traits=tuple(traits),
                    constraints=tuple(constraints),
                ),
            ),
            parameters=(("player", _str("opponent")),),
        )
    elif re.fullmatch(
        r"Switch (?:it|this Pokemon) with your Active Pokemon\.", value, re.I
    ):
        node = _perform(
            OperationKind.SWITCH,
            target="source_pokemon",
            parameters=(("player", _str("self")), ("mode", _str("promote_source")),),
        )
    elif (
        switch_except := re.fullmatch(
            r"Switch 1 of your Benched (?P<desc>[^.]*?)Pokemon, except any "
            r"(?P<exclude>[^.]+?), with your Active Pokemon\.",
            value,
            re.I,
        )
    ) is not None:
        traits, constraints = _pokemon_descriptor_traits(switch_except.group("desc").strip())
        constraints = list(constraints) + [
            Predicate(
                "not",
                (
                    Predicate(
                        "name_or_group",
                        (_str(_slug(switch_except.group("exclude"))),),
                    ),
                ),
            )
        ]
        node = _perform(
            OperationKind.SWITCH,
            target=TargetSpec(
                Chooser.SELF,
                1,
                1,
                _entity(
                    EntityKind.POKEMON,
                    owner="self",
                    zones=("bench",),
                    traits=tuple(traits),
                    constraints=tuple(constraints),
                ),
            ),
            parameters=(("player", _str("self")),),
        )
    else:
        return None
    return ExactParse(
        "switch_optional" if optional else "switch",
        OptionalNode(Chooser.SELF, node) if optional else node,
    )

def _parse_search(text: str) -> ExactParse | None:
    compact = re.fullmatch(
        r"You may search your deck for (?P<count>up to \d+) (?P<filter>.+?), "
        r"put them into your hand, then shuffle your deck\.",
        text,
        re.I,
    )
    if compact:
        return _parse_search(
            f"You may search your deck for {compact.group('count')} "
            f"{compact.group('filter')} and put them into your hand. "
            "Then, shuffle your deck."
        )
    optional = text.lower().startswith("you may ")
    value = text[8:] if optional else text
    heads_search = re.fullmatch(
        r"Search your deck for a number of cards up to the number of "
        r"(?P<limit>heads|your Benched Pokemon) and "
        r"put them into your hand\.(?P<shuffle> Then, shuffle your deck\.)?",
        value,
        re.I,
    )
    if heads_search:
        if heads_search.group("limit").lower() == "heads":
            limit_expr: Any = ValueExpr(
                "random_result_field",
                ValueType.INT,
                (
                    VarRef("coin_result", ValueType.STRUCTURED_RESULT),
                    _str("heads"),
                ),
            )
        else:
            limit_expr = ValueExpr(
                "entity_count",
                ValueType.INT,
                (_entity(EntityKind.POKEMON, owner="self", zones=("bench",)),),
            )
        heads_binding = Binding("searched_cards", ValueType.ENTITY_SET, may_be_empty=True)
        body = _sequence(
            PerformNode(
                Operation(
                    kind=OperationKind.LOOK_AT_CARDS,
                    source="self_deck",
                    amount=ValueExpr(
                        "chosen_count",
                        ValueType.INT,
                        (_int(0), limit_expr),
                    ),
                ),
                bind=heads_binding,
            ),
            _perform(
                OperationKind.MOVE_CARDS,
                source="self_deck",
                destination="self_hand",
                target=VarRef(heads_binding.name, heads_binding.value_type),
            ),
            _perform(OperationKind.SHUFFLE_ZONE, target="self_deck")
            if heads_search.group("shuffle")
            else None,
        )
        if optional:
            body = OptionalNode(Chooser.SELF, body)
        return ExactParse("search_deck_per_heads", body)
    partial_take = re.fullmatch(
        r"Search your deck for (?P<count>up to \d+) (?P<filter>.+?), reveal "
        r"them, and put (?P<take>\d+) of them into your hand\.",
        value,
        re.I,
    )
    if partial_take:
        minimum, maximum = _count_expr(partial_take.group("count"))
        binding = Binding("searched_cards", ValueType.ENTITY_SET, may_be_empty=True)
        body = _sequence(
            PerformNode(
                Operation(
                    kind=OperationKind.LOOK_AT_CARDS,
                    source="self_deck",
                    amount=ValueExpr(
                        "chosen_count",
                        ValueType.INT,
                        (
                            _int(minimum),
                            _int(maximum) if maximum is not None else _str("unbounded"),
                        ),
                    ),
                    parameters=(("filter", _card_filter(partial_take.group("filter"))),),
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
                amount=_int(int(partial_take.group("take"))),
                parameters=(("chooser", _str("self")),),
            ),
        )
        if optional:
            body = OptionalNode(Chooser.SELF, body)
        return ExactParse("search_reveal_partial_take", body)
    match = re.fullmatch(
        r"Search your deck for (?P<count>up to \d+|any number of|"
        r"up to that many|a|an|\d+)?\s*"
        r"(?P<filter>.+?)"
        r"(?:(?P<reveal>, reveal (?:it|them),?) and| and) put (?:it|them|those cards) "
        r"(?P<destination>into your hand|onto your Bench)"
        r"\.(?P<shuffle> Then, shuffle your deck\.)?",
        value,
        re.I,
    )
    if not match:
        return None
    count_raw = (match.group("count") or "a").strip()
    that_many = count_raw.lower() == "up to that many"
    if that_many:
        minimum, maximum = 0, None
    else:
        minimum, maximum = _count_expr(
            "any number" if count_raw.lower() == "any number of" else count_raw
        )
    binding = Binding("searched_cards", ValueType.ENTITY_SET, may_be_empty=minimum == 0)
    destination = (
        "self_hand"
        if match.group("destination").lower() == "into your hand"
        else "self_bench"
    )
    if that_many:
        choose_amount: Any = ValueExpr(
            "chosen_count",
            ValueType.INT,
            (_int(0), ValueExpr("previous_effect_count", ValueType.INT, ())),
        )
    elif maximum is not None and minimum == maximum:
        choose_amount = _int(maximum)
    else:
        choose_amount = ValueExpr(
            "chosen_count",
            ValueType.INT,
            (
                _int(minimum),
                _int(maximum) if maximum is not None else _str("unbounded"),
            ),
        )
    choose = PerformNode(
        Operation(
            kind=OperationKind.LOOK_AT_CARDS,
            source="self_deck",
            amount=choose_amount,
            parameters=(("filter", _card_filter(match.group("filter"))),),
        ),
        bind=binding,
    )
    move = _perform(
        OperationKind.MOVE_CARDS,
        source="self_deck",
        destination=destination,
        target=VarRef(binding.name, binding.value_type),
    )
    body = _sequence(
        choose,
        _perform(
            OperationKind.REVEAL_CARDS,
            target=VarRef(binding.name, binding.value_type),
        )
        if match.group("reveal")
        else None,
        move,
        _perform(OperationKind.SHUFFLE_ZONE, target="self_deck")
        if match.group("shuffle")
        else None,
    )
    if optional:
        body = OptionalNode(Chooser.SELF, body)
    return ExactParse("search_deck", body)

def _parse_search_attach(text: str) -> ExactParse | None:
    heads_form = re.fullmatch(
        r"Search your deck for an amount of (?P<filter>Basic Energy) up to the "
        r"number of heads and attach (?:it|them) to (?P<target>[^.]+?)"
        r"(?: in any way you like)?\.(?P<shuffle> Then, shuffle your deck\.)?",
        text,
        re.I,
    )
    if heads_form:
        target = _target_phrase(heads_form.group("target"))
        if target is None:
            return None
        binding = Binding("searched_energy", ValueType.ENTITY_SET, may_be_empty=True)
        return ExactParse(
            "search_and_attach_per_heads",
            _sequence(
                _perform(
                    OperationKind.LOOK_AT_CARDS,
                    source="self_deck",
                    amount=ValueExpr(
                        "chosen_count",
                        ValueType.INT,
                        (
                            _int(0),
                            ValueExpr(
                                "random_result_field",
                                ValueType.INT,
                                (
                                    VarRef("coin_result", ValueType.STRUCTURED_RESULT),
                                    _str("heads"),
                                ),
                            ),
                        ),
                    ),
                    parameters=(("filter", _card_filter(heads_form.group("filter"))),),
                    bind=binding,
                ),
                _perform(
                    OperationKind.ATTACH_CARD,
                    source="self_deck",
                    target=target,
                    amount=ValueExpr(
                        "cardinality",
                        ValueType.INT,
                        (VarRef(binding.name, binding.value_type),),
                    ),
                    parameters=(("cards", VarRef(binding.name, binding.value_type)),),
                ),
                _perform(OperationKind.SHUFFLE_ZONE, target="self_deck")
                if heads_form.group("shuffle")
                else None,
            ),
        )
    match = re.fullmatch(
        r"Search your deck for (?P<count>up to \d+|a|an|\d+) "
        r"(?P<filter>.+?) and attach (?:it|them) to "
        r"(?P<target>.+?)(?: in any way you like)?\.(?P<shuffle> Then, shuffle your deck\.)?",
        text,
        re.I,
    )
    if not match:
        return None
    amount, minimum, maximum = _amount_semantics(match.group("count"))
    target = _target_phrase(match.group("target"))
    if target is None:
        return None
    binding = Binding("searched_energy", ValueType.ENTITY_SET, may_be_empty=minimum == 0)
    choose = _perform(
        OperationKind.LOOK_AT_CARDS,
        source="self_deck",
        amount=amount,
        parameters=(("filter", _card_filter(match.group("filter"))),),
        bind=binding,
    )
    attach = _perform(
        OperationKind.ATTACH_CARD,
        source="self_deck",
        target=target,
        amount=ValueExpr(
            "cardinality",
            ValueType.INT,
            (VarRef(binding.name, binding.value_type),),
        ),
        parameters=(
            ("cards", VarRef(binding.name, binding.value_type)),
            (
                "distribution",
                _str("any_way" if "any way you like" in text.lower() else "single_target"),
            ),
        ),
    )
    return ExactParse(
        "search_and_attach",
        _sequence(
            choose,
            attach,
            _perform(OperationKind.SHUFFLE_ZONE, target="self_deck")
            if match.group("shuffle")
            else None,
        ),
    )

def _parse_search_to_discard(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Search your deck for (?P<count>up to \d+|a|an|\d+) "
        r"(?P<filter>.+?) and discard (?:it|them)\."
        r"(?P<shuffle> Then, shuffle your deck\.)?",
        text,
        re.I,
    )
    if not match:
        return None
    amount, minimum, maximum = _amount_semantics(match.group("count"))
    binding = Binding("searched_cards", ValueType.ENTITY_SET, may_be_empty=minimum == 0)
    return ExactParse(
        "search_to_discard",
        _sequence(
            _perform(
                OperationKind.LOOK_AT_CARDS,
                source="self_deck",
                amount=amount,
                parameters=(("filter", _card_filter(match.group("filter"))),),
                bind=binding,
            ),
            _perform(
                OperationKind.MOVE_CARDS,
                source="self_deck",
                destination="self_discard",
                target=VarRef(binding.name, binding.value_type),
                amount=ValueExpr(
                    "cardinality",
                    ValueType.INT,
                    (VarRef(binding.name, binding.value_type),),
                ),
            ),
            _perform(OperationKind.SHUFFLE_ZONE, target="self_deck")
            if match.group("shuffle")
            else None,
        ),
    )

def _amount_semantics(raw: str) -> tuple[Any, int, int | None]:
    minimum, maximum = _count_expr(raw)
    if maximum is None:
        amount: Any = ValueExpr("all_matching", ValueType.INT, ())
    elif minimum == maximum:
        amount = _int(minimum)
    else:
        amount = ValueExpr("chosen_count_up_to", ValueType.INT, (_int(maximum),))
    return amount, minimum, maximum

def _parse_attach(text: str) -> ExactParse | None:
    optional = text.lower().startswith("you may ")
    value = text[8:] if optional else text
    heads = re.fullmatch(
        r"Attach an amount of (?P<filter>Basic Energy) up to the number of heads "
        r"from (?P<source>your hand|your discard pile) to (?P<target>.+?)"
        r"(?: in any way you like)?\.",
        value,
        re.I,
    )
    if heads:
        target = _target_phrase(heads.group("target"))
        if target is None:
            return None
        node = _perform(
            OperationKind.ATTACH_CARD,
            source=(
                "self_hand"
                if heads.group("source").lower() == "your hand"
                else "self_discard"
            ),
            target=target,
            amount=ValueExpr(
                "random_result_field",
                ValueType.INT,
                (VarRef("coin_result", ValueType.STRUCTURED_RESULT), _str("heads")),
            ),
            parameters=(
                ("filter", _card_filter(heads.group("filter"))),
                ("distribution", _str("any_way")),
            ),
        )
        return ExactParse(
            "attach_energy_per_heads_optional" if optional else "attach_energy_per_heads",
            OptionalNode(Chooser.SELF, node) if optional else node,
        )
    match = re.fullmatch(
        r"Attach (?P<count>up to \d+|any number of|a|an|\d+) "
        r"(?P<filter>(?:.+? )?Energy cards?) from (?P<source>your hand|your discard pile) "
        r"to (?P<target>.+?)(?: in any way you like)?\.",
        value,
        re.I,
    )
    if not match:
        return None
    count_raw = match.group("count")
    if count_raw.lower() == "any number of":
        count_raw = "any number"
    amount, minimum, maximum = _amount_semantics(count_raw)
    target = _target_phrase(match.group("target"))
    if target is None:
        return None
    node = _perform(
        OperationKind.ATTACH_CARD,
        source=(
            "self_hand"
            if match.group("source").lower() == "your hand"
            else "self_discard"
        ),
        target=target,
        amount=amount,
        parameters=(
            ("filter", _card_filter(match.group("filter"))),
            ("minimum", _int(minimum)),
            ("maximum", _int(maximum) if maximum is not None else _str("unbounded")),
            (
                "distribution",
                _str("any_way" if "any way you like" in value.lower() else "single_target"),
            ),
        ),
    )
    return ExactParse(
        "attach_energy_optional" if optional else "attach_energy",
        OptionalNode(Chooser.SELF, node) if optional else node,
    )

def _parse_move_energy(text: str) -> ExactParse | None:
    optional = text.lower().startswith("you may ")
    value = text[8:] if optional else text
    match = re.fullmatch(
        r"Move (?P<count>an?|\d+|up to \d+|all|any amount of|any number of) "
        r"(?P<filter>(?:Basic )?(?:\{[A-Z]\} )?Energy) "
        r"from (?P<rest>[^.]+?)(?: in any way you like)?\.",
        value,
        re.I,
    )
    if not match:
        return None
    # The source phrase may itself contain " to " ("the Pokemon you moved to
    # your Bench"), so try every split point until both endpoints resolve.
    rest = match.group("rest")
    source: Any = None
    target: Any = None
    pieces = rest.split(" to ")
    for split_at in range(1, len(pieces)):
        source_raw = " to ".join(pieces[:split_at])
        target_raw = " to ".join(pieces[split_at:])
        candidate_source = _source_zone(source_raw)
        if candidate_source is None:
            candidate_source = _target_phrase(source_raw)
        candidate_target = _target_phrase(target_raw)
        if candidate_source is not None and candidate_target is not None:
            source, target = candidate_source, candidate_target
            break
    if source is None or target is None:
        return None
    amount, minimum, maximum = _amount_semantics(match.group("count"))
    node = _perform(
        OperationKind.MOVE_ATTACHMENT,
        source=source,
        destination=target,
        amount=amount,
        parameters=(
            ("filter", _card_filter(match.group("filter"))),
            ("minimum", _int(minimum)),
            ("maximum", _int(maximum) if maximum is not None else _str("unbounded")),
        ),
    )
    return ExactParse(
        "move_energy_optional" if optional else "move_energy",
        OptionalNode(Chooser.SELF, node) if optional else node,
    )

def _parse_damage_counters(text: str) -> ExactParse | None:
    optional = text.lower().startswith("you may ")
    if optional:
        text = text[8:]
        text = text[0].upper() + text[1:]
    parsed = _parse_damage_counters_inner(text)
    if parsed is None or not optional:
        return parsed
    return ExactParse(
        f"{parsed.rule}_optional", OptionalNode(Chooser.SELF, parsed.body)
    )

def _parse_damage_counters_inner(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"(?:Put|Place) (?P<count>\d+) (?P<modifier>more )?damage counters? on (?P<target>.+?)"
        r"(?: in any way you like)?"
        r"(?: for each (?P<per>.+?))?"
        r"(?P<instead> instead of \d+)?\.",
        text,
        re.I,
    )
    if match:
        target = _target_phrase(match.group("target"))
        if target is None:
            return None
        amount: Any = _int(int(match.group("count")))
        if match.group("per"):
            count = _quantity_for_each(match.group("per"))
            if count is None:
                return None
            amount = ValueExpr("multiply", ValueType.INT, (amount, count))
        any_way = "any way you like" in text.lower()
        parameters: tuple[tuple[str, Any], ...] = (
            (
                "counter_mode",
                _str("additional" if match.group("modifier") else "place"),
            ),
            ("distribution", _str("any_way" if any_way else "per_target")),
        )
        if any_way:
            parameters = parameters + (("chooser", _str("self")),)
        if match.groupdict().get("instead"):
            parameters = parameters + (("replaces", _str("default_amount")),)
        return ExactParse(
            "place_damage_counters",
            _perform(
                OperationKind.PLACE_DAMAGE_COUNTERS,
                target=target,
                amount=amount,
                parameters=parameters,
            ),
        )
    match = re.fullmatch(
        r"(?:Put|Place) damage counters on (?P<target>.+?) until its remaining "
        r"HP is (?P<hp>\d+)\.",
        text,
        re.I,
    )
    if match:
        target = _target_phrase(match.group("target"))
        if target is None:
            return None
        return ExactParse(
            "place_damage_counters_until_hp",
            _perform(
                OperationKind.PLACE_DAMAGE_COUNTERS,
                target=target,
                amount=ValueExpr(
                    "counters_until_remaining_hp",
                    ValueType.INT,
                    (target, _int(int(match.group("hp")))),
                ),
            ),
        )
    match = re.fullmatch(
        r"Move all damage counters from (?P<source>.+?) to (?P<target>.+?)\.",
        text,
        re.I,
    )
    if match:
        source = _target_phrase(match.group("source"))
        target = _target_phrase(match.group("target"))
        if source is None or target is None:
            return None
        return ExactParse(
            "move_damage_counters",
            _perform(
                OperationKind.MOVE_DAMAGE_COUNTERS,
                source=source,
                destination=target,
                amount=ValueExpr("all_damage_counters", ValueType.INT, (source,)),
            ),
        )
    match = re.fullmatch(
        r"Move (?P<count>\d+|a|up to \d+|any number of|any amount of) damage "
        r"counters? (?:from|on) (?P<source>.+?) to (?P<target>.+?)"
        r"(?: in any way you like)?\.",
        text,
        re.I,
    )
    if match:
        source = _target_phrase(match.group("source"))
        target = _target_phrase(match.group("target"))
        if source is None or target is None:
            return None
        amount, minimum, maximum = _amount_semantics(
            "any number"
            if match.group("count").lower() in {"any number of", "any amount of"}
            else match.group("count")
        )
        return ExactParse(
            "move_damage_counters_counted",
            _perform(
                OperationKind.MOVE_DAMAGE_COUNTERS,
                source=source,
                destination=target,
                amount=amount,
                parameters=(
                    ("minimum", _int(minimum)),
                    ("maximum", _int(maximum) if maximum is not None else _str("unbounded")),
                ),
            ),
        )
    return None

def _parse_card_movement(text: str) -> ExactParse | None:
    optional = text.lower().startswith("you may ")
    value = text[8:] if optional else text
    heads_count = re.fullmatch(
        r"Put a number of cards up to the number of heads from your discard "
        r"pile into your hand\.",
        value,
        re.I,
    )
    if heads_count:
        node = _perform(
            OperationKind.MOVE_CARDS,
            source="self_discard",
            destination="self_hand",
            amount=ValueExpr(
                "chosen_count",
                ValueType.INT,
                (
                    _int(0),
                    ValueExpr(
                        "random_result_field",
                        ValueType.INT,
                        (
                            VarRef("coin_result", ValueType.STRUCTURED_RESULT),
                            _str("heads"),
                        ),
                    ),
                ),
            ),
        )
        return ExactParse(
            "recover_cards_per_heads_optional" if optional else "recover_cards_per_heads",
            OptionalNode(Chooser.SELF, node) if optional else node,
        )
    modal = re.fullmatch(
        r"Put a (?P<first>[^.]+?) or an? (?P<second>[^.]+?) from your discard "
        r"pile into your hand\.",
        value,
        re.I,
    )
    if modal:
        chosen = Binding("recovered_card", ValueType.CARD)
        node = _sequence(
            ChooseNode(
                chosen,
                TargetSpec(
                    Chooser.SELF,
                    1,
                    1,
                    _entity(
                        EntityKind.CARD,
                        owner="self",
                        zones=("discard",),
                        constraints=(
                            Predicate(
                                "or",
                                (
                                    Predicate(
                                        "matches_filter",
                                        (_card_filter(modal.group("first")),),
                                    ),
                                    Predicate(
                                        "matches_filter",
                                        (_card_filter(modal.group("second")),),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
            _perform(
                OperationKind.MOVE_CARDS,
                source="self_discard",
                destination="self_hand",
                target=VarRef(chosen.name, chosen.value_type),
                amount=_int(1),
            ),
        )
        return ExactParse(
            "modal_recover_card_optional" if optional else "modal_recover_card",
            OptionalNode(Chooser.SELF, node) if optional else node,
        )
    match = re.fullmatch(
        r"Put (?P<count>up to \d+|a|an|\d+)?\s*"
        r"(?P<combo>in any combination of )?(?P<filter>.+?) from "
        r"(?P<source>your discard pile) (?P<destination>into your hand|onto your Bench)\."
        r"(?: \(Pokemon \{ex\}[^)]*\))?",
        value,
        re.I,
    )
    if match:
        count = match.group("count") or "a"
        amount, minimum, maximum = _amount_semantics(count)
        card_query = (
            _combination_filter(match.group("filter"))
            if match.group("combo")
            else _card_filter(match.group("filter"))
        )
        node = _perform(
            OperationKind.MOVE_CARDS,
            source="self_discard",
            destination=(
                "self_hand"
                if match.group("destination").lower() == "into your hand"
                else "self_bench"
            ),
            amount=amount,
            parameters=(
                ("filter", card_query),
                ("minimum", _int(minimum)),
                ("maximum", _int(maximum) if maximum is not None else _str("unbounded")),
            ),
        )
        return ExactParse(
            "recover_cards_optional" if optional else "recover_cards",
            OptionalNode(Chooser.SELF, node) if optional else node,
        )
    if re.fullmatch(r"Put this Pokemon and all attached cards into your hand\.", value, re.I):
        node = _perform(
            OperationKind.MOVE_CARDS,
            source="self_in_play",
            destination="self_hand",
            target="source_pokemon_with_attachments",
            amount=ValueExpr("source_and_all_attachments", ValueType.INT, ()),
        )
        return ExactParse(
            "return_source_to_hand_optional" if optional else "return_source_to_hand",
            OptionalNode(Chooser.SELF, node) if optional else node,
        )
    match = re.fullmatch(
        r"Put (?P<count>an?|\d+|all) Energy attached to this Pokemon into your hand\.",
        value,
        re.I,
    )
    if match:
        amount, _, _ = _amount_semantics(match.group("count"))
        node = _perform(
            OperationKind.MOVE_CARDS,
            source="source_pokemon_attachments",
            destination="self_hand",
            amount=amount,
            parameters=(("filter", _card_filter("Energy card")),),
        )
        return ExactParse(
            "return_attached_energy_optional" if optional else "return_attached_energy",
            OptionalNode(Chooser.SELF, node) if optional else node,
        )
    match = re.fullmatch(
        r"(?:Shuffle|Put) (?:this Pokemon|it) and all attached cards "
        r"(?P<destination>into your deck|on the bottom of your deck)\.",
        value,
        re.I,
    )
    if match:
        destination = (
            "self_deck"
            if match.group("destination").lower() == "into your deck"
            else "self_deck_bottom"
        )
        node = _perform(
            OperationKind.MOVE_CARDS,
            source="self_in_play",
            destination=destination,
            target="source_pokemon_with_attachments",
            amount=ValueExpr("source_and_all_attachments", ValueType.INT, ()),
        )
        if destination == "self_deck":
            node = _sequence(
                node,
                _perform(OperationKind.SHUFFLE_ZONE, target="self_deck"),
            )
        return ExactParse(
            "move_source_with_attachments_optional" if optional else "move_source_with_attachments",
            OptionalNode(Chooser.SELF, node) if optional else node,
        )
    if re.fullmatch(r"Discard this Pokemon and all attached cards\.", value, re.I):
        node = _perform(
            OperationKind.MOVE_CARDS,
            source="self_in_play",
            destination="self_discard",
            target="source_pokemon_with_attachments",
            amount=ValueExpr("source_and_all_attachments", ValueType.INT, ()),
        )
        return ExactParse("discard_source_with_attachments", node)
    match = re.fullmatch(
        r"Put (?P<count>an?|\d+|all) (?P<filter>.*?)Energy attached to "
        r"(?P<target>.+?) into (?P<owner>your|their) hand\.",
        value,
        re.I,
    )
    if match:
        target = _target_phrase(match.group("target"))
        if target is None:
            return None
        amount, _, _ = _amount_semantics(match.group("count"))
        destination = "self_hand" if match.group("owner").lower() == "your" else "opponent_hand"
        node = _perform(
            OperationKind.MOVE_CARDS,
            source=target,
            destination=destination,
            amount=amount,
            parameters=(
                ("filter", _card_filter(f"{match.group('filter')}Energy card")),
                ("source_kind", _str("attachments")),
            ),
        )
        return ExactParse(
            "return_attached_energy_optional" if optional else "return_attached_energy",
            OptionalNode(Chooser.SELF, node) if optional else node,
        )
    match = re.fullmatch(
        r"Put 1 of your (?P<benched>Benched )?Pokemon and "
        r"(?:all attached cards|every card attached to it) into your hand\.",
        value,
        re.I,
    )
    if match:
        returned = Binding("returned_pokemon", ValueType.POKEMON)
        target = TargetSpec(
            Chooser.SELF,
            1,
            1,
            _entity(
                EntityKind.POKEMON,
                owner="self",
                zones=("bench",) if match.group("benched") else ("in_play",),
            ),
        )
        if "every card attached to it" in value.lower():
            node = _sequence(
                ChooseNode(returned, target),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_in_play",
                    destination="self_hand",
                    target=VarRef(returned.name, returned.value_type),
                    amount=_int(1),
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source=VarRef(returned.name, returned.value_type),
                    destination="self_hand",
                    amount=ValueExpr("all_matching", ValueType.INT, ()),
                    parameters=(("selection", _str("attachments")),),
                ),
            )
        else:
            # Preserve the established corpus representation for the printed
            # "all attached cards" wording.
            node = _sequence(
                PerformNode(
                    Operation(
                        kind=OperationKind.MOVE_CARDS,
                        source="self_in_play",
                        destination="self_hand",
                        target=target,
                        amount=_int(1),
                    ),
                    bind=returned,
                ),
                _perform(
                    OperationKind.MOVE_CARDS,
                    source=VarRef(returned.name, returned.value_type),
                    destination="self_hand",
                    amount=ValueExpr("all_matching", ValueType.INT, ()),
                    parameters=(("selection", _str("attachments")),),
                ),
            )
        return ExactParse(
            "return_pokemon_to_hand_optional" if optional else "return_pokemon_to_hand",
            OptionalNode(Chooser.SELF, node) if optional else node,
        )
    match = re.fullmatch(
        r"Shuffle (?P<target>that Pokemon|those Pokemon) and all attached cards "
        r"into (?P<owner>their|your opponent's) deck\.",
        value,
        re.I,
    )
    if match:
        node = _sequence(
            _perform(
                OperationKind.MOVE_CARDS,
                source="opponent_in_play",
                destination="opponent_deck",
                target=VarRef("chosen_pokemon", ValueType.ANY),
                amount=ValueExpr("target_and_all_attachments", ValueType.INT, ()),
            ),
            _perform(OperationKind.SHUFFLE_ZONE, target="opponent_deck"),
        )
        return ExactParse("shuffle_referenced_pokemon_into_deck", node)
    match = re.fullmatch(
        r"Put this Pokemon into your hand\."
        r"(?: \(Discard all cards attached to this Pokemon\.\))?",
        value,
        re.I,
    )
    if match:
        node = _perform(
            OperationKind.MOVE_CARDS,
            source="self_in_play",
            destination="self_hand",
            target="source_pokemon",
            amount=_int(1),
            parameters=(("attachments", _str("discard")),),
        )
        return ExactParse(
            "return_source_only_to_hand_optional" if optional else "return_source_only_to_hand",
            OptionalNode(Chooser.SELF, node) if optional else node,
        )
    return None

def _parse_look_and_reorder(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Look at the top (?P<count>\d+|card) cards? of "
        r"(?P<owner>your|your opponent's) deck and put them back in any order\.",
        text,
        re.I,
    )
    if match:
        count = 1 if match.group("count").lower() == "card" else int(match.group("count"))
        owner = "self" if match.group("owner").lower() == "your" else "opponent"
        return ExactParse(
            "look_and_reorder_deck_top",
            _sequence(
                _perform(
                    OperationKind.LOOK_AT_CARDS,
                    source=f"{owner}_deck_top",
                    amount=_int(count),
                ),
                _perform(
                    OperationKind.REORDER_ZONE,
                    target=f"{owner}_deck_top",
                    amount=_int(count),
                    parameters=(("chooser", _str("self")),),
                ),
            ),
        )
    match = re.fullmatch(
        r"Look at the top card of your deck\. You may discard that card\.",
        text,
        re.I,
    )
    if match:
        binding = Binding("looked_at_card", ValueType.CARD)
        return ExactParse(
            "look_top_optional_discard",
            _sequence(
                _perform(
                    OperationKind.LOOK_AT_CARDS,
                    source="self_deck_top",
                    amount=_int(1),
                    bind=binding,
                ),
                OptionalNode(
                    Chooser.SELF,
                    _perform(
                        OperationKind.MOVE_CARDS,
                        source="self_deck_top",
                        destination="self_discard",
                        target=VarRef(binding.name, binding.value_type),
                        amount=_int(1),
                    ),
                ),
            ),
        )
    return None

def _parse_copy_attack(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"Choose 1 of (?P<source>[^.]+?)'s attacks and use it as this attack\.",
        text,
        re.I,
    )
    if not match:
        return None
    holder = match.group("source").lower().replace("pokémon", "pokemon").replace("’", "'")
    owner = "opponent" if "opponent" in holder else "self"
    traits: list[str] = []
    zones: tuple[str, ...] = ()
    if "active" in holder:
        traits.append("source:active_pokemon")
        zones = ("active",)
    if "benched" in holder:
        traits.append("source:benched_pokemon")
        zones = ("bench",)
    holder_traits, holder_constraints = _pokemon_descriptor_traits(
        re.sub(
            r"your opponent's|your|active|benched|pokemon", " ", holder
        ).strip()
    )
    binding = Binding("chosen_attack", ValueType.ATTACK)
    return ExactParse(
        "invoke_chosen_attack",
        _sequence(
            ChooseNode(
                binding,
                TargetSpec(
                    Chooser.SELF,
                    1,
                    1,
                    _entity(
                        EntityKind.ATTACK,
                        owner=owner,
                        zones=zones,
                        traits=tuple(traits + holder_traits),
                        constraints=tuple(holder_constraints),
                    ),
                ),
            ),
            InvokeReferencedEffectNode(
                VarRef(binding.name, binding.value_type),
                mode="use_as_current_attack",
                cost_policy="ignore_referenced_attack_energy_cost",
                source_context_policy="current_attacker",
            ),
        ),
    )

def _parse_prize(text: str) -> ExactParse | None:
    match = re.fullmatch(
        r"(?:Then, )?take (?P<count>\d+|a) (?P<more>more )?Prize cards?\.", text, re.I
    )
    if match:
        count = 1 if match.group("count").lower() == "a" else int(match.group("count"))
        parameters: tuple[tuple[str, Any], ...] = ()
        if match.group("more"):
            parameters = (("mode", _str("additional")),)
        return ExactParse(
            "take_additional_prize" if match.group("more") else "take_prize",
            _perform(
                OperationKind.TAKE_PRIZE_CARDS,
                target="self_player",
                amount=_int(count),
                parameters=parameters,
            ),
        )
    return None

__all__ = ('_damage_node', '_DAMAGE_RE', '_parse_damage', '_parse_status', '_parse_draw', '_parse_heal', '_parse_discard', '_parse_switch', '_parse_search', '_parse_search_attach', '_parse_search_to_discard', '_amount_semantics', '_parse_attach', '_parse_move_energy', '_parse_damage_counters', '_parse_damage_counters_inner', '_parse_card_movement', '_parse_look_and_reorder', '_parse_copy_attack', '_parse_prize')
