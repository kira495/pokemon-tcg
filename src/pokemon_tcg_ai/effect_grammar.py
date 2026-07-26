"""Corpus-oriented exact grammar for printed Pokémon card effects.

This module is deliberately separate from the lexical high-recall detector.
Every successful parse here must account for the complete matched clause with
typed IR values.  Returning ``None`` means "not parsed"; callers must never
promote lexical family guesses to exact coverage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .effect_ir import (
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


@dataclass(frozen=True)
class ExactParse:
    rule: str
    body: Any


def _int(value: int) -> Literal:
    return Literal(value, ValueType.INT)


def _bool(value: bool) -> Literal:
    return Literal(value, ValueType.BOOL)


def _str(value: str) -> Literal:
    return Literal(value, ValueType.STRING)


def _perform(
    kind: OperationKind,
    *,
    target: Any = None,
    amount: Any = None,
    source: Any = None,
    destination: Any = None,
    parameters: tuple[tuple[str, Any], ...] = (),
    bind: Binding | None = None,
) -> PerformNode:
    return PerformNode(
        Operation(
            kind=kind,
            target=target,
            amount=amount,
            source=source,
            destination=destination,
            parameters=parameters,
        ),
        bind=bind,
    )


def _sequence(*nodes: Any) -> Any:
    flattened: list[Any] = []
    for node in nodes:
        if node is None:
            continue
        if isinstance(node, SequenceNode):
            flattened.extend(node.children)
        else:
            flattened.append(node)
    if len(flattened) == 1:
        return flattened[0]
    return SequenceNode(tuple(flattened))


def _slug(value: str) -> str:
    value = value.lower().replace("’", "'").replace("pokémon", "pokemon")
    value = re.sub(r"[“”\"']", "", value)
    value = re.sub(r"\{([^}]+)\}", r"\1", value)
    value = re.sub(r"[^a-z0-9]+", "_", value).strip("_")
    return value


def _count_expr(raw: str) -> tuple[int, int | None]:
    value = raw.lower().strip()
    if value in {"a", "an", "1", "one"}:
        return 1, 1
    if value == "all" or value in {
        "any amount",
        "any amount of",
        "any number",
        "any number of",
    }:
        return 0, None
    match = re.fullmatch(r"up to (\d+)", value)
    if match:
        return 0, int(match.group(1))
    match = re.fullmatch(r"(\d+)", value)
    if match:
        number = int(match.group(1))
        return number, number
    raise ValueError(f"unsupported count expression: {raw!r}")


def _entity(
    kind: EntityKind,
    *,
    owner: str = "any",
    zones: tuple[str, ...] = (),
    traits: tuple[str, ...] = (),
    constraints: tuple[Predicate, ...] = (),
) -> EntityQuery:
    return EntityQuery(kind, owner, zones, traits, constraints)


_ENERGY_TYPES = {
    "G": "grass",
    "R": "fire",
    "W": "water",
    "L": "lightning",
    "P": "psychic",
    "F": "fighting",
    "D": "darkness",
    "M": "metal",
    "C": "colorless",
}


def _card_filter(raw: str) -> EntityQuery:
    """Parse the noun phrase following ``search ... for`` or ``discard``."""

    phrase = raw.strip().rstrip(".,")
    lower = phrase.lower().replace("pokémon", "pokemon").replace("’", "'")
    traits: list[str] = []
    constraints: list[Predicate] = []

    for symbol, energy_type in _ENERGY_TYPES.items():
        if f"{{{symbol.lower()}}}" in lower:
            traits.append(f"energy_type:{energy_type}")
    if "basic energy" in lower:
        traits.extend(("category:energy", "energy_class:basic"))
    elif "special energy" in lower:
        traits.extend(("category:energy", "energy_class:special"))
    elif re.search(r"\benergy cards?\b|\benergy\b", lower):
        traits.append("category:energy")

    if "basic pokemon" in lower:
        traits.extend(("category:pokemon", "stage:basic"))
    elif "stage 1 pokemon" in lower:
        traits.extend(("category:pokemon", "stage:stage_1"))
    elif "stage 2 pokemon" in lower:
        traits.extend(("category:pokemon", "stage:stage_2"))
    elif "evolution pokemon" in lower:
        traits.extend(("category:pokemon", "stage:evolution"))
    elif "pokemon" in lower:
        traits.append("category:pokemon")

    categories = {
        "item": "category:item",
        "pokemon tool": "category:pokemon_tool",
        "supporter": "category:supporter",
        "stadium": "category:stadium",
        "trainer": "category:trainer",
    }
    for needle, trait in categories.items():
        if re.search(rf"\b{re.escape(needle)} cards?\b", lower):
            traits.append(trait)

    if "pokemon ex" in lower or "{ex}" in lower:
        traits.append("rule_box:ex")
    if "pokemon v" in lower or "{v}" in lower:
        traits.append("rule_box:v")
    if "tera pokemon" in lower:
        traits.append("trait:tera")
    if "future pokemon" in lower:
        traits.append("trait:future")
    if "ancient pokemon" in lower:
        traits.append("trait:ancient")
    if "team rocket's pokemon" in lower:
        traits.append("owner_group:team_rocket")

    quoted = re.findall(r"[“\"]([^”\"]+)[”\"]", phrase)
    for value in quoted:
        constraints.append(Predicate("name_contains", (_str(value),)))

    named = re.match(
        r"(?:(?:basic|stage [12]|up to \d+|any number of)\s+)?"
        r"(.+?)\s+(?:cards?|pokemon)$",
        lower,
    )
    generic_words = {
        "a",
        "an",
        "any",
        "basic",
        "card",
        "cards",
        "energy",
        "evolution",
        "item",
        "pokemon",
        "special",
        "stage 1",
        "stage 2",
        "stadium",
        "supporter",
        "trainer",
        "tool",
    }
    if named:
        candidate = named.group(1).strip()
        if candidate not in generic_words and not candidate.startswith("{"):
            constraints.append(Predicate("name_or_group", (_str(_slug(candidate)),)))

    hp_cap = re.search(r"with (\d+) hp or less", lower)
    if hp_cap:
        constraints.append(
            Predicate(
                "compare",
                (
                    ValueExpr("maximum_hp", ValueType.INT, ("candidate",)),
                    _str("<="),
                    _int(int(hp_cap.group(1))),
                ),
            )
        )
    if "of different types" in lower:
        constraints.append(Predicate("distinct_energy_types", ()))
    if re.search(r"that (?:doesn't|don't) have a rule box", lower):
        constraints.append(
            Predicate("not", (Predicate("has_trait", ("candidate", _str("rule_box:any"))),))
        )
    if re.search(r"that (?:has|have) an ability", lower):
        constraints.append(Predicate("has_capability", ("candidate", _str("ability"))))
    if re.search(r"that (?:has|have) no abilities", lower):
        constraints.append(
            Predicate("not", (Predicate("has_capability", ("candidate", _str("ability"))),))
        )

    if not traits and not constraints:
        bare = re.sub(
            r"^(?:a|an|any|1|one|up to \d+|\d+|any number of)\s+", "", lower
        ).strip()
        bare = re.sub(r"\s+(?:cards?)$", "", bare).strip()
        if bare and bare not in generic_words and not bare.startswith("{"):
            names = re.split(r",? or |,? and |, ", bare)
            name_predicates = tuple(
                Predicate("name_or_group", (_str(_slug(item.strip())),))
                for item in names
                if item.strip() and item.strip() not in generic_words
            )
            if len(name_predicates) == 1:
                constraints.append(name_predicates[0])
            elif name_predicates:
                constraints.append(Predicate("or", name_predicates))

    if not traits:
        traits.append("category:any_card")
    return _entity(
        EntityKind.CARD,
        traits=tuple(dict.fromkeys(traits)),
        constraints=tuple(constraints),
    )


def _source_zone(raw: str) -> Any:
    phrase = raw.lower().replace("pokémon", "pokemon").replace("’", "'").strip()
    mappings = (
        ("1 of your opponent's pokemon", "selected_opponent_pokemon_attachments"),
        ("all of your opponent's pokemon", "all_opponent_pokemon_attachments"),
        ("among your pokemon", "all_self_pokemon_attachments"),
        ("your pokemon", "all_self_pokemon_attachments"),
        ("this pokemon", "source_pokemon_attachments"),
        ("your opponent's active pokemon", "opponent_active_attachments"),
        ("your active pokemon", "self_active_attachments"),
        ("your benched pokemon", "self_benched_pokemon_attachments"),
        ("your pokemon", "self_pokemon_attachments"),
        ("their pokemon", "opponent_pokemon_attachments"),
        ("your opponent's pokemon", "opponent_pokemon_attachments"),
        ("your opponent's hand", "opponent_hand"),
        ("your hand", "self_hand"),
        ("your opponent's deck", "opponent_deck"),
        ("your deck", "self_deck"),
        ("your discard pile", "self_discard"),
        ("their discard pile", "opponent_discard"),
        ("in play", "stadium_zone"),
        ("the attacking pokemon", "attacking_pokemon_attachments"),
        ("that pokemon", "previously_referenced_pokemon_attachments"),
        ("those pokemon", "previously_referenced_pokemon_attachments"),
    )
    for needle, result in mappings:
        if phrase == needle:
            return result
    if re.fullmatch(r"your opponent's active pokemon(?: \{ex\})?", phrase):
        return "opponent_active_attachments"
    return None


def _target_phrase(raw: str) -> Any:
    if "." in raw:
        # A period means a lazy capture group swallowed a sentence boundary;
        # never build a target from cross-sentence text.
        return None
    phrase = raw.lower().replace("pokémon", "pokemon").replace("’", "'").strip()
    direct = {
        "this pokemon": "source_pokemon",
        "it": "source_pokemon",
        "your active pokemon": "self_active",
        "your opponent's active pokemon": "opponent_active",
        "the defending pokemon": "defending_pokemon",
        "the attacking pokemon": "attacking_pokemon",
        "that pokemon": "previously_referenced_pokemon",
        "the new active pokemon": "new_opponent_active",
        "the new benched pokemon": "previously_referenced_pokemon",
        "each of your pokemon": "all_self_pokemon",
        "all of your pokemon": "all_self_pokemon",
        "each of your benched pokemon": "all_self_benched_pokemon",
        "each of your opponent's benched pokemon": "all_opponent_benched_pokemon",
        "each of your opponent's pokemon": "all_opponent_pokemon",
        "all of your opponent's pokemon": "all_opponent_pokemon",
        "both active pokemon": "both_active_pokemon",
        "another of your pokemon": "another_self_pokemon",
        "1 of your other pokemon": "another_self_pokemon",
        "the pokemon this card is attached to": "attached_pokemon",
    }
    if phrase in direct:
        return direct[phrase]
    attached = re.fullmatch(r"the (.+?) this card is attached to", phrase)
    if attached:
        return "attached_pokemon"
    if phrase == "the pokemon you moved to your bench":
        return "previously_benched_pokemon"
    each_of_n = re.fullmatch(
        r"each of (?P<count>\d+) of your opponent's (?P<benched>benched )?pokemon",
        phrase,
    )
    if each_of_n:
        count = int(each_of_n.group("count"))
        return TargetSpec(
            Chooser.SELF,
            count,
            count,
            _entity(
                EntityKind.POKEMON,
                owner="opponent",
                zones=("bench",) if each_of_n.group("benched") else ("in_play",),
            ),
        )
    rulebox_each = re.fullmatch(
        r"each of your opponent's pokemon \{ex\}(?P<v> and pokemon \{v\})?",
        phrase,
    )
    if rulebox_each:
        traits = ("rule_box:ex", "rule_box:v") if rulebox_each.group("v") else ("rule_box:ex",)
        return _entity(
            EntityKind.POKEMON, owner="opponent", zones=("in_play",), traits=traits
        )

    match = re.fullmatch(
        r"(?:(\d+|one) of )?(your|your opponent's|their) "
        r"(benched )?pokemon(?: (.+))?",
        phrase,
    )
    if match:
        raw_count = match.group(1)
        count = (
            None
            if raw_count is None
            else 1
            if raw_count == "one"
            else int(raw_count)
        )
        owner = "self" if match.group(2) == "your" else "opponent"
        zones = ("bench",) if match.group(3) else ("in_play",)
        constraints: tuple[Predicate, ...] = ()
        if match.group(4):
            constraints = (Predicate("has_description", (_str(_slug(match.group(4))),)),)
        query = _entity(
            EntityKind.POKEMON,
            owner=owner,
            zones=zones,
            constraints=constraints,
        )
        if count:
            return TargetSpec(Chooser.SELF, count, count, query)
        return query
    generic = re.fullmatch(
        r"(?P<quantifier>each of|all of|each|1 of|2 of|3 of|up to \d+ of)?\s*"
        r"(?P<owner>your opponent's|your|their)?\s*"
        r"(?P<description>.+?) pokemon"
        r"(?P<rulebox> \{ex\}(?: (?:and|or) (?:active )?pokemon \{v\})?| \{v\})?"
        r"(?: \((?P<both>both yours and your opponent's|yours or your opponent's)\))?"
        r"(?P<post> that (?:has|have) .+?)?",
        phrase,
    )
    if generic and generic.group("description").strip().lower() in {
        "your",
        "their",
        "your opponent's",
    }:
        generic = None
    if generic:
        description = generic.group("description").strip()
        owner = (
            "both"
            if generic.group("both")
            else "opponent"
            if generic.group("owner") in {"your opponent's", "their"}
            else "self"
            if generic.group("owner") == "your"
            else "any"
        )
        zones = ("bench",) if "benched" in description else (
            ("active",) if "active" in description else ("in_play",)
        )
        traits: list[str] = []
        constraints: list[Predicate] = []
        descriptors = {
            "basic": "stage:basic",
            "stage 1": "stage:stage_1",
            "stage 2": "stage:stage_2",
            "evolution": "stage:evolution",
            "mega evolution": "trait:mega_evolution",
            "tera": "trait:tera",
            "future": "trait:future",
            "ancient": "trait:ancient",
            "team rocket's": "owner_group:team_rocket",
            "n's": "owner_group:n",
            "iono's": "owner_group:iono",
            "steven's": "owner_group:steven",
            "poisoned": "status:poisoned",
            "burned": "status:burned",
            "confused": "status:confused",
            "pokemon {ex}": "rule_box:ex",
            "pokemon {v}": "rule_box:v",
        }
        for needle, trait in descriptors.items():
            if needle in description:
                traits.append(trait)
        rulebox = (generic.group("rulebox") or "").strip() if "rulebox" in generic.groupdict() else ""
        if rulebox.startswith("{ex}"):
            traits.append("rule_box:ex")
            if "{v}" in rulebox:
                traits.append("rule_box:v")
        elif rulebox == "{v}":
            traits.append("rule_box:v")
        for symbol, energy_type in _ENERGY_TYPES.items():
            if f"{{{symbol.lower()}}}" in description:
                traits.append(f"pokemon_type:{energy_type}")
        post = (generic.groupdict().get("post") or "").strip()
        for clause_text in (description, post):
            if not clause_text:
                continue
            if "any damage counters" in clause_text:
                constraints.append(
                    Predicate(
                        "compare",
                        (
                            ValueExpr("damage_counter_count", ValueType.INT, ("candidate",)),
                            _str(">"),
                            _int(0),
                        ),
                    )
                )
            if "an ability" in clause_text and "has" in clause_text:
                constraints.append(Predicate("has_capability", ("candidate", _str("ability"))))
            hp_left = re.search(r"(\d+) hp or less remaining", clause_text)
            if hp_left:
                constraints.append(
                    Predicate(
                        "compare",
                        (
                            ValueExpr("remaining_hp", ValueType.INT, ("candidate",)),
                            _str("<="),
                            _int(int(hp_left.group(1))),
                        ),
                    )
                )
            named = re.search(r'[“"]([^”"]+)[”"] in (?:its|their) name', clause_text)
            if named:
                constraints.append(Predicate("name_contains", (_str(named.group(1)),)))
            energy_attached = re.search(r"(any|no) energy attached", clause_text)
            if energy_attached:
                constraints.append(
                    Predicate(
                        "attachment_count",
                        (
                            "candidate",
                            _str("energy"),
                            _str("=" if energy_attached.group(1) == "no" else ">"),
                            _int(0),
                        ),
                    )
                )
        quantifier = generic.group("quantifier") or ""
        query = _entity(
            EntityKind.POKEMON,
            owner=owner,
            zones=zones,
            traits=tuple(dict.fromkeys(traits)),
            constraints=tuple(constraints),
        )
        number = re.search(r"\d+", quantifier)
        if number:
            maximum = int(number.group())
            minimum = 0 if quantifier.startswith("up to") else maximum
            return TargetSpec(Chooser.SELF, minimum, maximum, query)
        return query
    return None


def _quantity_for_each(raw: str) -> ValueExpr | None:
    if "." in raw.strip().rstrip("."):
        return None
    phrase = raw.strip().rstrip(".")
    lower = phrase.lower().replace("pokémon", "pokemon").replace("’", "'")
    if lower in {"head", "heads", "tail", "tails"}:
        field = "heads" if lower.startswith("head") else "tails"
        return ValueExpr(
            "random_result_field",
            ValueType.INT,
            (VarRef("coin_result", ValueType.STRUCTURED_RESULT), _str(field)),
        )
    target = _target_phrase(
        re.sub(r"^(?:energy attached to|damage counter on|damage counters on) ", "", lower)
    )
    if lower.startswith("damage counter on ") or lower.startswith("damage counters on "):
        return ValueExpr("damage_counter_count", ValueType.INT, (target or _str(_slug(lower)),))
    if lower.startswith("energy attached to "):
        return ValueExpr("attached_energy_count", ValueType.INT, (target or _str(_slug(lower)),))
    if lower.startswith("{") and " energy attached to " in lower:
        symbol, rest = lower.split(" energy attached to ", 1)
        energy_type = _ENERGY_TYPES.get(symbol.strip("{}").upper(), symbol.strip("{}"))
        return ValueExpr(
            "attached_energy_count",
            ValueType.INT,
            (_target_phrase(rest) or _str(_slug(rest)), _str(str(energy_type))),
        )
    if "retreat cost" in lower:
        return ValueExpr("retreat_cost_units", ValueType.INT, (_str(_slug(lower)),))
    if "prize card" in lower:
        owner = "opponent" if "opponent" in lower else "self"
        state = "remaining" if "remaining" in lower else "taken"
        return ValueExpr(
            "prize_card_count", ValueType.INT, (_str(f"{owner}_prizes"), _str(state))
        )
    if "special condition" in lower:
        return ValueExpr("special_condition_count", ValueType.INT, ("opponent_active",))
    if "card" in lower and ("hand" in lower or "discard pile" in lower):
        owner = "opponent" if "opponent" in lower else "self"
        zone = "hand" if "hand" in lower else "discard"
        query = _card_filter(lower.split(" in ", 1)[0])
        return ValueExpr("card_count", ValueType.INT, (_str(owner), _str(zone), query))
    if "pokemon" in lower:
        owner = "both" if "both yours and your opponent" in lower else (
            "opponent" if "opponent" in lower or "their" in lower else "self"
        )
        zone = "bench" if "bench" in lower else "in_play"
        traits = tuple(
            trait
            for trait in (
                "stage:stage_2" if "stage 2" in lower else "",
                "stage:evolution" if "evolution" in lower else "",
                "trait:ancient" if "ancient" in lower else "",
                "trait:future" if "future" in lower else "",
                "has_attack:round" if "round attack" in lower else "",
            )
            if trait
        )
        return ValueExpr(
            "entity_count",
            ValueType.INT,
            (_entity(EntityKind.POKEMON, owner=owner, zones=(zone,), traits=traits),),
        )
    return None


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
        r"(?P<filter>.+?) from (?P<source>.+?)\.",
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
        r"Put 1 of your (?P<benched>Benched )?Pokemon and all attached cards "
        r"into your hand\.",
        value,
        re.I,
    )
    if match:
        returned = Binding("returned_pokemon", ValueType.POKEMON)
        node = _sequence(
            PerformNode(
                Operation(
                    kind=OperationKind.MOVE_CARDS,
                    source="self_in_play",
                    destination="self_hand",
                    target=TargetSpec(
                        Chooser.SELF,
                        1,
                        1,
                        _entity(
                            EntityKind.POKEMON,
                            owner="self",
                            zones=("bench",) if match.group("benched") else ("in_play",),
                        ),
                    ),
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
        r"When you attach this card from your hand to (?P<target>.+?), "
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
        r"(?P<target>This Pokemon|.+? Pokemon) recovers? from all Special Conditions\.",
        text,
        re.I,
    )
    if match:
        target = _target_phrase(match.group("target"))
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
        first_type = _ENERGY_TYPES.get(
            combo.group("first").strip("{}").upper(), combo.group("first")
        )
        second_type = _ENERGY_TYPES.get(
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
        r"If you can't(?: discard \d+ cards in this way)?, this attack does nothing\.",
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


_CONDITION_SUBJECTS = {
    "this pokemon": "source_pokemon",
    "it": "source_pokemon",
    "this card": "source_card",
    "your opponent's active pokemon": "opponent_active",
    "your active pokemon": "self_active",
    "that pokemon": "previously_referenced_pokemon",
    "the defending pokemon": "defending_pokemon",
    "the attacking pokemon": "attacking_pokemon",
    "the pokemon this card is attached to": "attached_pokemon",
    "the new active pokemon": "new_opponent_active",
}

_STATUS_NAMES = ("burned", "poisoned", "asleep", "confused", "paralyzed")


def _condition_subject(phrase: str) -> Any:
    """Resolve a condition subject to a semantic ref or an EntityQuery."""

    value = phrase.lower().strip()
    if value in _CONDITION_SUBJECTS:
        return _CONDITION_SUBJECTS[value]
    if re.fullmatch(r"the .+? this card is attached to", value):
        return "attached_pokemon"
    quantified = re.fullmatch(
        r"(?:any of )?your (?P<desc>.*?)(?P<bench>benched )?pokemon(?: in play)?",
        value,
    )
    if quantified:
        description = f"{quantified.group('desc') or ''}".strip()
        traits, constraints = _pokemon_descriptor_traits(description)
        return _entity(
            EntityKind.POKEMON,
            owner="self",
            zones=("bench",) if quantified.group("bench") else ("in_play",),
            traits=tuple(traits),
            constraints=tuple(constraints),
        )
    named = re.fullmatch(r"(?:any of )?your benched (?P<name>[a-z0-9'\- ]+)", value)
    if named and "pokemon" not in named.group("name"):
        return _entity(
            EntityKind.POKEMON,
            owner="self",
            zones=("bench",),
            constraints=(Predicate("name_or_group", (_str(_slug(named.group("name"))),)),),
        )
    return None


def _pokemon_descriptor_traits(description: str) -> tuple[list[str], list[Predicate]]:
    """Extract trait slugs and constraints from a Pokémon noun-phrase description."""

    lower = description.lower().replace("pokémon", "pokemon").replace("’", "'")
    traits: list[str] = []
    constraints: list[Predicate] = []
    descriptors = {
        "basic": "stage:basic",
        "stage 1": "stage:stage_1",
        "stage 2": "stage:stage_2",
        "mega evolution": "trait:mega_evolution",
        "tera": "trait:tera",
        "future": "trait:future",
        "ancient": "trait:ancient",
        "team rocket's": "owner_group:team_rocket",
        "pokemon {ex}": "rule_box:ex",
        "pokemon {v}": "rule_box:v",
    }
    for needle, trait in descriptors.items():
        if needle in lower:
            traits.append(trait)
    if "evolution" in lower and "mega evolution" not in lower:
        traits.append("stage:evolution")
    if "{ex}" in lower and "rule_box:ex" not in traits:
        traits.append("rule_box:ex")
    if "{v}" in lower and "rule_box:v" not in traits:
        traits.append("rule_box:v")
    for symbol, energy_type in _ENERGY_TYPES.items():
        if f"{{{symbol.lower()}}}" in lower:
            traits.append(f"pokemon_type:{energy_type}")
    owner_group = re.search(r"\b([a-z]+)'s\b", lower)
    if owner_group and owner_group.group(1) not in {"rocket", "opponent"}:
        trait = f"owner_group:{owner_group.group(1)}"
        if "owner_group:team_rocket" not in traits and trait not in traits:
            traits.append(trait)
    leftover = lower
    for needle in descriptors:
        leftover = leftover.replace(needle, " ")
    leftover = re.sub(r"\{[a-z]+\}|evolution|pokemon|other|\b[a-z]+'s\b", " ", leftover)
    leftover = re.sub(r"[^a-z0-9']+", " ", leftover).strip()
    if leftover and leftover not in {"", "a", "an", "any"}:
        constraints.append(Predicate("name_or_group", (_str(_slug(leftover)),)))
    return list(dict.fromkeys(traits)), constraints


def _count_comparison(phrase: str | None) -> tuple[str, int] | None:
    """Parse quantity comparisons such as ``2 or more`` / ``no`` / ``exactly 3``."""

    if phrase is None:
        return None
    value = phrase.lower().strip()
    if value in {"any", "a", "an", "some"}:
        return ">", 0
    if value in {"no", "none"}:
        return "=", 0
    match = re.fullmatch(r"(\d+) or more", value)
    if match:
        return ">=", int(match.group(1))
    match = re.fullmatch(r"at least (\d+)", value)
    if match:
        return ">=", int(match.group(1))
    match = re.fullmatch(r"(\d+) or (?:fewer|less)", value)
    if match:
        return "<=", int(match.group(1))
    match = re.fullmatch(r"exactly (\d+)", value)
    if match:
        return "=", int(match.group(1))
    match = re.fullmatch(r"more than (\d+)", value)
    if match:
        return ">", int(match.group(1))
    match = re.fullmatch(r"(\d+)", value)
    if match:
        return "=", int(match.group(1))
    return None


def _attachment_filter_slug(raw: str) -> str | None:
    value = raw.lower().replace("pokémon", "pokemon").replace("’", "'").strip()
    value = re.sub(r"\bcards?\b", "", value).strip()
    if value in {"energy", "energies"}:
        return "energy"
    if value == "special energy":
        return "special_energy"
    if value == "basic energy":
        return "basic_energy"
    match = re.fullmatch(r"(basic )?\{([a-z])\} energy", value)
    if match:
        energy_type = _ENERGY_TYPES.get(match.group(2).upper(), match.group(2))
        return f"{energy_type}_energy"
    if value in {"pokemon tool", "a pokemon tool"}:
        return "pokemon_tool"
    if value == "team rocket's energy":
        return "team_rocket_energy"
    return None


def _subject_predicate(subject: Any, build) -> Predicate | None:
    """Apply a predicate builder to a resolved subject.

    String refs are used directly; EntityQuery subjects are wrapped in an
    existential ``any_entity_matches`` over ``candidate``.
    """

    if subject is None:
        return None
    if isinstance(subject, EntityQuery):
        inner = build("candidate")
        if inner is None:
            return None
        return Predicate("any_entity_matches", (subject, inner))
    return build(subject)


def _parse_condition_generic(condition: str) -> Predicate | None:
    text = condition.strip().rstrip(",.")
    text = re.sub(r"\s+before this attack does damage$", "", text, flags=re.I)
    lower = text.lower()

    cmp_pattern = (
        r"any|no|an?|some|\d+ or more|\d+ or fewer|\d+ or less|"
        r"exactly \d+|at least \d+|more than \d+|\d+"
    )

    # --- damage counters on <subject> ---
    match = re.fullmatch(
        rf"(?P<subj>.+?) (?:already )?(?:has|have) (?P<cmp>{cmp_pattern}) "
        r"damage counters? on (?:it|them)",
        lower,
    )
    if match:
        comparison = _count_comparison(match.group("cmp"))
        subject = _condition_subject(match.group("subj"))
        if comparison and subject is not None:
            operator, count = comparison
            return _subject_predicate(
                subject,
                lambda ref: Predicate(
                    "compare",
                    (
                        ValueExpr("damage_counter_count", ValueType.INT, (ref,)),
                        _str(operator),
                        _int(count),
                    ),
                ),
            )

    # --- attachments on <subject> ---
    match = re.fullmatch(
        rf"(?P<subj>.+?) (?:has|have) (?P<cmp>{cmp_pattern}) (?P<what>.+?) "
        r"attached(?: to it)?",
        lower,
    )
    if match:
        comparison = _count_comparison(match.group("cmp"))
        subject = _condition_subject(match.group("subj"))
        filter_slug = _attachment_filter_slug(match.group("what"))
        if comparison and subject is not None and filter_slug:
            operator, count = comparison
            return _subject_predicate(
                subject,
                lambda ref: Predicate(
                    "attachment_count",
                    (ref, _str(filter_slug), _str(operator), _int(count)),
                ),
            )

    # --- special conditions ---
    match = re.fullmatch(r"(?P<subj>.+?) is affected by a special condition", lower)
    if match:
        subject = _condition_subject(match.group("subj"))
        if subject is not None:
            return _subject_predicate(
                subject,
                lambda ref: Predicate(
                    "special_condition_count_at_least", (ref, _int(1))
                ),
            )
    status_alternation = "|".join(_STATUS_NAMES)
    match = re.fullmatch(
        rf"(?P<subj>.+?) is(?P<neg>n't| not)? "
        rf"(?P<statuses>(?:{status_alternation})(?: or (?:{status_alternation}))*)",
        lower,
    )
    if match:
        subject = _condition_subject(match.group("subj"))
        if subject is not None:
            statuses = re.split(r"\s+or\s+", match.group("statuses"))

            def build_status(ref: Any) -> Predicate:
                tests = tuple(
                    Predicate("has_status", (ref, _str(status)))
                    for status in statuses
                )
                combined = tests[0] if len(tests) == 1 else Predicate("or", tests)
                if match.group("neg"):
                    return Predicate("not", (combined,))
                return combined

            return _subject_predicate(subject, build_status)

    # --- stage / trait / type membership ---
    match = re.fullmatch(
        r"(?P<subj>.+?) is(?P<neg>n't| not)? (?:a |an )?(?P<desc>.+)",
        lower,
    )
    if match and match.group("desc"):
        subject = _condition_subject(match.group("subj"))
        raw_desc = match.group("desc")
        described = raw_desc if "pokemon" in raw_desc else f"{raw_desc} pokemon"
        trait_map = {
            "basic pokemon": ("stage:basic",),
            "stage 1 pokemon": ("stage:stage_1",),
            "stage 2 pokemon": ("stage:stage_2",),
            "evolution pokemon": ("stage:evolution",),
            "an evolution pokemon": ("stage:evolution",),
            "tera pokemon": ("trait:tera",),
            "mega evolution pokemon": ("trait:mega_evolution",),
            "pokemon {ex}": ("rule_box:ex",),
            "pokemon {v}": ("rule_box:v",),
            "pokemon {ex} or pokemon {v}": ("rule_box:ex", "rule_box:v"),
        }
        type_match = re.fullmatch(r"\{([a-z])\} pokemon", described)
        owner_match = re.fullmatch(r"([a-z]+(?: [a-z]+)?)'s pokemon", described)
        if owner_match and (
            set(owner_match.group(1).split())
            & {"from", "by", "out", "knocked", "damage", "attack", "your", "opponent"}
        ):
            owner_match = None
        traits: tuple[str, ...] | None = None
        if described in trait_map:
            traits = trait_map[described]
        elif type_match:
            energy_type = _ENERGY_TYPES.get(
                type_match.group(1).upper(), type_match.group(1)
            )
            traits = (f"pokemon_type:{energy_type}",)
        elif owner_match:
            traits = (f"owner_group:{_slug(owner_match.group(1))}",)
        if subject is not None and traits is not None:

            def build_trait(ref: Any) -> Predicate:
                tests = tuple(
                    Predicate("has_trait", (ref, _str(trait))) for trait in traits
                )
                combined = tests[0] if len(tests) == 1 else Predicate("or", tests)
                if match.group("neg"):
                    return Predicate("not", (combined,))
                return combined

            return _subject_predicate(subject, build_trait)

    # --- remaining HP ---
    match = re.fullmatch(
        r"(?P<subj>.+?)(?:'s)? remaining hp is (?P<count>\d+) or less",
        lower,
    )
    if match:
        subject = _condition_subject(match.group("subj"))
        if subject is not None:
            return _subject_predicate(
                subject,
                lambda ref: Predicate(
                    "compare",
                    (
                        ValueExpr("remaining_hp", ValueType.INT, (ref,)),
                        _str("<="),
                        _int(int(match.group("count"))),
                    ),
                ),
            )

    # --- printed weakness / resistance ---
    match = re.fullmatch(
        r"(?P<subj>.+?) has \{(?P<sym>[a-z])\} (?P<which>weakness|resistance)",
        lower,
    )
    if match:
        subject = _condition_subject(match.group("subj"))
        if subject is not None:
            energy_type = _ENERGY_TYPES.get(match.group("sym").upper(), match.group("sym"))
            trait = f"{match.group('which')}:{energy_type}"
            return _subject_predicate(
                subject,
                lambda ref: Predicate("has_trait", (ref, _str(trait))),
            )

    # --- zone membership ---
    match = re.fullmatch(r"(?P<subj>.+?) is in the active spot", lower)
    if match:
        subject = _condition_subject(match.group("subj"))
        if subject is not None:
            return _subject_predicate(
                subject,
                lambda ref: Predicate("in_zone", (ref, _str("active_spot"))),
            )
    match = re.fullmatch(r"(?P<subj>.+?) is in your hand", lower)
    if match:
        subject = _condition_subject(match.group("subj"))
        if subject is not None:
            return _subject_predicate(
                subject,
                lambda ref: Predicate("in_zone", (ref, _str("self_hand"))),
            )

    # --- rule box / named ability ---
    match = re.fullmatch(
        r"(?P<subj>.+?) (?:doesn't|don't) have a rule box", lower
    )
    if match:
        subject = _condition_subject(match.group("subj"))
        if subject is not None:
            return _subject_predicate(
                subject,
                lambda ref: Predicate(
                    "not",
                    (Predicate("has_trait", (ref, _str("rule_box:any"))),),
                ),
            )
    match = re.fullmatch(r"(?P<subj>.+?) has the (?P<name>.+?) ability", lower)
    if match:
        subject = _condition_subject(match.group("subj"))
        if subject is not None:
            return _subject_predicate(
                subject,
                lambda ref: Predicate(
                    "has_named_ability", (ref, _str(_slug(match.group("name"))))
                ),
            )

    # --- attack-usage context ---
    match = re.fullmatch(r"you use this attack when (?P<inner>.+)", lower)
    if match:
        return _parse_condition(match.group("inner"))
    match = re.fullmatch(r"(?P<names>.+?) are on your bench", lower)
    if match:
        names = re.split(r"\s+and\s+", match.group("names"))
        tests = tuple(
            Predicate(
                "named_pokemon_in_zone",
                (_str(_slug(name)), _str("self_bench")),
            )
            for name in names
            if name.strip()
        )
        if tests:
            return tests[0] if len(tests) == 1 else Predicate("and", tests)
    match = re.fullmatch(r"(?P<name>.+?) is in your discard pile", lower)
    if match:
        return Predicate(
            "named_card_in_zone",
            (_str(_slug(match.group("name"))), _str("self_discard")),
        )

    # --- turn order ---
    if lower == "you go first":
        return Predicate("player_went_first", ("self_player",))
    if lower == "you go second":
        return Predicate("not", (Predicate("player_went_first", ("self_player",)),))

    # --- stadium presence ---
    match = re.fullmatch(
        r"(?P<who>you|your opponent) (?:has|have) a stadium in play", lower
    )
    if match:
        args: tuple[Any, ...] = (_str("stadium_zone"), _str("any_stadium"))
        if match.group("who") == "your opponent":
            args = args + (_str("opponent"),)
        return Predicate("zone_has_card", args)

    # --- hand / deck size ---
    match = re.fullmatch(
        rf"(?:(?P<who>you|your opponent|they) (?:has|have)|there are) "
        rf"(?P<cmp>{cmp_pattern}) cards? in (?:your|their) (?P<zone>hand|deck)",
        lower,
    )
    if match:
        comparison = _count_comparison(match.group("cmp"))
        if comparison:
            operator, count = comparison
            owner = "opponent" if match.group("who") in {"your opponent", "they"} else "self"
            return Predicate(
                "zone_size_compare",
                (_str(f"{owner}_{match.group('zone')}"), _str(operator), _int(count)),
            )
    if lower == "you have the same number of cards in your hand as your opponent":
        return Predicate(
            "compare",
            (
                ValueExpr("zone_size", ValueType.INT, (_str("self_hand"),)),
                _str("="),
                ValueExpr("zone_size", ValueType.INT, (_str("opponent_hand"),)),
            ),
        )

    # --- negated player-scope conditions ---
    match = re.fullmatch(
        r"(?P<who>you|your opponent|they) (?:doesn't|don't) have (?P<body>.+)",
        lower,
    )
    if match:
        who = "your opponent" if match.group("who") in {"your opponent", "they"} else "you"
        verb = "has" if who == "your opponent" else "have"
        inner = _parse_condition(f"{who} {verb} {match.group('body')}")
        if inner is not None:
            return Predicate("not", (inner,))

    # --- prize counts ---
    match = re.fullmatch(
        rf"(?P<who>you|your opponent) (?:has|have) "
        rf"(?P<cmp>{cmp_pattern}|exactly \d+ or \d+) prize cards? remaining",
        lower,
    )
    if match:
        owner = "opponent" if match.group("who") == "your opponent" else "self"
        prize_value = ValueExpr(
            "prize_card_count", ValueType.INT, (_str(owner), _str("remaining"))
        )
        multi = re.fullmatch(r"exactly (\d+) or (\d+)", match.group("cmp"))
        if multi:
            return Predicate(
                "or",
                tuple(
                    Predicate("compare", (prize_value, _str("="), _int(int(value))))
                    for value in multi.groups()
                ),
            )
        comparison = _count_comparison(match.group("cmp"))
        if comparison:
            operator, count = comparison
            return Predicate(
                "compare",
                (prize_value, _str(operator), _int(count)),
            )
    if lower == "you have more prize cards remaining than your opponent":
        return Predicate(
            "compare",
            (
                ValueExpr(
                    "prize_card_count", ValueType.INT, (_str("self"), _str("remaining"))
                ),
                _str(">"),
                ValueExpr(
                    "prize_card_count",
                    ValueType.INT,
                    (_str("opponent"), _str("remaining")),
                ),
            ),
        )

    # --- benched pokemon counts ---
    match = re.fullmatch(
        rf"(?P<who>you|your opponent) (?:has|have) (?P<cmp>{cmp_pattern}) "
        r"benched pokemon",
        lower,
    )
    if match:
        comparison = _count_comparison(match.group("cmp"))
        if comparison:
            operator, count = comparison
            owner = "opponent" if match.group("who") == "your opponent" else "self"
            return Predicate(
                "entity_count_compare",
                (
                    _entity(EntityKind.POKEMON, owner=owner, zones=("bench",)),
                    _str(operator),
                    _int(count),
                ),
            )

    # --- entities / cards in a zone ---
    match = re.fullmatch(
        rf"(?P<who>you|your opponent) (?:has|have) (?P<cmp>{cmp_pattern})?\s*"
        r"(?P<what>.+?) (?P<where>in play|on your bench|on their bench|"
        r"in your discard pile|in their discard pile|in your hand)"
        r"(?P<post> that have .+? in the name)?",
        lower,
    )
    if match:
        comparison = _count_comparison(match.group("cmp") or "any")
        owner = "opponent" if match.group("who") == "your opponent" else "self"
        where = match.group("where")
        zones = ("bench",) if "bench" in where else (
            ("discard",) if "discard" in where else (
                ("hand",) if "hand" in where else ("in_play",)
            )
        )
        what = match.group("what").strip()
        if comparison:
            operator, count = comparison
            if re.search(r"\bcards?\b|\benergy\b", what) and zones[0] in {"discard", "hand"}:
                card_query = _card_filter(what)
                post = (match.groupdict().get("post") or "").strip()
                named = re.search(r'[“"]([^”"]+)[”"] in the name', post)
                if named:
                    card_query = EntityQuery(
                        card_query.entity_kind,
                        card_query.owner,
                        card_query.zones,
                        card_query.traits,
                        card_query.constraints
                        + (Predicate("name_contains", (_str(named.group(1)),)),),
                    )
                return Predicate(
                    "compare",
                    (
                        ValueExpr(
                            "card_count",
                            ValueType.INT,
                            (_str(owner), _str(zones[0]), card_query),
                        ),
                        _str(operator),
                        _int(count),
                    ),
                )
            if "pokemon" in what:
                traits, constraints = _pokemon_descriptor_traits(
                    re.sub(r"\s*pokemon.*$", "", what)
                )
                suffix = re.search(r"pokemon( \{ex\})?( or pokemon \{v\})?", what)
                if suffix and suffix.group(1):
                    traits.append("rule_box:ex")
                if suffix and suffix.group(2):
                    traits.append("rule_box:v")
                query = _entity(
                    EntityKind.POKEMON,
                    owner=owner,
                    zones=zones,
                    traits=tuple(dict.fromkeys(traits)),
                    constraints=tuple(constraints),
                )
                return Predicate(
                    "entity_count_compare", (query, _str(operator), _int(count))
                )
            names = re.split(r"\s+and\s+", what)
            zone_name = f"{owner}_{'bench' if zones[0] == 'bench' else 'in_play'}"
            tests = tuple(
                Predicate(
                    "named_pokemon_in_zone",
                    (_str(_slug(re.sub(r'^(?:any|an?|at least 1|1) ', '', name))), _str(zone_name)),
                )
                for name in names
                if name.strip()
            )
            if tests:
                combined = tests[0] if len(tests) == 1 else Predicate("and", tests)
                if operator == "=" and count == 0:
                    return Predicate("not", (combined,))
                return combined

    # --- history ---
    match = re.fullmatch(
        r"this pokemon evolved from (?P<name>.+?) during this turn", lower
    )
    if match:
        return Predicate(
            "history_exists",
            (
                EventPattern(
                    EventKind.CUSTOM,
                    subject="source_pokemon",
                    object=_str(_slug(match.group("name"))),
                    cause="evolve_from",
                ),
                _str("this_turn"),
            ),
        )
    match = re.fullmatch(
        r"(?:this pokemon|1 of your pokemon) used (?P<name>.+?) during your last turn",
        lower,
    )
    if match:
        return Predicate(
            "history_exists",
            (
                EventPattern(
                    EventKind.ATTACK_RESOLUTION,
                    actor="source_pokemon" if "this pokemon" in lower else _entity(
                        EntityKind.POKEMON, owner="self", zones=("in_play",)
                    ),
                    object=_str(_slug(match.group("name"))),
                ),
                _str("your_last_turn"),
            ),
        )
    match = re.fullmatch(
        r"(?:1|any) of your (?P<desc>.+? )?(?:other )?pokemon used "
        r"(?P<name>an attack|.+?) during your last turn",
        lower,
    )
    if match:
        traits, constraints = _pokemon_descriptor_traits(match.group("desc") or "")
        attack = match.group("name")
        return Predicate(
            "history_exists",
            (
                EventPattern(
                    EventKind.ATTACK_RESOLUTION,
                    actor=_entity(
                        EntityKind.POKEMON,
                        owner="self",
                        zones=("in_play",),
                        traits=tuple(traits),
                        constraints=tuple(constraints),
                    ),
                    object=None if attack == "an attack" else _str(_slug(attack)),
                ),
                _str("your_last_turn"),
            ),
        )
    match = re.fullmatch(
        r"any of your (?P<desc>.+? )pokemon were knocked out by damage from an "
        r"attack during your opponent's last turn",
        lower,
    )
    if match:
        traits, constraints = _pokemon_descriptor_traits(match.group("desc"))
        return Predicate(
            "history_exists",
            (
                EventPattern(
                    EventKind.KNOCK_OUT,
                    subject=_entity(
                        EntityKind.POKEMON,
                        owner="self",
                        traits=tuple(traits),
                        constraints=tuple(constraints),
                    ),
                    cause="attack_damage",
                ),
                _str("opponent_last_turn"),
            ),
        )
    if lower == "any of your pokemon were knocked out during your opponent's last turn":
        return Predicate(
            "history_exists",
            (
                EventPattern(
                    EventKind.KNOCK_OUT,
                    subject=_entity(EntityKind.POKEMON, owner="self"),
                ),
                _str("opponent_last_turn"),
            ),
        )
    match = re.fullmatch(
        r"this pokemon was damaged by an attack during your opponent's last turn",
        lower,
    )
    if match:
        return Predicate(
            "history_exists",
            (
                EventPattern(
                    EventKind.DAMAGE,
                    subject="source_pokemon",
                    cause="attack",
                ),
                _str("opponent_last_turn"),
            ),
        )
    match = re.fullmatch(
        r"you played (?P<card>.+?) from your hand (?:during )?this turn", lower
    )
    if match:
        return Predicate(
            "history_exists",
            (
                EventPattern(
                    EventKind.CARD_PLAYED,
                    actor="self_player",
                    object=_str(_slug(match.group("card"))),
                    source="self_hand",
                ),
                _str("this_turn"),
            ),
        )

    # --- corpus-specific comparisons ---
    if lower == (
        "any of your pokemon in play are the same type as any of your "
        "opponent's pokemon in play"
    ):
        return Predicate("shared_pokemon_type_in_play", ())
    if lower == (
        "this pokemon and your opponent's active pokemon have the same amount "
        "of energy attached"
    ):
        return Predicate(
            "compare",
            (
                ValueExpr(
                    "attached_energy_count", ValueType.INT, ("source_pokemon",)
                ),
                _str("="),
                ValueExpr(
                    "attached_energy_count", ValueType.INT, ("opponent_active",)
                ),
            ),
        )

    # --- result markers referring to an earlier clause of the same effect ---
    if lower == "you do":
        return Predicate("previous_optional_effect_performed", ())
    match = re.fullmatch(
        r"(?:you|they|either player) (?P<what>.+?) in this way", lower
    )
    if match:
        args: tuple[Any, ...] = (_str(_slug(match.group("what"))),)
        if "your active pokemon" in match.group("what"):
            args = args + (_str("self_active"),)
        return Predicate("previous_effect_marker", args)

    # --- attachment host conditions for Special Energy cards ---
    match = re.fullmatch(
        r"this card is attached to (?:a |an )?(?P<desc>.+?)(?: pokemon)?", lower
    )
    if match:
        description = match.group("desc")
        negated = False
        other = re.fullmatch(
            r"anything other than (?:a |an )?(?P<inner>.+?)", description
        )
        if other:
            negated = True
            description = other.group("inner")
        if description == "1 of your":
            return Predicate("is_attached", ("source_card",))
        traits, constraints = _pokemon_descriptor_traits(description)
        if description in {"evolution", "an evolution"}:
            traits = ["stage:evolution"]
        if traits or constraints:
            predicate = Predicate(
                "attached_to_matching",
                (
                    "source_card",
                    _entity(
                        EntityKind.POKEMON,
                        traits=tuple(traits),
                        constraints=tuple(constraints),
                    ),
                ),
            )
            if negated:
                return Predicate("not", (predicate,))
            return predicate

    # --- boolean combinators (kept last) ---
    for connective, operator in ((" and ", "and"), (" or ", "or")):
        start = 0
        while True:
            index = lower.find(connective, start)
            if index < 0:
                break
            left_raw = text[:index].rstrip(",")
            right_raw = re.sub(
                r"^if\s+", "", text[index + len(connective):], flags=re.I
            )
            left = _parse_condition(left_raw)
            right = _parse_condition(right_raw)
            if left is not None and right is not None:
                return Predicate(operator, (left, right))
            start = index + len(connective)
    return None


def _parse_condition(raw: str) -> Predicate | None:
    condition = raw.strip().replace("Pokémon", "Pokemon").replace("’", "'")
    lower = condition.lower()
    if lower == "a stadium is in play":
        return Predicate("zone_has_card", (_str("stadium_zone"), _str("any_stadium")))
    if lower == "there is no stadium in play":
        return Predicate(
            "not",
            (Predicate("zone_has_card", (_str("stadium_zone"), _str("any_stadium"))),),
        )
    match = re.fullmatch(
        r"your opponent's active pokemon is (?:a )?(?P<trait>pokemon \{ex\}|"
        r"an evolution pokemon|a \{[A-Z]\} pokemon|burned|poisoned|asleep|confused|paralyzed)",
        condition,
        re.I,
    )
    if match:
        trait = _slug(match.group("trait"))
        operator = "has_status" if trait in {
            "burned", "poisoned", "asleep", "confused", "paralyzed"
        } else "has_trait"
        return Predicate(operator, ("opponent_active", _str(trait)))
    if lower in {
        "your opponent's active pokemon already has any damage counters on it",
        "your opponent's active pokemon has any damage counters on it",
    }:
        return Predicate("compare", (
            ValueExpr("damage_counter_count", ValueType.INT, ("opponent_active",)),
            _str(">"),
            _int(0),
        ))
    if lower == "this pokemon has any damage counters on it":
        return Predicate("compare", (
            ValueExpr("damage_counter_count", ValueType.INT, ("source_pokemon",)),
            _str(">"),
            _int(0),
        ))
    match = re.fullmatch(
        r"this pokemon has (?P<state>a pokemon tool|any team rocket's energy|"
        r"any \{[A-Z]\} energy|no energy) attached",
        condition,
        re.I,
    )
    if match:
        state = _slug(match.group("state"))
        return Predicate(
            "attachment_count",
            (
                "source_pokemon",
                _str(state),
                _str("=" if state == "no_energy" else ">"),
                _int(0),
            ),
        )
    match = re.fullmatch(
        r"this pokemon has at least (?P<count>\d+) extra Energy attached "
        r"\(in addition to this attack's cost\)",
        condition,
        re.I,
    )
    if match:
        return Predicate(
            "extra_energy_count_at_least",
            ("source_pokemon", _int(int(match.group("count")))),
        )
    match = re.fullmatch(
        r"you have at least (?P<count>\d+) (?P<kind>\{[A-Z]\} Energy) in play",
        condition,
        re.I,
    )
    if match:
        return Predicate(
            "energy_in_play_at_least",
            (_str(_slug(match.group("kind"))), _int(int(match.group("count")))),
        )
    match = re.fullmatch(
        r"your opponent has (?P<count>\d+) or fewer Prize cards remaining",
        condition,
        re.I,
    )
    if match:
        return Predicate(
            "compare",
            (
                ValueExpr(
                    "prize_card_count",
                    ValueType.INT,
                    (_str("opponent"), _str("remaining")),
                ),
                _str("<="),
                _int(int(match.group("count"))),
            ),
        )
    if lower == "this pokemon moved from your bench to the active spot this turn":
        return Predicate(
            "history_exists",
            (
                EventPattern(
                    EventKind.CARD_MOVED,
                    subject="source_pokemon",
                    source="self_bench",
                    object="self_active",
                ),
                _str("this_turn"),
            ),
        )
    if lower == "this pokemon was healed during this turn":
        return Predicate(
            "history_exists",
            (
                EventPattern(EventKind.CUSTOM, subject="source_pokemon", cause="heal"),
                _str("this_turn"),
            ),
        )
    if lower == (
        "any of your pokemon were knocked out by damage from an attack during "
        "your opponent's last turn"
    ):
        return Predicate(
            "history_exists",
            (
                EventPattern(
                    EventKind.KNOCK_OUT,
                    subject=_entity(EntityKind.POKEMON, owner="self"),
                    cause="attack_damage",
                ),
                _str("opponent_last_turn"),
            ),
        )
    match = re.fullmatch(
        r"(?P<name>.+?) is on your Bench",
        condition,
        re.I,
    )
    if match:
        return Predicate(
            "named_pokemon_in_zone",
            (_str(_slug(match.group("name"))), _str("self_bench")),
        )
    match = re.fullmatch(
        r"you have (?P<count>\d+) or (?P<comparison>more|fewer) "
        r"(?P<entity>.+?) in play",
        condition,
        re.I,
    )
    if match:
        return Predicate(
            "entity_count_compare",
            (
                _str(_slug(match.group("entity"))),
                _str(">=" if match.group("comparison").lower() == "more" else "<="),
                _int(int(match.group("count"))),
            ),
        )
    match = re.fullmatch(
        r"you have (?P<count>\d+) or fewer Benched Pokemon",
        condition,
        re.I,
    )
    if match:
        return Predicate(
            "entity_count_compare",
            (
                _entity(EntityKind.POKEMON, owner="self", zones=("bench",)),
                _str("<="),
                _int(int(match.group("count"))),
            ),
        )
    match = re.fullmatch(
        r"(?:there are|you have) (?P<count>\d+) or fewer cards in your deck",
        condition,
        re.I,
    )
    if match:
        return Predicate(
            "zone_size_compare",
            (_str("self_deck"), _str("<="), _int(int(match.group("count")))),
        )
    match = re.fullmatch(
        r"you have (?P<count>\d+) or more cards in your hand",
        condition,
        re.I,
    )
    if match:
        return Predicate(
            "zone_size_compare",
            (_str("self_hand"), _str(">="), _int(int(match.group("count")))),
        )
    if lower == "all of your pokemon in play are team rocket's pokemon":
        return Predicate(
            "all_entities_match_trait",
            (
                _entity(EntityKind.POKEMON, owner="self", zones=("in_play",)),
                _str("owner_group:team_rocket"),
            ),
        )
    match = re.fullmatch(
        r"your opponent's Active Pokemon has exactly (?P<count>\d+) damage counters on it",
        condition,
        re.I,
    )
    if match:
        return Predicate(
            "compare",
            (
                ValueExpr("damage_counter_count", ValueType.INT, ("opponent_active",)),
                _str("="),
                _int(int(match.group("count"))),
            ),
        )
    if lower == "this pokemon has full hp":
        return Predicate("remaining_hp_equals_max_hp", ("source_pokemon",))
    if lower == "this pokemon is affected by a special condition":
        return Predicate("special_condition_count_at_least", ("source_pokemon", _int(1)))
    if lower == "this pokemon is in the active spot":
        return Predicate("in_zone", ("source_pokemon", _str("self_active")))
    match = re.fullmatch(
        r"(?:(?P<all>both|all) of them are|at least (?P<count>\d+) of them are|"
        r"exactly (?P<exact>\d+) of them are|either of them is|)"
        r"\s*(?P<face>heads|tails)",
        condition,
        re.I,
    )
    if match:
        operator = "="
        count_value: Any = _str("all")
        if match.group("count"):
            operator = ">="
            count_value = _int(int(match.group("count")))
        elif match.group("exact"):
            count_value = _int(int(match.group("exact")))
        elif lower.startswith("either "):
            operator = ">="
            count_value = _int(1)
        return Predicate(
            "coin_face_count_compare",
            (
                VarRef("coin_result", ValueType.STRUCTURED_RESULT),
                _str(match.group("face").lower()),
                _str(operator),
                count_value,
            ),
        )
    if lower in {"heads", "tails"}:
        return Predicate(
            "coin_result_is",
            (
                VarRef("coin_result", ValueType.STRUCTURED_RESULT),
                _str(lower),
            ),
        )
    match = re.fullmatch(
        r"you played (?P<card>.+?) from your hand during this turn",
        condition,
        re.I,
    )
    if match:
        return Predicate(
            "history_exists",
            (
                EventPattern(
                    EventKind.CARD_PLAYED,
                    actor="self_player",
                    object=_str(_slug(match.group("card"))),
                    source="self_hand",
                ),
                _str("this_turn"),
            ),
        )
    if lower == "your opponent has no benched pokemon":
        return Predicate(
            "entity_count_compare",
            (
                _entity(EntityKind.POKEMON, owner="opponent", zones=("bench",)),
                _str("="),
                _int(0),
            ),
        )
    return _parse_condition_generic(condition)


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
        r"(?:they|your opponent) can't play any (?P<cards>.+?) from their hand"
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


def _combination_filter(raw: str) -> EntityQuery:
    parts = re.split(r"\s+and\s+", raw, maxsplit=1)
    if len(parts) == 2:
        return _entity(
            EntityKind.CARD,
            constraints=(
                Predicate(
                    "or",
                    (
                        Predicate("matches_filter", (_card_filter(parts[0]),)),
                        Predicate("matches_filter", (_card_filter(parts[1]),)),
                    ),
                ),
            ),
        )
    return _card_filter(raw)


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
        energy_type = _ENERGY_TYPES.get(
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
    if re.fullmatch(r"Discard this card\.", text, re.I):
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
        energy_type = _ENERGY_TYPES.get(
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
            energy_type = _ENERGY_TYPES.get(symbol.group(1).upper(), symbol.group(1))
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


def _parse_reviewed_card_templates(text: str, source: SourceLocation) -> ExactParse | None:
    """Reviewed whole-clause templates for corpus one-offs.

    Each rule is a hand-checked translation of a unique card text into typed
    IR; the English is matched exactly so nothing silently drifts.
    """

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
    glued = re.fullmatch(
        r"(?P<first>This attack does .+?\. \(Don't apply Weakness and "
        r"Resistance for Benched Pokemon\.\))\s*(?P<rest>[A-Z].+)",
        text,
    )
    if glued:
        first = parse_exact_clause(glued.group("first"), source)
        rest = parse_exact_clause(glued.group("rest"), source)
        if first is not None and rest is not None:
            return ExactParse(
                "compound_clause", _sequence(first.body, rest.body)
            )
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
    match = re.fullmatch(
        r"If the Pokemon this card is attached to is damaged by an attack from "
        r"your opponent's (?P<sym>\{[A-Z]\}) Pokemon, it takes (?P<amount>\d+) "
        r"less damage \(after applying Weakness and Resistance\), and discard "
        r"this card\.",
        text,
        re.I,
    )
    if match:
        energy_type = _ENERGY_TYPES.get(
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
        stage_two = Binding("stage_two_card", ValueType.CARD)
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
                                                    (
                                                        _entity(
                                                            EntityKind.POKEMON,
                                                            owner="self",
                                                            zones=("in_play",),
                                                            traits=("stage:basic",),
                                                        ),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                            bind=stage_one,
                        ),
                        _perform(
                            OperationKind.EVOLVE,
                            target="previously_referenced_pokemon",
                            source=VarRef(stage_one.name, stage_one.value_type),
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
                                                        "stage:stage_2",
                                                    ),
                                                    constraints=(
                                                        Predicate(
                                                            "evolves_from",
                                                            (
                                                                "previously_referenced_pokemon",
                                                            ),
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
                                    target="previously_referenced_pokemon",
                                    source=VarRef(
                                        stage_two.name, stage_two.value_type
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

    parsers = (
        lambda value: _parse_optional_sequence(value, source),
        lambda value: _parse_triggered_body(value, source),
        _parse_corpus_control_rules,
        _parse_choose_and_reorder,
        lambda value: _parse_activation_declaration(value, source),
        lambda value: _parse_coin(value, source),
        lambda value: _parse_cost_or_combined_discard(value, source),
        lambda value: _parse_delayed_effect(value, source),
        _parse_mill_scaled_damage,
        _parse_discard_scaled_damage,
        _parse_conditional_damage,
        lambda value: _parse_generic_conditional(value, source),
        _parse_prevention_and_reduction,
        _parse_attack_modifier_rule,
        _parse_restriction_rules,
        _parse_damage_taken_modifier,
        _parse_damage,
        _parse_status,
        _parse_draw,
        _parse_heal,
        _parse_search_attach,
        _parse_search_to_discard,
        _parse_search_evolution,
        _parse_attach_each,
        _parse_attach,
        _parse_move_energy,
        _parse_damage_counters,
        _parse_card_movement,
        _parse_look_and_reorder,
        _parse_copy_attack,
        _parse_prize,
        _parse_basic_state_rules,
        _parse_opponent_discard,
        _parse_random_hand_shuffle,
        lambda value: _parse_before_damage_optional(value, source),
        _parse_before_damage_discard,
        _parse_misc_card_rules,
        lambda value: _parse_misc_operations(value, source),
        _parse_energy_provision_and_properties,
        _parse_discard,
        _parse_switch,
        _parse_search,
        _parse_simple_rules,
        lambda value: _parse_damage_response_trigger(value, source),
        lambda value: _parse_once_per_turn_conditional(value, source),
        _parse_choose_pokemon,
        lambda value: _parse_for_each_heads(value, source),
        _parse_make_status,
        lambda value: _parse_ability_cost(value, source),
        _parse_usage_limit,
        _parse_reveal_hand_ops,
        _parse_look_top_ops,
        _parse_place_counters_scaled,
        _parse_evolve_grant,
        _parse_attack_cost_rules,
        _parse_base_damage_override,
        _parse_prize_penalty,
        _parse_misc_new_rules,
        lambda value: _parse_for_each_pokemon(value, source),
        _parse_discard_with_attachments,
        _parse_heal_and_recover,
        _parse_counters_equal_to_damage,
        _parse_named_attack_next_turn_bonus,
        _parse_self_card_ops,
        _parse_hand_deck_ops,
        _parse_energy_shuffle_ops,
        _parse_random_choice_ops,
        _parse_attack_meta_ops,
        _parse_post_reveal_ops,
        _parse_decl_notes,
        _parse_global_rules_extra,
        lambda value: _parse_whenever_trigger(value, source),
        lambda value: _parse_when_once_trigger(value, source),
        lambda value: _parse_each_player_turn(value, source),
        lambda value: _parse_choice_bullets(value, source),
        _parse_choose_and_attach_each,
        _parse_choose_and_place_counters,
        _parse_devolve,
        lambda value: _parse_optional_cost_boost(value, source),
        lambda value: _parse_search_and_swap(value, source),
        lambda value: _parse_discard_hand_combined(value, source),
        _parse_source_cleanup_ops,
        lambda value: _parse_reviewed_card_templates(value, source),
        lambda value: _parse_cost_gate_pairs(value, source),
        lambda value: _parse_and_compound(value, source),
        lambda value: _parse_or_compound(value, source),
    )
    for parser in parsers:
        parsed = parser(text)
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


__all__ = ["ExactParse", "parse_exact_clause"]
