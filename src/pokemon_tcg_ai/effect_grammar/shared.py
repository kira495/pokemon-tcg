"""Shared IR builders, lexical resolvers, and quantity helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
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
    "N": "dragon",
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

__all__ = ('ExactParse', '_int', '_bool', '_str', '_perform', '_sequence', '_slug', '_count_expr', '_entity', '_ENERGY_TYPES', '_card_filter', '_combination_filter', '_source_zone', '_target_phrase', '_quantity_for_each', '_pokemon_descriptor_traits')
