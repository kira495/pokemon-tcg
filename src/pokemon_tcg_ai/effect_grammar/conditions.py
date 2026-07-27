"""Condition-subject resolution and predicate parsing."""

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
    if lower == "you healed any damage":
        return Predicate(
            "previous_effect_marker",
            (_str("healed_any_damage"),),
        )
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

__all__ = ('_CONDITION_SUBJECTS', '_STATUS_NAMES', '_condition_subject', '_count_comparison', '_attachment_filter_slug', '_subject_predicate', '_parse_condition_generic', '_parse_condition')
