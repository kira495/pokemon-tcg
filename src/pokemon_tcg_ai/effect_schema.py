"""Best-effort compiler and exhaustive audit for the canonical effect IR.

This first compiler is intentionally conservative.  It emits exact semantic
trees only for anchored templates it fully understands, preserves unsupported
text with ``OpaqueEffectNode``, and reports every gap for later schema/parser
iterations.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
import dataclasses
from dataclasses import dataclass, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable

from .effect_ir import (
    ActivationSpec,
    Binding,
    Chooser,
    ChooseNode,
    CompilationStatus,
    ConditionalNode,
    Confidence,
    EffectSource,
    EffectQuality,
    EntityKind,
    EntityQuery,
    EventKind,
    EventPattern,
    ExtractionReport,
    HistoryQuery,
    InstallRuleNode,
    InvokeReferencedEffectNode,
    Lifetime,
    LifetimeAnchor,
    Literal,
    NoOpNode,
    NodeProvenance,
    OpaqueEffectNode,
    OpaquePredicate,
    OpaqueQueryConstraint,
    OpaqueValueExpr,
    Operation,
    OperationKind,
    PerformNode,
    Predicate,
    OptionalNode,
    RuleKind,
    RuleSpec,
    SampleRandomNode,
    SemanticEffect,
    SequenceNode,
    Severity,
    SourceLocation,
    TemporalWindow,
    TargetSpec,
    TriggerKind,
    UsageLimit,
    UsageScope,
    ResetWindow,
    ValueExpr,
    ValueType,
    VarRef,
    canonical_body_json,
    iter_opaque_fragments,
    opaque_fragment_count,
    opaque_node_count,
    to_data,
    validate_effect,
    walk_nodes,
)
from .effect_source import source_semantic_families
from .effect_grammar import parse_exact_clause
from .effect_grammar.shared import _ENERGY_TYPES


PARSER_VERSION = "effect-source-parser.v4"

_TRANSLATION_OVERRIDES = {
    "コインを1回投げオモテなら、相手のバトルポケモンを【マヒ】にする。": (
        "Flip a coin. If heads, your opponent's Active Pokemon is now Paralyzed."
    ),
    "このポケモンがいるかぎり、自分のポケモンが使うワザの、相手のバトルポケモンへのダメージは「+20」される。": (
        "As long as this Pokemon is in play, attacks used by your Pokemon do "
        "20 more damage to your opponent's Active Pokemon."
    ),
    "のぞむなら、自分の山札から好きなカードを3枚まで選び、手札に加える。そして山札を切る。": (
        "You may search your deck for up to 3 cards, put them into your hand, "
        "then shuffle your deck."
    ),
}


@dataclass(frozen=True)
class RawEffectRecord:
    row_number: int
    card_id: int
    card_name: str
    source_kind: str
    component_name: str
    component_index: int
    raw_text: str
    raw_damage: str = ""
    raw_cost: str = ""
    attack_id: int | None = None
    card_type_label: str = ""
    definition_component_kind: str = ""
    definition_component_name: str = ""
    definition_component_index: int | None = None

    @property
    def source(self) -> EffectSource:
        return EffectSource(
            card_id=self.card_id,
            card_name=self.card_name,
            component_kind=(
                self.definition_component_kind or self.source_kind
            ),
            component_name=(
                self.definition_component_name or self.component_name
            ),
            component_index=(
                self.definition_component_index
                if self.definition_component_index is not None
                else self.component_index
            ),
            attack_id=self.attack_id,
            source_row=self.row_number,
        )


@dataclass(frozen=True)
class CompilationResult:
    record: RawEffectRecord
    effect: SemanticEffect
    extraction: ExtractionReport
    status: CompilationStatus
    matched_rules: tuple[str, ...]
    schema_issues: tuple[Any, ...]


def normalize_effect_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("Pokémon", "Pokemon").replace("pokémon", "pokemon")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalized_template(text: str) -> str:
    text = normalize_effect_text(text).lower()
    text = re.sub(r"\{[^}]+\}", "{E}", text)
    text = re.sub(r"\d+", "#", text)
    return text


def _int(value: int) -> Literal:
    return Literal(value, ValueType.INT)


def _string(value: str) -> Literal:
    return Literal(value, ValueType.STRING)


def _activation_for(record: RawEffectRecord) -> ActivationSpec:
    text = normalize_effect_text(record.raw_text).lower()
    source = record.source_kind.lower().replace("é", "e")
    card_type = record.card_type_label.lower().replace("é", "e")
    if source == "play_effect" and card_type in {
        "stadium",
        "pokemon tool",
    }:
        source = card_type
    elif source == "attach_effect":
        source = "special energy"
    usage = None
    prerequisites = None
    activation_costs: tuple[Any, ...] = ()
    event_pattern = None
    trigger_bindings: tuple[Binding, ...] = ()
    prerequisite_match = re.match(
        r"You can use this card only (?P<condition>if|when) (?P<body>.+?)\."
        r"(?:\s+|$)",
        normalize_effect_text(record.raw_text),
        re.I,
    )
    if prerequisite_match:
        body = prerequisite_match.group("body")
        lower_body = body.lower()
        discard = re.fullmatch(
            r"you discard (?P<count>\d+|another|a) (?P<filter>other cards?|"
            r"cards?|Basic \{[A-Z]\} Energy card) from your hand",
            body,
            re.I,
        )
        if discard:
            raw_count = discard.group("count").lower()
            count = int(raw_count) if raw_count.isdigit() else 1
            filter_text = discard.group("filter").lower()
            if "basic {" in filter_text:
                energy_symbol = filter_text[7].upper()
                traits = (
                    "category:energy",
                    "energy_class:basic",
                    f"energy_type:{_ENERGY_TYPES[energy_symbol]}",
                )
            else:
                traits = ("category:any_card",)
            activation_costs = (
                _perform(
                    OperationKind.MOVE_CARDS,
                    source="self_hand",
                    destination="self_discard",
                    amount=_int(count),
                    parameters=(
                        (
                            "filter",
                            EntityQuery(
                                EntityKind.CARD,
                                owner="self",
                                zones=("hand",),
                                traits=traits,
                            ),
                        ),
                        ("exclude_source_card", Literal(True, ValueType.BOOL)),
                    ),
                ),
            )
        elif re.fullmatch(
            r"(?:any|1) of your (?:team rocket's )?pokemon (?:was|were) "
            r"knocked out during your opponent's last turn",
            lower_body,
        ):
            traits = (
                ("owner_group:team_rocket",)
                if "team rocket" in lower_body
                else ()
            )
            prerequisites = Predicate(
                "history_exists",
                (
                    HistoryQuery(
                        EventPattern(
                            EventKind.KNOCK_OUT,
                            subject=EntityQuery(
                                EntityKind.POKEMON,
                                owner="self",
                                traits=traits,
                            ),
                        ),
                        "opponent_last_turn",
                    ),
                ),
            )
        elif lower_body == "you have any tera pokemon in play":
            prerequisites = Predicate(
                "entity_count_at_least",
                (
                    EntityQuery(
                        EntityKind.POKEMON,
                        owner="self",
                        zones=("in_play",),
                        traits=("trait:tera",),
                    ),
                    _int(1),
                ),
            )
        elif lower_body == "you go second, and only during your first turn":
            prerequisites = Predicate(
                "all",
                (
                    Predicate("turn_order_is", (_string("second"),)),
                    Predicate("turn_number_is", (_int(1),)),
                ),
            )
        elif lower_body == "it is the last card in your hand":
            prerequisites = Predicate("self_hand_size_is", (_int(1),))
        elif match := re.fullmatch(
            r"your opponent has (?:(?P<exact>exactly) )?(?P<count>\d+) "
            r"(?:or fewer )?Prize cards remaining",
            body,
            re.I,
        ):
            operator = "<=" if "or fewer" in lower_body else "="
            prerequisites = Predicate(
                "compare",
                (
                    ValueExpr(
                        "prize_card_count",
                        ValueType.INT,
                        (_string("opponent"), _string("remaining")),
                    ),
                    _string(operator),
                    _int(int(match.group("count"))),
                ),
            )
        elif lower_body == "you have more prize cards remaining than your opponent":
            prerequisites = Predicate(
                "compare",
                (
                    ValueExpr(
                        "prize_card_count",
                        ValueType.INT,
                        (_string("self"), _string("remaining")),
                    ),
                    _string(">"),
                    ValueExpr(
                        "prize_card_count",
                        ValueType.INT,
                        (_string("opponent"), _string("remaining")),
                    ),
                ),
            )
        elif lower_body.startswith("you have n's darmanitan"):
            names = (
                "n_s_darmanitan",
                "n_s_zoroark_ex",
                "n_s_vanilluxe",
                "n_s_klinklang",
                "n_s_reshiram",
                "n_s_zekrom",
            )
            prerequisites = Predicate(
                "all_named_pokemon_in_play",
                tuple(_string(name) for name in names),
            )
        else:
            prerequisites = OpaquePredicate(
                body,
                SourceLocation("effect_text", 0, len(body)),
            )
    elif "if you go first" in text and "use this attack during your first turn" in text:
        prerequisites = Predicate(
            "all",
            (
                Predicate("turn_order_is", (_string("first"),)),
                Predicate("turn_number_is", (_int(1),)),
            ),
        )
    if source == "attack":
        trigger = TriggerKind.ATTACK_RESOLUTION
    elif source in {"stadium", "pokemon tool", "special energy", "tera_rule"}:
        trigger = TriggerKind.STATIC
        if re.fullmatch(
            r"at the end of your turn, discard this card from the pokemon "
            r"it is attached to\.",
            text,
        ):
            trigger = TriggerKind.TURN_END
            event_pattern = EventPattern(
                EventKind.TURN_END,
                actor="self_player",
            )
        elif source == "pokemon tool":
            if re.search(
                r"damaged by an attack|takes damage from (?:an? |your )?"
                r"opponent's attack",
                text,
            ):
                trigger = TriggerKind.ON_DAMAGE
                event_pattern = EventPattern(
                    EventKind.DAMAGE,
                    actor="opponent_attacker",
                    subject="attached_pokemon",
                    cause="attack",
                )
                trigger_bindings = (
                    Binding("attacking_pokemon", ValueType.POKEMON),
                    Binding("damage_amount", ValueType.INT),
                )
            elif "knocked out by damage" in text:
                trigger = TriggerKind.ON_KNOCKOUT
                event_pattern = EventPattern(
                    EventKind.KNOCK_OUT,
                    subject="attached_pokemon",
                    cause="attack_damage",
                )
        elif source == "special energy" and re.search(
            r"\b(?:when|after) you attach this card\b", text
        ):
            trigger = TriggerKind.ON_ATTACH
            event_pattern = EventPattern(
                EventKind.CARD_MOVED,
                actor="self_player",
                subject="source_card",
                source="self_hand",
                object="pokemon_attachment",
            )
    elif source == "ability":
        if "once during" in text:
            trigger = TriggerKind.ACTIVATED_DURING_OWN_TURN
            usage = UsageLimit(1, ResetWindow.TURN, UsageScope.SOURCE_INSTANCE)
            if "when you play this pokemon from your hand" in text:
                event_pattern = EventPattern(
                    EventKind.CARD_PLAYED,
                    actor="self_player",
                    subject="source_pokemon",
                    source="self_hand",
                    object=(
                        "self_bench"
                        if "onto your bench" in text
                        else "evolution_stack"
                    ),
                )
            elif "when this pokemon moves from" in text:
                event_pattern = EventPattern(
                    EventKind.CARD_MOVED,
                    subject="source_pokemon",
                    source=(
                        "self_active"
                        if "from the active spot" in text
                        else "self_bench"
                    ),
                    object=(
                        "self_bench"
                        if "to your bench" in text or "to the bench" in text
                        else "self_active"
                    ),
                )
        elif "during pokemon checkup" in text:
            trigger = TriggerKind.CHECKUP
            event_pattern = EventPattern(EventKind.CHECKUP)
        elif "when you play" in text:
            trigger = TriggerKind.ON_PLAY
            event_pattern = EventPattern(
                EventKind.CARD_PLAYED,
                actor="self_player",
                subject="source_pokemon",
                source="self_hand",
                object=(
                    "self_bench"
                    if "onto your bench" in text
                    else "evolution_stack"
                ),
            )
        elif "when you attach" in text:
            trigger = TriggerKind.ON_ATTACH
            event_pattern = EventPattern(
                EventKind.CARD_MOVED,
                actor="self_player",
                subject="source_card",
                source="self_hand",
                object="pokemon_attachment",
            )
        elif re.search(
            r"damaged by an attack|takes damage from (?:an? |your )?"
            r"opponent's attack",
            text,
        ):
            trigger = TriggerKind.ON_DAMAGE
            damaged_subject: Any = "source_pokemon"
            damaged_binding: tuple[Binding, ...] = ()
            if "1 of your benched pokemon" in text:
                damaged_subject = EntityQuery(
                    EntityKind.POKEMON,
                    owner="self",
                    zones=("bench",),
                )
                damaged_binding = (
                    Binding("damaged_pokemon", ValueType.POKEMON),
                )
            elif "1 of your pokemon" in text:
                damaged_subject = EntityQuery(
                    EntityKind.POKEMON,
                    owner="self",
                    zones=("in_play",),
                )
                damaged_binding = (
                    Binding("damaged_pokemon", ValueType.POKEMON),
                )
            event_pattern = EventPattern(
                EventKind.DAMAGE,
                actor="opponent_attacker",
                subject=damaged_subject,
                cause="attack",
            )
            trigger_bindings = damaged_binding + (
                Binding("attacking_pokemon", ValueType.POKEMON),
                Binding("damage_amount", ValueType.INT),
            )
        elif "knocked out" in text:
            trigger = TriggerKind.ON_KNOCKOUT
            event_pattern = EventPattern(
                EventKind.KNOCK_OUT,
                subject="source_pokemon",
            )
        elif text.startswith("when ") or text.startswith("whenever "):
            trigger = TriggerKind.EVENT
            if "opponent plays" in text:
                event_pattern = EventPattern(
                    EventKind.CARD_PLAYED,
                    actor="opponent_player",
                    source="opponent_hand",
                )
            elif re.search(
                r"moves (?:from .+? )?to (?:your|the) bench", text
            ):
                opponent_move = "opponent" in text
                event_pattern = EventPattern(
                    EventKind.CARD_MOVED,
                    actor="opponent_player" if opponent_move else None,
                    subject=None if opponent_move else "source_pokemon",
                    source=(
                        "opponent_active"
                        if opponent_move
                        else "self_active"
                        if "from the active spot" in text
                        else "self_bench"
                    ),
                    object="opponent_bench" if opponent_move else "self_bench",
                )
        else:
            trigger = TriggerKind.STATIC
    elif re.search(r"\b(?:when|after) you attach\b", text):
        trigger = TriggerKind.ON_ATTACH
    elif "when you play" in text:
        trigger = TriggerKind.ON_PLAY
    elif "during pokemon checkup" in text:
        trigger = TriggerKind.CHECKUP
    elif "at the end of your turn" in text:
        trigger = TriggerKind.TURN_END
    elif text.startswith("when ") or text.startswith("whenever "):
        trigger = TriggerKind.EVENT
    else:
        trigger = TriggerKind.IMMEDIATE
    if prerequisites is None:
        if activation_costs:
            prerequisites = Predicate("can_pay_activation_costs", ())
        else:
            conditional_window = re.search(
                r"once during your turn, if (?P<cond>[^,]+(?:, and if [^,]+)?), "
                r"you may",
                text,
            )
            if conditional_window is not None:
                from .effect_grammar import _parse_condition

                prerequisites = _parse_condition(conditional_window.group("cond"))
            elif "you can't use this card during your first turn" in text:
                prerequisites = Predicate(
                    "not",
                    (Predicate("is_players_first_turn", ("self_player",)),),
                )
    return ActivationSpec(
        trigger=trigger,
        event_pattern=event_pattern,
        prerequisites=prerequisites,
        activation_costs=activation_costs,
        usage_limit=usage,
        trigger_bindings=trigger_bindings,
    )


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


def _coin_damage(match: re.Match[str], _: SourceLocation):
    coins = int(match.group("coins"))
    damage = int(match.group("damage"))
    binding = Binding("coin_result", ValueType.STRUCTURED_RESULT)
    return SequenceNode(
        (
            SampleRandomNode(
                experiment="coin_flips",
                bind=binding,
                parameters=(("count", _int(coins)),),
            ),
            _perform(
                OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                target="opponent_active",
                amount=ValueExpr(
                    "multiply",
                    ValueType.INT,
                    (
                        _int(damage),
                        VarRef("coin_result", ValueType.STRUCTURED_RESULT, "heads"),
                    ),
                ),
            ),
        )
    )


def _until_tails_damage(match: re.Match[str], _: SourceLocation):
    damage = int(match.group("damage"))
    binding = Binding("coin_result", ValueType.STRUCTURED_RESULT)
    return SequenceNode(
        (
            SampleRandomNode(experiment="flip_until_tails", bind=binding),
            _perform(
                OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                target="opponent_active",
                amount=ValueExpr(
                    "multiply",
                    ValueType.INT,
                    (
                        _int(damage),
                        VarRef("coin_result", ValueType.STRUCTURED_RESULT, "heads"),
                    ),
                ),
            ),
        )
    )


def _self_damage(match: re.Match[str], _: SourceLocation):
    return _perform(
        OperationKind.DEAL_EFFECT_DAMAGE,
        target="source_pokemon",
        amount=_int(int(match.group("damage"))),
        parameters=(("damage_role", _string("self_damage")),),
    )


def _cooldown_all(_: re.Match[str], __: SourceLocation):
    return InstallRuleNode(
        rule=RuleSpec(
            kind=RuleKind.RESTRICT_ACTION,
            subject="source_pokemon",
            parameters=(("action", _string("attack")),),
        ),
        lifetime=Lifetime(TemporalWindow.YOUR_NEXT_TURN, LifetimeAnchor.GAME_STATE),
    )


def _retreat_lock(_: re.Match[str], __: SourceLocation):
    return InstallRuleNode(
        rule=RuleSpec(
            kind=RuleKind.RESTRICT_ACTION,
            subject="defending_pokemon",
            parameters=(("action", _string("retreat")),),
        ),
        lifetime=Lifetime(TemporalWindow.OPPONENT_NEXT_TURN, LifetimeAnchor.GAME_STATE),
    )


def _reveal_hand(_: re.Match[str], __: SourceLocation):
    return _perform(
        OperationKind.REVEAL_CARDS,
        target="opponent_hand",
        parameters=(("cardinality", _string("all")),),
    )


def _discard_top(match: re.Match[str], _: SourceLocation):
    count = int(match.group("count") or 1)
    raw_owner = (match.group("owner") or "your opponent's").lower()
    owner = "self" if raw_owner == "your" else "opponent"
    return _perform(
        OperationKind.MOVE_CARDS,
        source=f"{owner}_deck_top",
        destination=f"{owner}_discard",
        amount=_int(count),
        parameters=(("reason", _string("discard_top_deck")),),
    )


def _draw(match: re.Match[str], _: SourceLocation):
    return _perform(
        OperationKind.DRAW_CARDS,
        target="self_player",
        amount=_int(int(match.group("count"))),
    )


def _optional_draw(match: re.Match[str], source: SourceLocation):
    from .effect_ir import OptionalNode, Chooser

    return OptionalNode(Chooser.SELF, _draw(match, source))


def _shuffle(_: re.Match[str], __: SourceLocation):
    return _perform(OperationKind.SHUFFLE_ZONE, target="self_deck")


def _heal(match: re.Match[str], _: SourceLocation):
    return _perform(
        OperationKind.HEAL,
        target="source_pokemon",
        amount=_int(int(match.group("amount"))),
    )


def _status(match: re.Match[str], _: SourceLocation):
    return _perform(
        OperationKind.APPLY_STATUS,
        target="opponent_active",
        parameters=(("status", _string(match.group("status").lower())),),
    )


def _both_active_ko(_: re.Match[str], __: SourceLocation):
    from .effect_ir import SimultaneousNode

    return SimultaneousNode(
        (
            _perform(OperationKind.KNOCK_OUT, target="self_active"),
            _perform(OperationKind.KNOCK_OUT, target="opponent_active"),
        )
    )


def _take_prize(match: re.Match[str], _: SourceLocation):
    return _perform(
        OperationKind.TAKE_PRIZE_CARDS,
        target="self_player",
        amount=_int(int(match.group("count") or 1)),
    )


TemplateBuilder = Callable[[re.Match[str], SourceLocation], Any]


_FULL_TEMPLATES: tuple[tuple[str, re.Pattern[str], TemplateBuilder], ...] = (
    (
        "coin_damage",
        re.compile(
            r"^Flip (?P<coins>\d+) coins\. This attack does (?P<damage>\d+) damage for each heads\.$",
            re.I,
        ),
        _coin_damage,
    ),
    (
        "until_tails_damage",
        re.compile(
            r"^Flip a coin until you get tails\. This attack does (?P<damage>\d+) damage for each heads\.$",
            re.I,
        ),
        _until_tails_damage,
    ),
    (
        "self_damage",
        re.compile(r"^This Pokemon also does (?P<damage>\d+) damage to itself\.$", re.I),
        _self_damage,
    ),
    (
        "attack_cooldown_all",
        re.compile(r"^During your next turn, this Pokemon can't use attacks\.$", re.I),
        _cooldown_all,
    ),
    (
        "defender_retreat_lock",
        re.compile(
            r"^During your opponent's next turn, the Defending Pokemon can't retreat\.$",
            re.I,
        ),
        _retreat_lock,
    ),
    (
        "reveal_opponent_hand",
        re.compile(r"^Your opponent reveals their hand\.$", re.I),
        _reveal_hand,
    ),
    (
        "discard_top_deck",
        re.compile(
            r"^Discard the top (?:(?P<count>\d+) cards?|card) of (?P<owner>your opponent's|your) deck\.$",
            re.I,
        ),
        _discard_top,
    ),
    (
        "draw_fixed",
        re.compile(r"^Draw (?P<count>\d+) cards?\.$", re.I),
        _draw,
    ),
    (
        "draw_fixed_optional",
        re.compile(r"^You may draw (?P<count>\d+) cards?\.$", re.I),
        _optional_draw,
    ),
    (
        "shuffle_self_deck",
        re.compile(r"^(?:Then, )?shuffle your deck\.$", re.I),
        _shuffle,
    ),
    (
        "heal_source",
        re.compile(r"^Heal (?P<amount>\d+) damage from this Pokemon\.$", re.I),
        _heal,
    ),
    (
        "apply_status",
        re.compile(
            r"^Your opponent's Active Pokemon is now (?P<status>Poisoned|Burned|Asleep|Paralyzed|Confused)\.$",
            re.I,
        ),
        _status,
    ),
    (
        "both_active_knockout",
        re.compile(r"^Both Active Pokemon are Knocked Out\.$", re.I),
        _both_active_ko,
    ),
    (
        "take_prize",
        re.compile(r"^(?:Then, )?take (?P<count>\d+|a) Prize cards?\.$", re.I),
        lambda match, source: _take_prize(
            _replace_group(match, "count", "1" if match.group("count").lower() == "a" else match.group("count")),
            source,
        ),
    ),
)


class _MatchProxy:
    def __init__(self, match: re.Match[str], replacements: dict[str, str]):
        self._match = match
        self._replacements = replacements

    def group(self, name: str):
        return self._replacements.get(name, self._match.group(name))


def _replace_group(match: re.Match[str], name: str, value: str):
    return _MatchProxy(match, {name: value})


_HINT_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("conditional", ("if ", "if any", "if this", "if your")),
    ("optional", ("you may", "up to")),
    ("random", ("flip a coin", "flip ", "random")),
    ("damage", ("damage", "damage counter")),
    ("search", ("search your deck", "look at the top")),
    ("draw", ("draw ", "draws ")),
    ("move_cards", ("discard", "put ", "shuffle")),
    ("attachment", ("attach", "energy")),
    ("switch", ("switch", "active pokemon")),
    ("status", ("poisoned", "burned", "asleep", "paralyzed", "confused")),
    ("persistent_rule", ("as long as", "can't ", "prevent all", "during your opponent's next turn")),
    (
        "property_or_action_modifier",
        (
            "attacks used by",
            "cost {",
            "retreat cost",
            "get +",
            "gets +",
            "gets -",
            "weakness",
            "have no abilities",
            "lose any ability",
        ),
    ),
    ("history", ("last turn", "this turn", "during your opponent's")),
    ("copy_reference", ("use it as this attack", "attacks and use it")),
    ("prize", ("prize card",)),
    ("evolution", ("evolve", "devolve")),
    ("direct_knockout", ("knock out", "knocked out")),
    ("status_recovery", ("recovers from all special conditions",)),
)


def semantic_hints(text: str) -> tuple[str, ...]:
    normalized = normalize_effect_text(text).lower()
    return tuple(
        name
        for name, needles in _HINT_PATTERNS
        if any(needle in normalized for needle in needles)
    )


_SOURCE_WRAPPER_FAMILIES = frozenset({"conditional", "optional"})


def _unresolved(
    text: str,
    source: SourceLocation,
    value_type: ValueType = ValueType.ANY,
) -> OpaqueValueExpr:
    return OpaqueValueExpr(text, source, value_type)


def _source_rule(
    family: str,
    text: str,
    source: SourceLocation,
) -> InstallRuleNode:
    property_names = {
        "damage_modifier": "attack_damage",
        "damage_override": "damage_calculation",
        "damage_prevention": "damage_event",
        "disable_effect": "effect_availability",
        "energy_provision": "energy_provided",
        "grant_attack": "available_attacks",
        "persistent_rule": "game_rule",
        "property_modifier": "card_property",
        "retreat_modifier": "retreat",
    }
    rule_kind = (
        RuleKind.PREVENT_EVENT
        if family == "damage_prevention"
        else RuleKind.CONTEXTUAL_OVERRIDE
    )
    return InstallRuleNode(
        rule=RuleSpec(
            kind=rule_kind,
            subject=_unresolved(text, source),
            event_pattern=(
                EventPattern(EventKind.DAMAGE)
                if family == "damage_prevention"
                else None
            ),
            property_name=property_names[family],
            value=_unresolved(text, source),
            parameters=(("source_family", _string(family)),),
        ),
        lifetime=Lifetime(
            TemporalWindow.WHILE_CONDITION_HOLDS,
            LifetimeAnchor.GAME_STATE,
            termination_condition=OpaquePredicate(text, source),
        ),
    )


def _source_structural_clause(
    text: str,
    source: SourceLocation,
) -> tuple[Any, tuple[str, ...]] | None:
    """Build a source-only, high-recall IR skeleton for a non-exact clause.

    This fallback never makes an exactness claim.  It identifies every
    operation/rule family directly from the printed text and keeps unresolved
    arguments as typed opaque values for later template-specific parsing.
    """

    families = source_semantic_families(text)
    if not families:
        return None

    nodes: list[Any] = []
    normalized = normalize_effect_text(text).lower()

    if "activation_declaration" in families:
        nodes.append(NoOpNode("activation and usage declaration represented by activation"))
    if "activation_prerequisite" in families:
        nodes.append(NoOpNode("play prerequisite represented by activation"))
    if "no_op" in families:
        nodes.append(NoOpNode("source text explicitly resolves this branch as no operation"))
    if "choose" in families:
        nodes.append(
            ChooseNode(
                bind=Binding(
                    f"source_choice_{source.start}",
                    ValueType.ENTITY_SET,
                    may_be_empty="may" in normalized or "up to" in normalized,
                ),
                target=TargetSpec(
                    chooser=Chooser.SELF,
                    min_count=0 if "may" in normalized or "up to" in normalized else 1,
                    max_count=None,
                    query=EntityQuery(
                        entity_kind=EntityKind.CARD,
                        constraints=(
                            OpaqueQueryConstraint(text, source),
                        ),
                    ),
                ),
            )
        )
    if "random" in families:
        nodes.append(
            SampleRandomNode(
                experiment="source_described_randomness",
                bind=Binding(
                    f"source_random_result_{source.start}",
                    ValueType.STRUCTURED_RESULT,
                ),
                parameters=(("description", _unresolved(text, source)),),
            )
        )
    if "draw" in families:
        nodes.append(
            _perform(
                OperationKind.DRAW_CARDS,
                target=_unresolved(text, source),
                amount=_unresolved(text, source, ValueType.INT),
            )
        )
    if "reveal_hand" in families:
        nodes.append(
            _perform(OperationKind.REVEAL_CARDS, target=_unresolved(text, source))
        )
    if "search" in families:
        nodes.append(
            _perform(
                OperationKind.LOOK_AT_CARDS,
                target=_unresolved(text, source),
                source=_unresolved(text, source),
                parameters=(("selection", _unresolved(text, source)),),
            )
        )
    if "energy_attachment" in families:
        nodes.append(
            _perform(
                OperationKind.ATTACH_CARD,
                target=_unresolved(text, source),
                source=_unresolved(text, source),
                amount=_unresolved(text, source, ValueType.INT),
            )
        )
    if "energy_movement" in families:
        nodes.append(
            _perform(
                OperationKind.MOVE_ATTACHMENT,
                target=_unresolved(text, source),
                source=_unresolved(text, source),
                destination=_unresolved(text, source),
            )
        )
    if "self_switch" in families or "opponent_switch" in families:
        role = "opponent" if "opponent_switch" in families else "self"
        nodes.append(
            _perform(
                OperationKind.SWITCH,
                target=_unresolved(text, source),
                parameters=(("player_role", _string(role)),),
            )
        )
    if "heal" in families:
        nodes.append(
            _perform(
                OperationKind.HEAL,
                target=_unresolved(text, source),
                amount=_unresolved(text, source, ValueType.INT),
            )
        )
    if "discard" in families:
        nodes.append(
            _perform(
                OperationKind.MOVE_CARDS,
                target=_unresolved(text, source),
                source=_unresolved(text, source),
                destination="unresolved_discard",
                amount=_unresolved(text, source, ValueType.INT),
            )
        )
    if "move_cards" in families and "damage_counters" not in families:
        nodes.append(
            _perform(
                OperationKind.MOVE_CARDS,
                target=_unresolved(text, source),
                source=_unresolved(text, source),
                destination=_unresolved(text, source),
                amount=_unresolved(text, source, ValueType.INT),
            )
        )
    if "recover" in families:
        nodes.append(
            _perform(
                OperationKind.MOVE_CARDS,
                target=_unresolved(text, source),
                source="unresolved_discard",
                destination="unresolved_hand",
                amount=_unresolved(text, source, ValueType.INT),
            )
        )
    if "exchange_cards" in families:
        nodes.append(
            _perform(
                OperationKind.MOVE_CARDS,
                target=_unresolved(text, source),
                source=_unresolved(text, source),
                destination=_unresolved(text, source),
                parameters=(("exchange", _string("simultaneous_exchange")),),
            )
        )
    if "bench" in families or "put_into_play" in families:
        nodes.append(
            _perform(
                OperationKind.MOVE_CARDS,
                target=_unresolved(text, source),
                source=_unresolved(text, source),
                destination="unresolved_play_zone",
                amount=_unresolved(text, source, ValueType.INT),
            )
        )
    if "evolution" in families:
        operation = (
            OperationKind.DEVOLVE if "devolve" in normalized else OperationKind.EVOLVE
        )
        nodes.append(
            _perform(
                operation,
                target=_unresolved(text, source),
                source=_unresolved(text, source),
            )
        )
    if "damage" in families:
        operation = (
            OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE
            if "this attack" in normalized and "does" in normalized
            else OperationKind.DEAL_EFFECT_DAMAGE
        )
        nodes.append(
            _perform(
                operation,
                target=_unresolved(text, source),
                amount=_unresolved(text, source, ValueType.INT),
            )
        )
    if "damage_counters" in families:
        nodes.append(
            _perform(
                OperationKind.PLACE_DAMAGE_COUNTERS,
                target=_unresolved(text, source),
                amount=_unresolved(text, source, ValueType.INT),
            )
        )
    if "status" in families:
        nodes.append(
            _perform(
                OperationKind.APPLY_STATUS,
                target=_unresolved(text, source),
                parameters=(("status", _unresolved(text, source, ValueType.STRING)),),
            )
        )
    if "status_recovery" in families:
        nodes.append(
            _perform(
                OperationKind.REMOVE_STATUS,
                target=_unresolved(text, source),
                parameters=(("status", _string("all")),),
            )
        )
    if "prize" in families:
        if re.search(r"\btake(?:s)?\b", normalized):
            nodes.append(
                _perform(
                    OperationKind.TAKE_PRIZE_CARDS,
                    target=_unresolved(text, source),
                    amount=_unresolved(text, source, ValueType.INT),
                )
            )
        else:
            nodes.append(_source_rule("property_modifier", text, source))
    if "deck_manipulation" in families:
        operation = (
            OperationKind.SHUFFLE_ZONE
            if "shuffl" in normalized
            else OperationKind.REORDER_ZONE
        )
        nodes.append(
            _perform(
                operation,
                target=_unresolved(text, source),
                parameters=(("scope", _unresolved(text, source)),),
            )
        )
    if "end_turn" in families:
        nodes.append(_perform(OperationKind.END_TURN, target=_unresolved(text, source)))
    if "copy_reference" in families:
        nodes.append(
            InvokeReferencedEffectNode(
                reference=_unresolved(text, source, ValueType.ATTACK),
                mode="use_as_this_attack",
                cost_policy="source_text",
                source_context_policy="source_text",
            )
        )
    if (
        "knock_out" in families
        and "not knocked out" not in normalized
        and (
            re.search(r"\bknock out\b|\bwill be knocked out\b", normalized)
            or re.search(r"(?:,|and) [^.]*\bis knocked out\b", normalized)
        )
    ):
        nodes.append(
            _perform(OperationKind.KNOCK_OUT, target=_unresolved(text, source))
        )

    rule_families = (
        "damage_modifier",
        "damage_override",
        "damage_prevention",
        "disable_effect",
        "energy_provision",
        "grant_attack",
        "property_modifier",
        "retreat_modifier",
    )
    added_specific_rule = False
    for family in rule_families:
        if family in families:
            nodes.append(_source_rule(family, text, source))
            added_specific_rule = True
    if "persistent_rule" in families and not added_specific_rule:
        nodes.append(_source_rule("persistent_rule", text, source))

    if not nodes:
        return None

    body = nodes[0] if len(nodes) == 1 else SequenceNode(tuple(nodes))
    if "conditional" in families:
        body = ConditionalNode(OpaquePredicate(text, source), body)
    if "optional" in families:
        body = OptionalNode(Chooser.SELF, body)
    semantic_families = tuple(
        family for family in families if family not in _SOURCE_WRAPPER_FAMILIES
    )
    return body, semantic_families


def _contains_non_english_script(text: str) -> bool:
    return any(
        "\u3040" <= char <= "\u30ff" or "\u4e00" <= char <= "\u9fff"
        for char in text
    )


def _try_full_template(text: str, source: SourceLocation):
    parsed = parse_exact_clause(text, source)
    if parsed is not None:
        return parsed.rule, parsed.body
    for name, pattern, builder in _FULL_TEMPLATES:
        match = pattern.fullmatch(text)
        if match is not None:
            return name, builder(match, source)
    return None


def _rewrite_refs(value: Any, mapping: dict[str, Any]) -> Any:
    """Rebuild a frozen IR tree with reference strings swapped for VarRefs."""

    if isinstance(value, (VarRef, Binding)):
        # Never rewrite inside existing references; their name fields are
        # strings but not endpoint slots.
        return value
    if isinstance(value, str) and not isinstance(value, Enum):
        return mapping.get(value, value)
    if isinstance(value, tuple):
        return tuple(_rewrite_refs(item, mapping) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        changes = {}
        for field_info in dataclasses.fields(value):
            if not field_info.init:
                continue
            old = getattr(value, field_info.name)
            new = _rewrite_refs(old, mapping)
            if new is not old:
                changes[field_info.name] = new
        return dataclasses.replace(value, **changes) if changes else value
    return value


def _tree_contains_string(value: Any, needle: str) -> bool:
    if isinstance(value, (VarRef, Binding)):
        return False
    if isinstance(value, str) and not isinstance(value, Enum):
        return value == needle
    if isinstance(value, tuple):
        return any(_tree_contains_string(item, needle) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return any(
            _tree_contains_string(getattr(value, field_info.name), needle)
            for field_info in dataclasses.fields(value)
        )
    return False


_POKEMON_TARGET_OPERATIONS = {
    OperationKind.ATTACH_CARD,
    OperationKind.HEAL,
    OperationKind.PLACE_DAMAGE_COUNTERS,
    OperationKind.SWITCH,
    OperationKind.MOVE_CARDS,
}


def _bind_first_pokemon_target(node: Any, binding: Binding) -> tuple[Any, bool]:
    """Attach ``binding`` to the first operation that selects a Pokémon."""

    if isinstance(node, PerformNode):
        target = node.operation.target
        if (
            node.bind is None
            and node.operation.kind in _POKEMON_TARGET_OPERATIONS
            and isinstance(target, TargetSpec)
            and target.query.entity_kind == EntityKind.POKEMON
        ):
            return PerformNode(node.operation, bind=binding), True
        return node, False
    if isinstance(node, OptionalNode):
        inner, bound = _bind_first_pokemon_target(node.effect, binding)
        if bound:
            return OptionalNode(node.chooser, inner, node.bind), True
        return node, False
    if isinstance(node, ConditionalNode):
        inner, bound = _bind_first_pokemon_target(node.then_effect, binding)
        if bound:
            return ConditionalNode(node.predicate, inner, node.else_effect), True
        return node, False
    if isinstance(node, SequenceNode):
        for index, child in enumerate(node.children):
            inner, bound = _bind_first_pokemon_target(child, binding)
            if bound:
                children = list(node.children)
                children[index] = inner
                return SequenceNode(tuple(children)), True
        return node, False
    return node, False


def _link_pokemon_references(children: list[Any]) -> list[Any]:
    """Resolve cross-sentence "that Pokémon" anaphora into typed bindings."""

    references = (
        "previously_referenced_pokemon",
        "previously_referenced_pokemon_attachments",
        "new_opponent_active",
    )
    provider: str | None = None
    linked = list(children)
    for index, child in enumerate(linked):
        if provider is not None and any(
            _tree_contains_string(child, reference) for reference in references
        ):
            ref = VarRef(provider, ValueType.ANY)
            linked[index] = _rewrite_refs(
                child, {reference: ref for reference in references}
            )
            child = linked[index]
        for node in walk_nodes(child) if not isinstance(child, OpaqueEffectNode) else ():
            if isinstance(node, ChooseNode) and node.target.query.entity_kind == EntityKind.POKEMON:
                provider = node.bind.name
                break
        else:
            if provider is None and index + 1 < len(linked) and any(
                _tree_contains_string(later, reference)
                for later in linked[index + 1:]
                for reference in references
            ):
                binding = Binding("referenced_pokemon", ValueType.POKEMON)
                rebuilt, bound = _bind_first_pokemon_target(child, binding)
                if bound:
                    linked[index] = rebuilt
                    provider = binding.name
    return linked


def _split_sentences(text: str) -> tuple[tuple[str, int, int], ...]:
    pieces: list[tuple[str, int, int]] = []
    depth = 0
    start = 0

    def append_piece(raw_start: int, raw_end: int) -> None:
        raw = text[raw_start:raw_end]
        stripped = raw.strip()
        if not stripped:
            return
        left_trim = len(raw) - len(raw.lstrip())
        piece_start = raw_start + left_trim
        piece_end = piece_start + len(stripped)
        if stripped.startswith("(") and pieces:
            _, prior_start, _ = pieces.pop()
            combined = text[prior_start:piece_end].strip()
            pieces.append((combined, prior_start, piece_end))
        else:
            pieces.append((stripped, piece_start, piece_end))

    for index, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        if char in ".!?" and depth == 0:
            append_piece(start, index + 1)
            start = index + 1
        elif char == "\n" and depth == 0 and index + 1 < len(text) and text[index + 1] == "\n":
            append_piece(start, index)
            start = index + 1
    append_piece(start, len(text))
    return tuple(pieces)


def compile_effect(record: RawEffectRecord) -> CompilationResult:
    raw_text = record.raw_text.strip()
    normalized = normalize_effect_text(raw_text)
    whole_source = SourceLocation("effect_text", 0, len(raw_text))
    matched_rules: list[str] = []
    provenance: list[NodeProvenance] = []
    unmatched: list[SourceLocation] = []
    warnings: list[str] = []

    translated = _TRANSLATION_OVERRIDES.get(raw_text)
    full = _try_full_template(normalized, whole_source)
    if translated is not None:
        translated_full = _try_full_template(
            normalize_effect_text(translated),
            whole_source,
        )
        if translated_full is None:
            body = OpaqueEffectNode(
                raw_text,
                whole_source,
                "translation override did not match exact grammar",
            )
            confidence = Confidence.UNKNOWN
            status = CompilationStatus.OPAQUE
            unmatched.append(whole_source)
        else:
            rule_name, body = translated_full
            matched_rules.append("reviewed_translation_override")
            matched_rules.append(rule_name)
            provenance.append(
                NodeProvenance(
                    node_path="body",
                    source=whole_source,
                    confidence=Confidence.EXACT_OVERRIDE,
                    parser_rule="reviewed_translation_override",
                )
            )
            confidence = Confidence.EXACT_OVERRIDE
            status = CompilationStatus.EXACT
    elif full is not None:
        rule_name, body = full
        matched_rules.append(rule_name)
        provenance.append(
            NodeProvenance(
                node_path="body",
                source=whole_source,
                confidence=Confidence.EXACT_TEMPLATE,
                parser_rule=rule_name,
            )
        )
        confidence = Confidence.EXACT_TEMPLATE
        status = CompilationStatus.EXACT
    else:
        children = []
        opaque_clauses = 0
        for index, (raw_sentence, start, end) in enumerate(_split_sentences(raw_text)):
            sentence = normalize_effect_text(raw_sentence)
            location = SourceLocation("effect_text", start, end)
            clause = _try_full_template(sentence, location)
            if clause is None:
                hints = semantic_hints(sentence)
                reason = "no exact semantic grammar matched"
                children.append(OpaqueEffectNode(sentence, location, reason, hints))
                opaque_clauses += 1
                unmatched.append(location)
                provenance.append(
                    NodeProvenance(
                        node_path=f"body.children[{index}]",
                        source=location,
                        confidence=Confidence.UNKNOWN,
                        parser_rule="opaque_fallback",
                        warnings=(reason,),
                    )
                )
            else:
                rule_name, node = clause
                matched_rules.append(rule_name)
                children.append(node)
                provenance.append(
                    NodeProvenance(
                        node_path=f"body.children[{index}]",
                        source=location,
                        confidence=Confidence.EXACT_TEMPLATE,
                        parser_rule=rule_name,
                    )
                )
        if not children:
            children = [OpaqueEffectNode(raw_text, whole_source, "empty or unparsable effect text")]
            opaque_clauses = 1
            unmatched.append(whole_source)
        children = _link_pokemon_references(children)
        body = children[0] if len(children) == 1 else SequenceNode(tuple(children))
        if opaque_clauses == len(children):
            confidence = Confidence.UNKNOWN
            status = CompilationStatus.OPAQUE
        elif opaque_clauses:
            confidence = Confidence.PARTIAL
            status = CompilationStatus.PARTIAL
            warnings.append("effect contains structured and fully opaque clauses")
        else:
            confidence = Confidence.EXACT_TEMPLATE
            status = CompilationStatus.EXACT

    if _contains_non_english_script(raw_text):
        warnings.append("effect contains non-English script and requires a reviewed override")

    activation = _activation_for(record)
    if any(
        item.name == "attacking_pokemon" for item in activation.trigger_bindings
    ) and _tree_contains_string(body, "attacking_pokemon"):
        # The trigger provides the attacker as a binding; reference it as a
        # typed variable rather than a loose string.
        body = _rewrite_refs(
            body, {"attacking_pokemon": VarRef("attacking_pokemon", ValueType.POKEMON)}
        )
    effect = SemanticEffect(
        source=record.source,
        activation=activation,
        body=body,
        raw_text=raw_text,
    )
    unresolved_fragments = (
        opaque_fragment_count(effect.activation)
        + opaque_fragment_count(effect.body)
    )
    if status == CompilationStatus.EXACT and unresolved_fragments:
        status = CompilationStatus.PARTIAL
        confidence = Confidence.PARTIAL
        warnings.append(
            "exact body template has unresolved activation or value fragments"
        )
    schema_issues = validate_effect(effect)
    error_issues = [
        issue for issue in schema_issues if issue.severity == Severity.ERROR
    ]
    if error_issues and all(issue.code == "unbound_variable" for issue in error_issues):
        # A clause referenced a binding (e.g. a coin result) whose producing
        # sibling clause did not parse.  Demote the referencing clause to an
        # opaque node rather than reporting a schema error for the effect.
        demote_indexes: set[int] = set()
        demote_whole = not isinstance(effect.body, SequenceNode)
        for issue in error_issues:
            child = re.match(r"body\.children\[(\d+)\]", issue.path)
            if child is not None:
                demote_indexes.add(int(child.group(1)))
            else:
                demote_whole = True
        reason = "clause references a binding that is not in scope"
        if demote_whole:
            body = OpaqueEffectNode(
                normalized, whole_source, reason, semantic_hints(normalized)
            )
            unmatched.append(whole_source)
            status = CompilationStatus.OPAQUE
            confidence = Confidence.UNKNOWN
        else:
            demoted_children = list(effect.body.children)
            for index in demote_indexes:
                child_source = whole_source
                for item in provenance:
                    if item.node_path == f"body.children[{index}]":
                        child_source = item.source
                        break
                sentence = normalize_effect_text(
                    raw_text[child_source.start:child_source.end]
                )
                demoted_children[index] = OpaqueEffectNode(
                    sentence, child_source, reason, semantic_hints(sentence)
                )
                unmatched.append(child_source)
            body = SequenceNode(tuple(demoted_children))
            if all(
                isinstance(child, OpaqueEffectNode) for child in demoted_children
            ):
                status = CompilationStatus.OPAQUE
                confidence = Confidence.UNKNOWN
            else:
                status = CompilationStatus.PARTIAL
                confidence = Confidence.PARTIAL
        warnings.append("demoted clauses with out-of-scope bindings to opaque")
        effect = SemanticEffect(
            source=record.source,
            activation=effect.activation,
            body=body,
            raw_text=raw_text,
        )
        schema_issues = validate_effect(effect)
    if any(issue.severity == Severity.ERROR for issue in schema_issues):
        status = CompilationStatus.SCHEMA_ERROR

    extraction = ExtractionReport(
        effect_id=effect.effect_id,
        parser_version=PARSER_VERSION,
        overall_confidence=confidence,
        provenance=tuple(provenance),
        unmatched_spans=tuple(unmatched),
        warnings=tuple(warnings),
    )
    effect = dataclasses.replace(
        effect,
        quality=EffectQuality(
            status=status,
            has_opaque_fragments=bool(
                opaque_fragment_count(effect.activation)
                + opaque_fragment_count(effect.body)
            ),
        ),
    )
    return CompilationResult(
        record=record,
        effect=effect,
        extraction=extraction,
        status=status,
        matched_rules=tuple(matched_rules),
        schema_issues=schema_issues,
    )


def load_raw_effect_records(
    csv_path: str | Path,
    *,
    cards: Any = None,
) -> tuple[tuple[RawEffectRecord, ...], dict[str, int]]:
    """Load printed text with identities aligned to canonical definitions.

    Reusing the production definitions preserves canonical skill ordering,
    CABT attack ownership, reviewed text overrides, and identical effect
    identities across audit and runtime consumers.
    """

    if cards is None:
        from .card_db import load_card_db

        cards = load_card_db(csv_path)
    sources_by_row: dict[int, EffectSource] = {}
    for card in cards.values():
        effects = list(card.semantic_effects)
        for skill in card.skills:
            effects.extend(skill.semantic_effects)
        for attack in card.attacks:
            effects.extend(attack.semantic_effects)
        for effect in effects:
            source_row = effect.source.source_row
            if source_row is None:
                raise ValueError(
                    f"{effect.effect_id} has no printed source row"
                )
            if source_row in sources_by_row:
                raise ValueError(
                    f"multiple effects link to CSV row {source_row}"
                )
            sources_by_row[source_row] = effect.source

    records: list[RawEffectRecord] = []
    card_ids: set[int] = set()
    attack_rows = 0
    card_rule_rows = 0
    effect_rows = 0
    consumed_source_rows: set[int] = set()
    component_counts: Counter[tuple[int, str]] = Counter()
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as handle:
        for row_number, row in enumerate(csv.DictReader(handle), start=2):
            card_id = int(row["Card ID"])
            card_ids.add(card_id)
            move_name = (row.get("Move Name") or "").strip()
            effect_text = (row.get("Effect Explanation") or "").strip()
            stage = (row.get("Stage (Pokémon)/Type (Energy and Trainer)") or "").strip()
            is_tera = move_name.strip("[] ").casefold() == "tera"
            if is_tera:
                card_rule_rows += 1
            elif move_name and move_name != "n/a":
                attack_rows += 1
            if not effect_text or effect_text == "n/a":
                continue
            effect_rows += 1
            source = sources_by_row.get(row_number)
            if source is None:
                raise ValueError(
                    f"CSV effect row {row_number} has no strict definition link"
                )
            consumed_source_rows.add(row_number)
            if is_tera:
                source_kind = "tera_rule"
                component_name = "Tera"
            elif move_name.startswith("[Ability]"):
                source_kind = "ability"
                component_name = move_name.removeprefix("[Ability]").strip()
            elif move_name and move_name != "n/a":
                source_kind = "attack"
                component_name = move_name
            else:
                source_kind = stage or "card"
                component_name = stage or "card_effect"
            count_key = (card_id, source_kind)
            component_index = component_counts[count_key]
            component_counts[count_key] += 1
            records.append(
                RawEffectRecord(
                    row_number=row_number,
                    card_id=card_id,
                    card_name=source.card_name,
                    source_kind=source_kind,
                    component_name=component_name,
                    component_index=component_index,
                    raw_text=effect_text,
                    raw_damage=(row.get("Damage") or "").strip(),
                    raw_cost=(row.get("Cost") or "").strip(),
                    attack_id=source.attack_id,
                    card_type_label=stage,
                    definition_component_kind=source.component_kind,
                    definition_component_name=source.component_name,
                    definition_component_index=source.component_index,
                )
            )
    unconsumed = set(sources_by_row) - consumed_source_rows
    if unconsumed:
        raise ValueError(
            "strict definitions contain effects without printed rows: "
            f"{sorted(unconsumed)[:8]}"
        )
    return tuple(records), {
        "cards_total": len(card_ids),
        "all_card_ids": sorted(card_ids),
        "attack_or_ability_rows_total": attack_rows,
        "card_rule_rows_total": card_rule_rows,
        "effect_text_rows_total": effect_rows,
    }


def _result_detail(result: CompilationResult) -> dict[str, Any]:
    if result.status == CompilationStatus.EXACT:
        gap_category = None
    elif result.status == CompilationStatus.SCHEMA_ERROR:
        gap_category = "schema_validation_error"
    elif _contains_non_english_script(result.record.raw_text):
        gap_category = "manual_translation_or_override_required"
    elif result.status == CompilationStatus.PARTIAL:
        gap_category = "structured_with_opaque_clause_remaining"
    else:
        gap_category = "source_parse_missing"
    fragments = list(
        iter_opaque_fragments(result.effect.activation, "activation")
    ) + list(iter_opaque_fragments(result.effect.body, "body"))
    return {
        "effect_id": result.effect.effect_id,
        "row_number": result.record.row_number,
        "card_id": result.record.card_id,
        "card_name": result.record.card_name,
        "source_kind": result.record.source_kind,
        "component_name": result.record.component_name,
        "status": result.status.value,
        "gap_category": gap_category,
        "matched_rules": list(result.matched_rules),
        "opaque_nodes": opaque_node_count(result.effect.body),
        "opaque_fragments": (
            opaque_fragment_count(result.effect.activation)
            + opaque_fragment_count(result.effect.body)
        ),
        "unresolved_fragments": [
            {
                "path": path,
                "fragment_type": fragment.__class__.__name__,
            }
            for path, fragment in fragments
        ],
        "source_semantic_families": list(
            source_semantic_families(result.record.raw_text)
        ),
        "unmatched_spans": [to_data(span) for span in result.extraction.unmatched_spans],
        "warnings": list(result.extraction.warnings),
        "schema_issues": [to_data(issue) for issue in result.schema_issues],
        "raw_text": result.record.raw_text,
        "canonical_body_sha256": hashlib.sha256(
            canonical_body_json(result.effect).encode("utf-8")
        ).hexdigest(),
    }


def load_deck_card_inventory(paths: Iterable[str | Path]) -> dict[str, Any]:
    """Read every simple card-id deck CSV below the supplied files/directories."""

    deck_files: set[Path] = set()
    missing_paths: list[str] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_file():
            deck_files.add(path)
        elif path.is_dir():
            deck_files.update(path.rglob("*.csv"))
        else:
            missing_paths.append(str(path))

    card_ids: set[int] = set()
    card_slots = 0
    invalid_rows: list[dict[str, Any]] = []
    for path in sorted(deck_files):
        for line_number, raw_line in enumerate(
            path.read_text(encoding="utf-8-sig").splitlines(),
            start=1,
        ):
            value = raw_line.strip()
            if not value:
                continue
            try:
                card_id = int(value)
            except ValueError:
                invalid_rows.append(
                    {
                        "path": str(path),
                        "line_number": line_number,
                        "value": value,
                    }
                )
                continue
            card_ids.add(card_id)
            card_slots += 1
    return {
        "deck_files": len(deck_files),
        "card_slots": card_slots,
        "unique_card_ids": len(card_ids),
        "card_ids": sorted(card_ids),
        "missing_paths": missing_paths,
        "invalid_rows": invalid_rows,
    }


def audit_effect_corpus(
    csv_path: str | Path,
    *,
    deck_paths: Iterable[str | Path] = (),
) -> dict[str, Any]:
    from .card_db import load_card_db_with_audit

    cards, card_audit = load_card_db_with_audit(csv_path)
    records, inventory = load_raw_effect_records(csv_path, cards=cards)
    all_card_ids = set(inventory.pop("all_card_ids"))
    results = tuple(
        card_audit.compilation_results[record.source.stable_id]
        for record in records
    )
    deck_inventory = load_deck_card_inventory(deck_paths)
    deck_card_ids = frozenset(deck_inventory["card_ids"])
    status_counts = Counter(result.status.value for result in results)
    unresolved_type_counts: Counter[str] = Counter()
    unresolved_field_counts: Counter[str] = Counter()
    for result in results:
        fragments = list(
            iter_opaque_fragments(result.effect.activation, "activation")
        ) + list(iter_opaque_fragments(result.effect.body, "body"))
        for path, fragment in fragments:
            unresolved_type_counts[fragment.__class__.__name__] += 1
            field = "other"
            for candidate in (
                "prerequisites",
                "termination_condition",
                "predicate",
                "constraints",
                "reference",
                "destination",
                "source",
                "target",
                "amount",
                "value",
                "parameters",
            ):
                if candidate in path:
                    field = candidate
                    break
            unresolved_field_counts[field] += 1
    parser_rule_counts = Counter(rule for result in results for rule in result.matched_rules)
    source_family_counts: Counter[str] = Counter()
    source_family_sets: list[tuple[str, ...]] = []
    cross_clause_references = 0
    cost_or_failure_semantics = 0
    multiple_trigger_windows = 0
    for record in records:
        analysis_text = _TRANSLATION_OVERRIDES.get(record.raw_text, record.raw_text)
        families = source_semantic_families(analysis_text)
        source_family_sets.append(families)
        source_family_counts.update(families)
        normalized_source = normalize_effect_text(analysis_text).lower()
        if re.search(
            r"\bif you do\b|\bin this way\b|\bthat card\b|\bthose cards\b|"
            r"\bthe other\b|\bfor each of those\b",
            normalized_source,
        ):
            cross_clause_references += 1
        if re.search(
            r"\byou can use this card only\b|\bif you can't\b|\bin order to\b|"
            r"\bdiscard .* if you do\b|\bif you don't\b",
            normalized_source,
        ):
            cost_or_failure_semantics += 1
        trigger_markers = sum(
            marker in normalized_source
            for marker in (
                "once during",
                "when ",
                "whenever ",
                "during pokemon checkup",
                "at the end of",
                "as long as",
            )
        )
        if trigger_markers > 1:
            multiple_trigger_windows += 1
    gap_reason_counts = Counter(
        detail["gap_category"]
        for result in results
        if (detail := _result_detail(result))["gap_category"] is not None
    )

    issue_rows: list[dict[str, Any]] = []
    cards_not_fit: set[int] = set()
    cards_with_effects = {result.record.card_id for result in results}
    for result in results:
        if result.status != CompilationStatus.EXACT:
            cards_not_fit.add(result.record.card_id)
            issue_rows.append(
                {
                    "severity": "warning" if result.status != CompilationStatus.SCHEMA_ERROR else "error",
                    "category": "effect_not_exact",
                    **_result_detail(result),
                }
            )
        for warning in result.extraction.warnings:
            issue_rows.append(
                {
                    "severity": "warning",
                    "category": "extraction_warning",
                    "effect_id": result.effect.effect_id,
                    "card_id": result.record.card_id,
                    "card_name": result.record.card_name,
                    "message": warning,
                }
            )
        for issue in result.schema_issues:
            issue_rows.append(
                {
                    "severity": issue.severity.value,
                    "category": "schema_validation",
                    "effect_id": result.effect.effect_id,
                    "card_id": result.record.card_id,
                    "card_name": result.record.card_name,
                    "code": issue.code,
                    "path": issue.path,
                    "message": issue.message,
                }
            )

    by_text: defaultdict[str, list[CompilationResult]] = defaultdict(list)
    by_body: defaultdict[str, list[CompilationResult]] = defaultdict(list)
    by_effect_id: defaultdict[str, list[CompilationResult]] = defaultdict(list)
    for result in results:
        by_text[normalize_effect_text(result.record.raw_text).lower()].append(result)
        by_body[canonical_body_json(result.effect)].append(result)
        by_effect_id[result.effect.effect_id].append(result)

    duplicate_text_groups = {text: group for text, group in by_text.items() if len(group) > 1}
    conflicting_duplicate_texts = []
    consistent_duplicate_texts = []
    for text, group in duplicate_text_groups.items():
        bodies = {canonical_body_json(item.effect) for item in group}
        payload = {
            "normalized_text": text,
            "occurrences": len(group),
            "card_ids": sorted({item.record.card_id for item in group}),
            "canonical_body_count": len(bodies),
        }
        if len(bodies) == 1:
            consistent_duplicate_texts.append(payload)
            issue_rows.append(
                {
                    "severity": "info",
                    "category": "consistent_duplicate_text",
                    **payload,
                }
            )
        else:
            conflicting_duplicate_texts.append(payload)
            issue_rows.append(
                {
                    "severity": "error",
                    "category": "duplicate_text_conflict",
                    **payload,
                }
            )

    canonical_collisions = []
    for body, group in by_body.items():
        texts = {normalize_effect_text(item.record.raw_text).lower() for item in group}
        if len(texts) <= 1:
            continue
        payload = {
            "canonical_body_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            "different_text_count": len(texts),
            "effect_count": len(group),
            "texts": sorted(texts),
            "card_ids": sorted({item.record.card_id for item in group}),
        }
        canonical_collisions.append(payload)
        issue_rows.append(
            {
                "severity": "info",
                "category": "different_text_same_canonical_body",
                **payload,
            }
        )

    duplicate_effect_ids = []
    for effect_id, group in by_effect_id.items():
        if len(group) > 1:
            payload = {
                "effect_id": effect_id,
                "occurrences": len(group),
                "rows": [item.record.row_number for item in group],
            }
            duplicate_effect_ids.append(payload)
            issue_rows.append(
                {"severity": "error", "category": "duplicate_effect_id", **payload}
            )

    severity_counts = Counter(row["severity"] for row in issue_rows)
    unsupported_language = sum(
        _contains_non_english_script(result.record.raw_text) for result in results
    )
    suspicious_exact = sum(
        result.status == CompilationStatus.EXACT
        and (
            (
                opaque_fragment_count(result.effect.activation)
                + opaque_fragment_count(result.effect.body)
            )
            > 0
            or bool(result.extraction.unmatched_spans)
        )
        for result in results
    )

    corpus_card_ids = {result.record.card_id for result in results}
    missing_deck_card_ids = deck_card_ids - all_card_ids
    deck_inventory["card_ids_missing_from_card_corpus"] = sorted(missing_deck_card_ids)
    deck_inventory["cards_with_effect_text"] = len(deck_card_ids & corpus_card_ids)
    deck_inventory["cards_without_effect_text"] = len(
        deck_card_ids - corpus_card_ids - missing_deck_card_ids
    )

    report = {
        "schema_version": results[0].effect.schema_version if results else "",
        "parser_version": PARSER_VERSION,
        "input": str(Path(csv_path)),
        "inventory": {
            **inventory,
            "cards_with_effect_text": len(cards_with_effects),
            "cards_without_effect_text": inventory["cards_total"] - len(cards_with_effects),
            "unique_exact_effect_texts": len(by_text),
            "unique_normalized_templates": len(
                {normalized_template(result.record.raw_text) for result in results}
            ),
        },
        "coverage": {
            "status_counts": dict(sorted(status_counts.items())),
            "exact_effects": status_counts[CompilationStatus.EXACT.value],
            "partial_effects": status_counts[CompilationStatus.PARTIAL.value],
            "fully_opaque_effects": status_counts[CompilationStatus.OPAQUE.value],
            "effects_with_unresolved_fragments": sum(
                (
                    opaque_fragment_count(result.effect.activation)
                    + opaque_fragment_count(result.effect.body)
                )
                > 0
                for result in results
            ),
            "unresolved_fragments_total": sum(unresolved_type_counts.values()),
            "unresolved_fragment_counts_by_type": dict(
                sorted(unresolved_type_counts.items())
            ),
            "unresolved_fragment_counts_by_field": dict(
                sorted(unresolved_field_counts.items())
            ),
            "effects_not_exact": len(results) - status_counts[CompilationStatus.EXACT.value],
            "cards_with_nonexact_effects": len(cards_not_fit),
            "parser_rule_counts": dict(sorted(parser_rule_counts.items())),
            "source_complexity": {
                "semantic_family_counts": dict(sorted(source_family_counts.items())),
                "multi_family_effects": sum(
                    len(families) > 1 for families in source_family_sets
                ),
                "multi_clause_effects": sum(
                    len(_split_sentences(record.raw_text)) > 1 for record in records
                ),
                "cross_clause_reference_candidates": cross_clause_references,
                "cost_or_failure_semantics_candidates": cost_or_failure_semantics,
                "multiple_trigger_window_candidates": multiple_trigger_windows,
            },
            "gap_reason_counts": dict(sorted(gap_reason_counts.items())),
            "nonexact_normalized_templates": len(
                {
                    normalized_template(result.record.raw_text)
                    for result in results
                    if result.status != CompilationStatus.EXACT
                }
            ),
            "unsupported_language_effects": unsupported_language,
            "suspicious_exact_effects": suspicious_exact,
        },
        "deck_inventory": deck_inventory,
        "duplicates": {
            "consistent_duplicate_text_groups": len(consistent_duplicate_texts),
            "conflicting_duplicate_text_groups": len(conflicting_duplicate_texts),
            "different_text_same_canonical_body_groups": len(canonical_collisions),
            "duplicate_effect_id_groups": len(duplicate_effect_ids),
            "consistent_duplicate_text_details": consistent_duplicate_texts,
            "conflicting_duplicate_text_details": conflicting_duplicate_texts,
            "canonical_collision_details": canonical_collisions,
            "duplicate_effect_id_details": duplicate_effect_ids,
        },
        "issues": {
            "counts_by_severity": dict(sorted(severity_counts.items())),
            "counts_by_category": dict(
                sorted(Counter(row["category"] for row in issue_rows).items())
            ),
            "distinct_effect_ids": len(
                {row["effect_id"] for row in issue_rows if "effect_id" in row}
            ),
            "distinct_card_ids": len(
                {row["card_id"] for row in issue_rows if "card_id" in row}
            ),
            "total": len(issue_rows),
            "details": issue_rows,
        },
        "effects": [_result_detail(result) for result in results],
    }
    return report


def write_audit_report(report: dict[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


__all__ = [
    "CompilationResult",
    "CompilationStatus",
    "PARSER_VERSION",
    "RawEffectRecord",
    "audit_effect_corpus",
    "compile_effect",
    "load_deck_card_inventory",
    "load_raw_effect_records",
    "normalize_effect_text",
    "normalized_template",
    "semantic_hints",
    "write_audit_report",
]
