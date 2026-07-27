"""Conservative printed-text compiler for the canonical effect IR.

The compiler emits exact semantic trees only for anchored templates it fully
understands, preserves unsupported text with ``OpaqueEffectNode``, and
attaches structured extraction diagnostics.
Corpus I/O and reporting live in :mod:`pokemon_tcg_ai.effect_audit`.
"""

from __future__ import annotations

import re
import unicodedata
import dataclasses
from dataclasses import dataclass, is_dataclass
from enum import Enum
from typing import Any

from .effect_ir import (
    ActivationSpec,
    Binding,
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
    Literal,
    NodeProvenance,
    OpaqueEffectNode,
    OpaquePredicate,
    Operation,
    OperationKind,
    PerformNode,
    Predicate,
    OptionalNode,
    SemanticEffect,
    SequenceNode,
    Severity,
    SourceLocation,
    TargetSpec,
    TriggerKind,
    UsageLimit,
    UsageScope,
    ResetWindow,
    ValueExpr,
    ValueType,
    VarRef,
    opaque_fragment_count,
    replace_refs,
    validate_effect,
    walk_nodes,
)
from .effect_grammar import ENERGY_TYPES, parse_exact_clause


PARSER_VERSION = "effect-source-parser.v5"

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


def reviewed_translation(text: str) -> str | None:
    """Return the exact reviewed translation for source text, when present."""

    return _TRANSLATION_OVERRIDES.get(text)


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
                    f"energy_type:{ENERGY_TYPES[energy_symbol]}",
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


def contains_non_english_script(text: str) -> bool:
    return any(
        "\u3040" <= char <= "\u30ff" or "\u4e00" <= char <= "\u9fff"
        for char in text
    )


def _try_full_template(text: str, source: SourceLocation):
    parsed = parse_exact_clause(text, source)
    if parsed is not None:
        return parsed.rule, parsed.body
    return None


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
            linked[index] = replace_refs(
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


def split_effect_sentences(text: str) -> tuple[tuple[str, int, int], ...]:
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

    translated = reviewed_translation(raw_text)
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
        for index, (raw_sentence, start, end) in enumerate(
            split_effect_sentences(raw_text)
        ):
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

    if contains_non_english_script(raw_text):
        warnings.append("effect contains non-English script and requires a reviewed override")

    activation = _activation_for(record)
    if any(
        item.name == "attacking_pokemon" for item in activation.trigger_bindings
    ) and _tree_contains_string(body, "attacking_pokemon"):
        # The trigger provides the attacker as a binding; reference it as a
        # typed variable rather than a loose string.
        body = replace_refs(
            body, {"attacking_pokemon": VarRef("attacking_pokemon", ValueType.POKEMON)}
        )
    effect = SemanticEffect(
        source=record.source,
        activation=activation,
        body=body,
        raw_text=raw_text,
        compiler_version=PARSER_VERSION,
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
            compiler_version=PARSER_VERSION,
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

_AUDIT_COMPAT_EXPORTS = frozenset(
    {
        "audit_effect_corpus",
        "load_deck_card_inventory",
        "load_raw_effect_records",
        "write_audit_report",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily preserve the pre-split audit imports without a compiler cycle."""

    if name in _AUDIT_COMPAT_EXPORTS:
        from . import effect_audit

        return getattr(effect_audit, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CompilationResult",
    "CompilationStatus",
    "PARSER_VERSION",
    "RawEffectRecord",
    "audit_effect_corpus",
    "compile_effect",
    "contains_non_english_script",
    "load_deck_card_inventory",
    "load_raw_effect_records",
    "normalize_effect_text",
    "normalized_template",
    "reviewed_translation",
    "semantic_hints",
    "split_effect_sentences",
    "write_audit_report",
]
