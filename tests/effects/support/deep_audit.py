"""Deeper, clause-associated AST audits and reviewed corpus contracts.

The base audit checks whether semantic evidence appears anywhere in an AST.
This module adds two stronger oracles:

* source actions are matched, in order, to operations carrying the same
  quantity, owner, and zone;
* reviewed contracts pin the intended semantics of representative difficult
  cards without depending on parser rule names.

Everything here is test-only.  No parser helper is used to derive expectations.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from typing import Any, Iterator, Sequence

from pokemon_tcg_ai.effects.ir import (
    ChoiceNode,
    ConditionalNode,
    CostGateNode,
    ForEachNode,
    InstallTriggerNode,
    Literal,
    Operation,
    OptionalNode,
    PerformNode,
    SampleRandomNode,
    SemanticEffect,
    SequenceNode,
    SimultaneousNode,
    TargetSpec,
    ValueExpr,
    VarRef,
)
from pokemon_tcg_ai.effects.schema import CompilationResult, CompilationStatus

from tests.effects.support.audit import (
    ERROR,
    AuditFinding,
    _parameter_items,
    collect_ast_facts,
    collect_value_facts,
)
from tests.effects.cases.golden import (
    CANONICAL_GOLDEN_SPECS,
    CANONICAL_PHENOMENA,
)


def _text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    normalized = normalized.replace("’", "'").replace("‘", "'")
    normalized = normalized.replace("Pokémon", "Pokemon").replace("pokémon", "pokemon")
    return re.sub(r"\s+", " ", normalized).strip().lower()


def _iter_values(value: Any) -> Iterator[Any]:
    yield value
    if is_dataclass(value):
        for field in fields(value):
            yield from _iter_values(getattr(value, field.name))
    elif isinstance(value, dict):
        for child in value.values():
            yield from _iter_values(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from _iter_values(child)


def _ints(value: Any) -> tuple[int, ...]:
    return tuple(
        item.value
        for item in _iter_values(value)
        if isinstance(item, Literal)
        and isinstance(item.value, int)
        and not isinstance(item.value, bool)
    )


@dataclass(frozen=True)
class OperationView:
    index: int
    path: str
    kind: str
    scopes: frozenset[str]
    target_scopes: frozenset[str]
    source_scopes: frozenset[str]
    destination_scopes: frozenset[str]
    amounts: tuple[int, ...]
    parameters: frozenset[tuple[str, str]]


def _node_operations(node: Any, path: str) -> Iterator[tuple[str, Operation]]:
    if isinstance(node, PerformNode):
        yield path, node.operation
    elif isinstance(node, (SequenceNode, SimultaneousNode)):
        for index, child in enumerate(node.children):
            yield from _node_operations(child, f"{path}.children[{index}]")
    elif isinstance(node, ConditionalNode):
        yield from _node_operations(node.then_effect, f"{path}.then_effect")
        if node.else_effect is not None:
            yield from _node_operations(node.else_effect, f"{path}.else_effect")
    elif isinstance(node, OptionalNode):
        yield from _node_operations(node.effect, f"{path}.effect")
    elif isinstance(node, ChoiceNode):
        for index, option in enumerate(node.options):
            yield from _node_operations(option.effect, f"{path}.options[{index}]")
    elif isinstance(node, ForEachNode):
        yield from _node_operations(node.effect, f"{path}.effect")
    elif isinstance(node, CostGateNode):
        for index, cost in enumerate(node.costs):
            yield from _node_operations(cost, f"{path}.costs[{index}]")
        yield from _node_operations(node.effect, f"{path}.effect")
    elif isinstance(node, InstallTriggerNode):
        yield from _node_operations(node.effect, f"{path}.effect")


def operation_views(effect: SemanticEffect) -> tuple[OperationView, ...]:
    raw: list[tuple[str, Operation]] = []
    for index, cost in enumerate(effect.activation.activation_costs):
        raw.extend(_node_operations(cost, f"activation.costs[{index}]"))
    raw.extend(_node_operations(effect.body, "body"))

    views: list[OperationView] = []
    for index, (path, operation) in enumerate(raw):
        field_scopes = {
            name: {
                fact.value
                for fact in collect_value_facts(
                    getattr(operation, name), f"{path}.{name}"
                )
                if fact.category == "scope"
            }
            for name in ("target", "source", "destination")
        }
        parameter_scopes = {
            fact.value
            for fact in collect_value_facts(
                operation.parameters, f"{path}.parameters"
            )
            if fact.category == "scope"
        }
        scopes = set().union(*field_scopes.values(), parameter_scopes)
        parameters: set[tuple[str, str]] = set()
        parameter_items = _parameter_items(operation.parameters)
        for name, value in parameter_items:
            if isinstance(value, Literal):
                parameters.add((name, str(value.value).lower()))
        if operation.kind.value == "switch":
            player = dict(parameter_items).get("player")
            if isinstance(player, Literal) and player.value in {"self", "opponent"}:
                scopes.update({f"{player.value}_active", f"{player.value}_bench"})
        views.append(
            OperationView(
                index=index,
                path=path,
                kind=operation.kind.value,
                scopes=frozenset(scopes),
                target_scopes=frozenset(field_scopes["target"]),
                source_scopes=frozenset(field_scopes["source"]),
                destination_scopes=frozenset(field_scopes["destination"]),
                amounts=_ints(operation.amount),
                parameters=frozenset(parameters),
            )
        )
    return tuple(views)


@dataclass(frozen=True)
class SourceAction:
    code: str
    start: int
    evidence: str
    accepted_kinds: tuple[str, ...]
    amount: int | None = None
    required_scope: str | None = None
    scope_role: str = "any"
    required_parameter: tuple[str, str] | None = None


def _scope_from_phrase(phrase: str) -> str | None:
    # A trailing "for each ..." clause describes a count source, not the
    # operation's own endpoint; never derive the target scope from it.
    value = phrase.lower().split(" for each ")[0]
    if "itself" in value or "this pokemon" in value:
        return "self"
    if "opponent's active" in value or "defending pokemon" in value:
        return "opponent_active"
    if "opponent's bench" in value or "opponent's benched" in value:
        return "opponent_bench"
    if "your active" in value:
        return "self_active"
    if "your bench" in value or "your benched" in value:
        return "self_bench"
    if "opponent's hand" in value or (
        "your opponent" in value and "their hand" in value
    ):
        return "opponent_hand"
    if "opponent's deck" in value or (
        "your opponent" in value and "their deck" in value
    ):
        return "opponent_deck"
    if "opponent's discard" in value:
        return "opponent_discard"
    if "your hand" in value:
        return "self_hand"
    if "your deck" in value:
        return "self_deck"
    if "your discard" in value:
        return "self_discard"
    if "your pokemon" in value:
        return "self"
    if "opponent's pokemon" in value:
        return "opponent"
    return None


def _add_action(
    actions: list[SourceAction],
    match: re.Match[str],
    code: str,
    kinds: Sequence[str],
    *,
    amount: int | None = None,
    scope: str | None = None,
    scope_role: str = "any",
    parameter: tuple[str, str] | None = None,
) -> None:
    actions.append(
        SourceAction(
            code=code,
            start=match.start(),
            evidence=match.group(0),
            accepted_kinds=tuple(kinds),
            amount=amount,
            required_scope=scope,
            scope_role=scope_role,
            required_parameter=parameter,
        )
    )


def source_actions(raw_text: str) -> tuple[SourceAction, ...]:
    """Extract only high-confidence imperative consequences from source text."""

    text = _text(raw_text)
    actions: list[SourceAction] = []

    damage_pattern = re.compile(
        r"\bthis (?P<subject>attack|pokemon) (?:also )?does "
        r"(?P<n>\d+) (?:(?:more|less) )?damage"
        r"(?P<target> to [^.!?]{0,90})?"
    )
    for match in damage_pattern.finditer(text):
        sentence_start = max(text.rfind(".", 0, match.start()), 0)
        lead = text[sentence_start:match.start()]
        if "during your next turn" in lead or "during your opponent's next turn" in lead:
            continue
        target = match.group("target") or ""
        scope = _scope_from_phrase(target)
        if match.group("subject") == "pokemon" and "itself" in target:
            scope = "self"
        _add_action(
            actions,
            match,
            "damage",
            ("deal_primary_attack_damage", "deal_effect_damage"),
            amount=int(match.group("n")),
            scope=scope,
            scope_role="target",
        )

    draw_pattern = re.compile(
        r"\b(?:(?P<actor>you|your opponent|that player|they) )?"
        r"draw(?:s)? (?P<n>\d+|a|that many) cards?\b"
    )
    for match in draw_pattern.finditer(text):
        actor = match.group("actor") or ""
        lead = text[max(0, match.start() - 70):match.start()]
        scope = (
            None
            if actor == "that player" or "that player" in lead
            else "opponent"
            if actor in {"your opponent", "they"}
            else "opponent"
            if not actor and "have your opponent" in lead
            else "self"
        )
        raw_amount = match.group("n")
        amount = int(raw_amount) if raw_amount.isdigit() else 1 if raw_amount == "a" else None
        if re.match(r"\s+for each\b", text[match.end():]):
            amount = None
        _add_action(
            actions,
            match,
            "draw",
            ("draw_cards",),
            amount=amount,
            scope=scope,
            scope_role="target",
        )

    for match in re.finditer(r"\bsearch (?P<owner>your|your opponent's) deck\b", text):
        scope = "self_deck" if match.group("owner") == "your" else "opponent_deck"
        _add_action(
            actions,
            match,
            "search",
            ("look_at_cards",),
            scope=scope,
            scope_role="source",
        )

    for match in re.finditer(
        r"\breveal(?:s)? (?:it|them|that card|those cards|their hand|\d+ cards?)\b",
        text,
    ):
        _add_action(
            actions,
            match,
            "reveal",
            ("reveal_cards",),
            scope=_scope_from_phrase(match.group(0)),
        )

    for match in re.finditer(r"\bshuffle (?P<owner>your|your opponent's) deck\b", text):
        scope = "self_deck" if match.group("owner") == "your" else "opponent_deck"
        _add_action(
            actions,
            match,
            "shuffle_deck",
            ("shuffle_zone",),
            scope=scope,
            scope_role="target",
        )

    for match in re.finditer(
        r"\b(?:put|shuffle) (?:it|them|that card|those cards|that pokemon)"
        r"[^.!?]{0,80}\b(?:into|onto) (?P<destination>your hand|your deck|"
        r"your bench|their hand|their deck|your opponent's deck)\b",
        text,
    ):
        _add_action(
            actions,
            match,
            "move_referenced_cards",
            ("move_cards",),
            scope=_scope_from_phrase(match.group("destination")),
            scope_role="destination",
        )

    for match in re.finditer(
        r"\battach\b(?P<body>[^.!?]{0,180})\benergy\b(?P<tail>[^.!?]{0,120})",
        text,
    ):
        lead = text[max(0, match.start() - 30):match.start()]
        if re.search(r"\bwhen(?:ever)?\b[^.!?]{0,20}$", lead):
            # "whenever you attach ..." describes the trigger, not an action.
            continue
        phrase = match.group(0)
        _add_action(
            actions,
            match,
            "attach_energy",
            ("attach_card",),
            scope=_scope_from_phrase(phrase),
        )

    for match in re.finditer(
        r"\bmove (?P<count>up to \d+|\d+|any amount of|an?) "
        r"(?P<what>energy|damage counters?)[^.!?]{0,160}",
        text,
    ):
        kind = (
            "move_damage_counters"
            if "damage counter" in match.group("what")
            else "move_attachment"
        )
        raw_count = match.group("count")
        number = next(iter(re.findall(r"\d+", raw_count)), None)
        _add_action(
            actions,
            match,
            kind,
            (kind,),
            amount=int(number) if number is not None else None,
        )

    for match in re.finditer(
        r"\bheal (?P<n>\d+|all) damage(?: from (?P<target>[^.!?]{0,90}))?",
        text,
    ):
        amount = int(match.group("n")) if match.group("n").isdigit() else None
        _add_action(
            actions,
            match,
            "heal",
            ("heal",),
            amount=amount,
            scope=_scope_from_phrase(match.group("target") or ""),
            scope_role="target",
        )

    for match in re.finditer(
        r"\b(?:put|place) (?P<n>\d+|a|that many) damage counters?"
        r"(?: on (?P<target>[^.!?]{0,90}))?",
        text,
    ):
        raw_amount = match.group("n")
        amount = int(raw_amount) if raw_amount.isdigit() else 1 if raw_amount == "a" else None
        _add_action(
            actions,
            match,
            "place_damage_counters",
            ("place_damage_counters",),
            amount=amount,
            scope=_scope_from_phrase(match.group("target") or ""),
            scope_role="target",
        )

    for match in re.finditer(
        r"\b(?P<target>your opponent's active pokemon|the attacking pokemon|"
        r"this pokemon) is now (?P<status>poisoned|burned|asleep|paralyzed|confused)\b",
        text,
    ):
        _add_action(
            actions,
            match,
            "apply_status",
            ("apply_status",),
            scope=_scope_from_phrase(match.group("target")),
            scope_role="target",
            parameter=("status", match.group("status")),
        )

    for match in re.finditer(
        r"\bswitch (?P<body>out |in |it |this pokemon|your|their|the defending)"
        r"[^.!?]{0,150}",
        text,
    ):
        phrase = match.group(0)
        player = "opponent" if "opponent" in phrase else "self"
        _add_action(
            actions,
            match,
            "switch",
            ("switch",),
            scope=f"{player}_active",
            parameter=("player", player),
        )

    for match in re.finditer(
        r"\bdiscard (?!pile\b)(?P<body>[^,.!?]{0,150})",
        text,
    ):
        phrase = match.group(0)
        # "cards you discarded" is a reference, not a second discard action.
        if phrase.startswith("discarded "):
            continue
        lead = text[max(0, match.start() - 18):match.start()]
        if re.search(r"(?:can't|cannot)\s*$", lead):
            continue
        source_scope = _scope_from_phrase(phrase)
        _add_action(
            actions,
            match,
            "discard",
            ("move_cards", "remove_attachment"),
            scope=source_scope,
            scope_role="source",
        )

    for match in re.finditer(r"\b(?:knock out(?! itself)|will be knocked out)\b", text):
        # "... requires the Pokemon using it to Knock Out itself" describes a
        # capability filter, not an instruction to knock something out.
        _add_action(actions, match, "knock_out", ("knock_out",))

    for match in re.finditer(r"\btake(?:s)? (?P<n>\d+|a) prize cards?\b", text):
        raw_amount = match.group("n")
        amount = int(raw_amount) if raw_amount.isdigit() else 1
        _add_action(
            actions,
            match,
            "take_prize",
            ("take_prize_cards",),
            amount=amount,
        )

    # Remove exact duplicate recognitions and retain source order.
    unique: dict[tuple[Any, ...], SourceAction] = {}
    for action in actions:
        key = (
            action.start,
            action.code,
            action.accepted_kinds,
            action.amount,
            action.required_scope,
            action.scope_role,
            action.required_parameter,
        )
        unique[key] = action
    return tuple(sorted(unique.values(), key=lambda item: (item.start, item.code)))


def _scope_satisfied(required: str, actual: frozenset[str]) -> bool:
    if required in actual:
        return True
    if required in {"self", "opponent"}:
        return any(
            scope == required or scope.startswith(f"{required}_")
            for scope in actual
        )
    return False


def _matches(action: SourceAction, operation: OperationView) -> bool:
    if operation.kind not in action.accepted_kinds:
        return False
    if action.amount is not None and action.amount not in operation.amounts:
        return False
    if action.required_scope is not None:
        scopes = {
            "any": operation.scopes,
            "target": operation.target_scopes,
            "source": operation.source_scopes,
            "destination": operation.destination_scopes,
        }[action.scope_role]
        if not _scope_satisfied(action.required_scope, scopes):
            return False
    if (
        action.required_parameter is not None
        and action.required_parameter not in operation.parameters
    ):
        return False
    return True


def audit_operation_alignment(effect: SemanticEffect) -> tuple[AuditFinding, ...]:
    """Match source consequences to AST operations without losing associations."""

    actions = source_actions(effect.raw_text)
    operations = operation_views(effect)
    findings: list[AuditFinding] = []
    cursor = 0
    used_indexes: set[int] = set()
    text = _text(effect.raw_text)
    enforce_order = not (
        ("if heads" in text and "if tails" in text)
        or "(" in text
        or any(
            fact.category == "node"
            and fact.value in {"ChoiceNode", "SimultaneousNode"}
            for fact in collect_ast_facts(effect)
        )
    )
    for action in actions:
        search_indexes = (
            range(cursor, len(operations))
            if enforce_order
            else (index for index in range(len(operations)) if index not in used_indexes)
        )
        match_index = next(
            (index for index in search_indexes if _matches(action, operations[index])),
            None,
        )
        if match_index is not None:
            used_indexes.add(match_index)
            if enforce_order:
                cursor = match_index + 1
            continue

        out_of_order = (
            next(
                (
                    operation
                    for operation in operations[:cursor]
                    if _matches(action, operation)
                ),
                None,
            )
            if enforce_order
            else None
        )
        if out_of_order is not None:
            findings.append(
                AuditFinding(
                    ERROR,
                    "deep_action_order_mismatch",
                    effect.effect_id,
                    f"{action.evidence!r} resolves before an earlier source action",
                    effect.raw_text,
                    (out_of_order.path,),
                )
            )
            continue

        requirements = [f"kind={list(action.accepted_kinds)}"]
        if action.amount is not None:
            requirements.append(f"amount={action.amount}")
        if action.required_scope is not None:
            requirements.append(
                f"{action.scope_role}_scope={action.required_scope}"
            )
        if action.required_parameter is not None:
            requirements.append(f"parameter={action.required_parameter}")
        candidate_paths = tuple(
            operation.path
            for operation in operations
            if operation.kind in action.accepted_kinds
        )
        findings.append(
            AuditFinding(
                ERROR,
                "deep_action_missing_or_misbound",
                effect.effect_id,
                f"{action.evidence!r} requires " + ", ".join(requirements),
                effect.raw_text,
                candidate_paths,
            )
        )
    return tuple(findings)


@dataclass(frozen=True)
class GoldenContract:
    card_id: int
    source_kind: str
    component_name: str
    description: str
    required_facts: tuple[tuple[str, str], ...] = ()
    forbidden_facts: tuple[tuple[str, str], ...] = ()
    operation_subsequence: tuple[str, ...] = ()
    minimum_operation_counts: tuple[tuple[str, int], ...] = ()
    minimum_node_counts: tuple[tuple[str, int], ...] = ()
    minimum_var_refs: int = 0
    required_var_refs: tuple[str, ...] = ()
    required_operation_scopes: tuple[tuple[str, str], ...] = ()
    phenomena: tuple[str, ...] = ("cross_feature_regression",)
    source_markers: tuple[str, ...] = ()

    @property
    def key(self) -> tuple[int, str, str]:
        return self.card_id, self.source_kind, self.component_name


def _facts(*values: tuple[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(values)


GOLDEN_CONTRACTS: tuple[GoldenContract, ...] = (
    GoldenContract(
        12,
        "Special Energy",
        "Special Energy",
        "static Energy plus knockout-triggered one-per-game Prize reduction",
        _facts(
            ("node", "InstallRuleNode"),
            ("node", "InstallTriggerNode"),
            ("operation", "set_prize_cards"),
            ("trigger", "static"),
        ),
    ),
    GoldenContract(
        14,
        "Special Energy",
        "Special Energy",
        "static Energy plus reactive placement of two counters on attacker",
        _facts(
            ("node", "InstallRuleNode"),
            ("node", "InstallTriggerNode"),
            ("operation", "place_damage_counters"),
            ("operation_amount", "place_damage_counters:2"),
        ),
    ),
    GoldenContract(
        19,
        "Special Energy",
        "Special Energy",
        "static energy provision plus an on-attach search pipeline",
        _facts(
            ("node", "InstallRuleNode"),
            ("node", "InstallTriggerNode"),
            ("operation", "look_at_cards"),
            ("operation", "move_cards"),
            ("operation", "shuffle_zone"),
            ("scope", "self_deck"),
            ("scope", "self_bench"),
        ),
        operation_subsequence=("look_at_cards", "move_cards", "shuffle_zone"),
    ),
    GoldenContract(
        36,
        "ability",
        "Snack Seek",
        "nested optional look then optional discard with a bound card",
        _facts(
            ("trigger", "activated_during_own_turn"),
            ("operation", "look_at_cards"),
            ("operation", "move_cards"),
            ("scope", "self_deck"),
            ("scope", "self_discard"),
        ),
        operation_subsequence=("look_at_cards", "move_cards"),
        minimum_node_counts=(("OptionalNode", 2),),
        minimum_var_refs=1,
    ),
    GoldenContract(
        43,
        "attack",
        "Ascension",
        "search evolution card, evolve source Pokemon, then shuffle",
        _facts(
            ("operation", "look_at_cards"),
            ("operation", "evolve"),
            ("operation", "shuffle_zone"),
            ("scope", "self_deck"),
            ("scope", "self"),
        ),
        operation_subsequence=("look_at_cards", "evolve", "shuffle_zone"),
        minimum_var_refs=1,
    ),
    GoldenContract(
        59,
        "attack",
        "Mysterious Beam",
        "coin branch discards opponent Active Energy",
        _facts(
            ("node", "SampleRandomNode"),
            ("node", "ConditionalNode"),
            ("operation", "move_cards"),
            ("scope", "opponent_active"),
            ("scope", "opponent_discard"),
        ),
        minimum_var_refs=1,
    ),
    GoldenContract(
        75,
        "ability",
        "Rapid Vernier",
        "on-play optional switch followed by conditional optional Energy movement",
        _facts(
            ("trigger", "on_play"),
            ("node", "ConditionalNode"),
            ("operation", "switch"),
            ("operation", "move_attachment"),
            ("scope", "self_active"),
            ("scope", "self_bench"),
        ),
        operation_subsequence=("switch", "move_attachment"),
        minimum_node_counts=(("OptionalNode", 2),),
    ),
    GoldenContract(
        98,
        "ability",
        "Alluring Light",
        "both players draw simultaneously",
        _facts(
            ("node", "OptionalNode"),
            ("node", "SimultaneousNode"),
            ("operation", "draw_cards"),
        ),
        minimum_operation_counts=(("draw_cards", 2),),
    ),
    GoldenContract(
        114,
        "attack",
        "Superpower",
        "optional outgoing modifier gates self-damage",
        _facts(
            ("node", "OptionalNode"),
            ("node", "SequenceNode"),
            ("node", "PerformNode"),
            ("operation", "deal_primary_attack_damage"),
            ("operation", "deal_effect_damage"),
            ("scope", "opponent_active"),
            ("scope", "self"),
        ),
        operation_subsequence=("deal_primary_attack_damage", "deal_effect_damage"),
    ),
    GoldenContract(
        117,
        "attack",
        "Demolish",
        "damage calculation ignores Weakness, Resistance, and target effects",
        _facts(
            ("node", "InstallRuleNode"),
            ("rule", "contextual_override"),
            ("parameter", "apply_weakness:false"),
            ("parameter", "apply_resistance:false"),
        ),
    ),
    GoldenContract(
        118,
        "ability",
        "Incandescent Body",
        "reactive damage event burns the attacking Pokemon",
        _facts(
            ("trigger", "on_damage"),
            ("operation", "apply_status"),
            ("parameter", "status:burned"),
        ),
    ),
    GoldenContract(
        129,
        "attack",
        "Power Shot",
        "failed discard cost prevents the attack effect",
        _facts(
            ("node", "CostGateNode"),
            ("node", "NoOpNode"),
            ("operation", "move_cards"),
            ("scope", "self_hand"),
            ("scope", "self_discard"),
        ),
    ),
    GoldenContract(
        134,
        "attack",
        "Mystical Return",
        "coin branch chooses opponent Bench and returns Pokemon plus attachments",
        _facts(
            ("node", "SampleRandomNode"),
            ("node", "ConditionalNode"),
            ("node", "ChooseNode"),
            ("operation", "move_cards"),
            ("scope", "opponent_bench"),
            ("scope", "opponent_deck"),
            ("cardinality", "1:1"),
        ),
        minimum_var_refs=1,
    ),
    GoldenContract(
        144,
        "attack",
        "Trifrost",
        "discard all Energy then hit exactly three targets without Weakness/Resistance",
        _facts(
            ("operation", "move_cards"),
            ("operation", "deal_primary_attack_damage"),
            ("cardinality", "3:3"),
            ("parameter", "apply_weakness:false"),
            ("parameter", "apply_resistance:false"),
            ("scope", "opponent"),
        ),
        operation_subsequence=("move_cards", "deal_primary_attack_damage"),
    ),
    GoldenContract(
        150,
        "ability",
        "Ripening Charge",
        "optional attachment binds its target for conditional healing",
        _facts(
            ("node", "OptionalNode"),
            ("node", "ConditionalNode"),
            ("operation", "attach_card"),
            ("operation", "heal"),
            ("scope", "self_hand"),
        ),
        operation_subsequence=("attach_card", "heal"),
        minimum_var_refs=1,
    ),
    GoldenContract(
        246,
        "attack",
        "Amazez",
        "devolve every opposing evolved Pokemon into opponent deck",
        _facts(
            ("operation", "devolve"),
            ("scope", "opponent"),
            ("scope", "opponent_deck"),
        ),
    ),
    GoldenContract(
        248,
        "attack",
        "Onyx",
        "discard Energy before taking one Prize",
        _facts(
            ("operation", "move_cards"),
            ("operation", "take_prize_cards"),
            ("scope", "self_discard"),
        ),
        operation_subsequence=("move_cards", "take_prize_cards"),
    ),
    GoldenContract(
        266,
        "attack",
        "Thump-Thump Boom",
        "self-damage then coin-gated opponent Active knockout",
        _facts(
            ("operation", "deal_effect_damage"),
            ("node", "SampleRandomNode"),
            ("node", "ConditionalNode"),
            ("operation", "knock_out"),
            ("scope", "self"),
            ("scope", "opponent_active"),
        ),
        operation_subsequence=("deal_effect_damage", "knock_out"),
        minimum_var_refs=1,
    ),
    GoldenContract(
        273,
        "attack",
        "Cursed Words",
        "opponent chooses exactly three hand cards to return to their deck",
        _facts(
            ("chooser", "opponent"),
            ("operation", "move_cards"),
            ("operation_amount", "move_cards:3"),
            ("scope", "opponent_hand"),
            ("scope", "opponent_deck"),
        ),
        forbidden_facts=(("chooser", "self"),),
    ),
    GoldenContract(
        277,
        "attack",
        "Victory Symbol",
        "one-Prize condition wins the game",
        _facts(
            ("node", "ConditionalNode"),
            ("operation", "win_game"),
        ),
    ),
    GoldenContract(
        293,
        "attack",
        "Night Joker",
        "chosen referenced attack is invoked with source context",
        _facts(
            ("node", "ChooseNode"),
            ("node", "InvokeReferencedEffectNode"),
            ("scope", "self_bench"),
            ("cardinality", "1:1"),
        ),
    ),
    GoldenContract(
        337,
        "attack",
        "Hyper Whirlpool",
        "flip-until-tails iterates one discard per head",
        _facts(
            ("sample", "flip_until_tails"),
            ("node", "ForEachNode"),
            ("operation", "move_cards"),
            ("scope", "opponent_active"),
            ("scope", "opponent_discard"),
        ),
        minimum_var_refs=1,
    ),
    GoldenContract(
        404,
        "attack",
        "Aroma Shot",
        "remove every Special Condition from source Pokemon",
        _facts(
            ("operation", "remove_status"),
            ("scope", "self"),
        ),
    ),
    GoldenContract(
        424,
        "attack",
        "Crushing Press",
        "optional Stadium discard gates a 140 damage modifier",
        _facts(
            ("node", "OptionalNode"),
            ("operation", "move_cards"),
            ("operation", "deal_primary_attack_damage"),
        ),
        operation_subsequence=("move_cards", "deal_primary_attack_damage"),
    ),
    GoldenContract(
        430,
        "attack",
        "Bench Manipulation",
        "opponent flips per Bench; tails scale damage with all calculation overrides",
        _facts(
            ("node", "SampleRandomNode"),
            ("operation", "deal_primary_attack_damage"),
            ("scope", "opponent_active"),
            ("parameter", "apply_weakness:false"),
            ("parameter", "apply_resistance:false"),
        ),
        minimum_var_refs=1,
    ),
    GoldenContract(
        435,
        "attack",
        "Disruptive Radar",
        "look at exactly five opponent deck cards and reorder them",
        _facts(
            ("operation", "look_at_cards"),
            ("operation", "reorder_zone"),
            ("scope", "opponent_deck"),
        ),
        operation_subsequence=("look_at_cards", "reorder_zone"),
    ),
    GoldenContract(
        533,
        "ability",
        "Sturdy",
        "full-HP knockout event is replaced and remaining HP becomes ten",
        _facts(
            ("node", "InstallRuleNode"),
            ("rule", "replace_event"),
            ("int", "10"),
        ),
    ),
    GoldenContract(
        630,
        "attack",
        "Odor Sleuth",
        "three flips bound the number of recovered discard cards",
        _facts(
            ("sample_count", "coin_flips:3"),
            ("operation", "move_cards"),
            ("scope", "self_discard"),
            ("scope", "self_hand"),
        ),
        minimum_var_refs=1,
    ),
    GoldenContract(
        700,
        "attack",
        "All-You-Can-Grab",
        "flip-until-tails binds search maximum then moves and shuffles",
        _facts(
            ("sample", "flip_until_tails"),
            ("operation", "look_at_cards"),
            ("operation", "move_cards"),
            ("operation", "shuffle_zone"),
            ("scope", "self_deck"),
            ("scope", "self_hand"),
        ),
        operation_subsequence=("look_at_cards", "move_cards", "shuffle_zone"),
        minimum_var_refs=2,
    ),
    GoldenContract(
        1021,
        "attack",
        "Feather Shot",
        "discard all Energy then select one opponent target with Bench overrides",
        _facts(
            ("operation", "move_cards"),
            ("operation", "deal_primary_attack_damage"),
            ("cardinality", "1:1"),
            ("parameter", "apply_weakness:false"),
            ("parameter", "apply_resistance:false"),
        ),
        operation_subsequence=("move_cards", "deal_primary_attack_damage"),
    ),
    GoldenContract(
        1054,
        "attack",
        "Wreak Havoc",
        "flip-until-tails count discards that many opponent deck cards",
        _facts(
            ("sample", "flip_until_tails"),
            ("operation", "move_cards"),
            ("scope", "opponent_deck"),
            ("scope", "opponent_discard"),
        ),
        minimum_var_refs=1,
    ),
    GoldenContract(
        1072,
        "attack",
        "Gormandizer",
        "heads bound Basic Energy search, attachment, and final shuffle",
        _facts(
            ("sample", "flip_until_tails"),
            ("operation", "look_at_cards"),
            ("operation", "attach_card"),
            ("operation", "shuffle_zone"),
            ("scope", "self_deck"),
        ),
        operation_subsequence=("look_at_cards", "attach_card", "shuffle_zone"),
        minimum_var_refs=1,
    ),
    GoldenContract(
        1080,
        "Item",
        "Item",
        "history prerequisite then both hands return before asymmetric draws",
        _facts(
            ("conditional", "activation"),
            ("operation", "draw_cards"),
            ("scope", "self_hand"),
            ("scope", "opponent_hand"),
            ("scope", "self_deck"),
            ("scope", "opponent_deck"),
        ),
        minimum_operation_counts=(("move_cards", 2), ("draw_cards", 2)),
    ),
    GoldenContract(
        1084,
        "Item",
        "Item",
        "search, reveal, move, shuffle, then end turn",
        _facts(
            ("operation", "look_at_cards"),
            ("operation", "reveal_cards"),
            ("operation", "move_cards"),
            ("operation", "shuffle_zone"),
            ("operation", "end_turn"),
        ),
        operation_subsequence=(
            "look_at_cards",
            "reveal_cards",
            "move_cards",
            "shuffle_zone",
            "end_turn",
        ),
    ),
    GoldenContract(
        1107,
        "Item",
        "Item",
        "self switch gates optional transfer from old Active to new Active",
        _facts(
            ("operation", "switch"),
            ("node", "ConditionalNode"),
            ("node", "OptionalNode"),
            ("operation", "move_attachment"),
            ("scope", "self_active"),
            ("scope", "self_bench"),
        ),
        operation_subsequence=("switch", "move_attachment"),
    ),
    GoldenContract(
        1112,
        "Item",
        "Item",
        "healing gates discard from the same bound Pokemon",
        _facts(
            ("operation", "heal"),
            ("node", "ConditionalNode"),
            ("operation", "move_cards"),
            ("scope", "self_discard"),
        ),
        operation_subsequence=("heal", "move_cards"),
        minimum_var_refs=1,
    ),
    GoldenContract(
        112,
        "ability",
        "Adrena-Brain",
        "optional move of up to three counters from self to opponent",
        _facts(
            ("node", "OptionalNode"),
            ("operation", "move_damage_counters"),
            ("scope", "self"),
            ("scope", "opponent"),
            ("cardinality", "0:3"),
        ),
    ),
    GoldenContract(
        1143,
        "Item",
        "Item",
        "gust makes opponent choose the replacement Active",
        _facts(
            ("operation", "switch"),
            ("chooser", "opponent"),
            ("scope", "opponent_active"),
            ("scope", "opponent_bench"),
        ),
        forbidden_facts=(("chooser", "self"),),
    ),
    GoldenContract(
        1191,
        "Supporter",
        "Supporter",
        "player chooses exactly one of two modal effects",
        _facts(
            ("node", "ChoiceNode"),
            ("chooser", "self"),
            ("operation", "switch"),
            ("node", "InstallRuleNode"),
        ),
    ),
    GoldenContract(
        1195,
        "Supporter",
        "Supporter",
        "choose up to two, iterate search/attach, then conditionally Poison Active",
        _facts(
            ("node", "ChooseNode"),
            ("node", "ForEachNode"),
            ("node", "ConditionalNode"),
            ("cardinality", "0:2"),
            ("operation", "look_at_cards"),
            ("operation", "attach_card"),
            ("operation", "shuffle_zone"),
            ("operation", "apply_status"),
        ),
        operation_subsequence=("look_at_cards", "attach_card", "shuffle_zone", "apply_status"),
        minimum_var_refs=2,
        required_var_refs=("chosen_pokemon", "iterated_pokemon"),
        required_operation_scopes=(("apply_status", "self_active"),),
    ),
    GoldenContract(
        1228,
        "Supporter",
        "Supporter",
        "chosen Pokemon receives opponent-next-turn attack prevention",
        _facts(
            ("conditional", "activation"),
            ("node", "ChooseNode"),
            ("cardinality", "1:1"),
            ("node", "InstallRuleNode"),
            ("temporal", "opponent_next_turn"),
            ("rule", "prevent_event"),
        ),
        minimum_var_refs=1,
    ),
)

GOLDEN_CONTRACTS += tuple(
    GoldenContract(**spec)
    for spec in CANONICAL_GOLDEN_SPECS
)


def find_contract_result(
    results: Sequence[CompilationResult],
    contract: GoldenContract,
) -> CompilationResult | None:
    return next(
        (
            result
            for result in results
            if result.record.card_id == contract.card_id
            and result.record.source_kind == contract.source_kind
            and result.record.component_name == contract.component_name
        ),
        None,
    )


def audit_golden_contract(
    result: CompilationResult | None,
    contract: GoldenContract,
) -> tuple[AuditFinding, ...]:
    effect_id = (
        result.effect.effect_id
        if result is not None
        else f"card:{contract.card_id}:{contract.source_kind}:{contract.component_name}"
    )
    source_text = result.record.raw_text if result is not None else ""
    findings: list[AuditFinding] = []

    def emit(code: str, message: str, *paths: str) -> None:
        findings.append(
            AuditFinding(
                ERROR,
                f"golden_{code}",
                effect_id,
                f"{contract.description}: {message}",
                source_text,
                tuple(paths),
            )
        )

    if result is None:
        emit("record_missing", "contract source record was not found")
        return tuple(findings)
    if result.status != CompilationStatus.EXACT:
        emit("not_exact", f"parser status is {result.status.value}")
        return tuple(findings)
    normalized_source = _text(source_text)
    for marker in contract.source_markers:
        if _text(marker) not in normalized_source:
            emit(
                "source_marker_missing",
                f"reviewed source marker {marker!r} is absent from the source text",
            )

    facts = collect_ast_facts(result.effect)
    fact_index: dict[tuple[str, str], tuple[str, ...]] = {}
    for fact in facts:
        fact_index.setdefault(fact.key, ())
        fact_index[fact.key] += (fact.path,)

    for required in contract.required_facts:
        if required not in fact_index:
            nearby = tuple(
                fact.path for fact in facts if fact.category == required[0]
            )
            emit("required_fact_missing", f"missing {required}", *nearby)
    for forbidden in contract.forbidden_facts:
        if forbidden in fact_index:
            emit(
                "forbidden_fact_present",
                f"forbidden semantic fact {forbidden} is present",
                *fact_index[forbidden],
            )

    views = operation_views(result.effect)
    kinds = tuple(view.kind for view in views)
    cursor = 0
    for required_kind in contract.operation_subsequence:
        position = next(
            (
                index
                for index in range(cursor, len(kinds))
                if kinds[index] == required_kind
            ),
            None,
        )
        if position is None:
            emit(
                "operation_sequence",
                f"operation sequence {kinds} lacks ordered {contract.operation_subsequence}",
            )
            break
        cursor = position + 1

    operation_counts = Counter(kinds)
    for kind, minimum in contract.minimum_operation_counts:
        if operation_counts[kind] < minimum:
            emit(
                "operation_count",
                f"expected at least {minimum} {kind}, found {operation_counts[kind]}",
            )

    node_counts = Counter(
        fact.value for fact in facts if fact.category == "node"
    )
    for node_name, minimum in contract.minimum_node_counts:
        if node_counts[node_name] < minimum:
            emit(
                "node_count",
                f"expected at least {minimum} {node_name}, found {node_counts[node_name]}",
            )

    var_ref_count = sum(fact.category == "var_ref" for fact in facts)
    if var_ref_count < contract.minimum_var_refs:
        emit(
            "var_ref_count",
            f"expected at least {contract.minimum_var_refs} VarRefs, found {var_ref_count}",
        )
    var_ref_names = {
        fact.value for fact in facts if fact.category == "var_ref"
    }
    for binding_name in contract.required_var_refs:
        if binding_name not in var_ref_names:
            emit(
                "required_var_ref_missing",
                f"binding {binding_name!r} is never referenced",
            )
    for operation_kind, required_scope in contract.required_operation_scopes:
        candidates = tuple(view for view in views if view.kind == operation_kind)
        if not any(
            _scope_satisfied(required_scope, view.scopes)
            for view in candidates
        ):
            emit(
                "operation_scope",
                f"{operation_kind} is not associated with scope {required_scope}",
                *(view.path for view in candidates),
            )
    return tuple(findings)


def contract_coverage() -> dict[str, Any]:
    operations = {
        kind
        for contract in GOLDEN_CONTRACTS
        for kind in contract.operation_subsequence
    } | {
        value
        for contract in GOLDEN_CONTRACTS
        for category, value in contract.required_facts
        if category == "operation"
    }
    nodes = {
        value
        for contract in GOLDEN_CONTRACTS
        for category, value in contract.required_facts
        if category == "node"
    } | {
        name
        for contract in GOLDEN_CONTRACTS
        for name, _ in contract.minimum_node_counts
    }
    dimensions = {
        "activation_and_triggers",
        "bindings_and_pronouns",
        "choice_and_chooser",
        "conditions_and_costs",
        "durations_and_rules",
        "iteration_and_randomness",
        "operation_order",
        "owner_zone_target",
        "quantities_and_cardinality",
        "weakness_resistance",
    }
    phenomenon_counts = Counter(
        phenomenon
        for contract in GOLDEN_CONTRACTS
        for phenomenon in contract.phenomena
    )
    return {
        "contracts": len(GOLDEN_CONTRACTS),
        "cards": len({contract.card_id for contract in GOLDEN_CONTRACTS}),
        "source_kinds": sorted(
            {contract.source_kind for contract in GOLDEN_CONTRACTS}
        ),
        "operations": sorted(operations),
        "nodes": sorted(nodes),
        "dimensions": sorted(dimensions),
        "phenomena": dict(sorted(phenomenon_counts.items())),
    }


__all__ = [
    "GOLDEN_CONTRACTS",
    "GoldenContract",
    "CANONICAL_PHENOMENA",
    "audit_golden_contract",
    "audit_operation_alignment",
    "contract_coverage",
    "find_contract_result",
    "operation_views",
    "source_actions",
]
