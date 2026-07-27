"""Independent semantic audits for parsed card-effect ASTs.

This module intentionally lives under ``tests`` and intentionally does not use
``effect_source.source_semantic_families``.  The source fingerprint must be a
second implementation, otherwise a parser bug can teach its own test oracle the
same mistake.

It can be imported by unit tests or run directly:

    PYTHONPATH=src python -m tests.effect_ast_audit
    PYTHONPATH=src python -m tests.effect_ast_audit --json /tmp/ast-audit.json
    PYTHONPATH=src python -m tests.effect_ast_audit --high-risk /tmp/high-risk.tsv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from pokemon_tcg_ai.effect_ir import (
    ActivationSpec,
    AssignNode,
    ChoiceNode,
    ChooseNode,
    Chooser,
    ConditionalNode,
    CostGateNode,
    EntityQuery,
    ForEachNode,
    InstallRuleNode,
    InstallTriggerNode,
    Lifetime,
    Literal,
    OpaqueRule,
    Operation,
    OperationKind,
    Predicate,
    OptionalNode,
    PerformNode,
    RuleSpec,
    SampleRandomNode,
    SemanticEffect,
    SequenceNode,
    SimultaneousNode,
    SourceLocation,
    TargetSpec,
    TemporalWindow,
    ValueExpr,
    VarRef,
    canonical_body_json,
    opaque_fragment_count,
    to_data,
    validate_effect,
    walk_nodes,
)
from pokemon_tcg_ai.effect_schema import (
    CompilationResult,
    CompilationStatus,
    RawEffectRecord,
    compile_effect,
)
from pokemon_tcg_ai.effect_audit import load_raw_effect_records


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CARD_DATA = ROOT / "data" / "EN_Card_Data.csv"

ERROR = "error"
WARNING = "warning"
INFO = "info"


@dataclass(frozen=True, order=True)
class AstFact:
    category: str
    value: str
    path: str

    @property
    def key(self) -> tuple[str, str]:
        return self.category, self.value


@dataclass(frozen=True)
class SourceRequirement:
    code: str
    evidence: str
    accepted_facts: tuple[tuple[str, str], ...]
    severity: str = ERROR


@dataclass(frozen=True)
class AuditFinding:
    severity: str
    code: str
    effect_id: str
    message: str
    source_text: str
    paths: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "effect_id": self.effect_id,
            "message": self.message,
            "source_text": self.source_text,
            "paths": list(self.paths),
        }


@dataclass(frozen=True)
class HighRiskRow:
    effect_id: str
    card_name: str
    source_kind: str
    component_name: str
    status: str
    risks: tuple[str, ...]
    trigger: str
    operations: tuple[str, ...]
    scopes: tuple[str, ...]
    choosers: tuple[str, ...]
    quantities: tuple[int, ...]
    durations: tuple[str, ...]
    nodes: tuple[str, ...]
    body_sha256: str
    source_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "effect_id": self.effect_id,
            "card_name": self.card_name,
            "source_kind": self.source_kind,
            "component_name": self.component_name,
            "status": self.status,
            "risks": list(self.risks),
            "trigger": self.trigger,
            "operations": list(self.operations),
            "scopes": list(self.scopes),
            "choosers": list(self.choosers),
            "quantities": list(self.quantities),
            "durations": list(self.durations),
            "nodes": list(self.nodes),
            "body_sha256": self.body_sha256,
            "source_text": self.source_text,
        }


@dataclass(frozen=True)
class AstAuditReport:
    effects_total: int
    exact_effects: int
    findings: tuple[AuditFinding, ...]
    high_risk_rows: tuple[HighRiskRow, ...]

    @property
    def errors(self) -> tuple[AuditFinding, ...]:
        return tuple(item for item in self.findings if item.severity == ERROR)

    @property
    def warnings(self) -> tuple[AuditFinding, ...]:
        return tuple(item for item in self.findings if item.severity == WARNING)

    def counts(self) -> dict[str, Any]:
        return {
            "effects_total": self.effects_total,
            "exact_effects": self.exact_effects,
            "high_risk_effects": len(self.high_risk_rows),
            "severity": dict(
                sorted(Counter(item.severity for item in self.findings).items())
            ),
            "codes": dict(sorted(Counter(item.code for item in self.findings).items())),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.counts(),
            "findings": [item.to_dict() for item in self.findings],
            "high_risk": [item.to_dict() for item in self.high_risk_rows],
        }

    def failure_summary(self, *, limit: int = 30) -> str:
        lines = [json.dumps(self.counts(), sort_keys=True)]
        for finding in self.errors[:limit]:
            text = " ".join(finding.source_text.split())
            if len(text) > 180:
                text = text[:177] + "..."
            lines.append(
                f"{finding.code}: {finding.effect_id}: {finding.message}\n"
                f"  source: {text}"
            )
        remaining = len(self.errors) - limit
        if remaining > 0:
            lines.append(f"... {remaining} more errors; use the JSON audit for all rows")
        return "\n".join(lines)


def _normal_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", text)
    value = value.replace("’", "'").replace("‘", "'")
    value = value.replace("Pokémon", "Pokemon").replace("pokémon", "pokemon")
    return re.sub(r"\s+", " ", value).strip().lower()


def _iter_values(value: Any, path: str) -> Iterator[tuple[str, Any]]:
    yield path, value
    if is_dataclass(value):
        for field in fields(value):
            child = getattr(value, field.name)
            yield from _iter_values(child, f"{path}.{field.name}")
    elif isinstance(value, Mapping):
        for key, child in value.items():
            yield from _iter_values(child, f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, child in enumerate(value):
            yield from _iter_values(child, f"{path}[{index}]")


def _semantic_ints(value: Any) -> tuple[int, ...]:
    found: list[int] = []
    for _, item in _iter_values(value, "value"):
        if isinstance(item, bool):
            continue
        if isinstance(item, Literal) and isinstance(item.value, int):
            found.append(item.value)
        elif isinstance(item, TargetSpec):
            found.append(item.min_count)
            if item.max_count is not None:
                found.append(item.max_count)
    return tuple(found)


def _endpoint_scopes(value: str) -> set[str]:
    """Map the IR's endpoint vocabulary onto owner/zone review scopes."""

    lower = value.lower()
    scopes: set[str] = set()
    owner = ""
    if lower == "defending_pokemon":
        return {"opponent", "opponent_active"}
    if "opponent" in lower or lower.startswith("their_"):
        owner = "opponent"
    elif (
        "self" in lower
        or lower.startswith("your_")
        or lower.startswith("source_pokemon")
        or lower.startswith("source_card")
        or lower in {"source_pokemon", "source_card", "self_player"}
    ):
        owner = "self"

    if owner:
        scopes.add(owner)
    if "active" in lower:
        scopes.add(f"{owner or 'any'}_active")
    if "bench" in lower:
        scopes.add(f"{owner or 'any'}_bench")
    if "discard" in lower:
        scopes.add(f"{owner or 'any'}_discard")
    if "hand" in lower:
        scopes.add(f"{owner or 'any'}_hand")
    if "deck" in lower:
        scopes.add(f"{owner or 'any'}_deck")
    if "prize" in lower:
        scopes.add(f"{owner or 'any'}_prize")
    if "attachment" in lower:
        scopes.add(f"{owner or 'any'}_attachments")
    return scopes


def _parameter_items(parameters: Any) -> tuple[tuple[str, Any], ...]:
    """Return parameter pairs without letting malformed parser output crash audits."""

    if isinstance(parameters, Mapping):
        return tuple((str(name), value) for name, value in parameters.items())
    if not isinstance(parameters, (tuple, list)) or not parameters:
        return ()
    if (
        len(parameters) == 2
        and isinstance(parameters[0], str)
        and not isinstance(parameters[1], (tuple, list))
    ):
        return ((parameters[0], parameters[1]),)

    pairs: list[tuple[str, Any]] = []
    for item in parameters:
        if (
            isinstance(item, (tuple, list))
            and len(item) == 2
            and isinstance(item[0], str)
        ):
            pairs.append((item[0], item[1]))
    return tuple(pairs)


def _parameters_are_canonical(parameters: Any) -> bool:
    return (
        isinstance(parameters, tuple)
        and all(
            isinstance(item, tuple)
            and len(item) == 2
            and isinstance(item[0], str)
            for item in parameters
        )
    )


def collect_ast_facts(effect: SemanticEffect) -> tuple[AstFact, ...]:
    """Collect a query-friendly, parser-independent projection of an AST."""

    facts: set[AstFact] = set()

    def add(category: str, value: Any, path: str) -> None:
        if isinstance(value, Enum):
            value = value.value
        facts.add(AstFact(category, str(value), path))

    for path, item in _iter_values(
        {"activation": effect.activation, "body": effect.body}, "effect"
    ):
        if is_dataclass(item):
            add("node", item.__class__.__name__, path)
        if isinstance(item, Operation):
            add("operation", item.kind.value, f"{path}.kind")
            for number in _semantic_ints(item.amount):
                add("operation_amount", f"{item.kind.value}:{number}", f"{path}.amount")
            if (
                item.kind == OperationKind.DRAW_CARDS
                and isinstance(item.amount, ValueExpr)
                and item.amount.operator == "cards_until_hand_size"
                and isinstance(item.target, str)
            ):
                owner = "opponent" if "opponent" in item.target else "self"
                add("scope", f"{owner}_hand", f"{path}.amount")
            parameter_items = _parameter_items(item.parameters)
            for name, value in parameter_items:
                if isinstance(value, Literal):
                    add("parameter", f"{name}:{str(value.value).lower()}", path)
                    if name == "chooser" and value.value in {
                        "self",
                        "opponent",
                        "system",
                        "random",
                    }:
                        add("chooser", value.value, f"{path}.parameters.{name}")
            parameters = dict(parameter_items)
            minimum = parameters.get("minimum")
            maximum = parameters.get("maximum")
            if (
                isinstance(minimum, Literal)
                and isinstance(maximum, Literal)
                and isinstance(minimum.value, int)
                and not isinstance(minimum.value, bool)
            ):
                maximum_value = maximum.value
                if isinstance(maximum_value, int) and not isinstance(maximum_value, bool):
                    add(
                        "cardinality",
                        f"{minimum.value}:{maximum_value}",
                        f"{path}.parameters",
                    )
                elif maximum_value == "unbounded":
                    add(
                        "cardinality",
                        f"{minimum.value}:*",
                        f"{path}.parameters",
                    )
            if item.kind == OperationKind.SWITCH:
                player = parameters.get("player")
                if isinstance(player, Literal) and player.value in {"self", "opponent"}:
                    add("scope", f"{player.value}_active", f"{path}.parameters.player")
                    add("scope", f"{player.value}_bench", f"{path}.parameters.player")
        elif isinstance(item, RuleSpec):
            add("rule", item.kind.value, f"{path}.kind")
            add("rule_property", item.property_name, f"{path}.property_name")
            if (
                item.property_name == "damage_calculation_ignores"
                and isinstance(item.value, Literal)
                and isinstance(item.value.value, str)
            ):
                ignored = item.value.value.lower()
                if "weakness" in ignored:
                    add("parameter", "apply_weakness:false", f"{path}.value")
                if "resistance" in ignored:
                    add("parameter", "apply_resistance:false", f"{path}.value")
        elif isinstance(item, ActivationSpec):
            add("trigger", item.trigger.value, f"{path}.trigger")
            if item.prerequisites is not None:
                add("conditional", "activation", f"{path}.prerequisites")
            if item.event_pattern is not None:
                add("conditional", "event", f"{path}.event_pattern")
        elif isinstance(item, Lifetime):
            add("temporal", item.temporal_window.value, f"{path}.temporal_window")
            add("anchor", item.anchor.value, f"{path}.anchor")
            if item.termination_condition is not None:
                add("conditional", "lifetime", f"{path}.termination_condition")
        elif isinstance(item, EntityQuery):
            add("owner", item.owner, f"{path}.owner")
            for zone in item.zones:
                add("zone", zone, f"{path}.zones")
                add("scope", f"{item.owner}_{zone}", path)
        elif isinstance(item, TargetSpec):
            add("chooser", item.chooser.value, f"{path}.chooser")
            maximum = "*" if item.max_count is None else item.max_count
            add("cardinality", f"{item.min_count}:{maximum}", path)
        elif isinstance(item, (OptionalNode, ChoiceNode, AssignNode)):
            add("chooser", item.chooser.value, f"{path}.chooser")
        elif isinstance(item, Chooser):
            add("chooser", item.value, path)
        elif isinstance(item, SampleRandomNode):
            add("sample", item.experiment, f"{path}.experiment")
            parameters = dict(_parameter_items(item.parameters))
            count = parameters.get("count")
            for number in _semantic_ints(count):
                add("sample_count", f"{item.experiment}:{number}", path)
        elif isinstance(item, ValueExpr):
            add("expression", item.operator, f"{path}.operator")
            add("iteration", "computed_value", path)
            literal_args = [
                arg.value
                for arg in item.args
                if isinstance(arg, Literal) and isinstance(arg.value, str)
            ]
            owners = {"self", "opponent"} & set(literal_args)
            zones = {"active", "bench", "deck", "discard", "hand", "prize"} & set(
                literal_args
            )
            for owner in owners:
                add("owner", owner, path)
                for zone in zones:
                    add("scope", f"{owner}_{zone}", path)
            ints = _semantic_ints(item)
            if item.operator in {"chosen_count", "chosen_count_up_to"} and ints:
                minimum = 0 if item.operator == "chosen_count_up_to" else min(ints)
                maximum = max(ints)
                add("cardinality", f"{minimum}:{maximum}", path)
        elif isinstance(item, Literal):
            if isinstance(item.value, bool):
                add("bool", str(item.value).lower(), path)
            elif isinstance(item.value, int):
                add("int", item.value, path)
            else:
                add("literal", item.value, path)
                for scope in _endpoint_scopes(str(item.value)):
                    add("scope", scope, path)
        elif isinstance(item, str):
            add("string", item, path)
            for scope in _endpoint_scopes(item):
                add("scope", scope, path)
        elif isinstance(item, VarRef):
            add("var_ref", item.binding, path)
        if isinstance(item, Predicate) and item.operator == "has_status":
            for arg in item.args:
                if isinstance(arg, Literal) and isinstance(arg.value, str):
                    add("parameter", f"status:{arg.value}", path)
        if isinstance(item, ConditionalNode):
            add("conditional", "branch", path)
        elif isinstance(item, CostGateNode):
            add("conditional", "cost_gate", path)
            add("cost", "explicit", path)
        elif isinstance(item, ForEachNode):
            add("iteration", "for_each", path)
        elif isinstance(item, InstallTriggerNode):
            add("conditional", "event", path)
        elif (
            isinstance(item, OptionalNode)
            and isinstance(item.effect, SequenceNode)
            and len(item.effect.children) > 1
        ):
            add("conditional", "optional_chain", path)

    return tuple(sorted(facts))


def _require(
    requirements: list[SourceRequirement],
    code: str,
    evidence: str,
    *facts: tuple[str, str],
    severity: str = ERROR,
) -> None:
    requirements.append(SourceRequirement(code, evidence, tuple(facts), severity))


def source_requirements(raw_text: str) -> tuple[SourceRequirement, ...]:
    """Build shallow expectations from printed text without invoking the parser."""

    text = _normal_text(raw_text)
    requirements: list[SourceRequirement] = []

    # Target and zone ownership.  Remove opponent phrases before looking for
    # "your" so "your opponent's" cannot accidentally count as self-owned.
    scope_patterns = (
        (
            "opponent_active",
            r"(?:your )?opponent's active pokemon|defending pokemon",
        ),
        (
            "opponent_bench",
            r"(?:your )?opponent's benched pokemon|opponent's bench",
        ),
        ("opponent_hand", r"(?:your )?opponent's hand"),
        ("opponent_deck", r"(?:your )?opponent's deck"),
        ("opponent_discard", r"(?:your )?opponent's discard pile"),
    )
    opponent_spans: list[tuple[int, int]] = []
    for scope, pattern in scope_patterns:
        for match in re.finditer(pattern, text):
            opponent_spans.append(match.span())
            _require(
                requirements,
                f"source_scope_{scope}",
                match.group(0),
                ("scope", scope),
            )

    self_text = list(text)
    for start, end in opponent_spans:
        self_text[start:end] = " " * (end - start)
    without_opponent_phrases = "".join(self_text)
    self_scope_patterns = (
        ("self_active", r"\byour active pokemon\b|\byour active spot\b"),
        (
            "self_bench",
            r"\byour benched pokemon\b|\byour bench\b|\bonto your bench\b",
        ),
        ("self_hand", r"\byour hand\b"),
        ("self_deck", r"\byour deck\b"),
        ("self_discard", r"\byour discard pile\b"),
    )
    for scope, pattern in self_scope_patterns:
        if match := re.search(pattern, without_opponent_phrases):
            _require(
                requirements,
                f"source_scope_{scope}",
                match.group(0),
                ("scope", scope),
            )

    if match := re.search(
        r"\byour opponent chooses\b|\bhave your opponent choose\b", text
    ):
        _require(
            requirements,
            "opponent_is_chooser",
            match.group(0),
            ("chooser", "opponent"),
        )

    # Combinators and timing.
    optional_text = re.sub(
        r"(?:once|as often as)[^.]*\byou may use this ability\b[,.]?", "", text
    )
    optional_text = re.sub(
        r"\byou may use this card during your first turn\b", "", optional_text
    )
    optional_text = re.sub(
        r"\byou may also use this ability\b[^.]*", "", optional_text
    )
    optional_text = re.sub(
        r"\byou may (?:use an attack(?: again)?|attack again)\b", "", optional_text
    )
    optional_text = re.sub(r"\byou may have up to\b", "", optional_text)
    if match := re.search(r"\byou may\b", optional_text):
        _require(
            requirements,
            "optional_wrapper",
            match.group(0),
            ("node", OptionalNode.__name__),
        )
    if match := re.search(r"\bflip(?:s)? (?:a|\d+) coins?\b", text):
        _require(
            requirements,
            "random_wrapper",
            match.group(0),
            ("node", SampleRandomNode.__name__),
        )
    if match := re.search(r"\bduring your next turn\b", text):
        _require(
            requirements,
            "your_next_turn_window",
            match.group(0),
            ("temporal", TemporalWindow.YOUR_NEXT_TURN.value),
        )
    if match := re.search(r"\bduring your opponent's next turn\b", text):
        _require(
            requirements,
            "opponent_next_turn_window",
            match.group(0),
            ("temporal", TemporalWindow.OPPONENT_NEXT_TURN.value),
            ("temporal", TemporalWindow.THROUGH_OPPONENT_NEXT_TURN.value),
        )
    if match := re.search(r"(?:^|[.!?]\s*)if\b(?! yes\b)(?! no\b)|\bif you do\b", text):
        _require(
            requirements,
            "conditional_structure",
            match.group(0).strip(),
            ("conditional", "branch"),
            ("conditional", "activation"),
            ("conditional", "event"),
            ("conditional", "lifetime"),
            ("conditional", "cost_gate"),
            ("conditional", "optional_chain"),
        )
    if match := re.search(r"\bin order to\b|\bif you can't pay\b", text):
        _require(
            requirements,
            "cost_gate",
            match.group(0),
            ("node", CostGateNode.__name__),
        )
    if match := re.search(r"\bfor each\b", text):
        _require(
            requirements,
            "iteration",
            match.group(0),
            ("node", ForEachNode.__name__),
            ("expression", "multiply"),
            ("sample", "coin_flips"),
            ("iteration", "computed_value"),
        )
    if match := re.search(
        r"(?:don't apply|isn't affected by|not affected by) weakness", text
    ):
        _require(
            requirements,
            "weakness_disabled",
            match.group(0),
            ("parameter", "apply_weakness:false"),
        )
    if match := re.search(
        r"(?:don't apply|isn't affected by|not affected by)[^.]{0,40}resistance",
        text,
    ):
        _require(
            requirements,
            "resistance_disabled",
            match.group(0),
            ("parameter", "apply_resistance:false"),
        )

    # Atomic consequences.  Patterns are deliberately narrower than a parser:
    # an uncertain source phrase should yield no assertion, never a guessed AST.
    operation_patterns: tuple[
        tuple[str, str, tuple[OperationKind, ...]], ...
    ] = (
        ("draw", r"\bdraw(?:s)? (?:a|\d+|that many) cards?\b", (OperationKind.DRAW_CARDS,)),
        (
            "search",
            r"\bsearch (?:your|your opponent's|the) deck\b",
            (OperationKind.LOOK_AT_CARDS,),
        ),
        ("shuffle", r"\bshuffle (?:your|your opponent's|the) deck\b", (OperationKind.SHUFFLE_ZONE,)),
        (
            "attach",
            r"\battach\b[^.]{0,160}\benergy\b|\battach (?:it|them|that card)\b",
            (OperationKind.ATTACH_CARD,),
        ),
        (
            "move_attachment",
            r"\bmove\b[^.]{0,120}\benergy\b",
            (OperationKind.MOVE_ATTACHMENT,),
        ),
        (
            "heal",
            r"\bheal\b|\bremove (?:all|\d+) damage counters?\b",
            (OperationKind.HEAL,),
        ),
        (
            "switch",
            r"\bswitch (?:out |in |it |this pokemon|your|their|the defending)",
            (OperationKind.SWITCH,),
        ),
        (
            "apply_status",
            r"\bis now (?:poisoned|burned|asleep|paralyzed|confused)\b",
            (OperationKind.APPLY_STATUS,),
        ),
        (
            "place_damage_counters",
            r"\b(?:put|place) (?:a|\d+|that many) damage counters?\b",
            (OperationKind.PLACE_DAMAGE_COUNTERS,),
        ),
        (
            "move_damage_counters",
            r"\bmove (?:up to \d+|\d+|any number of) damage counters?\b",
            (OperationKind.MOVE_DAMAGE_COUNTERS,),
        ),
        (
            "take_prizes",
            r"\btake(?:s)? (?:a|\d+|that many) prize cards?\b",
            (OperationKind.TAKE_PRIZE_CARDS,),
        ),
        (
            "knock_out",
            r"\bknock out\b(?! itself)|\bwill be knocked out\b",
            (OperationKind.KNOCK_OUT,),
        ),
        (
            "reveal",
            r"\breveal(?:s)? (?:it|them|that card|those cards|their hand|\d+ cards?)\b",
            (OperationKind.REVEAL_CARDS,),
        ),
    )
    for code, pattern, kinds in operation_patterns:
        for match in re.finditer(pattern, text):
            if code == "attach":
                lead = text[max(0, match.start() - 30):match.start()]
                if re.search(r"\bwhen(?:ever)?\b[^.!?]{0,20}$", lead):
                    # "whenever you attach ..." is a trigger description.
                    continue
            if code == "knock_out":
                lead = text[max(0, match.start() - 30):match.start()]
                if re.search(r"\bfor that\s*$", lead):
                    # "for that Knock Out" refers to the triggering event; it
                    # does not instruct a second Knock Out consequence.
                    continue
            _require(
                requirements,
                f"source_operation_{code}",
                match.group(0),
                *(("operation", kind.value) for kind in kinds),
            )
            break

    damage_match = re.search(
        r"\b(?:this attack |this pokemon )?(?:also )?does? (\d+) "
        r"(?:more |less )?damage\b",
        text,
    )
    if damage_match:
        lead = text[max(0, damage_match.start() - 90):damage_match.start()]
        if re.search(r"during your (?:opponent's )?next turn[^.]*$", lead):
            # A future-turn damage modifier installs a rule; no damage
            # operation resolves now.
            damage_match = None
    if damage_match and "less damage from attacks" not in text:
        amount = int(damage_match.group(1))
        _require(
            requirements,
            "source_operation_damage",
            damage_match.group(0),
            ("operation", OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE.value),
            ("operation", OperationKind.DEAL_EFFECT_DAMAGE.value),
        )
        _require(
            requirements,
            "damage_amount",
            damage_match.group(1),
            (
                "operation_amount",
                f"{OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE.value}:{amount}",
            ),
            (
                "operation_amount",
                f"{OperationKind.DEAL_EFFECT_DAMAGE.value}:{amount}",
            ),
        )

    quantified_operations = (
        (
            "draw_amount",
            r"\bdraw(?:s)? (?P<n>\d+) cards?\b",
            OperationKind.DRAW_CARDS,
        ),
        (
            "heal_amount",
            r"\bheal (?P<n>\d+) damage\b",
            OperationKind.HEAL,
        ),
        (
            "counter_amount",
            r"\b(?:put|place) (?P<n>\d+) damage counters?\b",
            OperationKind.PLACE_DAMAGE_COUNTERS,
        ),
    )
    for code, pattern, kind in quantified_operations:
        if match := re.search(pattern, text):
            amount = int(match.group("n"))
            _require(
                requirements,
                code,
                match.group(0),
                ("operation_amount", f"{kind.value}:{amount}"),
            )

    if match := re.search(r"\bflip(?:s)? (?P<n>\d+) coins?\b", text):
        amount = int(match.group("n"))
        _require(
            requirements,
            "coin_count",
            match.group(0),
            ("sample_count", f"coin_flips:{amount}"),
        )

    for match in re.finditer(r"\bup to (?P<n>\d+)\b", text):
        prefix = text[max(0, match.start() - 24):match.start()]
        if re.search(r"(?:may|can) have\s*$", prefix):
            # This is a capacity/property limit ("may have up to 2 Tools",
            # "can have up to 8 Benched Pokemon"), not a 0..N selection.
            continue
        maximum = int(match.group("n"))
        _require(
            requirements,
            "up_to_cardinality",
            match.group(0),
            ("cardinality", f"0:{maximum}"),
            ("operation_amount", f"{OperationKind.MOVE_DAMAGE_COUNTERS.value}:{maximum}"),
            severity=WARNING,
        )
    for match in re.finditer(
        r"(?:\bchoose|\bon|(?<!\bup )(?<!attached )\bto) (?P<n>\d+) of "
        r"(?:your|your opponent's|their)\b",
        text,
    ):
        first_comma = text.find(",")
        if (
            first_comma >= 0
            and match.start() < first_comma
            and re.match(r"^(?:when|whenever|after)\b", text)
        ):
            # Cardinality inside the trigger antecedent constrains the event
            # endpoint; it is not a target selection performed by the effect.
            continue
        count = int(match.group("n"))
        _require(
            requirements,
            "exact_target_cardinality",
            match.group(0),
            ("cardinality", f"{count}:{count}"),
        )

    return tuple(requirements)


def audit_source_fingerprint(effect: SemanticEffect) -> tuple[AuditFinding, ...]:
    facts = collect_ast_facts(effect)
    index: defaultdict[tuple[str, str], list[str]] = defaultdict(list)
    for fact in facts:
        index[fact.key].append(fact.path)

    findings: list[AuditFinding] = []
    for requirement in source_requirements(effect.raw_text):
        if any(key in index for key in requirement.accepted_facts):
            continue
        expected = " or ".join(f"{kind}={value}" for kind, value in requirement.accepted_facts)
        nearby_paths = tuple(
            sorted(
                {
                    path
                    for (category, _), paths in index.items()
                    if category in {item[0] for item in requirement.accepted_facts}
                    for path in paths
                }
            )
        )
        findings.append(
            AuditFinding(
                requirement.severity,
                f"fingerprint_{requirement.code}",
                effect.effect_id,
                f"source evidence {requirement.evidence!r} requires {expected}",
                effect.raw_text,
                nearby_paths,
            )
        )
    return tuple(findings)


def _operation_scope(operation: Operation) -> set[str]:
    scopes: set[str] = set()
    for name in ("target", "source", "destination", "parameters"):
        for fact in collect_value_facts(getattr(operation, name), f"operation.{name}"):
            if fact.category == "scope":
                scopes.add(fact.value)
    return scopes


def collect_value_facts(value: Any, path: str = "value") -> tuple[AstFact, ...]:
    """Fact extraction for an isolated IR value or operation field."""

    facts: set[AstFact] = set()
    for item_path, item in _iter_values(value, path):
        if isinstance(item, EntityQuery):
            facts.add(AstFact("owner", item.owner, f"{item_path}.owner"))
            for zone in item.zones:
                facts.add(AstFact("zone", zone, f"{item_path}.zones"))
                facts.add(AstFact("scope", f"{item.owner}_{zone}", item_path))
        elif isinstance(item, TargetSpec):
            facts.add(AstFact("chooser", item.chooser.value, f"{item_path}.chooser"))
        elif isinstance(item, Literal):
            if isinstance(item.value, int) and not isinstance(item.value, bool):
                facts.add(AstFact("int", str(item.value), item_path))
            elif isinstance(item.value, str):
                for scope in _endpoint_scopes(item.value):
                    facts.add(AstFact("scope", scope, item_path))
        elif isinstance(item, str):
            for scope in _endpoint_scopes(item):
                facts.add(AstFact("scope", scope, item_path))
    return tuple(sorted(facts))


def _path_for_node(effect: SemanticEffect, target: Any) -> str:
    for path, item in _iter_values(effect.body, "body"):
        if item is target:
            return path
    return "body"


def lint_effect(effect: SemanticEffect) -> tuple[AuditFinding, ...]:
    """Semantic invariants that are independent of any particular text rule."""

    findings: list[AuditFinding] = []

    def emit(
        severity: str,
        code: str,
        message: str,
        *paths: str,
    ) -> None:
        findings.append(
            AuditFinding(
                severity,
                f"lint_{code}",
                effect.effect_id,
                message,
                effect.raw_text,
                tuple(path for path in paths if path),
            )
        )

    for issue in validate_effect(effect):
        if issue.severity.value == ERROR:
            emit(ERROR, issue.code, issue.message, issue.path)

    referenced_bindings = {
        fact.value
        for fact in collect_ast_facts(effect)
        if fact.category == "var_ref"
    }

    for node in walk_nodes(effect.body):
        path = _path_for_node(effect, node)
        if isinstance(node, (SequenceNode, SimultaneousNode)) and not node.children:
            emit(ERROR, "empty_combinator", f"{type(node).__name__} has no children", path)
        if isinstance(node, SequenceNode):
            child_bodies = [
                json.dumps(
                    to_data(child),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                for child in node.children
            ]
            if len(set(child_bodies)) != len(child_bodies):
                emit(
                    WARNING,
                    "duplicate_sequence_child",
                    "sequence contains semantically identical child nodes",
                    path,
                )
        if isinstance(node, ChoiceNode):
            if not node.options:
                emit(ERROR, "empty_choice", "choice has no options", path)
            if node.min_count < 0 or node.max_count < node.min_count:
                emit(ERROR, "invalid_choice_cardinality", "choice cardinality is invalid", path)
        if isinstance(node, OptionalNode) and node.effect is None:
            emit(ERROR, "empty_optional", "optional wrapper has no effect", path)
        if isinstance(node, ForEachNode) and node.effect is None:
            emit(ERROR, "empty_for_each", "for-each wrapper has no effect", path)
        if isinstance(node, ForEachNode):
            if (
                isinstance(node.collection, str)
                and "previous" in node.collection.lower()
            ):
                emit(
                    ERROR,
                    "implicit_iteration_collection",
                    "for-each collection uses an implicit previous-reference string",
                    path,
                )
        if isinstance(node, ChooseNode) and node.bind.name not in referenced_bindings:
            emit(
                ERROR,
                "unused_choice_binding",
                f"choice binding {node.bind.name!r} is never consumed",
                path,
            )
        if isinstance(node, CostGateNode):
            if not node.costs:
                emit(ERROR, "cost_gate_without_cost", "cost gate has no costs", path)
            if node.effect is None:
                emit(ERROR, "cost_gate_without_effect", "cost gate has no effect", path)
        if isinstance(node, InstallTriggerNode):
            if node.effect is None:
                emit(ERROR, "trigger_without_effect", "installed trigger has no effect", path)
            if node.lifetime.temporal_window == TemporalWindow.IMMEDIATE:
                emit(
                    WARNING,
                    "immediate_installed_trigger",
                    "installed trigger has an immediate lifetime; verify the event can occur",
                    path,
                )
        if isinstance(node, InstallRuleNode):
            if node.lifetime is None:
                emit(ERROR, "rule_without_lifetime", "installed rule has no lifetime", path)
            elif (
                node.lifetime.temporal_window == TemporalWindow.WHILE_CONDITION_HOLDS
                and node.lifetime.termination_condition is None
            ):
                emit(
                    ERROR,
                    "conditional_lifetime_without_condition",
                    "while-condition-holds lifetime has no termination condition",
                    path,
                )
            if isinstance(node.rule, OpaqueRule):
                emit(ERROR, "opaque_rule", "installed rule is still opaque", path)
        if isinstance(node, SampleRandomNode) and node.bind.name not in referenced_bindings:
            emit(
                ERROR,
                "unused_random_result",
                f"random result binding {node.bind.name!r} is never consumed",
                path,
            )
        if isinstance(node, PerformNode):
            operation = node.operation
            kind = operation.kind
            scopes = _operation_scope(operation)
            parameter_items = _parameter_items(operation.parameters)
            if not _parameters_are_canonical(operation.parameters):
                emit(
                    ERROR,
                    "malformed_operation_parameters",
                    "operation parameters are not a tuple of (name, value) pairs",
                    path,
                )
            if kind in {
                OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                OperationKind.DEAL_EFFECT_DAMAGE,
                OperationKind.PLACE_DAMAGE_COUNTERS,
                OperationKind.MOVE_DAMAGE_COUNTERS,
                OperationKind.HEAL,
            } and operation.amount is None:
                emit(ERROR, "quantity_operation_without_amount", f"{kind.value} has no amount", path)
            if kind in {
                OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                OperationKind.DEAL_EFFECT_DAMAGE,
                OperationKind.PLACE_DAMAGE_COUNTERS,
                OperationKind.APPLY_STATUS,
                OperationKind.REMOVE_STATUS,
                OperationKind.HEAL,
                OperationKind.KNOCK_OUT,
            } and operation.target is None:
                emit(ERROR, "targeted_operation_without_target", f"{kind.value} has no target", path)
            if kind == OperationKind.MOVE_CARDS:
                if operation.source is None or operation.destination is None:
                    emit(
                        ERROR,
                        "move_cards_missing_endpoint",
                        "move_cards requires both source and destination",
                        path,
                    )
                elif to_data(operation.source) == to_data(operation.destination):
                    emit(
                        ERROR,
                        "move_cards_same_endpoint",
                        "move_cards source and destination are identical",
                        path,
                    )
            if kind == OperationKind.SHUFFLE_ZONE:
                endpoint_scopes = {
                    scope
                    for scope in scopes
                    if scope.endswith("_deck")
                }
                if not endpoint_scopes:
                    emit(
                        ERROR,
                        "shuffle_non_deck",
                        "shuffle_zone does not identify a deck",
                        path,
                    )
            if kind == OperationKind.ATTACH_CARD:
                if operation.source is None:
                    emit(ERROR, "attach_without_source", "attach_card has no source zone", path)
                if operation.target is None:
                    emit(ERROR, "attach_without_target", "attach_card has no target", path)
            if kind == OperationKind.MOVE_ATTACHMENT:
                if operation.source is None or operation.destination is None:
                    emit(
                        ERROR,
                        "move_attachment_missing_endpoint",
                        "move_attachment requires source and destination",
                        path,
                    )
            if kind == OperationKind.DRAW_CARDS and operation.target is None:
                emit(ERROR, "draw_without_player", "draw_cards has no player target", path)
            if kind == OperationKind.LOOK_AT_CARDS:
                if operation.source is None:
                    emit(
                        ERROR,
                        "look_at_cards_without_source",
                        "look_at_cards does not identify a source zone",
                        path,
                    )
            if kind == OperationKind.REVEAL_CARDS:
                if operation.target is None and operation.source is None:
                    emit(
                        ERROR,
                        "reveal_without_subject",
                        "reveal_cards identifies neither target nor source cards",
                        path,
                    )
            if kind == OperationKind.SWITCH:
                parameters = dict(parameter_items)
                player = parameters.get("player")
                if not (
                    isinstance(player, Literal)
                    and player.value in {"self", "opponent"}
                ):
                    emit(
                        ERROR,
                        "switch_without_player",
                        "switch does not identify which player switches",
                        path,
                    )
            if kind == OperationKind.APPLY_STATUS:
                parameters = dict(parameter_items)
                if "status" not in parameters:
                    emit(
                        ERROR,
                        "status_without_status",
                        "apply_status does not identify a Special Condition",
                        path,
                    )

    opaque_count = opaque_fragment_count(effect.activation) + opaque_fragment_count(effect.body)
    if opaque_count:
        emit(
            WARNING,
            "opaque_fragments",
            f"effect still contains {opaque_count} opaque semantic fragment(s)",
            "activation",
            "body",
        )

    # Cross-clause pronouns should not survive as untyped "previous" or
    # "remainder" placeholders. Direct source aliases and atomic selections do
    # not need a VarRef; they already identify their subject inside one node.
    text = _normal_text(effect.raw_text)
    if re.search(
        r"\b(?:put|attach|discard|shuffle) (?:it|them|that card|those cards)\b",
        text,
    ):
        implicit_paths = tuple(
            path
            for path, item in _iter_values(effect.body, "body")
            if (
                isinstance(item, str)
                and (
                    item.startswith("previously_referenced_")
                    or item in {
                        "looked_at_cards_remainder",
                        "previously_revealed_cards",
                    }
                )
            )
            or (
                isinstance(item, ValueExpr)
                and item.operator == "previous_effect_count"
            )
        )
        if implicit_paths:
            emit(
                WARNING,
                "unbound_source_pronoun",
                "source pronoun remains an implicit previous/remainder placeholder",
                *implicit_paths,
            )

    return tuple(findings)


def audit_source_coverage(result: CompilationResult) -> tuple[AuditFinding, ...]:
    """Ensure exact parses account for every meaningful source character."""

    if result.status != CompilationStatus.EXACT:
        return ()
    text = result.effect.raw_text
    covered = [False] * len(text)
    findings: list[AuditFinding] = []
    for provenance in result.extraction.provenance:
        location = provenance.source
        if location.start < 0 or location.end < location.start or location.end > len(text):
            findings.append(
                AuditFinding(
                    ERROR,
                    "lint_invalid_source_span",
                    result.effect.effect_id,
                    f"invalid source span [{location.start}, {location.end})",
                    text,
                    (provenance.node_path,),
                )
            )
            continue
        for index in range(location.start, location.end):
            covered[index] = True

    meaningful_uncovered = [
        index
        for index, character in enumerate(text)
        if not covered[index] and not character.isspace()
    ]
    if meaningful_uncovered:
        preview = "".join(text[index] for index in meaningful_uncovered[:80])
        findings.append(
            AuditFinding(
                ERROR,
                "lint_uncovered_source_text",
                result.effect.effect_id,
                f"exact AST provenance leaves source characters uncovered: {preview!r}",
                text,
            )
        )
    if result.extraction.unmatched_spans:
        findings.append(
            AuditFinding(
                ERROR,
                "lint_exact_with_unmatched_span",
                result.effect.effect_id,
                "exact parse still reports unmatched source spans",
                text,
            )
        )
    return tuple(findings)


def _replace_numeric_semantics(value: Any) -> Any:
    data = to_data(value)

    def visit(item: Any, key: str = "") -> Any:
        if isinstance(item, dict):
            output = {name: visit(child, name) for name, child in item.items()}
            if output.get("_type") == "Literal" and isinstance(output.get("value"), int):
                output["value"] = "#"
            return output
        if isinstance(item, list):
            return [visit(child, key) for child in item]
        if (
            isinstance(item, int)
            and not isinstance(item, bool)
            and key in {"min_count", "max_count", "count"}
        ):
            return "#"
        if isinstance(item, str):
            return re.sub(r"\d+", "#", item)
        return item

    return visit(data)


def numeric_shape_json(value: Any) -> str:
    return json.dumps(
        _replace_numeric_semantics(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def audit_template_consistency(
    results: Sequence[CompilationResult],
) -> tuple[AuditFinding, ...]:
    """Audit identical text and number-only template variants."""

    findings: list[AuditFinding] = []
    by_text: defaultdict[str, list[CompilationResult]] = defaultdict(list)
    by_template: defaultdict[str, list[CompilationResult]] = defaultdict(list)
    for result in results:
        if result.status != CompilationStatus.EXACT:
            continue
        by_text[_normal_text(result.record.raw_text)].append(result)
        number_only_template = re.sub(r"\d+", "#", _normal_text(result.record.raw_text))
        by_template[number_only_template].append(result)

    for text, group in by_text.items():
        bodies = {canonical_body_json(item.effect) for item in group}
        if len(bodies) <= 1:
            continue
        ids = ", ".join(item.effect.effect_id for item in group[:8])
        findings.append(
            AuditFinding(
                ERROR,
                "template_identical_text_different_ast",
                group[0].effect.effect_id,
                f"identical normalized text produced {len(bodies)} AST bodies: {ids}",
                group[0].record.raw_text,
            )
        )

    for template, group in by_template.items():
        exact_texts = {_normal_text(item.record.raw_text) for item in group}
        if len(exact_texts) <= 1:
            continue
        shapes = {numeric_shape_json(item.effect.body) for item in group}
        if len(shapes) <= 1:
            continue
        ids = ", ".join(item.effect.effect_id for item in group[:8])
        findings.append(
            AuditFinding(
                ERROR,
                "template_numeric_variant_shape_changed",
                group[0].effect.effect_id,
                f"number-only source variants produced {len(shapes)} AST shapes: {ids}",
                template,
            )
        )
    return tuple(findings)


def _risk_labels(effect: SemanticEffect) -> tuple[str, ...]:
    text = _normal_text(effect.raw_text)
    facts = collect_ast_facts(effect)
    operations = [node for node in walk_nodes(effect.body) if isinstance(node, PerformNode)]
    labels: set[str] = set()
    patterns = (
        ("opponent_target", r"\bopponent\b|\bdefending pokemon\b"),
        ("multiple_owners", r"\bboth yours and your opponent"),
        ("choice", r"\bchoose\b|\bchooses\b"),
        ("optional", r"\byou may\b|\bup to \d+\b"),
        ("random", r"\bflip\b|\brandom\b"),
        ("conditional", r"\bif\b|\bas long as\b"),
        ("cost_or_failure", r"\bif you do\b|\bif you can't\b|\bin order to\b"),
        ("pronoun_binding", r"\bthat card\b|\bthose cards\b|\bif you do\b|\bin this way\b"),
        ("duration", r"\bnext turn\b|\bas long as\b|\buntil\b|\bfor the rest of"),
        ("iteration", r"\bfor each\b|\beach of\b"),
        ("replacement_or_prevention", r"\binstead\b|\bprevent\b|\bno effect\b"),
        ("weakness_resistance", r"\bweakness\b|\bresistance\b"),
    )
    for label, pattern in patterns:
        if re.search(pattern, text):
            labels.add(label)
    if len(operations) > 1:
        labels.add("multiple_operations")
    if any(fact.category == "expression" for fact in facts):
        labels.add("computed_value")
    if any(isinstance(node, InstallTriggerNode) for node in walk_nodes(effect.body)):
        labels.add("installed_trigger")
    if any(isinstance(node, InstallRuleNode) for node in walk_nodes(effect.body)):
        labels.add("persistent_rule")
    return tuple(sorted(labels))


def high_risk_row(result: CompilationResult) -> HighRiskRow | None:
    effect = result.effect
    risks = _risk_labels(effect)
    if not risks:
        return None
    facts = collect_ast_facts(effect)

    def values(category: str) -> tuple[str, ...]:
        return tuple(sorted({fact.value for fact in facts if fact.category == category}))

    return HighRiskRow(
        effect_id=effect.effect_id,
        card_name=result.record.card_name,
        source_kind=result.record.source_kind,
        component_name=result.record.component_name,
        status=result.status.value,
        risks=risks,
        trigger=effect.activation.trigger.value,
        operations=values("operation"),
        scopes=values("scope"),
        choosers=values("chooser"),
        quantities=tuple(sorted(set(_semantic_ints(effect.body)))),
        durations=values("temporal"),
        nodes=values("node"),
        body_sha256=hashlib.sha256(
            canonical_body_json(effect).encode("utf-8")
        ).hexdigest(),
        source_text=effect.raw_text,
    )


@dataclass(frozen=True)
class MetamorphicProbe:
    name: str
    original: str
    mutated: str
    dimension: str
    old_fact: tuple[str, str] | None = None
    new_fact: tuple[str, str] | None = None


METAMORPHIC_PROBES: tuple[MetamorphicProbe, ...] = (
    MetamorphicProbe(
        "opponent_bench_to_self_bench",
        "This attack also does 30 damage to 1 of your opponent's Benched Pokémon.",
        "This attack also does 30 damage to 1 of your Benched Pokémon.",
        "side",
        ("scope", "opponent_bench"),
        ("scope", "self_bench"),
    ),
    MetamorphicProbe(
        "opponent_active_to_self_active",
        "Your opponent's Active Pokémon is now Burned.",
        "Your Active Pokémon is now Burned.",
        "side",
        ("scope", "opponent_active"),
        ("scope", "self_active"),
    ),
    MetamorphicProbe(
        "optional_to_mandatory",
        "You may draw 3 cards.",
        "Draw 3 cards.",
        "optionality",
        ("node", OptionalNode.__name__),
        None,
    ),
    MetamorphicProbe(
        "heads_to_tails",
        "Flip a coin. If heads, your opponent's Active Pokémon is now Paralyzed.",
        "Flip a coin. If tails, your opponent's Active Pokémon is now Paralyzed.",
        "coin_face",
        ("literal", "heads"),
        ("literal", "tails"),
    ),
    MetamorphicProbe(
        "damage_literal",
        "This attack does 30 damage.",
        "This attack does 70 damage.",
        "number",
        (
            "operation_amount",
            f"{OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE.value}:30",
        ),
        (
            "operation_amount",
            f"{OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE.value}:70",
        ),
    ),
    MetamorphicProbe(
        "up_to_to_exact_cardinality",
        "Choose up to 2 of your Benched Pokémon.",
        "Choose 2 of your Benched Pokémon.",
        "cardinality",
        ("cardinality", "0:2"),
        ("cardinality", "2:2"),
    ),
    MetamorphicProbe(
        "more_to_less_modifier",
        "This attack does 30 more damage.",
        "This attack does 30 less damage.",
        "modifier_direction",
        ("literal", "more"),
        ("literal", "less"),
    ),
    MetamorphicProbe(
        "your_next_turn_to_opponent_next_turn",
        "During your next turn, this Pokémon can't use attacks.",
        "During your opponent's next turn, this Pokémon can't use attacks.",
        "temporal",
        ("temporal", TemporalWindow.YOUR_NEXT_TURN.value),
        ("temporal", TemporalWindow.OPPONENT_NEXT_TURN.value),
    ),
)


def _project_mutation_dimension(value: Any, dimension: str) -> str:
    data = to_data(value)

    def visit(item: Any, key: str = "") -> Any:
        if isinstance(item, dict):
            result = {name: visit(child, name) for name, child in item.items()}
            if dimension == "optionality" and result.get("_type") == OptionalNode.__name__:
                return result["effect"]
            return result
        if isinstance(item, list):
            return [visit(child, key) for child in item]
        if dimension == "cardinality" and key == "may_be_empty":
            return "<cardinality>"
        if isinstance(item, bool):
            return item
        if dimension == "number" and isinstance(item, int):
            return "#"
        if isinstance(item, str):
            value = item
            if dimension == "side":
                value = value.replace("opponent", "<side>").replace("self", "<side>")
            elif dimension == "coin_face":
                value = re.sub(r"\bheads?\b|\btails?\b", "<coin_face>", value)
            elif dimension == "temporal" and key == "temporal_window":
                value = "<temporal>"
            elif dimension == "modifier_direction":
                value = re.sub(r"\bmore\b|\bless\b", "<direction>", value)
            return value
        if (
            dimension == "cardinality"
            and isinstance(item, int)
            and not isinstance(item, bool)
            and key in {"min_count", "max_count"}
        ):
            return "#"
        return item

    return json.dumps(
        visit(data),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _probe_result(text: str, index: int) -> CompilationResult:
    return compile_effect(
        RawEffectRecord(
            row_number=-(index + 1),
            card_id=-(index + 1),
            card_name=f"Metamorphic Probe {index + 1}",
            source_kind="attack",
            component_name="Probe",
            component_index=0,
            raw_text=text,
        )
    )


def audit_metamorphic_probes(
    probes: Sequence[MetamorphicProbe] = METAMORPHIC_PROBES,
) -> tuple[AuditFinding, ...]:
    findings: list[AuditFinding] = []
    for index, probe in enumerate(probes):
        original = _probe_result(probe.original, index * 2)
        mutated = _probe_result(probe.mutated, index * 2 + 1)
        effect_id = f"metamorphic:{probe.name}"
        if original.status != CompilationStatus.EXACT:
            findings.append(
                AuditFinding(
                    ERROR,
                    "metamorphic_original_not_exact",
                    effect_id,
                    f"baseline probe parsed as {original.status.value}",
                    probe.original,
                )
            )
            continue
        if mutated.status != CompilationStatus.EXACT:
            findings.append(
                AuditFinding(
                    ERROR,
                    "metamorphic_mutation_not_exact",
                    effect_id,
                    f"{probe.dimension} mutation parsed as {mutated.status.value}",
                    probe.mutated,
                )
            )
            continue

        original_facts = {fact.key for fact in collect_ast_facts(original.effect)}
        mutated_facts = {fact.key for fact in collect_ast_facts(mutated.effect)}
        if probe.old_fact is not None and probe.old_fact not in original_facts:
            findings.append(
                AuditFinding(
                    ERROR,
                    "metamorphic_baseline_fact_missing",
                    effect_id,
                    f"baseline lacks expected fact {probe.old_fact}",
                    probe.original,
                )
            )
        if probe.old_fact is not None and probe.old_fact in mutated_facts:
            findings.append(
                AuditFinding(
                    ERROR,
                    "metamorphic_old_fact_survived",
                    effect_id,
                    f"mutated AST retained old fact {probe.old_fact}",
                    probe.mutated,
                )
            )
        if probe.new_fact is not None and probe.new_fact not in mutated_facts:
            findings.append(
                AuditFinding(
                    ERROR,
                    "metamorphic_new_fact_missing",
                    effect_id,
                    f"mutated AST lacks expected fact {probe.new_fact}",
                    probe.mutated,
                )
            )

        original_projection = _project_mutation_dimension(
            original.effect.body, probe.dimension
        )
        mutated_projection = _project_mutation_dimension(
            mutated.effect.body, probe.dimension
        )
        if original_projection != mutated_projection:
            findings.append(
                AuditFinding(
                    ERROR,
                    "metamorphic_unrelated_ast_change",
                    effect_id,
                    f"changing only {probe.dimension} changed unrelated AST structure",
                    probe.mutated,
                )
            )
    return tuple(findings)


def audit_results(results: Sequence[CompilationResult]) -> AstAuditReport:
    findings: list[AuditFinding] = []
    rows: list[HighRiskRow] = []
    exact = 0
    for result in results:
        row = high_risk_row(result)
        if row is not None:
            rows.append(row)
        if result.status != CompilationStatus.EXACT:
            continue
        exact += 1
        findings.extend(audit_source_fingerprint(result.effect))
        findings.extend(lint_effect(result.effect))
        findings.extend(audit_source_coverage(result))
    findings.extend(audit_template_consistency(results))
    findings.extend(audit_metamorphic_probes())
    return AstAuditReport(
        effects_total=len(results),
        exact_effects=exact,
        findings=tuple(
            sorted(findings, key=lambda item: (item.severity, item.code, item.effect_id))
        ),
        high_risk_rows=tuple(sorted(rows, key=lambda item: item.effect_id)),
    )


def audit_corpus(card_data: str | Path = DEFAULT_CARD_DATA) -> AstAuditReport:
    records, _ = load_raw_effect_records(card_data)
    results = tuple(compile_effect(record) for record in records)
    return audit_results(results)


def render_high_risk_tsv(rows: Iterable[HighRiskRow]) -> str:
    columns = (
        "effect_id",
        "card_name",
        "source_kind",
        "component_name",
        "status",
        "risks",
        "trigger",
        "operations",
        "scopes",
        "choosers",
        "quantities",
        "durations",
        "nodes",
        "body_sha256",
        "source_text",
    )

    def cell(value: Any) -> str:
        if isinstance(value, (tuple, list)):
            value = "|".join(str(item) for item in value)
        return str(value).replace("\t", " ").replace("\r", " ").replace("\n", "\\n")

    lines = ["\t".join(columns)]
    for row in rows:
        data = row.to_dict()
        lines.append("\t".join(cell(data[column]) for column in columns))
    return "\n".join(lines) + "\n"


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card-data", type=Path, default=DEFAULT_CARD_DATA)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--high-risk", type=Path)
    parser.add_argument("--fail-on-error", action="store_true")
    args = parser.parse_args(argv)

    report = audit_corpus(args.card_data)
    print(report.failure_summary())
    if args.json is not None:
        args.json.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.high_risk is not None:
        args.high_risk.write_text(
            render_high_risk_tsv(report.high_risk_rows),
            encoding="utf-8",
        )
    return 1 if args.fail_on_error and report.errors else 0


if __name__ == "__main__":
    raise SystemExit(_main())
