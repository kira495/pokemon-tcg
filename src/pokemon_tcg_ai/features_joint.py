"""Joint state-action features φ(s, a, context) for learned rankers.

Within one decision every option shares the state vector, so state-only
terms cancel in any within-decision ranking objective: a linear ranker sees
state ONLY through per-context weights and explicit state×action interaction
features. This module defines those interactions.

Formulas are structured expression trees (addendum §8) — nodes over feature
names, interpreted here, serialized into the schema manifest, hashed into the
``feature_set_id``, and pretty-printed for debugging. One definition drives
all four; ``eval``/``exec`` are never used.

Expression node forms::

    {"op": "feature", "name": "us_can_attack"}
    {"op": "const", "value": 1.0}
    {"op": "product"|"and"|"or"|"min"|"max", "args": [expr, ...]}
    {"op": "not", "args": [expr]}
    {"op": "eq"|"ne"|"ge"|"le"|"gt"|"lt", "args": [expr, expr]}
    {"op": "clip", "args": [expr, expr_lo, expr_hi]}

Every interaction must reference at least one ``action_*`` feature —
otherwise it is constant within a decision and cancels in pairwise ranking
(enforced by ``validate_interaction_specs``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .features_registry import FeatureVector


CLASS_RAW = "RAW"
CLASS_DERIVED_EXACT = "DERIVED_EXACT"
CLASS_DERIVED_ESTIMATED = "DERIVED_ESTIMATED"
CLASS_HEURISTIC = "HEURISTIC"

CLASSIFICATIONS = (
    CLASS_RAW,
    CLASS_DERIVED_EXACT,
    CLASS_DERIVED_ESTIMATED,
    CLASS_HEURISTIC,
)

Expr = Mapping[str, object]


def feature(name: str) -> dict:
    return {"op": "feature", "name": name}


def const(value: float) -> dict:
    return {"op": "const", "value": float(value)}


def product(*args: Expr) -> dict:
    return {"op": "product", "args": list(args)}


def and_(*args: Expr) -> dict:
    return {"op": "and", "args": list(args)}


def or_(*args: Expr) -> dict:
    return {"op": "or", "args": list(args)}


def not_(arg: Expr) -> dict:
    return {"op": "not", "args": [arg]}


def eq(left: Expr, right: Expr) -> dict:
    return {"op": "eq", "args": [left, right]}


def ge(left: Expr, right: Expr) -> dict:
    return {"op": "ge", "args": [left, right]}


def le(left: Expr, right: Expr) -> dict:
    return {"op": "le", "args": [left, right]}


def gt(left: Expr, right: Expr) -> dict:
    return {"op": "gt", "args": [left, right]}


def lt(left: Expr, right: Expr) -> dict:
    return {"op": "lt", "args": [left, right]}


def evaluate(expr: Expr, values: Mapping[str, float]) -> float:
    """Interpret an expression tree against merged state+action values."""
    op = expr["op"]
    if op == "feature":
        name = expr["name"]
        if name not in values:
            raise KeyError(f"expression references unknown feature {name!r}")
        return float(values[name])
    if op == "const":
        return float(expr["value"])

    args = [evaluate(arg, values) for arg in expr.get("args", ())]
    if op == "product":
        result = 1.0
        for value in args:
            result *= value
        return result
    if op == "and":
        return 1.0 if all(value != 0.0 for value in args) else 0.0
    if op == "or":
        return 1.0 if any(value != 0.0 for value in args) else 0.0
    if op == "not":
        (value,) = args
        return 1.0 if value == 0.0 else 0.0
    if op == "eq":
        return 1.0 if args[0] == args[1] else 0.0
    if op == "ne":
        return 1.0 if args[0] != args[1] else 0.0
    if op == "ge":
        return 1.0 if args[0] >= args[1] else 0.0
    if op == "le":
        return 1.0 if args[0] <= args[1] else 0.0
    if op == "gt":
        return 1.0 if args[0] > args[1] else 0.0
    if op == "lt":
        return 1.0 if args[0] < args[1] else 0.0
    if op == "min":
        return min(args)
    if op == "max":
        return max(args)
    if op == "clip":
        value, low, high = args
        return max(low, min(high, value))
    raise ValueError(f"unknown expression op {op!r}")


def referenced_features(expr: Expr) -> frozenset[str]:
    if expr["op"] == "feature":
        return frozenset({str(expr["name"])})
    names: set[str] = set()
    for arg in expr.get("args", ()):
        names.update(referenced_features(arg))
    return frozenset(names)


def pretty(expr: Expr) -> str:
    """Debug rendering, generated from the same structured definition."""
    op = expr["op"]
    if op == "feature":
        return str(expr["name"])
    if op == "const":
        return str(expr["value"])
    args = [pretty(arg) for arg in expr.get("args", ())]
    if op in {"product", "and", "or", "min", "max"}:
        joiner = {"product": " * ", "and": " AND ", "or": " OR "}.get(op)
        if joiner:
            return "(" + joiner.join(args) + ")"
        return f"{op}({', '.join(args)})"
    if op == "not":
        return f"NOT({args[0]})"
    if op in {"eq", "ne", "ge", "le", "gt", "lt"}:
        symbol = {"eq": "==", "ne": "!=", "ge": ">=", "le": "<=", "gt": ">", "lt": "<"}[op]
        return f"({args[0]} {symbol} {args[1]})"
    if op == "clip":
        return f"clip({args[0]}, {args[1]}, {args[2]})"
    return json.dumps(expr, sort_keys=True)


@dataclass(frozen=True)
class InteractionSpec:
    name: str
    expr: Expr
    classification: str
    limitations: str = ""

    def __post_init__(self) -> None:
        if self.classification not in CLASSIFICATIONS:
            raise ValueError(
                f"{self.name}: classification {self.classification!r} not in {CLASSIFICATIONS}"
            )

    def to_manifest_entry(self) -> dict:
        return {
            "name": self.name,
            "expr": _canonical_expr(self.expr),
            "classification": self.classification,
            "limitations": self.limitations,
        }


def _canonical_expr(expr: Expr) -> dict:
    node = {"op": expr["op"]}
    if "name" in expr:
        node["name"] = expr["name"]
    if "value" in expr:
        node["value"] = float(expr["value"])
    if "args" in expr:
        node["args"] = [_canonical_expr(arg) for arg in expr["args"]]
    return node


def _is_action_feature(name: str) -> bool:
    return name.startswith("action_")


def validate_interaction_specs(specs: Sequence[InteractionSpec]) -> None:
    """Every interaction must vary within a decision (reference an action_*
    feature); names must be unique and prefixed for the joint namespace."""
    seen: set[str] = set()
    for spec in specs:
        if spec.name in seen:
            raise ValueError(f"duplicate interaction name {spec.name!r}")
        seen.add(spec.name)
        if not spec.name.startswith("joint_"):
            raise ValueError(f"interaction {spec.name!r} must start with 'joint_'")
        referenced = referenced_features(spec.expr)
        if not referenced:
            raise ValueError(f"interaction {spec.name!r} references no features")
        if not any(_is_action_feature(name) for name in referenced):
            raise ValueError(
                f"interaction {spec.name!r} is state-only — it cancels in "
                f"within-decision ranking (references: {sorted(referenced)})"
            )


# Transcription of the v1 lexicographic policy's state gates (policy.py
# _main_priority and the forced-context builders), so a linear ranker over φ
# can express the decisions v1 makes. Limitations name what each estimate
# leans on. HEURISTIC entries inherit v1 thresholds and are ablated in
# teacher-trained models.
INTERACTION_SPECS_V1: tuple[InteractionSpec, ...] = (
    InteractionSpec(
        "joint_wins_now_est",
        product(feature("action_modeled_would_ko_est"),
                ge(feature("action_modeled_prize_yield"), feature("opp_prizes_left"))),
        CLASS_DERIVED_ESTIMATED,
        "ko estimate ignores attack effects; prize modifiers flagged separately",
    ),
    InteractionSpec(
        "joint_attack_when_can_attack",
        product(feature("action_kind_attack"), feature("us_can_attack")),
        CLASS_DERIVED_EXACT,
        "legality-derived",
    ),
    InteractionSpec(
        "joint_attack_with_lethal_est",
        product(feature("action_kind_attack"),
                feature("us_modeled_active_attack_is_lethal_est")),
        CLASS_DERIVED_ESTIMATED,
        "weakness/resistance-adjusted best attack; effects not applied",
    ),
    InteractionSpec(
        "joint_attack_under_threat",
        product(feature("action_kind_attack"),
                feature("opp_active_best_attack_is_lethal")),
        CLASS_DERIVED_ESTIMATED,
        "legacy v1 damage model for the opponent threat",
    ),
    InteractionSpec(
        "joint_ko_prevents_loss",
        product(feature("action_would_ko_opp_active"),
                feature("opp_active_best_attack_is_lethal")),
        CLASS_DERIVED_ESTIMATED,
        "both sides use damage estimates",
    ),
    InteractionSpec(
        "joint_attack_when_payability_uncertain",
        product(feature("action_kind_attack"),
                feature("us_modeled_active_payability_uncertain")),
        CLASS_DERIVED_EXACT,
        "diagnostic: exposed attack while modeled payability is uncertain",
    ),
    InteractionSpec(
        "joint_attack_productively",
        product(feature("action_kind_attack"),
                gt(feature("us_active_best_attack_damage"), const(0))),
        CLASS_DERIVED_ESTIMATED,
        "legacy v1 damage model",
    ),
    InteractionSpec(
        "joint_end_turn_when_can_attack",
        product(feature("action_kind_end_turn"), feature("us_can_attack")),
        CLASS_DERIVED_EXACT,
        "legality-derived; learnable negative signal",
    ),
    InteractionSpec(
        "joint_draw_when_hand_bad",
        product(feature("action_card_has_draw_effect"), feature("us_hand_is_bad")),
        CLASS_HEURISTIC,
        "inherits v1 hand<=3 threshold; effect tags are keyword-derived",
    ),
    InteractionSpec(
        "joint_hand_refresh_when_hand_bad",
        product(feature("action_card_has_hand_refresh_effect"), feature("us_hand_is_bad")),
        CLASS_HEURISTIC,
        "inherits v1 hand<=3 threshold",
    ),
    InteractionSpec(
        "joint_simple_draw_when_cannot_attack",
        product(feature("action_card_has_draw_effect"), not_(feature("us_can_attack"))),
        CLASS_DERIVED_EXACT,
        "legality-derived gate; effect tag keyword-derived",
    ),
    InteractionSpec(
        "joint_search_when_setup_needed",
        product(feature("action_card_has_search_effect"), feature("us_setup_needed")),
        CLASS_HEURISTIC,
        "us_setup_needed transcribes v1's setup_is_needed (state-only part)",
    ),
    InteractionSpec(
        "joint_develop_when_setup_needed",
        product(feature("action_would_develop_board"), feature("us_setup_needed")),
        CLASS_HEURISTIC,
        "",
    ),
    InteractionSpec(
        "joint_develop_when_board_wipe_risk",
        product(feature("action_would_develop_board"),
                feature("action_card_is_basic_pokemon"),
                feature("us_board_wipe_risk")),
        CLASS_HEURISTIC,
        "board-wipe risk uses legacy opponent lethality estimate",
    ),
    InteractionSpec(
        "joint_attach_active_completes_attack",
        product(feature("action_would_consume_manual_energy_attach"),
                feature("action_targets_active"),
                eq(feature("action_target_energy_shortfall_best_attack"), const(1)),
                gt(feature("action_target_best_attack_damage"), const(0))),
        CLASS_DERIVED_ESTIMATED,
        "legacy shortfall (untyped); v2 typed shortfalls available separately",
    ),
    InteractionSpec(
        "joint_attach_bench_creates_ready_backup",
        product(feature("action_would_consume_manual_energy_attach"),
                feature("action_targets_bench"),
                eq(feature("action_target_energy_shortfall_best_attack"), const(1)),
                gt(feature("action_target_best_attack_damage"), const(0))),
        CLASS_DERIVED_ESTIMATED,
        "legacy shortfall (untyped)",
    ),
    InteractionSpec(
        "joint_attach_bench_when_backup_needed",
        product(feature("action_would_consume_manual_energy_attach"),
                feature("action_targets_bench"),
                feature("us_backup_needed")),
        CLASS_HEURISTIC,
        "",
    ),
    InteractionSpec(
        "joint_attach_bench_near_backup_when_needed",
        product(feature("action_would_consume_manual_energy_attach"),
                feature("action_targets_bench"),
                eq(feature("action_target_energy_shortfall_best_attack"), const(2)),
                feature("us_backup_needed")),
        CLASS_HEURISTIC,
        "legacy shortfall (untyped)",
    ),
    InteractionSpec(
        "joint_attach_target_ready_after_one_exact",
        product(feature("action_would_consume_manual_energy_attach"),
                eq(feature("action_modeled_target_shortfall_upper"), const(1))),
        CLASS_DERIVED_ESTIMATED,
        "typed interval shortfall; attack set from parsed damage",
    ),
    InteractionSpec(
        "joint_retreat_escape",
        product(feature("action_kind_retreat"),
                feature("opp_active_best_attack_is_lethal"),
                ge(feature("us_bench_count"), const(1))),
        CLASS_DERIVED_ESTIMATED,
        "legacy opponent lethality estimate",
    ),
    InteractionSpec(
        "joint_retreat_when_cannot_attack",
        product(feature("action_kind_retreat"), not_(feature("us_can_attack"))),
        CLASS_DERIVED_EXACT,
        "legality-derived",
    ),
    InteractionSpec(
        "joint_promote_ready_attacker",
        product(feature("action_kind_choose_new_active"),
                feature("action_modeled_target_ready_exact")),
        CLASS_DERIVED_EXACT,
        "definitely-payable claim under modeled Special Energy rules",
    ),
    InteractionSpec(
        "joint_promote_survives_hit_est",
        product(feature("action_kind_choose_new_active"),
                gt(feature("action_target_hp"), feature("opp_active_best_attack_damage"))),
        CLASS_DERIVED_ESTIMATED,
        "legacy opponent damage estimate",
    ),
    InteractionSpec(
        "joint_bench_basic_when_bench_thin",
        product(feature("action_card_is_basic_pokemon"),
                feature("action_would_develop_board"),
                le(feature("us_bench_count"), const(1))),
        CLASS_HEURISTIC,
        "inherits v1 bench<=1 threshold",
    ),
    InteractionSpec(
        "joint_pick_basic_when_board_thin",
        product(feature("action_card_is_basic_pokemon"),
                le(feature("us_bench_count"), const(1)),
                ge(feature("us_bench_open_slots"), const(1))),
        CLASS_HEURISTIC,
        "inherits v1 bench<=1 threshold",
    ),
    InteractionSpec(
        "joint_pick_energy_when_shortfall_one",
        product(feature("action_card_is_energy"),
                eq(feature("us_active_energy_shortfall_best_attack"), const(1))),
        CLASS_DERIVED_ESTIMATED,
        "legacy untyped shortfall",
    ),
    InteractionSpec(
        "joint_pick_energy_when_hand_has_none",
        product(feature("action_card_is_energy"),
                le(feature("us_hand_energy_count"), const(0))),
        CLASS_DERIVED_EXACT,
        "",
    ),
    InteractionSpec(
        "joint_pick_evolution_with_board",
        product(feature("action_card_is_evolution"),
                ge(feature("us_bench_count"), const(1))),
        CLASS_DERIVED_EXACT,
        "",
    ),
    InteractionSpec(
        "joint_discard_energy_when_none_needed",
        product(feature("action_card_is_energy"),
                le(feature("us_active_energy_shortfall_best_attack"), const(0))),
        CLASS_DERIVED_ESTIMATED,
        "legacy untyped shortfall; discard/energy-discard contexts",
    ),
)

validate_interaction_specs(INTERACTION_SPECS_V1)


# R5 Step 6, mining round 1. Authored from OOF-fold disagreements of the
# early-stopped curve2 teacher model (44.3% disagreement in `main`) against
# the mega_lucario_ex reference source. Two recurring failure shapes:
#
# 1. MAGNITUDE LEAKAGE — raw per-target magnitudes (max HP, energy count)
#    are predictive WITHIN attach/promote choices but, as global columns,
#    leak into cross-kind ranking and swamp the binary kind tiers. The
#    kind-scoped copies below let the global columns fall to zero while
#    keeping the in-kind signal.
# 2. MISSING TIER BASIS — the teacher orders `main` options in strict score
#    tiers (play basic Pokémon > generic item > evolve > attach energy >
#    supporters > retreat > attack); the scoped products give the ranker an
#    explicit basis for those tiers.
#
# Teacher regularities that need card-identity/duplication counts (e.g.
# "second Lunatone is worthless") are NOT expressible as interactions over
# the current base features and are recorded as a known residual.
INTERACTION_SPECS_ROUND1: tuple[InteractionSpec, ...] = (
    InteractionSpec(
        "joint_attach_target_max_hp",
        product(feature("action_kind_attach_energy"), feature("action_target_max_hp")),
        CLASS_DERIVED_EXACT,
        "scopes the raw HP magnitude to attach decisions (teacher's attach "
        "heuristic favors its evolved attackers); stops cross-kind leakage",
    ),
    InteractionSpec(
        "joint_attach_target_shortfall_open",
        product(feature("action_kind_attach_energy"),
                gt(feature("action_target_energy_shortfall_best_attack"), const(0))),
        CLASS_DERIVED_ESTIMATED,
        "attach where energy is still needed (teacher: +100 while the "
        "attacker line is under its requirement); shortfall uses the modeled "
        "best attack",
    ),
    InteractionSpec(
        "joint_attach_target_energy_count",
        product(feature("action_kind_attach_energy"), feature("action_target_energy_count")),
        CLASS_DERIVED_EXACT,
        "teacher penalizes over-stacking charged attackers (-50/-100 once "
        "ready); signed weight learnable per context",
    ),
    InteractionSpec(
        "joint_evolve_target_energy_count",
        product(feature("action_kind_card_to_pokemon"), feature("action_target_energy_count")),
        CLASS_DERIVED_EXACT,
        "teacher evolve score is 9000 + len(energies): prefer evolving the "
        "loaded target",
    ),
    InteractionSpec(
        "joint_play_basic_pokemon",
        product(feature("action_kind_play_card"), feature("action_card_is_basic_pokemon")),
        CLASS_DERIVED_EXACT,
        "teacher tier 20000: bench basics before anything else in main",
    ),
    InteractionSpec(
        "joint_play_item",
        product(feature("action_kind_play_card"), feature("action_card_is_item")),
        CLASS_DERIVED_EXACT,
        "teacher tier 10000: generic items (search/draw engines) before "
        "attach/evolve/supporters",
    ),
    InteractionSpec(
        "joint_play_supporter",
        product(feature("action_kind_play_card"), feature("action_card_is_supporter")),
        CLASS_DERIVED_EXACT,
        "teacher tier ~3000-3100: supporters BELOW items/attach/evolve — the "
        "sign matters, not just presence",
    ),
    InteractionSpec(
        "joint_attack_damage_scaled",
        product(feature("action_kind_attack"), feature("action_modeled_damage_vs_opp_est")),
        CLASS_DERIVED_ESTIMATED,
        "continuous attack preference (teacher plans around 130 vs 270 "
        "damage lines); modeled damage, effects not applied",
    ),
    InteractionSpec(
        "joint_promote_target_energy_count",
        product(feature("action_kind_choose_new_active"), feature("action_target_energy_count")),
        CLASS_DERIVED_EXACT,
        "teacher promote score includes energy_count * 2; scoped to promote",
    ),
    InteractionSpec(
        "joint_promote_target_max_hp",
        product(feature("action_kind_choose_new_active"), feature("action_target_max_hp")),
        CLASS_DERIVED_EXACT,
        "scoped magnitude for promote choices (evolved-attacker preference); "
        "stops cross-kind leakage",
    ),
)

INTERACTION_SPECS_V2: tuple[InteractionSpec, ...] = (
    INTERACTION_SPECS_V1 + INTERACTION_SPECS_ROUND1
)

validate_interaction_specs(INTERACTION_SPECS_V2)


# R5 Step 6, mining round 2 (the LAST round — linear_falsifier_v1 caps
# mining at two). Residual OOF disagreement in `main` after round 1: 37.0%,
# dominated by attack TIMING (the teacher attaches first and attacks as the
# closing action of the turn) and by the evolve-vs-tool tier split inside
# the card_to_pokemon kind. The wrong-card-among-plays residual (340/888)
# needs hand/field duplication counts that φ does not carry — recorded as
# the known linear ceiling.
INTERACTION_SPECS_ROUND2: tuple[InteractionSpec, ...] = (
    InteractionSpec(
        "joint_attack_after_attach",
        product(feature("action_kind_attack"), feature("us_energy_attached_this_turn")),
        CLASS_DERIVED_EXACT,
        "teacher attaches its planned energy before attacking; attacking "
        "pre-attach forfeits the turn's attachment",
    ),
    InteractionSpec(
        "joint_attack_turn_actions",
        product(feature("action_kind_attack"), feature("turn_action_count")),
        CLASS_DERIVED_EXACT,
        "teacher attacks as the CLOSING action (score tier 1000, below every "
        "play); actions-taken-this-turn is the observable proxy",
    ),
    InteractionSpec(
        "joint_evolve_card",
        product(feature("action_kind_card_to_pokemon"), feature("action_card_is_evolution")),
        CLASS_DERIVED_EXACT,
        "teacher tier 9000: evolutions rank above tools (7000) within the "
        "card_to_pokemon kind",
    ),
    InteractionSpec(
        "joint_attach_tool_card",
        product(feature("action_kind_card_to_pokemon"), feature("action_card_is_tool")),
        CLASS_DERIVED_EXACT,
        "teacher tier 7000: tool attachments below evolutions and energy",
    ),
    InteractionSpec(
        "joint_attach_when_ready_attacker_exists",
        product(feature("action_kind_attach_energy"),
                ge(feature("us_bench_attack_ready_count"), const(1))),
        CLASS_DERIVED_ESTIMATED,
        "teacher discounts further charging (-50) once an attacker line is "
        "ready; readiness uses modeled payability",
    ),
)

INTERACTION_SPECS_V3: tuple[InteractionSpec, ...] = (
    INTERACTION_SPECS_V2 + INTERACTION_SPECS_ROUND2
)

validate_interaction_specs(INTERACTION_SPECS_V3)


class JointFeatureEncoder:
    """Builds φ(s, a, context) = selected action features ⊕ interaction values.

    ``action_names`` is the learned action-feature subset (raw categorical ids
    excluded upstream); state features are deliberately NOT included — they
    cancel in within-decision ranking and belong to value models instead.
    """

    def __init__(
        self,
        action_names: Sequence[str],
        interaction_specs: Sequence[InteractionSpec] = INTERACTION_SPECS_V1,
    ) -> None:
        validate_interaction_specs(interaction_specs)
        self.action_names = tuple(action_names)
        self.interaction_specs = tuple(interaction_specs)
        self.names = self.action_names + tuple(spec.name for spec in self.interaction_specs)

    def encode(
        self,
        state_values: Mapping[str, float],
        action_values: Mapping[str, float],
    ) -> FeatureVector:
        merged = dict(state_values)
        merged.update(action_values)
        values = [float(action_values.get(name, 0.0)) for name in self.action_names]
        values.extend(evaluate(spec.expr, merged) for spec in self.interaction_specs)
        return FeatureVector(self.names, tuple(values))


__all__ = [
    "CLASSIFICATIONS",
    "CLASS_DERIVED_ESTIMATED",
    "CLASS_DERIVED_EXACT",
    "CLASS_HEURISTIC",
    "CLASS_RAW",
    "INTERACTION_SPECS_ROUND1",
    "INTERACTION_SPECS_ROUND2",
    "INTERACTION_SPECS_V1",
    "INTERACTION_SPECS_V2",
    "INTERACTION_SPECS_V3",
    "InteractionSpec",
    "JointFeatureEncoder",
    "evaluate",
    "pretty",
    "referenced_features",
    "validate_interaction_specs",
]
