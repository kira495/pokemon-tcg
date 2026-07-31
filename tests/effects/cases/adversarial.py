"""High-risk synthetic contracts for silent semantic parser failures.

Unlike corpus goldens, these cases isolate one or two linguistic decisions at
a time.  They are intentionally independent of card IDs and card names.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Sequence

from pokemon_tcg_ai.effects.ir import (
    Binding,
    ChooseNode,
    ConditionalNode,
    ForEachNode,
    InstallTriggerNode,
    OptionalNode,
    PerformNode,
    SampleRandomNode,
    SemanticEffect,
    VarRef,
    walk_nodes,
)
from pokemon_tcg_ai.effects.schema import (
    CompilationResult,
    CompilationStatus,
    RawEffectRecord,
    compile_effect,
)

from tests.effects.support.audit import (
    ERROR,
    MetamorphicProbe,
    collect_ast_facts,
    lint_effect,
)
from tests.effects.support.deep_audit import operation_views


@dataclass(frozen=True)
class AdversarialCase:
    name: str
    risk_class: str
    source_kind: str
    text: str
    required_facts: tuple[tuple[str, str], ...] = ()
    forbidden_facts: tuple[tuple[str, str], ...] = ()
    operation_subsequence: tuple[str, ...] = ()
    minimum_operation_counts: tuple[tuple[str, int], ...] = ()
    minimum_node_counts: tuple[tuple[str, int], ...] = ()
    required_operation_roles: tuple[tuple[str, str, str], ...] = ()
    minimum_var_refs: int = 0
    then_operations: tuple[str, ...] = ()
    else_operations: tuple[str, ...] = ()
    required_binding_flows: tuple[tuple[str, str, str], ...] = ()
    required_distinct_binding_roles: tuple[tuple[str, str, str], ...] = ()


def _case(
    name: str,
    risk_class: str,
    source_kind: str,
    text: str,
    required_facts: tuple[tuple[str, str], ...],
    **kwargs: Any,
) -> AdversarialCase:
    return AdversarialCase(
        name=name,
        risk_class=risk_class,
        source_kind=source_kind,
        text=text,
        required_facts=required_facts,
        **kwargs,
    )


ADVERSARIAL_CASES: tuple[AdversarialCase, ...] = (
    # Owner, chooser, role, and zone inversions.
    _case(
        "opponent_active_status_not_self",
        "role_and_ownership",
        "attack",
        "Your opponent's Active Pokémon is now Burned.",
        (("operation", "apply_status"), ("scope", "opponent_active"),
         ("parameter", "status:burned")),
        forbidden_facts=(("scope", "self_active"),),
        required_operation_roles=(("apply_status", "target", "opponent_active"),),
    ),
    _case(
        "self_active_status_not_opponent",
        "role_and_ownership",
        "attack",
        "This Pokémon is now Confused.",
        (("operation", "apply_status"), ("scope", "self"),
         ("parameter", "status:confused")),
        forbidden_facts=(("scope", "opponent_active"),),
        required_operation_roles=(("apply_status", "target", "self"),),
    ),
    _case(
        "hand_to_deck_direction",
        "role_and_ownership",
        "Item",
        "Put 2 cards from your hand on the bottom of your deck.",
        (("operation", "move_cards"), ("scope", "self_hand"),
         ("scope", "self_deck"), ("operation_amount", "move_cards:2")),
        required_operation_roles=(
            ("move_cards", "source", "self_hand"),
            ("move_cards", "destination", "self_deck"),
        ),
    ),
    _case(
        "discard_to_hand_direction",
        "role_and_ownership",
        "Item",
        "Put a Pokémon from your discard pile into your hand.",
        (("operation", "move_cards"), ("scope", "self_discard"),
         ("scope", "self_hand")),
        required_operation_roles=(
            ("move_cards", "source", "self_discard"),
            ("move_cards", "destination", "self_hand"),
        ),
    ),
    _case(
        "opponent_deck_mill_direction",
        "role_and_ownership",
        "attack",
        "Discard the top 3 cards of your opponent's deck.",
        (("operation", "move_cards"), ("scope", "opponent_deck"),
         ("scope", "opponent_discard"), ("operation_amount", "move_cards:3")),
        required_operation_roles=(
            ("move_cards", "source", "opponent_deck"),
            ("move_cards", "destination", "opponent_discard"),
        ),
    ),
    _case(
        "discard_energy_to_self_bench",
        "role_and_ownership",
        "Item",
        "Attach a Basic Energy card from your discard pile to 1 of your Benched Pokémon.",
        (("operation", "attach_card"), ("scope", "self_discard"),
         ("scope", "self_bench"), ("cardinality", "1:1")),
        required_operation_roles=(
            ("attach_card", "source", "self_discard"),
            ("attach_card", "target", "self_bench"),
        ),
    ),
    _case(
        "opponent_energy_moves_within_opponent_board",
        "role_and_ownership",
        "Pokémon Tool",
        "Move an Energy from your opponent's Active Pokémon to 1 of their Benched Pokémon.",
        (("operation", "move_attachment"), ("scope", "opponent_active"),
         ("scope", "opponent_bench"), ("cardinality", "1:1")),
        required_operation_roles=(
            ("move_attachment", "source", "opponent_active"),
            ("move_attachment", "destination", "opponent_bench"),
        ),
    ),
    _case(
        "opponent_chooses_forced_switch",
        "role_and_ownership",
        "attack",
        "Switch out your opponent's Active Pokémon. Your opponent chooses the new Active Pokémon.",
        (("operation", "switch"), ("chooser", "opponent"),
         ("scope", "opponent_active"), ("scope", "opponent_bench")),
        forbidden_facts=(("chooser", "self"),),
    ),

    # Dataflow: later clauses must consume earlier selections/results.
    _case(
        "attachment_target_is_heal_target",
        "binding_dataflow",
        "attack",
        "Attach a Basic Energy card from your hand to 1 of your Benched Pokémon. "
        "If you do, heal all damage from that Pokémon.",
        (("operation", "attach_card"), ("node", "ConditionalNode"),
         ("operation", "heal"), ("scope", "self_bench")),
        operation_subsequence=("attach_card", "heal"),
        minimum_var_refs=1,
    ),
    _case(
        "chosen_target_receives_status",
        "binding_dataflow",
        "ability",
        "Choose 1 of your Pokémon. That Pokémon is now Poisoned.",
        (("node", "ChooseNode"), ("operation", "apply_status"),
         ("parameter", "status:poisoned"), ("cardinality", "1:1")),
        minimum_var_refs=1,
    ),
    _case(
        "searched_card_is_moved_then_revealed",
        "binding_dataflow",
        "Item",
        "Search your deck for a Pokémon, reveal it, and put it into your hand. "
        "Then, shuffle your deck.",
        (("operation", "look_at_cards"), ("operation", "reveal_cards"),
         ("operation", "move_cards"), ("operation", "shuffle_zone")),
        operation_subsequence=("look_at_cards", "reveal_cards", "move_cards", "shuffle_zone"),
        minimum_var_refs=1,
    ),
    _case(
        "chosen_collection_drives_iteration",
        "binding_dataflow",
        "Supporter",
        "Choose up to 2 of your Benched Pokémon. For each Pokémon you chose, "
        "attach a Basic Energy card from your discard pile to that Pokémon.",
        (("node", "ChooseNode"), ("node", "ForEachNode"),
         ("operation", "attach_card"), ("cardinality", "0:2"),
         ("scope", "self_discard"), ("scope", "self_bench")),
        minimum_var_refs=2,
    ),
    _case(
        "new_active_is_attachment_destination",
        "binding_dataflow",
        "Item",
        "Switch your Active Pokémon with 1 of your Benched Pokémon. If you do, "
        "move an Energy from the Pokémon you moved to your Bench to the new Active Pokémon.",
        (("operation", "switch"), ("node", "ConditionalNode"),
         ("operation", "move_attachment"), ("scope", "self_active"),
         ("scope", "self_bench")),
        operation_subsequence=("switch", "move_attachment"),
        minimum_var_refs=1,
    ),
    _case(
        "random_count_drives_damage",
        "binding_dataflow",
        "attack",
        "Flip 4 coins. This attack does 30 damage for each heads.",
        (("node", "SampleRandomNode"), ("sample_count", "coin_flips:4"),
         ("operation", "deal_primary_attack_damage")),
        minimum_var_refs=1,
    ),
    _case(
        "payment_success_gates_draw",
        "binding_dataflow",
        "ability",
        "Discard a card from your hand. If you do, draw 2 cards.",
        (("node", "CostGateNode"), ("operation", "move_cards"),
         ("operation", "draw_cards"), ("operation_amount", "draw_cards:2")),
        operation_subsequence=("move_cards", "draw_cards"),
    ),
    _case(
        "revealed_subset_is_moved",
        "binding_dataflow",
        "Item",
        "Look at the top 5 cards of your deck. Reveal up to 2 Pokémon you find "
        "there and put them into your hand. Shuffle the other cards into your deck.",
        (("operation", "look_at_cards"), ("operation", "reveal_cards"),
         ("operation", "move_cards"), ("operation", "shuffle_zone"),
         ("cardinality", "0:2")),
        operation_subsequence=("look_at_cards", "reveal_cards", "move_cards", "shuffle_zone"),
        minimum_var_refs=1,
    ),

    # Branch isolation, optionality, and random outcomes.
    _case(
        "heads_and_tails_are_distinct_branches",
        "branching_and_randomness",
        "attack",
        "Flip a coin. If heads, your opponent's Active Pokémon is now Burned. "
        "If tails, your opponent's Active Pokémon is now Confused.",
        (("node", "SampleRandomNode"), ("node", "ConditionalNode"),
         ("parameter", "status:burned"), ("parameter", "status:confused")),
        minimum_operation_counts=(("apply_status", 2),),
        minimum_var_refs=1,
        then_operations=("apply_status",),
        else_operations=("apply_status",),
    ),
    _case(
        "if_you_do_is_not_unconditional",
        "branching_and_randomness",
        "attack",
        "You may discard a card from your hand. If you do, draw 3 cards.",
        (("node", "OptionalNode"), ("node", "ConditionalNode"),
         ("operation", "move_cards"), ("operation", "draw_cards")),
        operation_subsequence=("move_cards", "draw_cards"),
    ),
    _case(
        "modal_choice_selects_one_effect",
        "branching_and_randomness",
        "Supporter",
        "Choose 1: Draw 3 cards; or heal 50 damage from your Active Pokémon.",
        (("node", "ChoiceNode"), ("chooser", "self"),
         ("operation", "draw_cards"), ("operation", "heal")),
        minimum_operation_counts=(("draw_cards", 1), ("heal", 1)),
    ),
    _case(
        "may_does_not_become_mandatory",
        "branching_and_randomness",
        "Item",
        "You may draw 2 cards.",
        (("node", "OptionalNode"), ("operation", "draw_cards"),
         ("operation_amount", "draw_cards:2")),
    ),
    _case(
        "failed_cost_has_explicit_no_effect_path",
        "branching_and_randomness",
        "attack",
        "Discard 2 cards from your hand. If you can't discard 2 cards in this "
        "way, this attack does nothing.",
        (("node", "CostGateNode"), ("node", "NoOpNode"),
         ("operation", "move_cards"), ("operation_amount", "move_cards:2")),
    ),
    _case(
        "nested_optional_clauses_stay_nested",
        "branching_and_randomness",
        "ability",
        "You may look at the top card of your deck. Then, you may discard that card.",
        (("operation", "look_at_cards"), ("operation", "move_cards"),
         ("node", "OptionalNode")),
        minimum_node_counts=(("OptionalNode", 2),),
        operation_subsequence=("look_at_cards", "move_cards"),
        minimum_var_refs=1,
    ),
    _case(
        "coin_branches_have_different_owners",
        "branching_and_randomness",
        "Item",
        "Flip a coin. If heads, put 2 damage counters on your opponent's Active "
        "Pokémon. If tails, put 2 damage counters on your Active Pokémon.",
        (("node", "SampleRandomNode"), ("node", "ConditionalNode"),
         ("operation", "place_damage_counters"), ("scope", "opponent_active"),
         ("scope", "self_active")),
        minimum_operation_counts=(("place_damage_counters", 2),),
        minimum_var_refs=1,
        then_operations=("place_damage_counters",),
        else_operations=("place_damage_counters",),
    ),
    _case(
        "status_predicate_gates_damage",
        "branching_and_randomness",
        "attack",
        "If your opponent's Active Pokémon is Burned, this attack does 40 more damage.",
        (("node", "ConditionalNode"), ("parameter", "status:burned"),
         ("operation", "deal_primary_attack_damage"),
         ("scope", "opponent_active")),
    ),

    # Trigger identity and temporal scope.
    _case(
        "damage_trigger_targets_attacker",
        "timing_and_lifetimes",
        "ability",
        "If this Pokémon is damaged by an attack, put 3 damage counters on the "
        "Attacking Pokémon.",
        (("trigger", "on_damage"), ("operation", "place_damage_counters"),
         ("operation_amount", "place_damage_counters:3"), ("scope", "opponent")),
        minimum_var_refs=1,
    ),
    _case(
        "knockout_trigger_not_damage_trigger",
        "timing_and_lifetimes",
        "Pokémon Tool",
        "If the Pokémon this card is attached to is Knocked Out by damage from "
        "an attack, draw 2 cards.",
        (("trigger", "on_knockout"), ("operation", "draw_cards"),
         ("operation_amount", "draw_cards:2")),
        forbidden_facts=(("trigger", "on_damage"),),
    ),
    _case(
        "attach_trigger_preserves_source_zone",
        "timing_and_lifetimes",
        "Special Energy",
        "When you attach this card from your hand to a Pokémon, draw 4 cards.",
        (("trigger", "on_attach"), ("operation", "draw_cards"),
         ("operation_amount", "draw_cards:4"), ("scope", "self_hand")),
    ),
    _case(
        "on_play_trigger_not_static",
        "timing_and_lifetimes",
        "ability",
        "When you play this Pokémon from your hand onto your Bench during your "
        "turn, draw 2 cards.",
        (("trigger", "on_play"), ("operation", "draw_cards"),
         ("scope", "self_hand"), ("scope", "self_bench")),
        forbidden_facts=(("trigger", "static"),),
    ),
    _case(
        "delayed_knockout_has_end_window",
        "timing_and_lifetimes",
        "attack",
        "At the end of your opponent's next turn, the Defending Pokémon is Knocked Out.",
        (("node", "InstallTriggerNode"), ("operation", "knock_out"),
         ("temporal", "opponent_next_turn"), ("scope", "opponent_active")),
    ),
    _case(
        "opponent_next_turn_prevention",
        "timing_and_lifetimes",
        "attack",
        "During your opponent's next turn, prevent all damage from attacks done "
        "to this Pokémon.",
        (("node", "InstallRuleNode"), ("rule", "prevent_event"),
         ("temporal", "opponent_next_turn"), ("scope", "self")),
        forbidden_facts=(("temporal", "your_next_turn"),),
    ),
    _case(
        "current_turn_damage_modifier",
        "timing_and_lifetimes",
        "Item",
        "During this turn, attacks used by your Pokémon do 30 more damage.",
        (("node", "InstallRuleNode"), ("rule", "modify_property"),
         ("temporal", "current_turn")),
    ),
    _case(
        "while_attached_static_rule",
        "timing_and_lifetimes",
        "Pokémon Tool",
        "As long as this card is attached to a Pokémon, that Pokémon's Retreat "
        "Cost is 1 less.",
        (("trigger", "static"), ("node", "InstallRuleNode"),
         ("rule", "modify_property"), ("temporal", "while_source_in_play")),
    ),

    # Ordering, multiplicity, and simultaneous-player semantics.
    _case(
        "discard_precedes_draw",
        "ordering_and_multiplicity",
        "Supporter",
        "Discard your hand. Then, draw 5 cards.",
        (("operation", "move_cards"), ("operation", "draw_cards"),
         ("scope", "self_hand"), ("operation_amount", "draw_cards:5")),
        operation_subsequence=("move_cards", "draw_cards"),
    ),
    _case(
        "heal_precedes_conditional_discard",
        "ordering_and_multiplicity",
        "Item",
        "Heal 50 damage from 1 of your Pokémon. If you healed any damage in this "
        "way, discard an Energy from that Pokémon.",
        (("operation", "heal"), ("node", "ConditionalNode"),
         ("operation", "move_cards"), ("cardinality", "1:1")),
        operation_subsequence=("heal", "move_cards"),
        minimum_var_refs=1,
    ),
    _case(
        "full_search_pipeline_and_end_turn",
        "ordering_and_multiplicity",
        "Item",
        "Search your deck for an Item card, reveal it, and put it into your hand. "
        "Then, shuffle your deck. Your turn ends.",
        (("operation", "look_at_cards"), ("operation", "reveal_cards"),
         ("operation", "move_cards"), ("operation", "shuffle_zone"),
         ("operation", "end_turn")),
        operation_subsequence=(
            "look_at_cards", "reveal_cards", "move_cards", "shuffle_zone", "end_turn"
        ),
    ),
    _case(
        "two_switches_remain_ordered",
        "ordering_and_multiplicity",
        "Item",
        "Switch in 1 of your opponent's Benched Pokémon to the Active Spot. If "
        "you do, switch your Active Pokémon with 1 of your Benched Pokémon.",
        (("operation", "switch"), ("node", "ConditionalNode"),
         ("scope", "opponent_active"), ("scope", "self_active")),
        minimum_operation_counts=(("switch", 2),),
        operation_subsequence=("switch", "switch"),
    ),
    _case(
        "both_players_draw_separate_operations",
        "ordering_and_multiplicity",
        "attack",
        "Each player draws 3 cards.",
        (("node", "SimultaneousNode"), ("operation", "draw_cards"),
         ("operation_amount", "draw_cards:3"), ("scope", "self_hand"),
         ("scope", "opponent_hand")),
        minimum_operation_counts=(("draw_cards", 2),),
    ),
    _case(
        "two_statuses_are_not_collapsed",
        "ordering_and_multiplicity",
        "Item",
        "Your opponent's Active Pokémon is now Burned and Confused.",
        (("node", "SimultaneousNode"), ("operation", "apply_status"),
         ("parameter", "status:burned"), ("parameter", "status:confused"),
         ("scope", "opponent_active")),
        minimum_operation_counts=(("apply_status", 2),),
    ),
    _case(
        "self_damage_precedes_random_knockout",
        "ordering_and_multiplicity",
        "attack",
        "This Pokémon does 30 damage to itself. Then, flip a coin. If heads, "
        "Knock Out your opponent's Active Pokémon.",
        (("operation", "deal_effect_damage"), ("node", "SampleRandomNode"),
         ("node", "ConditionalNode"), ("operation", "knock_out"),
         ("scope", "self"), ("scope", "opponent_active")),
        operation_subsequence=("deal_effect_damage", "knock_out"),
        minimum_var_refs=1,
    ),
    _case(
        "mutual_shuffle_and_draw_has_four_operations",
        "ordering_and_multiplicity",
        "Supporter",
        "Each player shuffles their hand into their deck. Then, each player draws 4 cards.",
        (("operation", "move_cards"), ("operation", "draw_cards"),
         ("scope", "self_hand"), ("scope", "opponent_hand"),
         ("scope", "self_deck"), ("scope", "opponent_deck")),
        minimum_operation_counts=(("move_cards", 2), ("draw_cards", 2)),
    ),
)


ADVERSARIAL_PAIRS: tuple[MetamorphicProbe, ...] = (
    MetamorphicProbe(
        "pair_opponent_active_to_self_active",
        "Your opponent's Active Pokémon is now Burned.",
        "Your Active Pokémon is now Burned.",
        "side",
        ("scope", "opponent_active"),
        ("scope", "self_active"),
    ),
    MetamorphicProbe(
        "pair_opponent_bench_to_self_bench",
        "Put 2 damage counters on your opponent's Benched Pokémon.",
        "Put 2 damage counters on your Benched Pokémon.",
        "side",
        ("scope", "opponent_bench"),
        ("scope", "self_bench"),
    ),
    MetamorphicProbe(
        "pair_opponent_hand_to_self_hand",
        "Discard 2 cards from your opponent's hand.",
        "Discard 2 cards from your hand.",
        "side",
        ("scope", "opponent_hand"),
        ("scope", "self_hand"),
    ),
    MetamorphicProbe(
        "pair_optional_to_mandatory_draw",
        "You may draw 3 cards.",
        "Draw 3 cards.",
        "optionality",
        ("node", "OptionalNode"),
        None,
    ),
    MetamorphicProbe(
        "pair_optional_to_mandatory_attach",
        "You may attach a Basic Energy card from your hand to your Active Pokémon.",
        "Attach a Basic Energy card from your hand to your Active Pokémon.",
        "optionality",
        ("node", "OptionalNode"),
        None,
    ),
    MetamorphicProbe(
        "pair_up_to_to_exact_three",
        "Choose up to 3 of your Benched Pokémon.",
        "Choose 3 of your Benched Pokémon.",
        "cardinality",
        ("cardinality", "0:3"),
        ("cardinality", "3:3"),
    ),
    MetamorphicProbe(
        "pair_draw_two_to_draw_four",
        "Draw 2 cards.",
        "Draw 4 cards.",
        "number",
        ("operation_amount", "draw_cards:2"),
        ("operation_amount", "draw_cards:4"),
    ),
    MetamorphicProbe(
        "pair_heads_to_tails_branch",
        "Flip a coin. If heads, your opponent's Active Pokémon is now Paralyzed.",
        "Flip a coin. If tails, your opponent's Active Pokémon is now Paralyzed.",
        "coin_face",
        ("literal", "heads"),
        ("literal", "tails"),
    ),
    MetamorphicProbe(
        "pair_your_to_opponent_next_turn",
        "During your next turn, this Pokémon can't attack.",
        "During your opponent's next turn, this Pokémon can't attack.",
        "temporal",
        ("temporal", "your_next_turn"),
        ("temporal", "opponent_next_turn"),
    ),
    MetamorphicProbe(
        "pair_damage_thirty_to_seventy",
        "This attack does 30 damage.",
        "This attack does 70 damage.",
        "number",
        ("operation_amount", "deal_primary_attack_damage:30"),
        ("operation_amount", "deal_primary_attack_damage:70"),
    ),
    MetamorphicProbe(
        "pair_more_to_less_damage",
        "This attack does 30 more damage.",
        "This attack does 30 less damage.",
        "modifier_direction",
        ("literal", "more"),
        ("literal", "less"),
    ),
    MetamorphicProbe(
        "pair_self_to_opponent_deck_mill",
        "Discard the top card of your deck.",
        "Discard the top card of your opponent's deck.",
        "side",
        ("scope", "self_deck"),
        ("scope", "opponent_deck"),
    ),
)


def compile_adversarial_case(
    case: AdversarialCase,
    index: int,
    *,
    alternate_metadata: bool = False,
) -> CompilationResult:
    namespace = 20_000 if alternate_metadata else 10_000
    return compile_effect(
        RawEffectRecord(
            row_number=-(namespace + index + 1),
            card_id=-(namespace + index + 1),
            card_name=(
                f"Alternate Metadata {index + 1}"
                if alternate_metadata
                else f"Adversarial Contract {index + 1}"
            ),
            source_kind=case.source_kind,
            component_name=(
                "Alternate Component"
                if alternate_metadata
                else f"Adversarial {case.risk_class}"
            ),
            component_index=0,
            raw_text=case.text,
        )
    )


def _scope_satisfied(required: str, actual: Sequence[str]) -> bool:
    values = set(actual)
    if required in values:
        return True
    if required in {"self", "opponent"}:
        return any(
            value == required or value.startswith(f"{required}_")
            for value in values
        )
    return False


def _operation_kinds(node: Any) -> set[str]:
    if node is None:
        return set()
    return {
        child.operation.kind.value
        for child in walk_nodes(node)
        if isinstance(child, PerformNode)
    }


def _var_ref_names(value: Any) -> set[str]:
    if isinstance(value, VarRef):
        return {value.binding}
    if isinstance(value, Binding):
        return set()
    if is_dataclass(value):
        return {
            name
            for field_info in fields(value)
            for name in _var_ref_names(getattr(value, field_info.name))
        }
    if isinstance(value, (tuple, list)):
        return {name for item in value for name in _var_ref_names(item)}
    if isinstance(value, dict):
        return {name for item in value.values() for name in _var_ref_names(item)}
    return set()


def _binding_producers(effect: SemanticEffect) -> dict[str, set[str]]:
    producers: dict[str, set[str]] = {
        "activation_trigger": {
            binding.name for binding in effect.activation.trigger_bindings
        }
    }

    def add(selector: str, binding: Binding | None) -> None:
        if binding is not None:
            producers.setdefault(selector, set()).add(binding.name)

    for node in walk_nodes(effect.body):
        if isinstance(node, PerformNode):
            add(f"operation:{node.operation.kind.value}", node.bind)
        elif isinstance(node, ChooseNode):
            add("choose", node.bind)
        elif isinstance(node, SampleRandomNode):
            add("sample_random", node.bind)
        elif isinstance(node, ForEachNode):
            add("for_each", node.bind)
        elif isinstance(node, OptionalNode):
            add("optional", node.bind)
        elif isinstance(node, InstallTriggerNode):
            for binding in node.trigger_bindings:
                add("installed_trigger", binding)
    return producers


def _consumer_binding_refs(
    effect: SemanticEffect,
    consumer: str,
    role: str,
) -> set[str]:
    refs: set[str] = set()
    for node in walk_nodes(effect.body):
        if isinstance(node, PerformNode) and node.operation.kind.value == consumer:
            if role not in {
                "target",
                "amount",
                "source",
                "destination",
                "parameters",
            }:
                continue
            refs.update(_var_ref_names(getattr(node.operation, role)))
        elif consumer == "conditional" and isinstance(node, ConditionalNode):
            if role == "predicate":
                refs.update(_var_ref_names(node.predicate))
        elif consumer == "for_each" and isinstance(node, ForEachNode):
            if role == "collection":
                refs.update(_var_ref_names(node.collection))
    return refs


def audit_adversarial_case(
    result: CompilationResult,
    case: AdversarialCase,
) -> tuple[str, ...]:
    errors: list[str] = []
    if result.status != CompilationStatus.EXACT:
        return (f"status is {result.status.value}, expected exact",)
    if result.schema_issues:
        errors.extend(f"schema issue: {issue}" for issue in result.schema_issues)

    facts = collect_ast_facts(result.effect)
    fact_keys = {fact.key for fact in facts}
    for required in case.required_facts:
        if required not in fact_keys:
            errors.append(f"missing fact {required}")
    for forbidden in case.forbidden_facts:
        if forbidden in fact_keys:
            errors.append(f"forbidden fact present {forbidden}")

    views = operation_views(result.effect)
    kinds = tuple(view.kind for view in views)
    cursor = 0
    for required_kind in case.operation_subsequence:
        position = next(
            (
                index
                for index in range(cursor, len(kinds))
                if kinds[index] == required_kind
            ),
            None,
        )
        if position is None:
            errors.append(
                f"operation sequence {kinds} lacks {case.operation_subsequence}"
            )
            break
        cursor = position + 1

    counts = Counter(kinds)
    for kind, minimum in case.minimum_operation_counts:
        if counts[kind] < minimum:
            errors.append(f"expected at least {minimum} {kind}, found {counts[kind]}")

    node_counts = Counter(
        fact.value for fact in facts if fact.category == "node"
    )
    for node_name, minimum in case.minimum_node_counts:
        if node_counts[node_name] < minimum:
            errors.append(
                f"expected at least {minimum} {node_name}, found {node_counts[node_name]}"
            )

    for kind, role, scope in case.required_operation_roles:
        candidates = [view for view in views if view.kind == kind]
        role_values = {
            "target": "target_scopes",
            "source": "source_scopes",
            "destination": "destination_scopes",
            "any": "scopes",
        }
        attribute = role_values[role]
        if not any(
            _scope_satisfied(scope, getattr(view, attribute))
            for view in candidates
        ):
            errors.append(f"{kind} lacks {role} scope {scope}")

    var_refs = sum(fact.category == "var_ref" for fact in facts)
    if var_refs < case.minimum_var_refs:
        errors.append(
            f"expected at least {case.minimum_var_refs} VarRefs, found {var_refs}"
        )

    producers = _binding_producers(result.effect)
    for producer, consumer, role in case.required_binding_flows:
        produced_names = {
            name
            for selector in producer.split("|")
            for name in producers.get(selector, set())
        }
        consumed_names = _consumer_binding_refs(
            result.effect,
            consumer,
            role,
        )
        if not produced_names.intersection(consumed_names):
            errors.append(
                f"{producer} binding does not feed {consumer}.{role}; "
                f"produced={sorted(produced_names)}, "
                f"consumed={sorted(consumed_names)}"
            )

    for operation_kind, first_role, second_role in case.required_distinct_binding_roles:
        matches = []
        for node in walk_nodes(result.effect.body):
            if (
                isinstance(node, PerformNode)
                and node.operation.kind.value == operation_kind
            ):
                first_refs = _var_ref_names(
                    getattr(node.operation, first_role)
                )
                second_refs = _var_ref_names(
                    getattr(node.operation, second_role)
                )
                if first_refs and second_refs and first_refs.isdisjoint(second_refs):
                    matches.append(node)
        if not matches:
            errors.append(
                f"{operation_kind} does not use distinct bindings for "
                f"{first_role} and {second_role}"
            )

    if case.then_operations or case.else_operations:
        conditional_nodes = [
            node
            for node in walk_nodes(result.effect.body)
            if isinstance(node, ConditionalNode)
        ]
        matching_branch = any(
            set(case.then_operations).issubset(_operation_kinds(node.then_effect))
            and set(case.else_operations).issubset(_operation_kinds(node.else_effect))
            for node in conditional_nodes
        )
        if not matching_branch and case.else_operations:
            matching_then_nodes = sum(
                set(case.then_operations).issubset(
                    _operation_kinds(node.then_effect)
                )
                for node in conditional_nodes
            )
            matching_else_nodes = sum(
                set(case.else_operations).issubset(
                    _operation_kinds(node.then_effect)
                )
                for node in conditional_nodes
            )
            matching_branch = (
                len(conditional_nodes) >= 2
                and matching_then_nodes >= 1
                and matching_else_nodes >= 1
            )
        if not matching_branch:
            errors.append(
                "no conditional keeps required then/else operations in separate branches"
            )

    errors.extend(
        f"{finding.code}: {finding.message}"
        for finding in lint_effect(result.effect)
        if finding.severity == ERROR
    )
    return tuple(dict.fromkeys(errors))


def adversarial_coverage() -> dict[str, Any]:
    return {
        "cases": len(ADVERSARIAL_CASES),
        "pairs": len(ADVERSARIAL_PAIRS),
        "risk_classes": dict(
            sorted(Counter(case.risk_class for case in ADVERSARIAL_CASES).items())
        ),
        "source_kinds": sorted({case.source_kind for case in ADVERSARIAL_CASES}),
    }


__all__ = [
    "ADVERSARIAL_CASES",
    "ADVERSARIAL_PAIRS",
    "AdversarialCase",
    "adversarial_coverage",
    "audit_adversarial_case",
    "compile_adversarial_case",
]
