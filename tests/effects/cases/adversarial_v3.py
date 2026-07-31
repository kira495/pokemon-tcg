"""Third adversarial batch: relational contracts for wrong-but-exact ASTs.

These cases emphasize identity, dataflow, event payloads, and composed
semantics.  A parser does not pass merely because it emits the right node
types: bindings produced by one operation must feed the correct later role.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from pokemon_tcg_ai.effects.schema import CompilationResult, CompilationStatus

from tests.effects.cases.adversarial import AdversarialCase, audit_adversarial_case
from tests.effects.support.audit import ERROR, audit_source_fingerprint, lint_effect


def _v3(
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


ADVERSARIAL_V3_CASES: tuple[AdversarialCase, ...] = (
    # The exact entity/set produced earlier must feed the correct later role.
    _v3(
        "searched_bench_pokemon_receives_moved_energy",
        "binding_identity_and_sets",
        "attack",
        "Search your deck for a Basic Pokémon, put it onto your Bench, and "
        "shuffle your deck. If you put a Pokémon onto your Bench in this way, "
        "move an Energy from this Pokémon to that Pokémon.",
        (
            ("operation", "look_at_cards"),
            ("operation", "move_cards"),
            ("operation", "shuffle_zone"),
            ("node", "ConditionalNode"),
            ("operation", "move_attachment"),
            ("scope", "self_bench"),
        ),
        operation_subsequence=(
            "look_at_cards",
            "move_cards",
            "shuffle_zone",
            "move_attachment",
        ),
        required_binding_flows=(
            ("operation:move_cards", "move_attachment", "destination"),
        ),
    ),
    _v3(
        "returned_cards_bound_replacement_search_limit",
        "binding_identity_and_sets",
        "Supporter",
        "Reveal up to 2 Pokémon from your hand and put them into your deck. If "
        "you put any cards into your deck in this way, search your deck for up "
        "to that many Pokémon, reveal them, and put them into your hand. Then, "
        "shuffle your deck.",
        (
            ("operation", "reveal_cards"),
            ("operation", "move_cards"),
            ("node", "ConditionalNode"),
            ("operation", "look_at_cards"),
            ("operation", "shuffle_zone"),
            ("cardinality", "0:2"),
        ),
        minimum_operation_counts=(("move_cards", 2), ("reveal_cards", 2)),
        required_binding_flows=(
            ("operation:reveal_cards", "conditional", "predicate"),
            ("operation:reveal_cards", "look_at_cards", "amount"),
        ),
    ),
    _v3(
        "looked_subset_and_remainder_are_bound",
        "binding_identity_and_sets",
        "Item",
        "Look at the top 5 cards of your deck. Reveal up to 2 Item cards you "
        "find there and put them into your hand. Put the other cards on the "
        "bottom of your deck in any order.",
        (
            ("operation", "look_at_cards"),
            ("operation", "reveal_cards"),
            ("operation", "move_cards"),
            ("scope", "self_hand"),
            ("scope", "self_deck"),
            ("cardinality", "0:2"),
        ),
        minimum_operation_counts=(("move_cards", 2),),
        required_binding_flows=(
            ("operation:look_at_cards", "reveal_cards", "source"),
            ("operation:reveal_cards", "move_cards", "target"),
            ("operation:look_at_cards", "move_cards", "target"),
        ),
    ),
    _v3(
        "discarded_collection_drives_draw_count",
        "binding_identity_and_sets",
        "Supporter",
        "Discard any number of cards from your hand. Then, draw that many cards.",
        (
            ("operation", "move_cards"),
            ("operation", "draw_cards"),
            ("expression", "cardinality"),
            ("scope", "self_hand"),
            ("scope", "self_discard"),
        ),
        operation_subsequence=("move_cards", "draw_cards"),
        required_binding_flows=(
            ("operation:move_cards", "draw_cards", "amount"),
        ),
    ),
    _v3(
        "heads_count_reused_by_damage_and_draw",
        "binding_identity_and_sets",
        "attack",
        "Flip 3 coins. This attack does 20 damage for each heads. Then, draw a "
        "card for each heads.",
        (
            ("node", "SampleRandomNode"),
            ("sample_count", "coin_flips:3"),
            ("operation", "deal_primary_attack_damage"),
            ("operation", "draw_cards"),
            ("expression", "multiply"),
        ),
        operation_subsequence=("deal_primary_attack_damage", "draw_cards"),
        required_binding_flows=(
            ("sample_random", "deal_primary_attack_damage", "amount"),
            ("sample_random", "draw_cards", "amount"),
        ),
    ),
    _v3(
        "switched_in_pokemon_receives_status",
        "binding_identity_and_sets",
        "attack",
        "Switch in 1 of your opponent's Benched Pokémon to the Active Spot. The "
        "new Active Pokémon is now Poisoned.",
        (
            ("operation", "switch"),
            ("operation", "apply_status"),
            ("parameter", "status:poisoned"),
            ("scope", "opponent_bench"),
            ("scope", "opponent_active"),
        ),
        operation_subsequence=("switch", "apply_status"),
        required_binding_flows=(
            ("operation:switch", "apply_status", "target"),
        ),
    ),
    _v3(
        "damage_counter_source_and_destination_are_distinct",
        "binding_identity_and_sets",
        "ability",
        "Choose 1 of your Pokémon. Then, choose another of your Pokémon. Move "
        "up to 3 damage counters from the first Pokémon to the second Pokémon.",
        (
            ("node", "ChooseNode"),
            ("operation", "move_damage_counters"),
            ("cardinality", "0:3"),
            ("scope", "self"),
        ),
        minimum_node_counts=(("ChooseNode", 2),),
        required_binding_flows=(
            ("choose", "move_damage_counters", "source"),
            ("choose", "move_damage_counters", "destination"),
        ),
        required_distinct_binding_roles=(
            ("move_damage_counters", "source", "destination"),
        ),
    ),
    _v3(
        "two_stage_evolution_reuses_same_pokemon",
        "binding_identity_and_sets",
        "Stadium",
        "Once during each player's turn, that player may choose 1 of their "
        "Basic Pokémon, search their deck for a Stage 1 Pokémon that evolves "
        "from it, and evolve it. If that Pokémon evolved in this way, that "
        "player may search their deck for a Stage 2 Pokémon that evolves from "
        "it and evolve it again. Then, that player shuffles their deck.",
        (
            ("node", "ChooseNode"),
            ("operation", "look_at_cards"),
            ("operation", "evolve"),
            ("node", "ConditionalNode"),
            ("operation", "shuffle_zone"),
        ),
        minimum_operation_counts=(("look_at_cards", 2), ("evolve", 2)),
        required_binding_flows=(
            ("choose", "evolve", "target"),
            ("operation:evolve", "conditional", "predicate"),
            ("operation:evolve", "evolve", "target"),
        ),
    ),

    # Event actor, subject, object, and source must survive into consequences.
    _v3(
        "damaged_bench_pokemon_is_heal_target",
        "event_payload_and_actor",
        "ability",
        "Whenever 1 of your Benched Pokémon is damaged by an attack, heal 30 "
        "damage from that Pokémon.",
        (
            ("trigger", "on_damage"),
            ("operation", "heal"),
            ("operation_amount", "heal:30"),
            ("scope", "self_bench"),
        ),
        required_binding_flows=(
            ("activation_trigger|installed_trigger", "heal", "target"),
        ),
    ),
    _v3(
        "attacking_pokemon_is_retaliation_target",
        "event_payload_and_actor",
        "ability",
        "When this Pokémon takes damage from an opponent's attack, put 2 damage "
        "counters on the Pokémon that attacked.",
        (
            ("trigger", "on_damage"),
            ("operation", "place_damage_counters"),
            ("operation_amount", "place_damage_counters:2"),
            ("scope", "opponent"),
        ),
        required_binding_flows=(
            (
                "activation_trigger|installed_trigger",
                "place_damage_counters",
                "target",
            ),
        ),
    ),
    _v3(
        "opponent_attachment_event_pokemon_is_counter_target",
        "event_payload_and_actor",
        "Pokémon Tool",
        "Whenever your opponent attaches an Energy card from their hand to "
        "their Active Pokémon, put 2 damage counters on that Pokémon.",
        (
            ("node", "InstallTriggerNode"),
            ("operation", "place_damage_counters"),
            ("operation_amount", "place_damage_counters:2"),
            ("scope", "opponent_active"),
            ("scope", "opponent_hand"),
        ),
        required_binding_flows=(
            (
                "activation_trigger|installed_trigger",
                "place_damage_counters",
                "target",
            ),
        ),
    ),
    _v3(
        "moved_active_pokemon_is_later_healed",
        "event_payload_and_actor",
        "ability",
        "When your Active Pokémon moves to your Bench, heal all damage from "
        "that Pokémon.",
        (
            ("trigger", "event"),
            ("operation", "heal"),
            ("expression", "all_damage"),
            ("scope", "self_active"),
            ("scope", "self_bench"),
        ),
        required_binding_flows=(
            ("activation_trigger|installed_trigger", "heal", "target"),
        ),
    ),
    _v3(
        "knocked_out_pokemon_supplies_returned_attachments",
        "event_payload_and_actor",
        "ability",
        "When 1 of your Benched Pokémon is Knocked Out by damage from an attack, "
        "put all cards that were attached to that Pokémon into your hand.",
        (
            ("trigger", "on_knockout"),
            ("operation", "move_cards"),
            ("scope", "self_bench"),
            ("scope", "self_hand"),
        ),
        required_binding_flows=(
            ("activation_trigger|installed_trigger", "move_cards", "source"),
        ),
    ),
    _v3(
        "opponent_played_item_is_discard_target",
        "event_payload_and_actor",
        "Pokémon Tool",
        "Whenever your opponent plays an Item card from their hand, discard "
        "that card instead of resolving its effects.",
        (
            ("node", "InstallTriggerNode"),
            ("operation", "move_cards"),
            ("scope", "opponent_hand"),
            ("scope", "opponent_discard"),
        ),
        required_binding_flows=(
            ("activation_trigger|installed_trigger", "move_cards", "target"),
        ),
    ),
    _v3(
        "evolved_pokemon_is_heal_target",
        "event_payload_and_actor",
        "Stadium",
        "Whenever 1 of a player's Pokémon evolves, heal 50 damage from that Pokémon.",
        (
            ("node", "InstallTriggerNode"),
            ("operation", "heal"),
            ("operation_amount", "heal:50"),
        ),
        required_binding_flows=(
            ("activation_trigger|installed_trigger", "heal", "target"),
        ),
    ),
    _v3(
        "attacker_attachment_is_discard_source",
        "event_payload_and_actor",
        "Pokémon Tool",
        "If the Pokémon this card is attached to is damaged by an attack, "
        "discard an Energy attached to the Attacking Pokémon.",
        (
            ("trigger", "on_damage"),
            ("operation", "move_cards"),
            ("scope", "opponent"),
            ("scope", "opponent_discard"),
        ),
        required_binding_flows=(
            ("activation_trigger|installed_trigger", "move_cards", "source"),
        ),
    ),

    # Nested options, costs, branches, and random experiments must not flatten.
    _v3(
        "choice_keeps_cost_gate_inside_first_branch",
        "nested_branch_random_and_failure",
        "Supporter",
        "Choose 1: Discard 2 cards from your hand. If you do, draw 4 cards; or "
        "heal 60 damage from your Active Pokémon.",
        (
            ("node", "ChoiceNode"),
            ("node", "CostGateNode"),
            ("operation", "move_cards"),
            ("operation", "draw_cards"),
            ("operation", "heal"),
        ),
        operation_subsequence=("move_cards", "draw_cards", "heal"),
    ),
    _v3(
        "two_coin_three_outcome_partition",
        "nested_branch_random_and_failure",
        "Item",
        "Flip 2 coins. If both are heads, draw 4 cards. If exactly 1 is heads, "
        "draw 2 cards. If neither is heads, draw a card.",
        (
            ("node", "SampleRandomNode"),
            ("sample_count", "coin_flips:2"),
            ("node", "ConditionalNode"),
            ("operation", "draw_cards"),
        ),
        minimum_operation_counts=(("draw_cards", 3),),
        minimum_node_counts=(("ConditionalNode", 2),),
        required_binding_flows=(
            ("sample_random", "conditional", "predicate"),
        ),
    ),
    _v3(
        "flip_until_tails_count_scales_damage",
        "nested_branch_random_and_failure",
        "attack",
        "Flip a coin until you get tails. This attack does 30 damage for each "
        "heads you flipped.",
        (
            ("node", "SampleRandomNode"),
            ("operation", "deal_primary_attack_damage"),
            ("expression", "multiply"),
        ),
        required_binding_flows=(
            ("sample_random", "deal_primary_attack_damage", "amount"),
        ),
    ),
    _v3(
        "optional_payment_gates_modal_choice",
        "nested_branch_random_and_failure",
        "ability",
        "You may discard an Energy card from your hand. If you do, choose 1: "
        "Draw 3 cards; or heal 60 damage from your Active Pokémon.",
        (
            ("node", "OptionalNode"),
            ("node", "ConditionalNode"),
            ("node", "ChoiceNode"),
            ("operation", "move_cards"),
            ("operation", "draw_cards"),
            ("operation", "heal"),
        ),
        operation_subsequence=("move_cards", "draw_cards", "heal"),
    ),
    _v3(
        "two_named_energy_payment_is_atomic",
        "nested_branch_random_and_failure",
        "attack",
        "Discard a Fire Energy and a Water Energy from this Pokémon. If you "
        "can't discard both cards, this attack does nothing.",
        (
            ("node", "CostGateNode"),
            ("node", "NoOpNode"),
            ("operation", "move_cards"),
            ("scope", "self_attachments"),
        ),
        minimum_operation_counts=(("move_cards", 2),),
    ),
    _v3(
        "second_optional_action_controls_followup",
        "nested_branch_random_and_failure",
        "ability",
        "You may discard a card from your hand. Then, you may discard an Energy "
        "from your Active Pokémon. If you discarded an Energy in this way, draw "
        "3 cards.",
        (
            ("node", "OptionalNode"),
            ("node", "ConditionalNode"),
            ("operation", "move_cards"),
            ("operation", "draw_cards"),
            ("operation_amount", "draw_cards:3"),
        ),
        minimum_node_counts=(("OptionalNode", 2),),
        minimum_operation_counts=(("move_cards", 2),),
        operation_subsequence=("move_cards", "move_cards", "draw_cards"),
        required_binding_flows=(
            ("operation:move_cards", "conditional", "predicate"),
        ),
    ),
    _v3(
        "opponent_prediction_and_coin_result_both_control_branch",
        "nested_branch_random_and_failure",
        "Supporter",
        "Your opponent chooses heads or tails. Then, flip a coin. If the result "
        "matches their choice, you draw 4 cards. Otherwise, your opponent draws "
        "4 cards.",
        (
            ("node", "ChoiceNode"),
            ("chooser", "opponent"),
            ("node", "SampleRandomNode"),
            ("node", "ConditionalNode"),
            ("operation", "draw_cards"),
            ("scope", "self_hand"),
            ("scope", "opponent_hand"),
        ),
        minimum_operation_counts=(("draw_cards", 2),),
        required_binding_flows=(
            ("sample_random", "conditional", "predicate"),
        ),
    ),
    _v3(
        "randomly_chosen_pokemon_reused_by_two_effects",
        "nested_branch_random_and_failure",
        "attack",
        "Choose 1 of your opponent's Benched Pokémon at random. Put 3 damage "
        "counters on it. Then, switch it with your opponent's Active Pokémon.",
        (
            ("node", "ChooseNode"),
            ("chooser", "random"),
            ("operation", "place_damage_counters"),
            ("operation", "switch"),
            ("scope", "opponent_bench"),
            ("scope", "opponent_active"),
        ),
        required_binding_flows=(
            ("choose", "place_damage_counters", "target"),
            ("choose", "switch", "target"),
        ),
    ),

    # Lifetimes and replacement timing must remain attached to the right event.
    _v3(
        "next_damage_event_only_shield",
        "timing_replacement_and_lifetime",
        "attack",
        "During your opponent's next turn, the next time this Pokémon would be "
        "damaged by an attack, prevent that damage.",
        (
            ("node", "InstallRuleNode"),
            ("rule", "prevent_event"),
            ("temporal", "opponent_next_turn"),
            ("scope", "self"),
        ),
    ),
    _v3(
        "delayed_heal_captures_chosen_target",
        "timing_replacement_and_lifetime",
        "Item",
        "Choose 1 of your Pokémon. At the end of your next turn, heal all damage "
        "from that Pokémon.",
        (
            ("node", "ChooseNode"),
            ("node", "InstallTriggerNode"),
            ("operation", "heal"),
            ("expression", "all_damage"),
            ("temporal", "your_next_turn"),
        ),
        required_binding_flows=(
            ("choose", "heal", "target"),
        ),
    ),
    _v3(
        "retreat_lock_tracks_original_defending_pokemon",
        "timing_replacement_and_lifetime",
        "attack",
        "During your opponent's next turn, the Defending Pokémon can't retreat, "
        "even if it moves to the Bench.",
        (
            ("node", "InstallRuleNode"),
            ("rule", "restrict_action"),
            ("temporal", "opponent_next_turn"),
            ("scope", "opponent_active"),
        ),
    ),
    _v3(
        "source_knockout_reduces_prize_taken",
        "timing_replacement_and_lifetime",
        "ability",
        "If this Pokémon is Knocked Out by damage from an attack, your opponent "
        "takes 1 fewer Prize card for that Knock Out.",
        (
            ("trigger", "on_knockout"),
            ("node", "InstallRuleNode"),
            ("rule", "modify_property"),
            ("scope", "opponent_prize"),
        ),
    ),
    _v3(
        "leaving_tool_discards_former_hosts_energy",
        "timing_replacement_and_lifetime",
        "Pokémon Tool",
        "When this card leaves play, discard all Energy from the Pokémon this "
        "card was attached to.",
        (
            ("node", "InstallTriggerNode"),
            ("operation", "move_cards"),
            ("scope", "self_attachments"),
            ("scope", "self_discard"),
        ),
        required_binding_flows=(
            ("activation_trigger|installed_trigger", "move_cards", "source"),
        ),
    ),
    _v3(
        "attached_energy_installs_end_turn_self_discard",
        "timing_replacement_and_lifetime",
        "Special Energy",
        "When you attach this card from your hand to 1 of your Pokémon, at the "
        "end of that turn, discard this card.",
        (
            ("trigger", "on_attach"),
            ("node", "InstallTriggerNode"),
            ("operation", "move_cards"),
            ("scope", "self_hand"),
            ("scope", "self_discard"),
        ),
    ),
    _v3(
        "current_turn_bonus_does_not_leak",
        "timing_replacement_and_lifetime",
        "Item",
        "Until the end of this turn, attacks used by your Pokémon do 20 more damage.",
        (
            ("node", "InstallRuleNode"),
            ("rule", "modify_property"),
            ("temporal", "current_turn"),
            ("int", "20"),
        ),
        forbidden_facts=(("temporal", "your_next_turn"),),
    ),
    _v3(
        "conditional_static_bonus_has_termination",
        "timing_replacement_and_lifetime",
        "ability",
        "As long as your Active Pokémon has a Fire Energy attached, its attacks "
        "do 30 more damage.",
        (
            ("trigger", "static"),
            ("node", "InstallRuleNode"),
            ("rule", "modify_property"),
            ("temporal", "while_condition_holds"),
            ("conditional", "lifetime"),
            ("scope", "self_active"),
        ),
    ),

    # Computed amounts, per-player values, set splits, and operation order.
    _v3(
        "damage_sums_both_bench_counts",
        "quantity_distribution_and_order",
        "attack",
        "This attack does 20 damage for each of your Benched Pokémon and each "
        "of your opponent's Benched Pokémon.",
        (
            ("operation", "deal_primary_attack_damage"),
            ("expression", "add"),
            ("expression", "multiply"),
            ("scope", "self_bench"),
            ("scope", "opponent_bench"),
        ),
    ),
    _v3(
        "draw_until_seven_is_dynamic",
        "quantity_distribution_and_order",
        "Supporter",
        "Draw cards until you have 7 cards in your hand.",
        (
            ("operation", "draw_cards"),
            ("expression", "cards_until_hand_size"),
            ("scope", "self_hand"),
        ),
    ),
    _v3(
        "discard_then_draw_exact_discarded_count",
        "quantity_distribution_and_order",
        "Supporter",
        "Discard any number of cards from your hand. Then, draw the same number "
        "of cards you discarded.",
        (
            ("operation", "move_cards"),
            ("operation", "draw_cards"),
            ("expression", "cardinality"),
            ("scope", "self_hand"),
            ("scope", "self_discard"),
        ),
        operation_subsequence=("move_cards", "draw_cards"),
        required_binding_flows=(
            ("operation:move_cards", "draw_cards", "amount"),
        ),
    ),
    _v3(
        "hand_refresh_draws_original_hand_size",
        "quantity_distribution_and_order",
        "Supporter",
        "Count the cards in your hand, shuffle your hand into your deck, then "
        "draw that many cards.",
        (
            ("operation", "move_cards"),
            ("operation", "draw_cards"),
            ("operation", "shuffle_zone"),
            ("expression", "cardinality"),
            ("scope", "self_hand"),
            ("scope", "self_deck"),
        ),
        operation_subsequence=("move_cards", "shuffle_zone", "draw_cards"),
        required_binding_flows=(
            ("operation:move_cards", "draw_cards", "amount"),
        ),
    ),
    _v3(
        "move_counter_amount_is_one_shared_choice",
        "quantity_distribution_and_order",
        "ability",
        "Move up to 5 damage counters from 1 of your Pokémon to another of your Pokémon.",
        (
            ("operation", "move_damage_counters"),
            ("cardinality", "0:5"),
            ("chooser", "self"),
            ("scope", "self"),
        ),
    ),
    _v3(
        "each_player_refreshes_using_own_hand_count",
        "quantity_distribution_and_order",
        "Supporter",
        "Each player shuffles their hand into their deck, then draws the same "
        "number of cards they shuffled.",
        (
            ("node", "ForEachNode"),
            ("operation", "move_cards"),
            ("operation", "draw_cards"),
            ("expression", "cardinality"),
        ),
        required_binding_flows=(
            ("operation:move_cards", "draw_cards", "amount"),
        ),
    ),
    _v3(
        "looked_cards_split_between_hand_and_discard",
        "quantity_distribution_and_order",
        "Item",
        "Look at the top 6 cards of your deck. Reveal up to 2 Basic Energy cards "
        "you find there and put them into your hand. Discard the other cards.",
        (
            ("operation", "look_at_cards"),
            ("operation", "reveal_cards"),
            ("operation", "move_cards"),
            ("cardinality", "0:2"),
            ("scope", "self_hand"),
            ("scope", "self_discard"),
        ),
        minimum_operation_counts=(("move_cards", 2),),
        required_binding_flows=(
            ("operation:look_at_cards", "reveal_cards", "source"),
            ("operation:reveal_cards", "move_cards", "target"),
            ("operation:look_at_cards", "move_cards", "target"),
        ),
    ),
    _v3(
        "attach_once_to_each_selected_pokemon",
        "quantity_distribution_and_order",
        "Supporter",
        "Choose up to 3 of your Pokémon. For each Pokémon you chose, attach a "
        "Basic Energy card from your discard pile to that Pokémon.",
        (
            ("node", "ChooseNode"),
            ("node", "ForEachNode"),
            ("operation", "attach_card"),
            ("cardinality", "0:3"),
            ("scope", "self_discard"),
            ("scope", "self"),
        ),
        required_binding_flows=(
            ("choose", "for_each", "collection"),
            ("for_each", "attach_card", "target"),
        ),
    ),
)


def audit_adversarial_v3_case(
    result: CompilationResult,
    case: AdversarialCase,
) -> tuple[str, ...]:
    """Apply strict V3 checks, including warnings and source fingerprints."""

    errors = list(audit_adversarial_case(result, case))
    if result.status == CompilationStatus.EXACT:
        errors.extend(
            f"{finding.code}: {finding.message}"
            for finding in lint_effect(result.effect)
            if finding.severity != ERROR
        )
        errors.extend(
            f"{finding.code}: {finding.message}"
            for finding in audit_source_fingerprint(result.effect)
            if finding.severity == ERROR
        )
    return tuple(dict.fromkeys(errors))


def adversarial_v3_coverage() -> dict[str, Any]:
    return {
        "cases": len(ADVERSARIAL_V3_CASES),
        "risk_classes": dict(
            sorted(Counter(case.risk_class for case in ADVERSARIAL_V3_CASES).items())
        ),
        "source_kinds": sorted({case.source_kind for case in ADVERSARIAL_V3_CASES}),
        "binding_flow_contracts": sum(
            len(case.required_binding_flows) for case in ADVERSARIAL_V3_CASES
        ),
        "distinct_role_contracts": sum(
            len(case.required_distinct_binding_roles)
            for case in ADVERSARIAL_V3_CASES
        ),
    }


__all__ = [
    "ADVERSARIAL_V3_CASES",
    "adversarial_v3_coverage",
    "audit_adversarial_v3_case",
]
