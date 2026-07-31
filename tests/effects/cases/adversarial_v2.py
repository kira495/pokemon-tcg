"""Second adversarial batch: semantic distinctions absent from generation one."""

from __future__ import annotations

from collections import Counter
from typing import Any

from tests.effects.cases.adversarial import AdversarialCase


def _v2(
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


ADVERSARIAL_V2_CASES: tuple[AdversarialCase, ...] = (
    # Negation must apply to the correct event/property and preserve exceptions.
    _v2(
        "prevent_damage_but_not_effects",
        "negation_and_exceptions",
        "Pokémon Tool",
        "Prevent all damage done to this Pokémon by attacks from your opponent's "
        "Pokémon. Effects of those attacks still happen.",
        (("node", "InstallRuleNode"), ("rule", "prevent_event"),
         ("literal", "damage"), ("scope", "self")),
        forbidden_facts=(("literal", "effects"),),
    ),
    _v2(
        "prevent_effects_but_not_damage",
        "negation_and_exceptions",
        "Special Energy",
        "Prevent all effects of attacks used by your opponent's Pokémon done to "
        "the Pokémon this card is attached to. Damage is not an effect.",
        (("node", "InstallRuleNode"), ("rule", "prevent_event"),
         ("literal", "effects"), ("scope", "self")),
        forbidden_facts=(("literal", "damage"),),
    ),
    _v2(
        "ignore_weakness_only",
        "negation_and_exceptions",
        "attack",
        "This attack's damage isn't affected by Weakness.",
        (("node", "InstallRuleNode"), ("rule", "contextual_override"),
         ("parameter", "apply_weakness:false")),
        forbidden_facts=(("parameter", "apply_resistance:false"),),
    ),
    _v2(
        "ignore_resistance_only",
        "negation_and_exceptions",
        "attack",
        "This attack's damage isn't affected by Resistance.",
        (("node", "InstallRuleNode"), ("rule", "contextual_override"),
         ("parameter", "apply_resistance:false")),
        forbidden_facts=(("parameter", "apply_weakness:false"),),
    ),
    _v2(
        "self_attack_lock_not_opponent_lock",
        "negation_and_exceptions",
        "attack",
        "During your next turn, this Pokémon can't use this attack.",
        (("node", "InstallRuleNode"), ("rule", "restrict_action"),
         ("temporal", "your_next_turn"), ("scope", "self")),
        forbidden_facts=(("temporal", "opponent_next_turn"),),
    ),
    _v2(
        "opponent_retreat_lock",
        "negation_and_exceptions",
        "attack",
        "During your opponent's next turn, the Defending Pokémon can't retreat.",
        (("node", "InstallRuleNode"), ("rule", "restrict_action"),
         ("temporal", "opponent_next_turn"), ("scope", "opponent_active")),
    ),
    _v2(
        "exclude_source_from_mass_heal",
        "negation_and_exceptions",
        "ability",
        "Heal 20 damage from each of your Pokémon except this Pokémon.",
        (("operation", "heal"), ("operation_amount", "heal:20"),
         ("scope", "self")),
        forbidden_facts=(("scope", "opponent"),),
    ),
    _v2(
        "opponent_item_lock_not_supporter_lock",
        "negation_and_exceptions",
        "attack",
        "During your opponent's next turn, they can't play Item cards from their hand.",
        (("node", "InstallRuleNode"), ("rule", "restrict_action"),
         ("temporal", "opponent_next_turn"), ("scope", "opponent_hand"),
         ("literal", "item")),
    ),

    # Exact/all/up-to/each semantics and distribution of a shared quantity.
    _v2(
        "exactly_three_distinct_bench_targets",
        "quantifiers_and_distribution",
        "attack",
        "Choose exactly 3 of your opponent's Benched Pokémon. This attack does "
        "30 damage to each of them.",
        (("node", "ChooseNode"), ("cardinality", "3:3"),
         ("operation", "deal_effect_damage"), ("scope", "opponent_bench")),
        minimum_var_refs=1,
    ),
    _v2(
        "up_to_three_discard_recovery",
        "quantifiers_and_distribution",
        "Item",
        "Put up to 3 Pokémon from your discard pile into your hand.",
        (("operation", "move_cards"), ("cardinality", "0:3"),
         ("scope", "self_discard"), ("scope", "self_hand")),
        required_operation_roles=(
            ("move_cards", "source", "self_discard"),
            ("move_cards", "destination", "self_hand"),
        ),
    ),
    _v2(
        "any_number_energy_search",
        "quantifiers_and_distribution",
        "Item",
        "Search your deck for any number of Basic Energy cards, reveal them, "
        "and put them into your hand. Then, shuffle your deck.",
        (("operation", "look_at_cards"), ("operation", "reveal_cards"),
         ("operation", "move_cards"), ("operation", "shuffle_zone"),
         ("expression", "chosen_count"), ("literal", "unbounded")),
        operation_subsequence=("look_at_cards", "reveal_cards", "move_cards", "shuffle_zone"),
    ),
    _v2(
        "heal_all_is_not_fixed_amount",
        "quantifiers_and_distribution",
        "Item",
        "Heal all damage from 1 of your Pokémon.",
        (("operation", "heal"), ("cardinality", "1:1"),
         ("scope", "self"), ("expression", "all_damage")),
    ),
    _v2(
        "heal_each_self_pokemon",
        "quantifiers_and_distribution",
        "attack",
        "Heal 20 damage from each of your Pokémon.",
        (("operation", "heal"), ("operation_amount", "heal:20"),
         ("scope", "self")),
    ),
    _v2(
        "distribute_six_counters_across_bench",
        "quantifiers_and_distribution",
        "attack",
        "Put 6 damage counters on your opponent's Benched Pokémon in any way you like.",
        (("operation", "place_damage_counters"),
         ("operation_amount", "place_damage_counters:6"),
         ("parameter", "distribution:any_way"),
         ("chooser", "self"), ("scope", "opponent_bench")),
    ),
    _v2(
        "one_card_from_each_trainer_category",
        "quantifiers_and_distribution",
        "Item",
        "Search your deck for an Item card, a Pokémon Tool card, and a Supporter "
        "card, reveal them, and put them into your hand. Then, shuffle your deck.",
        (("operation", "look_at_cards"), ("operation", "reveal_cards"),
         ("operation", "move_cards"), ("operation", "shuffle_zone")),
        operation_subsequence=("look_at_cards", "reveal_cards", "move_cards", "shuffle_zone"),
        minimum_var_refs=1,
    ),
    _v2(
        "bench_count_scales_damage",
        "quantifiers_and_distribution",
        "attack",
        "This attack does 30 damage for each of your Benched Pokémon.",
        (("operation", "deal_primary_attack_damage"), ("expression", "multiply"),
         ("expression", "entity_count"), ("scope", "self_bench")),
    ),

    # Replacement, prevention, partial resolution, and failure gating.
    _v2(
        "knockout_returns_source_instead",
        "replacement_and_failure",
        "ability",
        "If this Pokémon would be Knocked Out by damage from an attack, put it "
        "into your hand instead of the discard pile.",
        (("node", "InstallTriggerNode"), ("trigger", "on_knockout"),
         ("operation", "move_cards"), ("parameter", "replaces:discard_on_knockout"),
         ("scope", "self_hand")),
        forbidden_facts=(("operation", "knock_out"),),
    ),
    _v2(
        "full_hp_survives_at_ten",
        "replacement_and_failure",
        "ability",
        "If this Pokémon has full HP and would be Knocked Out by damage from an "
        "attack, it is not Knocked Out, and its remaining HP becomes 10.",
        (("node", "InstallRuleNode"), ("rule", "replace_event"),
         ("int", "10"), ("scope", "self")),
    ),
    _v2(
        "return_pokemon_and_attachments",
        "replacement_and_failure",
        "Item",
        "Put 1 of your Pokémon and every card attached to it into your hand.",
        (("node", "ChooseNode"), ("operation", "move_cards"),
         ("cardinality", "1:1"), ("scope", "self_hand")),
        minimum_operation_counts=(("move_cards", 2),),
        minimum_var_refs=1,
    ),
    _v2(
        "unpayable_cost_has_no_effect",
        "replacement_and_failure",
        "attack",
        "Discard 3 Energy cards from your hand. If you can't discard all 3, "
        "this attack does nothing.",
        (("node", "CostGateNode"), ("node", "NoOpNode"),
         ("operation", "move_cards"), ("operation_amount", "move_cards:3"),
         ("scope", "self_hand")),
    ),
    _v2(
        "discard_only_after_successful_heal",
        "replacement_and_failure",
        "Item",
        "Heal 60 damage from 1 of your Pokémon. If you healed any damage, "
        "discard an Energy attached to that Pokémon.",
        (("operation", "heal"), ("node", "ConditionalNode"),
         ("operation", "move_cards"), ("cardinality", "1:1")),
        operation_subsequence=("heal", "move_cards"),
        minimum_var_refs=1,
    ),
    _v2(
        "shuffle_even_when_search_finds_nothing",
        "replacement_and_failure",
        "Item",
        "Search your deck for up to 2 Pokémon and put them into your hand. "
        "Then, shuffle your deck.",
        (("operation", "look_at_cards"), ("operation", "move_cards"),
         ("operation", "shuffle_zone"), ("cardinality", "0:2")),
        operation_subsequence=("look_at_cards", "move_cards", "shuffle_zone"),
    ),
    _v2(
        "discard_until_five_dynamic_count",
        "replacement_and_failure",
        "Supporter",
        "Discard cards from your hand until you have exactly 5 cards there.",
        (("operation", "move_cards"), ("expression", "cards_over_hand_size"),
         ("scope", "self_hand"), ("scope", "self_discard")),
        required_operation_roles=(
            ("move_cards", "source", "self_hand"),
            ("move_cards", "destination", "self_discard"),
        ),
    ),
    _v2(
        "prevent_knockout_also_prevents_prize",
        "replacement_and_failure",
        "Pokémon Tool",
        "If the Pokémon this card is attached to would be Knocked Out by damage "
        "from an attack, prevent that Knock Out.",
        (("node", "InstallRuleNode"), ("rule", "prevent_event"),
         ("scope", "self")),
        forbidden_facts=(("operation", "take_prize_cards"),),
    ),

    # Event actor/subject capture and turn-history predicates.
    _v2(
        "opponent_supporter_play_trigger",
        "trigger_payload_and_history",
        "Pokémon Tool",
        "Whenever your opponent plays a Supporter card from their hand, prevent "
        "all effects of that card done to this Pokémon.",
        (("trigger", "static"), ("node", "InstallRuleNode"),
         ("rule", "prevent_event"), ("literal", "supporter"),
         ("scope", "opponent_hand"),
         ("scope", "self")),
    ),
    _v2(
        "active_to_bench_movement_trigger",
        "trigger_payload_and_history",
        "ability",
        "When this Pokémon moves from the Active Spot to your Bench, draw 2 cards.",
        (("trigger", "event"), ("operation", "draw_cards"),
         ("scope", "self_active"), ("scope", "self_bench"),
         ("operation_amount", "draw_cards:2")),
    ),
    _v2(
        "any_self_pokemon_knockout_trigger",
        "trigger_payload_and_history",
        "ability",
        "When 1 of your Pokémon is Knocked Out by damage from an attack, draw a card.",
        (("trigger", "on_knockout"), ("operation", "draw_cards"),
         ("scope", "self")),
    ),
    _v2(
        "last_turn_knockout_prerequisite",
        "trigger_payload_and_history",
        "Supporter",
        "You can use this card only if 1 of your Pokémon was Knocked Out during "
        "your opponent's last turn. Draw 3 cards.",
        (("conditional", "activation"), ("operation", "draw_cards"),
         ("operation_amount", "draw_cards:3")),
    ),
    _v2(
        "supporter_played_this_turn_predicate",
        "trigger_payload_and_history",
        "attack",
        "If you played a Supporter card from your hand during this turn, this "
        "attack does 80 more damage.",
        (("node", "ConditionalNode"), ("operation", "deal_primary_attack_damage"),
         ("operation_amount", "deal_primary_attack_damage:80"),
         ("scope", "self_hand")),
    ),
    _v2(
        "checkup_trigger_removes_status",
        "trigger_payload_and_history",
        "ability",
        "During Pokémon Checkup, remove all Special Conditions from this Pokémon.",
        (("trigger", "checkup"), ("operation", "remove_status"),
         ("scope", "self")),
    ),
    _v2(
        "own_turn_end_trigger_discards_source",
        "trigger_payload_and_history",
        "Special Energy",
        "At the end of your turn, discard this card from the Pokémon it is attached to.",
        (("trigger", "turn_end"), ("operation", "move_cards"),
         ("scope", "self_discard"), ("scope", "self")),
    ),
    _v2(
        "special_energy_attach_event_draw",
        "trigger_payload_and_history",
        "Special Energy",
        "After you attach this card from your hand to 1 of your Pokémon, draw 2 cards.",
        (("trigger", "on_attach"), ("operation", "draw_cards"),
         ("operation_amount", "draw_cards:2"), ("scope", "self_hand")),
    ),

    # Each player's state, choice, random result, and ordering remain independent.
    _v2(
        "each_player_flips_own_coin",
        "cross_player_independence",
        "Supporter",
        "Each player flips a coin. A player who flips heads draws 3 cards; a "
        "player who flips tails draws 1 card.",
        (("node", "ForEachNode"), ("node", "SampleRandomNode"),
         ("node", "ConditionalNode"), ("operation", "draw_cards"),
         ("scope", "self_hand"), ("scope", "opponent_hand")),
        minimum_var_refs=2,
    ),
    _v2(
        "each_player_moves_own_hand_card",
        "cross_player_independence",
        "Stadium",
        "Once during each player's turn, that player may put a card from their "
        "hand on top of their deck.",
        (("node", "OptionalNode"), ("operation", "move_cards"),
         ("scope", "self_hand"), ("scope", "self_deck")),
    ),
    _v2(
        "opponent_discards_before_self",
        "cross_player_independence",
        "Item",
        "Your opponent discards cards from their hand until they have 5. Then, "
        "you discard cards from your hand until you have 5.",
        (("node", "SequenceNode"), ("operation", "move_cards"),
         ("scope", "opponent_hand"), ("scope", "self_hand")),
        minimum_operation_counts=(("move_cards", 2),),
        operation_subsequence=("move_cards", "move_cards"),
    ),
    _v2(
        "asymmetric_player_draw_counts",
        "cross_player_independence",
        "Supporter",
        "You draw 5 cards, and your opponent draws 2 cards.",
        (("node", "SequenceNode"), ("operation", "draw_cards"),
         ("operation_amount", "draw_cards:5"), ("operation_amount", "draw_cards:2"),
         ("scope", "self_hand"), ("scope", "opponent")),
        minimum_operation_counts=(("draw_cards", 2),),
        required_operation_roles=(("draw_cards", "target", "opponent"),),
    ),
    _v2(
        "opponent_answer_controls_branch",
        "cross_player_independence",
        "Supporter",
        "Ask your opponent to choose yes or no. If yes, each player draws 2 "
        "cards. If no, you draw 4 cards.",
        (("node", "ChoiceNode"), ("chooser", "opponent"),
         ("node", "ConditionalNode"), ("operation", "draw_cards"),
         ("scope", "self_hand"), ("scope", "opponent_hand")),
        minimum_operation_counts=(("draw_cards", 3),),
    ),
    _v2(
        "opponent_selects_replacement_active",
        "cross_player_independence",
        "attack",
        "Move your opponent's Active Pokémon to their Bench. Your opponent "
        "chooses 1 of their Benched Pokémon as the new Active Pokémon.",
        (("operation", "switch"), ("chooser", "opponent"),
         ("scope", "opponent_active"), ("scope", "opponent_bench"),
         ("cardinality", "1:1")),
        forbidden_facts=(("chooser", "self"),),
    ),
    _v2(
        "each_player_searches_own_deck",
        "cross_player_independence",
        "Stadium",
        "Each player searches their own deck for a Basic Energy card, reveals "
        "it, puts it into their hand, and shuffles their deck.",
        (("node", "ForEachNode"), ("operation", "look_at_cards"),
         ("operation", "reveal_cards"), ("operation", "move_cards"),
         ("operation", "shuffle_zone"), ("scope", "self_deck"),
         ("scope", "opponent_deck")),
        minimum_var_refs=1,
    ),
    _v2(
        "both_active_retreat_costs_increase",
        "cross_player_independence",
        "Pokémon Tool",
        "The Retreat Cost of both Active Pokémon is 1 more.",
        (("node", "InstallRuleNode"), ("rule", "modify_property"),
         ("scope", "self_active"), ("scope", "opponent_active")),
    ),
)


def adversarial_v2_coverage() -> dict[str, Any]:
    return {
        "cases": len(ADVERSARIAL_V2_CASES),
        "risk_classes": dict(
            sorted(Counter(case.risk_class for case in ADVERSARIAL_V2_CASES).items())
        ),
        "source_kinds": sorted({case.source_kind for case in ADVERSARIAL_V2_CASES}),
    }


__all__ = ["ADVERSARIAL_V2_CASES", "adversarial_v2_coverage"]
