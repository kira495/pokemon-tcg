"""Feature schema registry for policy and future vector models.

This module names the feature space. It intentionally does not try to compute
all features yet; the registry is the stable contract that heuristic policies
and later ML vectorizers can share.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .actions import ActionKind


FeatureKind = str
FeatureGroup = str


KIND_RAW = "raw"
KIND_DERIVED = "derived"
KIND_BELIEF = "belief"
KIND_MASK = "mask"
KIND_DEBUG = "debug"

VALID_KINDS = frozenset(
    {
        KIND_RAW,
        KIND_DERIVED,
        KIND_BELIEF,
        KIND_MASK,
        KIND_DEBUG,
    }
)


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    group: FeatureGroup
    kind: FeatureKind
    default: float = 0.0


@dataclass(frozen=True)
class FeatureVector:
    names: tuple[str, ...]
    values: tuple[float, ...]
    _index: Mapping[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        names = tuple(self.names)
        values = tuple(float(value) for value in self.values)
        if len(names) != len(values):
            raise ValueError(f"feature vector has {len(names)} names but {len(values)} values")
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate feature vector names: {', '.join(duplicates[:20])}")
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "_index", {name: index for index, name in enumerate(names)})

    def __getitem__(self, name: str) -> float:
        try:
            return self.values[self._index[name]]
        except KeyError as exc:
            raise KeyError(f"feature {name!r} is not in this vector") from exc

    def get(self, name: str, default: float = 0.0) -> float:
        index = self._index.get(name)
        return default if index is None else self.values[index]

    def to_dict(self) -> dict[str, float]:
        return dict(zip(self.names, self.values, strict=True))


@dataclass(frozen=True)
class VectorSpec:
    state_names: tuple[str, ...]
    action_names: tuple[str, ...]

    def __post_init__(self) -> None:
        state_names = tuple(self.state_names)
        action_names = tuple(self.action_names)
        _validate_selected_names(state_names, STATE_FEATURE_SPECS, "state")
        _validate_selected_names(action_names, ACTION_FEATURE_SPECS, "action")
        object.__setattr__(self, "state_names", state_names)
        object.__setattr__(self, "action_names", action_names)

    def state_vector(self, values: Mapping[str, float], *, strict: bool = True) -> FeatureVector:
        return build_feature_vector(values, self.state_names, STATE_FEATURE_SPECS, strict=strict)

    def action_vector(self, values: Mapping[str, float], *, strict: bool = True) -> FeatureVector:
        return build_feature_vector(values, self.action_names, ACTION_FEATURE_SPECS, strict=strict)


SIDES = ("us", "opp")
BENCH_SLOTS = tuple(f"bench_{index}" for index in range(5))
POKEMON_SLOTS = ("active",) + BENCH_SLOTS

ENERGY_TYPES = (
    "grass",
    "fire",
    "water",
    "lightning",
    "psychic",
    "fighting",
    "darkness",
    "metal",
    "dragon",
    "colorless",
    "any",
    "unknown",
)

CARD_CATEGORIES = (
    "pokemon",
    "basic_pokemon",
    "stage1",
    "stage2",
    "evolution",
    "energy",
    "basic_energy",
    "special_energy",
    "trainer",
    "item",
    "supporter",
    "stadium",
    "tool",
)

STATUS_CONDITIONS = (
    "asleep",
    "burned",
    "confused",
    "paralyzed",
    "poisoned",
)

EFFECT_TAGS = (
    "draw",
    "search",
    "search_deck",
    "search_pokemon",
    "search_basic_pokemon",
    "search_energy",
    "attach_energy",
    "accelerate_energy",
    "recover_discard",
    "hand_refresh",
    "discard_cost",
    "discard_opponent",
    "evolve",
    "switch_self",
    "gust_opponent",
    "heal",
    "status_condition",
    "coin_flip",
    "damage_modifier",
    "damage_counter",
    "prevent_damage",
    "retreat_modifier",
    "tool_removal",
    "prize_modifier",
    "once_per_turn",
    "passive",
    "turn_ends",
)

VISIBLE_CARD_ZONES = ("discard", "deck_known", "prize_known")
US_CARD_ZONES = ("hand",) + VISIBLE_CARD_ZONES
OPP_CARD_ZONES = VISIBLE_CARD_ZONES

ALLOWED_STATE_PREFIXES = (
    "us_",
    "opp_",
    "delta_",
    "turn_",
    "half_turn_",
    "is_",
    "game_",
    "result_",
    "active_player_",
    "stadium_",
    "last_turn_",
    "state_",
)


def _spec(name: str, group: str, kind: str = KIND_DERIVED, default: float = 0.0) -> FeatureSpec:
    return FeatureSpec(name=name, group=group, kind=kind, default=default)


def _side_specs(
    suffixes: Sequence[tuple[str, str, str] | tuple[str, str, str, float]],
) -> tuple[FeatureSpec, ...]:
    specs: list[FeatureSpec] = []
    for side in SIDES:
        for item in suffixes:
            suffix, group, kind, *rest = item
            default = float(rest[0]) if rest else 0.0
            specs.append(_spec(f"{side}_{suffix}", group, kind, default))
    return tuple(specs)


def _delta_specs(names: Sequence[tuple[str, str]]) -> tuple[FeatureSpec, ...]:
    return tuple(_spec(f"delta_{name}", group, KIND_DERIVED) for name, group in names)


def _build_state_specs() -> tuple[FeatureSpec, ...]:
    specs: list[FeatureSpec] = [
        _spec("turn_number", "turn", KIND_RAW),
        _spec("half_turn_number", "turn", KIND_DERIVED),
        _spec("turn_action_count", "turn", KIND_RAW),
        _spec("is_us_turn", "turn", KIND_DERIVED),
        _spec("is_opp_turn", "turn", KIND_DERIVED),
        _spec("is_first_turn", "turn", KIND_DERIVED),
        _spec("is_setup_phase", "turn", KIND_DERIVED),
        _spec("game_has_result", "result", KIND_RAW),
        _spec("result_is_win", "result", KIND_DERIVED),
        _spec("result_is_loss", "result", KIND_DERIVED),
        _spec("result_is_draw", "result", KIND_DERIVED),
        _spec("active_player_index", "debug", KIND_DEBUG, -1.0),
        _spec("stadium_in_play", "stadium", KIND_RAW),
        _spec("stadium_card_id", "stadium", KIND_RAW, -1.0),
        _spec("stadium_owner_is_us", "stadium", KIND_DERIVED),
        _spec("stadium_owner_is_opp", "stadium", KIND_DERIVED),
        _spec("stadium_turns_in_play", "stadium", KIND_DERIVED),
    ]

    specs.extend(
        _side_specs(
            (
                ("player_index", "debug", KIND_DEBUG, -1.0),
                ("is_active_player", "turn", KIND_DERIVED),
                ("is_first_player", "turn", KIND_DERIVED),
                ("prizes_left", "prize", KIND_RAW),
                ("prizes_taken", "prize", KIND_DERIVED),
                ("deck_count", "deck", KIND_RAW),
                ("deckout_risk_next_turn", "deck", KIND_DERIVED),
                ("turns_until_deckout_estimate", "deck", KIND_DERIVED),
                ("pokemon_in_play_count", "board", KIND_DERIVED),
                ("no_pokemon_loss_risk", "board", KIND_DERIVED),
                ("hand_count", "hand", KIND_RAW),
                ("hand_visible_mask", "hand", KIND_MASK),
                ("discard_count", "discard", KIND_RAW),
                ("prize_known_count", "prize", KIND_RAW),
                ("unknown_prize_count", "prize", KIND_DERIVED),
                ("bench_count", "bench", KIND_RAW),
                ("bench_open_slots", "bench", KIND_DERIVED),
                ("total_hp", "board", KIND_DERIVED),
                ("total_max_hp", "board", KIND_DERIVED),
                ("total_damage", "board", KIND_DERIVED),
                ("total_hp_ratio", "board", KIND_DERIVED),
                ("total_energy_in_play", "energy", KIND_DERIVED),
                ("energy_on_active", "energy", KIND_DERIVED),
                ("energy_on_bench", "energy", KIND_DERIVED),
                ("attack_ready_count", "attack", KIND_DERIVED),
                ("damaged_pokemon_count", "board", KIND_DERIVED),
                ("prize_liability_total", "prize", KIND_DERIVED),
                ("two_prize_liability_count", "prize", KIND_DERIVED),
                ("final_prize_liability_count", "prize", KIND_DERIVED),
                ("energy_at_risk_active", "energy", KIND_DERIVED),
                ("energy_at_risk_board", "energy", KIND_DERIVED),
                ("setup_score", "tempo", KIND_DERIVED),
                ("tempo_score", "tempo", KIND_DERIVED),
                ("pressure_score", "tempo", KIND_DERIVED),
                ("resource_score", "tempo", KIND_DERIVED),
                ("development_score", "tempo", KIND_DERIVED),
            )
        )
    )

    specs.extend(
        _side_specs(
            (
                ("energy_attached_this_turn", "turn_usage", KIND_RAW),
                ("can_attach_energy_this_turn", "turn_usage", KIND_DERIVED),
                ("supporter_played_this_turn", "turn_usage", KIND_RAW),
                ("can_play_supporter_this_turn", "turn_usage", KIND_DERIVED),
                ("stadium_played_this_turn", "turn_usage", KIND_RAW),
                ("can_play_stadium_this_turn", "turn_usage", KIND_DERIVED),
                ("retreat_used_this_turn", "turn_usage", KIND_RAW),
                ("can_retreat_this_turn", "turn_usage", KIND_DERIVED),
                ("has_attacked_this_turn", "turn_usage", KIND_DERIVED),
                ("can_end_turn", "legal_action", KIND_DERIVED),
                ("can_attack", "legal_action", KIND_DERIVED),
                ("can_play_card", "legal_action", KIND_DERIVED),
                ("can_use_ability", "legal_action", KIND_DERIVED),
                ("can_choose_prize", "legal_action", KIND_DERIVED),
            )
        )
    )

    slot_suffixes = (
        ("exists", "pokemon_slot", KIND_MASK),
        ("card_id", "pokemon_slot", KIND_RAW, -1.0),
        ("serial", "debug", KIND_DEBUG, -1.0),
        ("player_index", "debug", KIND_DEBUG, -1.0),
        ("is_active", "pokemon_slot", KIND_DERIVED),
        ("is_bench", "pokemon_slot", KIND_DERIVED),
        ("hp", "hp", KIND_RAW),
        ("max_hp", "hp", KIND_RAW),
        ("damage", "hp", KIND_DERIVED),
        ("hp_ratio", "hp", KIND_DERIVED),
        ("damage_ratio", "hp", KIND_DERIVED),
        ("damage_counters", "hp", KIND_DERIVED),
        ("is_damaged", "hp", KIND_DERIVED),
        ("is_full_hp", "hp", KIND_DERIVED),
        ("is_koed", "hp", KIND_DERIVED),
        ("within_10_damage_of_ko", "hp", KIND_DERIVED),
        ("within_20_damage_of_ko", "hp", KIND_DERIVED),
        ("within_30_damage_of_ko", "hp", KIND_DERIVED),
        ("within_50_damage_of_ko", "hp", KIND_DERIVED),
        ("stage_level", "identity", KIND_DERIVED, -1.0),
        ("is_basic", "identity", KIND_DERIVED),
        ("is_stage1", "identity", KIND_DERIVED),
        ("is_stage2", "identity", KIND_DERIVED),
        ("is_evolution", "identity", KIND_DERIVED),
        ("is_ex", "identity", KIND_DERIVED),
        ("has_rule_box", "identity", KIND_DERIVED),
        ("prize_value", "prize", KIND_DERIVED),
        ("appeared_this_turn", "evolution", KIND_RAW),
        ("turns_in_play", "evolution", KIND_DERIVED),
        ("can_evolve_this_turn", "evolution", KIND_DERIVED),
        ("has_evolution_in_hand", "evolution", KIND_DERIVED),
        ("has_evolution_in_deck_known", "evolution", KIND_DERIVED),
        ("evolution_stage_distance_to_final", "evolution", KIND_DERIVED),
        ("next_evolution_hp_gain", "evolution", KIND_DERIVED),
        ("is_fully_evolved", "evolution", KIND_DERIVED),
        ("energy_count", "energy", KIND_DERIVED),
        ("basic_energy_count", "energy", KIND_DERIVED),
        ("special_energy_count", "energy", KIND_DERIVED),
        ("has_energy_attached", "energy", KIND_DERIVED),
        ("energy_overattached_count", "energy", KIND_DERIVED),
        ("energy_shortfall_cheapest_attack", "energy", KIND_DERIVED),
        ("energy_shortfall_best_attack", "energy", KIND_DERIVED),
        ("retreat_cost", "retreat", KIND_DERIVED),
        ("can_pay_retreat", "retreat", KIND_DERIVED),
        ("retreat_energy_surplus", "retreat", KIND_DERIVED),
        ("attack_count", "attack", KIND_DERIVED),
        ("cheapest_attack_cost", "attack", KIND_DERIVED, -1.0),
        ("best_attack_cost", "attack", KIND_DERIVED, -1.0),
        ("best_attack_damage", "attack", KIND_DERIVED),
        ("best_raw_damage", "attack", KIND_DERIVED),
        ("can_use_any_attack", "attack", KIND_DERIVED),
        ("can_use_cheapest_attack", "attack", KIND_DERIVED),
        ("can_use_best_attack", "attack", KIND_DERIVED),
        ("turns_to_cheapest_attack", "attack", KIND_DERIVED),
        ("turns_to_best_attack", "attack", KIND_DERIVED),
        ("can_attack_opp_active_for_ko", "attack", KIND_DERIVED),
        ("can_attack_opp_bench_for_ko", "attack", KIND_DERIVED),
        ("can_take_prize_now", "prize", KIND_DERIVED),
        ("max_prizes_takeable_now", "prize", KIND_DERIVED),
        ("has_ability", "ability", KIND_DERIVED),
        ("available_ability_count", "ability", KIND_DERIVED),
        ("once_per_turn_ability_available_count", "ability", KIND_DERIVED),
        ("has_tool", "tool", KIND_DERIVED),
        ("tool_count", "tool", KIND_DERIVED),
        ("tool_card_id", "tool", KIND_DERIVED, -1.0),
        ("tool_open_slot", "tool", KIND_DERIVED),
        ("can_attach_tool", "tool", KIND_DERIVED),
        ("damage_modifier_outgoing", "modifier", KIND_DERIVED),
        ("damage_modifier_incoming", "modifier", KIND_DERIVED),
        ("has_damage_reduction", "modifier", KIND_DERIVED),
        ("has_damage_boost", "modifier", KIND_DERIVED),
        ("has_no_retreat", "modifier", KIND_DERIVED),
        ("cannot_retreat", "modifier", KIND_DERIVED),
        ("cannot_attack", "modifier", KIND_DERIVED),
    )
    for side in SIDES:
        for slot in POKEMON_SLOTS:
            for suffix, group, kind, *rest in slot_suffixes:
                default = float(rest[0]) if rest else 0.0
                specs.append(_spec(f"{side}_{slot}_{suffix}", group, kind, default))
            for energy_type in ENERGY_TYPES:
                specs.append(_spec(f"{side}_{slot}_energy_{energy_type}_count", "energy", KIND_DERIVED))
                specs.append(_spec(f"{side}_{slot}_type_{energy_type}", "identity", KIND_DERIVED))

    for side in SIDES:
        specs.extend(
            [
                _spec(f"{side}_active_has_any_status", "status", KIND_DERIVED),
                _spec(f"{side}_active_status_count", "status", KIND_DERIVED),
                _spec(f"{side}_active_can_attack_after_status", "status", KIND_DERIVED),
                _spec(f"{side}_active_can_retreat_after_status", "status", KIND_DERIVED),
                _spec(f"{side}_active_checkup_damage_expected", "status", KIND_DERIVED),
                _spec(f"{side}_active_checkup_ko_risk", "status", KIND_DERIVED),
                _spec(f"{side}_active_can_attack_after_manual_energy", "attack", KIND_DERIVED),
                _spec(f"{side}_active_can_ko_opp_active", "attack", KIND_DERIVED),
                _spec(f"{side}_active_can_take_final_prize", "prize", KIND_DERIVED),
                _spec(f"{side}_active_attack_damage_to_opp_active", "attack", KIND_DERIVED),
                _spec(f"{side}_active_attack_damage_shortfall_to_ko", "attack", KIND_DERIVED),
                _spec(f"{side}_active_best_attack_is_lethal", "attack", KIND_DERIVED),
                _spec(f"{side}_active_best_attack_prizes_taken", "prize", KIND_DERIVED),
            ]
        )
        for condition in STATUS_CONDITIONS:
            specs.append(_spec(f"{side}_active_is_{condition}", "status", KIND_RAW))

    for side in SIDES:
        for zone in US_CARD_ZONES if side == "us" else OPP_CARD_ZONES:
            for category in CARD_CATEGORIES:
                specs.append(_spec(f"{side}_{zone}_{category}_count", zone, KIND_DERIVED))
        if side == "opp":
            for category in CARD_CATEGORIES:
                specs.append(_spec(f"opp_hand_visible_{category}_count", "hand", KIND_RAW))

    for side in SIDES:
        for zone in US_CARD_ZONES if side == "us" else OPP_CARD_ZONES:
            for tag in EFFECT_TAGS:
                specs.append(_spec(f"{side}_{zone}_{tag}_effect_count", "effect", KIND_DERIVED))
        if side == "opp":
            for tag in EFFECT_TAGS:
                specs.append(_spec(f"opp_hand_visible_{tag}_effect_count", "effect", KIND_DERIVED))
        for tag in EFFECT_TAGS:
            specs.append(_spec(f"{side}_in_play_{tag}_ability_count", "ability", KIND_DERIVED))
            specs.append(_spec(f"{side}_in_play_{tag}_passive_effect_count", "effect", KIND_DERIVED))

    specs.extend(
        _side_specs(
            (
                ("bench_damaged_count", "bench", KIND_DERIVED),
                ("bench_energy_count", "bench", KIND_DERIVED),
                ("bench_attack_ready_count", "bench", KIND_DERIVED),
                ("bench_can_attack_next_turn_count", "bench", KIND_DERIVED),
                ("bench_pivot_candidate_count", "bench", KIND_DERIVED),
                ("bench_low_retreat_candidate_count", "bench", KIND_DERIVED),
                ("bench_support_pokemon_count", "bench", KIND_DERIVED),
                ("bench_liability_count", "bench", KIND_DERIVED),
                ("bench_two_prize_liability_count", "bench", KIND_DERIVED),
                ("bench_average_hp", "bench", KIND_DERIVED),
                ("bench_min_hp", "bench", KIND_DERIVED),
                ("bench_max_hp", "bench", KIND_DERIVED),
                ("bench_total_hp", "bench", KIND_DERIVED),
                ("active_under_ko_threat", "threat", KIND_DERIVED),
                ("active_under_two_shot_threat", "threat", KIND_DERIVED),
                ("active_under_status_lock_threat", "threat", KIND_DERIVED),
                ("bench_has_easy_prize_liability", "threat", KIND_DERIVED),
                ("board_has_two_prize_liability", "threat", KIND_DERIVED),
                ("board_has_final_prize_liability", "threat", KIND_DERIVED),
                ("must_respond_to_threat", "threat", KIND_DERIVED),
                ("can_remove_threat_by_ko", "threat", KIND_DERIVED),
                ("can_remove_threat_by_retreat", "threat", KIND_DERIVED),
                ("can_remove_threat_by_switch", "threat", KIND_DERIVED),
                ("can_remove_threat_by_heal", "threat", KIND_DERIVED),
                ("can_take_1_prize_this_turn", "prize", KIND_DERIVED),
                ("can_take_2_prizes_this_turn", "prize", KIND_DERIVED),
                ("can_take_3_prizes_this_turn", "prize", KIND_DERIVED),
                ("can_take_multiple_prizes_this_turn", "prize", KIND_DERIVED),
                ("final_prize_target_available", "prize", KIND_DERIVED),
                ("lowest_hp_prize_target_hp", "prize", KIND_DERIVED),
                ("best_prize_target_slot_id", "prize", KIND_DERIVED, -1.0),
                ("prize_race_turns_to_win_estimate", "prize", KIND_DERIVED),
                ("can_evolve_any", "evolution", KIND_DERIVED),
                ("evolution_available_count", "evolution", KIND_DERIVED),
                ("evolution_targets_in_play_count", "evolution", KIND_DERIVED),
                ("dead_evolution_cards_in_hand_count", "evolution", KIND_DERIVED),
                ("basic_without_evolution_count", "evolution", KIND_DERIVED),
                ("stage1_without_stage2_count", "evolution", KIND_DERIVED),
                ("can_play_item", "trainer", KIND_DERIVED),
                ("can_play_supporter", "trainer", KIND_DERIVED),
                ("can_play_stadium", "trainer", KIND_DERIVED),
                ("can_play_tool", "trainer", KIND_DERIVED),
                ("item_count_playable", "trainer", KIND_DERIVED),
                ("supporter_count_playable", "trainer", KIND_DERIVED),
                ("stadium_count_playable", "trainer", KIND_DERIVED),
                ("tool_count_playable", "trainer", KIND_DERIVED),
                ("tool_attached_count", "tool", KIND_DERIVED),
                ("tool_open_slots_count", "tool", KIND_DERIVED),
                ("has_free_retreat_pivot", "retreat", KIND_DERIVED),
                ("best_retreat_target_slot_id", "retreat", KIND_DERIVED, -1.0),
                ("retreat_improves_survival", "retreat", KIND_DERIVED),
                ("retreat_improves_damage", "retreat", KIND_DERIVED),
                ("retreat_enables_attack", "retreat", KIND_DERIVED),
                ("retreat_cures_status", "retreat", KIND_DERIVED),
                ("retreat_preserves_prizes", "retreat", KIND_DERIVED),
                ("switch_effect_available", "retreat", KIND_DERIVED),
                ("switch_better_than_retreat", "retreat", KIND_DERIVED),
                ("can_recover_energy", "recovery", KIND_DERIVED),
                ("can_recover_pokemon", "recovery", KIND_DERIVED),
                ("can_recover_trainer", "recovery", KIND_DERIVED),
                ("recovery_targets_count", "recovery", KIND_DERIVED),
                ("recovery_value_estimate", "recovery", KIND_DERIVED),
            )
        )
    )

    specs.extend(
        [
            _spec("delta_prizes_left", "prize", KIND_DERIVED),
            _spec("delta_prizes_taken", "prize", KIND_DERIVED),
            _spec("delta_deck_count", "deck", KIND_DERIVED),
            _spec("delta_hand_count", "hand", KIND_DERIVED),
            _spec("delta_discard_count", "discard", KIND_DERIVED),
            _spec("delta_bench_count", "bench", KIND_DERIVED),
            _spec("delta_pokemon_in_play_count", "board", KIND_DERIVED),
            _spec("delta_total_hp", "board", KIND_DERIVED),
            _spec("delta_total_damage", "board", KIND_DERIVED),
            _spec("delta_total_energy_in_play", "energy", KIND_DERIVED),
            _spec("delta_attack_ready_count", "attack", KIND_DERIVED),
            _spec("delta_prize_liability_total", "prize", KIND_DERIVED),
            _spec("delta_setup_score", "tempo", KIND_DERIVED),
            _spec("delta_tempo_score", "tempo", KIND_DERIVED),
            _spec("delta_pressure_score", "tempo", KIND_DERIVED),
            _spec("delta_resource_score", "tempo", KIND_DERIVED),
            _spec("delta_development_score", "tempo", KIND_DERIVED),
            _spec("delta_active_hp", "active_combat", KIND_DERIVED),
            _spec("delta_active_damage", "active_combat", KIND_DERIVED),
            _spec("delta_active_energy_count", "active_combat", KIND_DERIVED),
            _spec("delta_active_best_attack_damage", "active_combat", KIND_DERIVED),
            _spec("delta_active_prize_liability", "active_combat", KIND_DERIVED),
            _spec("last_turn_us_action_count", "history", KIND_DERIVED),
            _spec("last_turn_opp_action_count", "history", KIND_DERIVED),
            _spec("last_turn_us_damage_dealt", "history", KIND_DERIVED),
            _spec("last_turn_opp_damage_dealt", "history", KIND_DERIVED),
            _spec("last_turn_us_prizes_taken", "history", KIND_DERIVED),
            _spec("last_turn_opp_prizes_taken", "history", KIND_DERIVED),
            _spec("last_turn_us_energy_attached", "history", KIND_DERIVED),
            _spec("last_turn_opp_energy_attached", "history", KIND_DERIVED),
            _spec("last_turn_us_supporter_played", "history", KIND_DERIVED),
            _spec("last_turn_opp_supporter_played", "history", KIND_DERIVED),
            _spec("last_turn_us_active_koed", "history", KIND_DERIVED),
            _spec("last_turn_opp_active_koed", "history", KIND_DERIVED),
        ]
    )

    for tag in EFFECT_TAGS:
        specs.append(_spec(f"stadium_has_{tag}_effect", "stadium", KIND_DERIVED))

    # v2 heuristic composite gates (Iteration 3): v1 predictor internals
    # exposed as named features so joint interactions can reference them.
    # Classification HEURISTIC in the learned-schema manifest.
    specs.extend(
        (
            _spec("us_hand_is_bad", "heuristic_gate", KIND_DERIVED),
            _spec("us_board_wipe_risk", "heuristic_gate", KIND_DERIVED),
            _spec("us_backup_needed", "heuristic_gate", KIND_DERIVED),
            _spec("us_setup_needed", "heuristic_gate", KIND_DERIVED),
        )
    )

    # v2 modeled block (Iteration 2): tri-state payability, weakness/resistance
    # adjusted damage estimates, corrected prize values. "modeled_*" features
    # are hypothetical-readiness estimates and NEVER override CABT legality
    # (addendum §1); the legality facts stay in the legal_action group.
    specs.extend(
        _side_specs(
            (
                ("modeled_active_attack_ready_exact", "modeled", KIND_DERIVED),
                ("modeled_active_attack_ready_optimistic", "modeled", KIND_DERIVED),
                ("modeled_active_payability_uncertain", "modeled", KIND_DERIVED),
                ("modeled_active_shortfall_lower", "modeled", KIND_DERIVED),
                ("modeled_active_shortfall_upper", "modeled", KIND_DERIVED),
                ("modeled_active_damage_vs_opposing_est", "modeled", KIND_DERIVED),
                ("modeled_active_damage_is_variable", "modeled", KIND_DERIVED),
                ("modeled_active_attack_is_lethal_est", "modeled", KIND_DERIVED),
            )
        )
    )

    return tuple(specs)


def _build_belief_specs() -> tuple[FeatureSpec, ...]:
    specs: list[FeatureSpec] = []

    for category in CARD_CATEGORIES:
        specs.append(_spec(f"opp_hand_{category}_probability", "belief_hand", KIND_BELIEF))
        specs.append(_spec(f"opp_deck_{category}_expected_count", "belief_deck", KIND_BELIEF))
        specs.append(_spec(f"us_prize_{category}_expected_count", "belief_prize", KIND_BELIEF))
        specs.append(_spec(f"opp_prize_{category}_expected_count", "belief_prize", KIND_BELIEF))

    for tag in EFFECT_TAGS:
        specs.append(_spec(f"opp_hand_{tag}_effect_probability", "belief_hand", KIND_BELIEF))
        specs.append(_spec(f"opp_deck_{tag}_effect_expected_count", "belief_deck", KIND_BELIEF))
        specs.append(_spec(f"us_next_draw_{tag}_effect_probability", "belief_draw", KIND_BELIEF))
        specs.append(_spec(f"opp_next_draw_{tag}_effect_probability", "belief_draw", KIND_BELIEF))

    for draw_count in (1, 2, 3, 5, 7):
        for target in ("energy", "basic_pokemon", "evolution", "supporter", "switch", "gust", "search"):
            specs.append(_spec(f"us_draw_{draw_count}_hits_{target}_probability", "belief_draw", KIND_BELIEF))
            specs.append(_spec(f"opp_draw_{draw_count}_hits_{target}_probability", "belief_draw", KIND_BELIEF))

    specs.extend(
        _spec(name, group, KIND_BELIEF)
        for name, group in (
            ("opp_hand_brick_probability", "belief_hand"),
            ("opp_hand_has_playable_card_probability", "belief_hand"),
            ("opp_hand_can_improve_hand_probability", "belief_hand"),
            ("opp_hand_can_find_energy_probability", "belief_hand"),
            ("opp_hand_can_find_attacker_probability", "belief_hand"),
            ("opp_hand_can_find_evolution_probability", "belief_hand"),
            ("opp_hand_can_unbrick_probability", "belief_hand"),
            ("opp_can_ko_us_active_next_turn_probability", "belief_threat"),
            ("opp_can_ko_us_bench_liability_next_turn_probability", "belief_threat"),
            ("opp_can_take_final_prize_next_turn_probability", "belief_threat"),
            ("opp_can_gust_for_game_next_turn_probability", "belief_threat"),
            ("opp_can_switch_and_attack_next_turn_probability", "belief_threat"),
            ("opp_can_evolve_and_attack_next_turn_probability", "belief_threat"),
            ("opp_can_attach_and_attack_next_turn_probability", "belief_threat"),
            ("opp_can_recover_energy_and_attack_next_turn_probability", "belief_threat"),
            ("opp_can_disrupt_us_hand_next_turn_probability", "belief_threat"),
            ("us_main_attacker_prized_probability", "belief_prize"),
            ("us_key_evolution_prized_probability", "belief_prize"),
            ("us_key_energy_prized_probability", "belief_prize"),
            ("us_switch_card_prized_probability", "belief_prize"),
            ("us_gust_card_prized_probability", "belief_prize"),
            ("us_draw_supporter_prized_probability", "belief_prize"),
            ("us_stadium_prized_probability", "belief_prize"),
            ("opp_main_attacker_prized_probability", "belief_prize"),
            ("opp_key_evolution_prized_probability", "belief_prize"),
            ("opp_key_energy_prized_probability", "belief_prize"),
            ("opp_gust_card_prized_probability", "belief_prize"),
            ("us_search_basic_target_available_probability", "belief_search"),
            ("us_search_evolution_target_available_probability", "belief_search"),
            ("us_search_energy_target_available_probability", "belief_search"),
            ("us_search_main_attacker_available_probability", "belief_search"),
            ("us_search_pivot_available_probability", "belief_search"),
            ("us_search_gust_target_available_probability", "belief_search"),
            ("opp_archetype_fast_aggro_probability", "belief_archetype"),
            ("opp_archetype_stage2_setup_probability", "belief_archetype"),
            ("opp_archetype_control_probability", "belief_archetype"),
            ("opp_archetype_single_prize_probability", "belief_archetype"),
            ("opp_archetype_big_basic_probability", "belief_archetype"),
            ("opp_archetype_energy_accel_probability", "belief_archetype"),
            ("opp_archetype_spread_damage_probability", "belief_archetype"),
            ("opp_archetype_status_lock_probability", "belief_archetype"),
            ("opp_archetype_unknown_probability", "belief_archetype"),
            ("opp_likely_setting_up_big_attacker_probability", "belief_plan"),
            ("opp_likely_trying_to_gust_bench_probability", "belief_plan"),
            ("opp_likely_trying_to_deck_us_out_probability", "belief_plan"),
            ("opp_likely_trying_to_stall_probability", "belief_plan"),
            ("opp_likely_trying_to_trade_single_prizers_probability", "belief_plan"),
            ("opp_likely_trying_to_race_prizes_probability", "belief_plan"),
            ("opp_likely_preserving_energy_probability", "belief_plan"),
            ("opp_likely_sacrificing_active_probability", "belief_plan"),
            ("if_bench_low_hp_pokemon_opp_can_gust_ko_probability", "belief_response"),
            ("if_promote_active_opp_can_ko_probability", "belief_response"),
            ("if_leave_active_damaged_opp_can_finish_probability", "belief_response"),
            ("if_attach_energy_to_active_energy_lost_next_turn_probability", "belief_response"),
            ("if_play_stadium_opp_can_bump_probability", "belief_response"),
            ("if_take_prize_opp_return_ko_probability", "belief_response"),
            ("if_do_not_ko_opp_active_opp_can_snowball_probability", "belief_response"),
        )
    )

    return tuple(specs)


def _build_action_specs() -> tuple[FeatureSpec, ...]:
    specs: list[FeatureSpec] = [
        _spec("action_index", "action_raw", KIND_RAW, -1.0),
        _spec("action_select_type", "action_raw", KIND_RAW, -1.0),
        _spec("action_context", "action_raw", KIND_RAW, -1.0),
        _spec("action_raw_type", "action_raw", KIND_RAW, -1.0),
        _spec("action_is_known", "action_kind", KIND_DERIVED),
        _spec("action_is_unknown", "action_kind", KIND_DERIVED),
        _spec("action_has_card_id", "action_target", KIND_MASK),
        _spec("action_card_id", "action_target", KIND_RAW, -1.0),
        _spec("action_has_target_slot", "action_target", KIND_MASK),
        _spec("action_target_slot_id", "action_target", KIND_RAW, -1.0),
        _spec("action_has_source_slot", "action_target", KIND_MASK),
        _spec("action_source_slot_id", "action_target", KIND_RAW, -1.0),
        _spec("action_target_exists", "action_target", KIND_MASK),
        _spec("action_targets_active", "action_target", KIND_DERIVED),
        _spec("action_targets_bench", "action_target", KIND_DERIVED),
        _spec("action_targets_hand", "action_target", KIND_DERIVED),
        _spec("action_targets_discard", "action_target", KIND_DERIVED),
        _spec("action_targets_prize", "action_target", KIND_DERIVED),
        _spec("action_targets_energy", "action_target", KIND_DERIVED),
        _spec("action_target_hp", "action_target", KIND_DERIVED),
        _spec("action_target_max_hp", "action_target", KIND_DERIVED),
        _spec("action_target_hp_ratio", "action_target", KIND_DERIVED),
        _spec("action_target_energy_count", "action_target", KIND_DERIVED),
        _spec("action_target_best_attack_damage", "action_target", KIND_DERIVED),
        _spec("action_target_energy_shortfall_best_attack", "action_target", KIND_DERIVED),
        _spec("action_target_has_tool", "action_target", KIND_DERIVED),
        _spec("action_would_consume_manual_energy_attach", "action_cost", KIND_DERIVED),
        _spec("action_would_consume_supporter", "action_cost", KIND_DERIVED),
        _spec("action_would_consume_retreat", "action_cost", KIND_DERIVED),
        _spec("action_would_consume_tool_slot", "action_cost", KIND_DERIVED),
        _spec("action_would_end_turn", "action_cost", KIND_DERIVED),
        _spec("action_would_attack", "action_outcome", KIND_DERIVED),
        _spec("action_would_attach_tool", "action_outcome", KIND_DERIVED),
        _spec("action_would_take_prize", "action_outcome", KIND_DERIVED),
        _spec("action_would_ko_opp_active", "action_outcome", KIND_DERIVED),
        _spec("action_would_improve_hand", "action_outcome", KIND_DERIVED),
        _spec("action_would_develop_board", "action_outcome", KIND_DERIVED),
        _spec("action_would_increase_energy_in_play", "action_outcome", KIND_DERIVED),
        _spec("action_would_reduce_threat", "action_outcome", KIND_DERIVED),
    ]

    for kind in ActionKind:
        specs.append(_spec(f"action_kind_{kind.value}", "action_kind", KIND_DERIVED))

    for category in CARD_CATEGORIES:
        specs.append(_spec(f"action_card_is_{category}", "action_card", KIND_DERIVED))

    for energy_type in ENERGY_TYPES:
        specs.append(_spec(f"action_card_energy_{energy_type}", "action_card", KIND_DERIVED))

    for tag in EFFECT_TAGS:
        specs.append(_spec(f"action_card_has_{tag}_effect", "action_effect", KIND_DERIVED))
        specs.append(_spec(f"action_enables_{tag}", "action_effect", KIND_DERIVED))

    # v2 modeled block (Iteration 2): estimates, never legality (addendum §1).
    specs.extend(
        (
            _spec("action_modeled_prize_yield", "modeled", KIND_DERIVED),
            _spec("action_modeled_prize_modifier_present", "modeled", KIND_DERIVED),
            _spec("action_modeled_wins_by_prizes", "modeled", KIND_DERIVED),
            _spec("action_modeled_would_ko_est", "modeled", KIND_DERIVED),
            _spec("action_modeled_damage_vs_opp_est", "modeled", KIND_DERIVED),
            _spec("action_modeled_damage_is_variable", "modeled", KIND_DERIVED),
            _spec("action_modeled_target_ready_exact", "modeled", KIND_DERIVED),
            _spec("action_modeled_target_ready_optimistic", "modeled", KIND_DERIVED),
            _spec("action_modeled_target_uncertain", "modeled", KIND_DERIVED),
            _spec("action_modeled_target_shortfall_lower", "modeled", KIND_DERIVED),
            _spec("action_modeled_target_shortfall_upper", "modeled", KIND_DERIVED),
        )
    )

    return tuple(specs)


STATE_FEATURE_SPECS = _build_state_specs()
BELIEF_FEATURE_SPECS = _build_belief_specs()
ACTION_FEATURE_SPECS = _build_action_specs()


def state_feature_names() -> tuple[str, ...]:
    return tuple(spec.name for spec in STATE_FEATURE_SPECS)


def belief_feature_names() -> tuple[str, ...]:
    return tuple(spec.name for spec in BELIEF_FEATURE_SPECS)


def action_feature_names() -> tuple[str, ...]:
    return tuple(spec.name for spec in ACTION_FEATURE_SPECS)


def all_feature_names() -> tuple[str, ...]:
    return tuple(spec.name for spec in all_feature_specs())


def all_feature_specs() -> tuple[FeatureSpec, ...]:
    return STATE_FEATURE_SPECS + BELIEF_FEATURE_SPECS + ACTION_FEATURE_SPECS


def specs_by_name(specs: Sequence[FeatureSpec]) -> dict[str, FeatureSpec]:
    return {spec.name: spec for spec in specs}


def vectorize_features(values: Mapping[str, float], specs: Sequence[FeatureSpec]) -> tuple[float, ...]:
    """Return values in registry order, using each spec default when absent."""
    return tuple(float(values.get(spec.name, spec.default)) for spec in specs)


def load_feature_names(path: str | Path) -> tuple[str, ...]:
    """Load an ordered feature-name list from a text file.

    Blank lines and ``#`` comments are ignored. The file only chooses a subset
    and order from the registry; it does not define new feature names.
    """
    names: list[str] = []
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        name = raw_line.partition("#")[0].strip()
        if name:
            names.append(name)
    return tuple(names)


def load_vector_spec(state_path: str | Path, action_path: str | Path) -> VectorSpec:
    return VectorSpec(
        state_names=load_feature_names(state_path),
        action_names=load_feature_names(action_path),
    )


def build_feature_vector(
    values: Mapping[str, float],
    names: Sequence[str],
    specs: Sequence[FeatureSpec],
    *,
    strict: bool = True,
) -> FeatureVector:
    selected_names = tuple(names)
    _validate_selected_names(selected_names, specs, "feature")
    spec_map = specs_by_name(specs)
    missing = tuple(name for name in selected_names if name not in values)
    if strict and missing:
        raise ValueError(f"missing feature values: {', '.join(missing[:20])}")
    return FeatureVector(
        names=selected_names,
        values=tuple(float(values.get(name, spec_map[name].default)) for name in selected_names),
    )


def _validate_selected_names(
    names: Sequence[str],
    specs: Sequence[FeatureSpec],
    label: str,
) -> None:
    selected_names = tuple(names)
    duplicates = sorted({name for name in selected_names if selected_names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate {label} feature names: {', '.join(duplicates[:20])}")

    known = {spec.name for spec in specs}
    unknown = sorted(name for name in selected_names if name not in known)
    if unknown:
        raise ValueError(f"unknown {label} feature names: {', '.join(unknown[:20])}")


def validate_feature_specs(specs: Sequence[FeatureSpec] | None = None) -> None:
    """Raise ValueError if the registry contains duplicate or misplaced specs."""
    selected = tuple(specs) if specs is not None else all_feature_specs()
    names = [spec.name for spec in selected]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate feature names: {', '.join(duplicates[:20])}")

    for spec in selected:
        if not spec.name:
            raise ValueError("feature name cannot be empty")
        if spec.kind not in VALID_KINDS:
            raise ValueError(f"{spec.name} has invalid kind {spec.kind!r}")
        if not spec.group:
            raise ValueError(f"{spec.name} has empty group")
        if spec.kind != KIND_BELIEF and spec.name.endswith(("_probability", "_expected_count")):
            raise ValueError(f"{spec.name} looks like a belief feature but has kind {spec.kind!r}")

    for spec in STATE_FEATURE_SPECS:
        if spec.kind == KIND_BELIEF:
            raise ValueError(f"belief feature leaked into state specs: {spec.name}")
        if not spec.name.startswith(ALLOWED_STATE_PREFIXES):
            raise ValueError(f"state feature has unsupported prefix: {spec.name}")

    for spec in BELIEF_FEATURE_SPECS:
        if spec.kind != KIND_BELIEF:
            raise ValueError(f"belief spec must have belief kind: {spec.name}")

    for spec in ACTION_FEATURE_SPECS:
        if spec.kind == KIND_BELIEF:
            raise ValueError(f"belief feature leaked into action specs: {spec.name}")
        if not spec.name.startswith("action_"):
            raise ValueError(f"action feature has unsupported prefix: {spec.name}")


__all__ = [
    "ACTION_FEATURE_SPECS",
    "BELIEF_FEATURE_SPECS",
    "KIND_BELIEF",
    "KIND_DEBUG",
    "KIND_DERIVED",
    "KIND_MASK",
    "KIND_RAW",
    "STATE_FEATURE_SPECS",
    "FeatureSpec",
    "FeatureVector",
    "VectorSpec",
    "action_feature_names",
    "all_feature_names",
    "all_feature_specs",
    "belief_feature_names",
    "build_feature_vector",
    "load_feature_names",
    "load_vector_spec",
    "specs_by_name",
    "state_feature_names",
    "validate_feature_specs",
    "vectorize_features",
]
