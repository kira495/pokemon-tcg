"""Computed feature values for snapshots and legal actions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .actions import ActionKind, ActionOption
from .card_db import best_damage, parse_damage
from .models import (
    CardDefinition,
    CardInstance,
    GameSnapshot,
    PlayerSnapshot,
    PokemonInPlay,
    StatusCondition,
)
from .payability import (
    attack_readiness,
    base_prize_worth,
    energy_supply,
    modeled_damage_vs,
)
from .state import AREA_ACTIVE, AREA_BENCH, AREA_HAND, target_from_option


LEGACY_ENERGY_CARD_ID = 12  # prize-modifier Special Energy (see special_energy.py)


AREA_DISCARD = 6
AREA_PRIZE = 7


def build_state_feature_values(
    snapshot: GameSnapshot,
    legal_actions: tuple[ActionOption, ...],
    cards: Mapping[int, CardDefinition],
) -> dict[str, float]:
    """Compute factual v1 state feature values."""
    us = snapshot.us
    opp = snapshot.opponent
    us_active = us.active
    opp_active = opp.active

    values: dict[str, float] = {
        "is_us_turn": _bool(snapshot.active_player == us.index),
        "turn_number": float(snapshot.turn),
        "turn_action_count": float(snapshot.turn_usage.turn_action_count),
        "us_prizes_left": float(us.prizes_left),
        "opp_prizes_left": float(opp.prizes_left),
        "delta_prizes_left": float(us.prizes_left - opp.prizes_left),
        "us_deck_count": float(us.deck_count),
        "opp_deck_count": float(opp.deck_count),
        "delta_deck_count": float(us.deck_count - opp.deck_count),
        "us_hand_count": float(us.hand_count),
        "opp_hand_count": float(opp.hand_count),
        "delta_hand_count": float(us.hand_count - opp.hand_count),
        "us_bench_count": float(us.bench_count),
        "opp_bench_count": float(opp.bench_count),
        "delta_bench_count": float(us.bench_count - opp.bench_count),
        "us_bench_open_slots": float(us.bench_available_slots),
        "opp_bench_open_slots": float(opp.bench_available_slots),
        "us_energy_attached_this_turn": _bool(snapshot.turn_usage.energy_attached),
        "us_supporter_played_this_turn": _bool(snapshot.turn_usage.supporter_played),
        "us_stadium_played_this_turn": _bool(snapshot.turn_usage.stadium_played),
        "us_retreat_used_this_turn": _bool(snapshot.turn_usage.retreated),
    }

    values.update(_active_features("us", us_active, opp_active, cards, legal_actions))
    values.update(_active_features("opp", opp_active, us_active, cards, ()))
    values.update(
        {
            "delta_active_hp": values["us_active_hp"] - values["opp_active_hp"],
            "delta_active_damage": values["us_active_damage"] - values["opp_active_damage"],
            "delta_active_energy_count": values["us_active_energy_count"]
            - values["opp_active_energy_count"],
            "us_bench_attack_ready_count": float(_bench_attack_ready_count(us, cards)),
            "us_bench_can_attack_next_turn_count": float(_bench_can_attack_next_turn_count(us, cards)),
            "us_total_energy_in_play": float(_energy_in_play(us)),
            "opp_total_energy_in_play": float(_energy_in_play(opp)),
            "us_tool_attached_count": float(_tool_count(us)),
            "opp_tool_attached_count": float(_tool_count(opp)),
            "us_tool_open_slots_count": float(_tool_open_slots(us)),
        }
    )
    values["delta_total_energy_in_play"] = (
        values["us_total_energy_in_play"] - values["opp_total_energy_in_play"]
    )
    values["delta_active_best_attack_damage"] = (
        values["us_active_best_attack_damage"] - values["opp_active_best_attack_damage"]
    )

    action_card_cache = {action.index: _action_card(cards, snapshot, action) for action in legal_actions}
    values.update(_legal_action_features(legal_actions, action_card_cache))
    values.update(_hand_features(us.hand_cards, cards))
    values.update(_status_and_combat_v2_features("us", us, opp, cards))
    values.update(_status_and_combat_v2_features("opp", opp, us, cards))
    values.update(_heuristic_gate_features(values))
    return values


def _heuristic_gate_features(values: Mapping[str, float]) -> dict[str, float]:
    """HEURISTIC composite gates transcribed from the v1 predictor's internals
    (policy.py _main_priority), exposed as named state features so joint
    interactions can reference them. Classification: HEURISTIC — these are
    inherited v1 policy judgments, not facts; teacher-trained models ablate
    them (roadmap D.2 step 5b).
    """
    hand_is_bad = 1.0 if values["us_hand_count"] <= 3 else 0.0
    opponent_lethal = values["opp_active_best_attack_is_lethal"]
    board_wipe_risk = 1.0 if opponent_lethal and values["us_bench_count"] <= 0 else 0.0
    ready_backup = values["us_bench_attack_ready_count"] > 0
    near_backup = (
        values["us_bench_can_attack_next_turn_count"] > values["us_bench_attack_ready_count"]
        and values["us_hand_energy_count"] > 0
    )
    backup_needed = 1.0 if opponent_lethal and not (ready_backup or near_backup) else 0.0
    setup_needed = max(
        hand_is_bad,
        0.0 if values["us_can_attack"] else 1.0,
        backup_needed,
    )
    return {
        "us_hand_is_bad": hand_is_bad,
        "us_board_wipe_risk": board_wipe_risk,
        "us_backup_needed": backup_needed,
        "us_setup_needed": setup_needed,
    }


def build_action_feature_values(
    snapshot: GameSnapshot,
    action: ActionOption,
    cards: Mapping[int, CardDefinition],
) -> dict[str, float]:
    """Compute factual v1 action feature values for one legal CABT option."""
    raw = action.raw
    card = _action_card(cards, snapshot, action)
    target = target_from_option(snapshot, raw)
    target_best_damage = _active_best_damage(target, cards)
    target_energy_shortfall = _energy_shortfall_best_attack(target, cards)
    area = _optional_int(raw.get("area"))
    in_play_area = _optional_int(raw.get("inPlayArea"))
    target_area = in_play_area if in_play_area is not None else area
    target_slot = _optional_int(raw.get("inPlayIndex", raw.get("index")))
    is_attack = action.kind == ActionKind.ATTACK
    attack_damage = _active_best_damage(snapshot.us.active, cards) if is_attack else 0
    ko_active = bool(is_attack and snapshot.opponent.active and attack_damage >= snapshot.opponent.active.hp)

    values: dict[str, float] = {
        "action_index": float(action.index),
        "action_select_type": _float_or_default(action.select_type),
        "action_context": _float_or_default(action.context),
        "action_raw_type": _float_or_default(action.raw_type),
        "action_is_known": _bool(action.kind != ActionKind.UNKNOWN),
        "action_is_unknown": _bool(action.kind == ActionKind.UNKNOWN),
        "action_has_card_id": _bool(card is not None),
        "action_card_id": float(card.card_id if card else -1),
        "action_has_target_slot": _bool(target_slot is not None),
        "action_target_slot_id": _float_or_default(target_slot),
        "action_target_exists": _bool(target is not None),
        "action_targets_active": _bool(target_area == AREA_ACTIVE),
        "action_targets_bench": _bool(target_area == AREA_BENCH),
        "action_targets_hand": _bool(area == AREA_HAND),
        "action_targets_discard": _bool(area == AREA_DISCARD),
        "action_targets_prize": _bool(area == AREA_PRIZE),
        "action_targets_energy": _bool(
            action.kind
            in {
                ActionKind.SELECT_ENERGY,
                ActionKind.DISCARD_ENERGY,
                ActionKind.MOVE_ENERGY_EFFECT,
                ActionKind.RETURN_ENERGY_TO_HAND,
            }
        ),
        "action_target_hp": float(target.hp if target else 0),
        "action_target_max_hp": float(target.max_hp if target else 0),
        "action_target_hp_ratio": _hp_ratio(target),
        "action_target_energy_count": float(target.energy_count if target else 0),
        "action_target_best_attack_damage": float(target_best_damage),
        "action_target_energy_shortfall_best_attack": float(target_energy_shortfall),
        "action_target_has_tool": _bool(bool(target and target.tools)),
        "action_would_end_turn": _bool(action.kind == ActionKind.END_TURN),
        "action_would_attack": _bool(is_attack),
        "action_would_take_prize": _bool(ko_active),
        "action_would_ko_opp_active": _bool(ko_active),
        "action_would_reduce_threat": _bool(ko_active or action.kind == ActionKind.RETREAT),
    }

    for kind in ActionKind:
        values[f"action_kind_{kind.value}"] = _bool(action.kind == kind)

    values.update(_action_card_type_features(card))
    values.update(_action_card_effect_features(card))

    card_is_energy = bool(card and card.is_energy)
    card_is_tool = bool(card and card.is_tool)
    improves_hand = any(
        values.get(name, 0.0)
        for name in (
            "action_card_has_draw_effect",
            "action_card_has_search_effect",
            "action_card_has_search_pokemon_effect",
            "action_card_has_search_energy_effect",
        )
    )
    develops_board = action.kind in {
        ActionKind.SETUP_BENCH,
        ActionKind.PICK_TO_BENCH,
        ActionKind.CARD_TO_POKEMON,
        ActionKind.EFFECT_EVOLVE,
        ActionKind.EVOLUTION_EFFECT_CARD,
        ActionKind.PLAY_FOSSIL_AS_POKEMON,
    } or bool(
        (action.kind == ActionKind.PLAY_CARD and card and card.is_basic_pokemon)
        or (action.kind == ActionKind.ATTACH_ENERGY and (card_is_energy or card_is_tool))
    )

    values.update(_modeled_action_features(snapshot, action, cards, target, is_attack))
    values.update(
        {
            "action_would_consume_manual_energy_attach": _bool(
                action.kind == ActionKind.ATTACH_ENERGY and card_is_energy
            ),
            "action_would_consume_supporter": _bool(
                action.kind == ActionKind.PLAY_CARD and bool(card and card.is_supporter)
            ),
            "action_would_consume_retreat": _bool(action.kind == ActionKind.RETREAT),
            "action_would_consume_tool_slot": _bool(
                action.kind == ActionKind.ATTACH_ENERGY and card_is_tool
            ),
            "action_would_attach_tool": _bool(action.kind == ActionKind.ATTACH_ENERGY and card_is_tool),
            "action_would_improve_hand": _bool(improves_hand),
            "action_would_develop_board": _bool(develops_board),
            "action_would_increase_energy_in_play": _bool(
                action.kind == ActionKind.ATTACH_ENERGY and card_is_energy
            ),
        }
    )
    return values


def _status_and_combat_v2_features(
    side: str,
    player: PlayerSnapshot,
    opposing: PlayerSnapshot,
    cards: Mapping[int, CardDefinition],
) -> dict[str, float]:
    """v2 factual + modeled features (Iteration 2).

    ``modeled_*`` values are hypothetical-readiness estimates from the
    payability model; they never override CABT legality (addendum §1). The
    legality fact for "can we attack right now" remains ``us_can_attack``.
    """
    active = player.active
    active_card = cards.get(active.card_id) if active else None
    opposing_card = (
        cards.get(opposing.active.card_id) if opposing.active else None
    )

    values: dict[str, float] = {}

    # Status conditions: RAW facts (player-level flags refer to the active).
    for condition in StatusCondition:
        values[f"{side}_active_is_{condition.value}"] = _bool(condition in player.statuses)
    values[f"{side}_active_has_any_status"] = _bool(bool(player.statuses))
    values[f"{side}_active_status_count"] = float(len(player.statuses))

    # Retreat: DERIVED_EXACT base cost; payable when the guaranteed supply
    # covers a colorless-only cost of that size.
    retreat_cost = float(active_card.retreat or 0) if active_card else 0.0
    values[f"{side}_active_retreat_cost"] = retreat_cost
    if active is not None:
        guaranteed_units = len(energy_supply(active, cards).pessimistic)
        values[f"{side}_active_can_pay_retreat"] = _bool(guaranteed_units >= retreat_cost)
    else:
        values[f"{side}_active_can_pay_retreat"] = 0.0

    # Prize value: DERIVED_EXACT from the rule class (Mega ex = 3, ex = 2).
    values[f"{side}_active_prize_value"] = float(base_prize_worth(active_card))

    # Tri-state payability (uncertain never collapses to ready).
    readiness = attack_readiness(active, cards)
    values[f"{side}_modeled_active_attack_ready_exact"] = _bool(readiness.ready_exact)
    values[f"{side}_modeled_active_attack_ready_optimistic"] = _bool(readiness.ready_optimistic)
    values[f"{side}_modeled_active_payability_uncertain"] = _bool(readiness.uncertain)
    values[f"{side}_modeled_active_shortfall_lower"] = float(readiness.shortfall_lower)
    values[f"{side}_modeled_active_shortfall_upper"] = float(readiness.shortfall_upper)

    # Weakness/resistance adjusted damage: DERIVED_ESTIMATED with companion flag.
    damage, is_variable = modeled_damage_vs(active_card, opposing_card)
    values[f"{side}_modeled_active_damage_vs_opposing_est"] = float(damage)
    values[f"{side}_modeled_active_damage_is_variable"] = _bool(is_variable)
    values[f"{side}_modeled_active_attack_is_lethal_est"] = _bool(
        bool(
            active
            and opposing.active
            and readiness.ready_optimistic
            and damage >= opposing.active.hp
        )
    )
    return values


def _active_features(
    side: str,
    active: PokemonInPlay | None,
    opposing_active: PokemonInPlay | None,
    cards: Mapping[int, CardDefinition],
    legal_actions: tuple[ActionOption, ...],
) -> dict[str, float]:
    damage = _active_best_damage(active, cards)
    shortfall = _energy_shortfall_best_attack(active, cards)
    can_attack = side == "opp" or any(action.kind == ActionKind.ATTACK for action in legal_actions)
    lethal = bool(can_attack and opposing_active and damage >= opposing_active.hp)
    return {
        f"{side}_active_hp": float(active.hp if active else 0),
        f"{side}_active_max_hp": float(active.max_hp if active else 0),
        f"{side}_active_damage": float(active.damage if active else 0),
        f"{side}_active_hp_ratio": _hp_ratio(active),
        f"{side}_active_energy_count": float(active.energy_count if active else 0),
        f"{side}_active_best_attack_damage": float(damage),
        f"{side}_active_energy_shortfall_best_attack": float(shortfall),
        f"{side}_active_attack_damage_shortfall_to_ko": float(
            max(0, (opposing_active.hp if opposing_active else 0) - damage)
        ),
        f"{side}_active_best_attack_is_lethal": _bool(lethal),
        f"{side}_active_has_tool": _bool(bool(active and active.tools)),
    }


def _legal_action_features(
    legal_actions: tuple[ActionOption, ...],
    action_cards: Mapping[int, CardDefinition | None],
) -> dict[str, float]:
    values = {
        "us_can_attach_energy_this_turn": 0.0,
        "us_can_play_supporter_this_turn": 0.0,
        "us_can_play_stadium_this_turn": 0.0,
        "us_can_retreat_this_turn": 0.0,
        "us_can_attack": 0.0,
        "us_can_play_card": 0.0,
        "us_can_use_ability": 0.0,
        "us_can_end_turn": 0.0,
    }
    for action in legal_actions:
        card = action_cards.get(action.index)
        if action.kind == ActionKind.ATTACH_ENERGY and card and card.is_energy:
            values["us_can_attach_energy_this_turn"] = 1.0
        elif action.kind == ActionKind.RETREAT:
            values["us_can_retreat_this_turn"] = 1.0
        elif action.kind == ActionKind.ATTACK:
            values["us_can_attack"] = 1.0
        elif action.kind == ActionKind.PLAY_CARD:
            values["us_can_play_card"] = 1.0
            if card and card.is_supporter:
                values["us_can_play_supporter_this_turn"] = 1.0
            if card and card.is_stadium:
                values["us_can_play_stadium_this_turn"] = 1.0
        elif action.kind == ActionKind.USE_ABILITY:
            values["us_can_use_ability"] = 1.0
        elif action.kind == ActionKind.END_TURN:
            values["us_can_end_turn"] = 1.0
    return values


def _hand_features(
    hand: tuple[CardInstance, ...],
    cards: Mapping[int, CardDefinition],
) -> dict[str, float]:
    values = {
        "us_hand_energy_count": 0.0,
        "us_hand_basic_pokemon_count": 0.0,
        "us_hand_item_count": 0.0,
        "us_hand_supporter_count": 0.0,
        "us_hand_stadium_count": 0.0,
        "us_hand_tool_count": 0.0,
        "us_hand_draw_effect_count": 0.0,
        "us_hand_search_effect_count": 0.0,
        "us_hand_search_pokemon_effect_count": 0.0,
        "us_hand_search_energy_effect_count": 0.0,
        "us_hand_switch_self_effect_count": 0.0,
        "us_hand_gust_opponent_effect_count": 0.0,
        "us_hand_attach_energy_effect_count": 0.0,
        "us_hand_hand_refresh_effect_count": 0.0,
        "us_hand_heal_effect_count": 0.0,
    }
    for instance in hand:
        card = cards.get(instance.card_id)
        if card is None:
            continue
        values["us_hand_energy_count"] += _bool(card.is_energy)
        values["us_hand_basic_pokemon_count"] += _bool(card.is_basic_pokemon)
        values["us_hand_item_count"] += _bool(card.is_item)
        values["us_hand_supporter_count"] += _bool(card.is_supporter)
        values["us_hand_stadium_count"] += _bool(card.is_stadium)
        values["us_hand_tool_count"] += _bool(card.is_tool)
        tags = _effect_tags(card)
        for tag in (
            "draw",
            "search",
            "search_pokemon",
            "search_energy",
            "switch_self",
            "gust_opponent",
            "attach_energy",
            "hand_refresh",
            "heal",
        ):
            values[f"us_hand_{tag}_effect_count"] += _bool(tag in tags)
    return values


def _modeled_action_features(
    snapshot: GameSnapshot,
    action: ActionOption,
    cards: Mapping[int, CardDefinition],
    target: PokemonInPlay | None,
    is_attack: bool,
) -> dict[str, float]:
    """v2 modeled action features: estimates only, never legality (addendum §1)."""
    us_active_card = cards.get(snapshot.us.active.card_id) if snapshot.us.active else None
    opp_active = snapshot.opponent.active
    opp_active_card = cards.get(opp_active.card_id) if opp_active else None

    damage, is_variable = (
        modeled_damage_vs(us_active_card, opp_active_card) if is_attack else (0, False)
    )
    would_ko_est = bool(is_attack and opp_active and damage >= opp_active.hp)
    prize_yield = base_prize_worth(opp_active_card) if would_ko_est else 0
    # Prize modifiers (Legacy Energy on the KO target) are flagged, not summed:
    # the modifier is once-per-game and match-state dependent (ESTIMATED).
    modifier_present = bool(
        would_ko_est
        and opp_active is not None
        and LEGACY_ENERGY_CARD_ID in tuple(opp_active.energies)
    )
    wins_by_prizes = bool(
        would_ko_est and prize_yield >= snapshot.opponent.prizes_left
    )

    values: dict[str, float] = {
        "action_modeled_prize_yield": float(prize_yield),
        "action_modeled_prize_modifier_present": _bool(modifier_present),
        "action_modeled_wins_by_prizes": _bool(wins_by_prizes),
        "action_modeled_would_ko_est": _bool(would_ko_est),
        "action_modeled_damage_vs_opp_est": float(damage),
        "action_modeled_damage_is_variable": _bool(is_variable),
    }

    readiness = attack_readiness(target, cards)
    values["action_modeled_target_ready_exact"] = _bool(readiness.ready_exact)
    values["action_modeled_target_ready_optimistic"] = _bool(readiness.ready_optimistic)
    values["action_modeled_target_uncertain"] = _bool(readiness.uncertain)
    values["action_modeled_target_shortfall_lower"] = float(readiness.shortfall_lower)
    values["action_modeled_target_shortfall_upper"] = float(readiness.shortfall_upper)
    return values


def _action_card_type_features(card: CardDefinition | None) -> dict[str, float]:
    return {
        "action_card_is_pokemon": _bool(bool(card and card.is_pokemon)),
        "action_card_is_basic_pokemon": _bool(bool(card and card.is_basic_pokemon)),
        "action_card_is_evolution": _bool(bool(card and (card.is_stage1 or card.is_stage2))),
        "action_card_is_energy": _bool(bool(card and card.is_energy)),
        "action_card_is_basic_energy": _bool(bool(card and card.is_basic_energy)),
        "action_card_is_special_energy": _bool(bool(card and card.is_special_energy)),
        "action_card_is_trainer": _bool(bool(card and card.is_trainer)),
        "action_card_is_item": _bool(bool(card and card.is_item)),
        "action_card_is_supporter": _bool(bool(card and card.is_supporter)),
        "action_card_is_stadium": _bool(bool(card and card.is_stadium)),
        "action_card_is_tool": _bool(bool(card and card.is_tool)),
    }


def _action_card_effect_features(card: CardDefinition | None) -> dict[str, float]:
    tags = _effect_tags(card)
    values: dict[str, float] = {}
    for tag in (
        "draw",
        "search",
        "search_pokemon",
        "search_energy",
        "switch_self",
        "gust_opponent",
        "attach_energy",
        "hand_refresh",
        "discard_cost",
        "heal",
        "tool_removal",
    ):
        values[f"action_card_has_{tag}_effect"] = _bool(tag in tags)
    return values


def resolve_action_card(
    cards: Mapping[int, CardDefinition],
    snapshot: GameSnapshot,
    action: ActionOption,
) -> CardDefinition | None:
    """Public name for the card definition a legal option refers to, if any."""
    return _action_card(cards, snapshot, action)


def _action_card(
    cards: Mapping[int, CardDefinition],
    snapshot: GameSnapshot,
    action: ActionOption,
) -> CardDefinition | None:
    raw = action.raw
    for key in ("cardId", "cardID", "id"):
        if raw.get(key) is not None:
            return cards.get(int(raw[key]))

    area = _optional_int(raw.get("area"))
    index = _optional_int(raw.get("index"))
    player_index = _optional_int(raw.get("playerIndex"))
    if (
        area == AREA_HAND
        and index is not None
        and (player_index is None or player_index == snapshot.us.index)
        and 0 <= index < len(snapshot.us.hand_cards)
    ):
        return cards.get(snapshot.us.hand_cards[index].card_id)

    if (
        action.kind in {ActionKind.PLAY_CARD, ActionKind.ATTACH_ENERGY, ActionKind.CARD_TO_POKEMON}
        and index is not None
        and 0 <= index < len(snapshot.us.hand_cards)
    ):
        return cards.get(snapshot.us.hand_cards[index].card_id)
    return None


def _active_best_damage(active: PokemonInPlay | None, cards: Mapping[int, CardDefinition]) -> int:
    return best_damage(cards.get(active.card_id)) if active else 0


def _bench_attack_ready_count(player: PlayerSnapshot, cards: Mapping[int, CardDefinition]) -> int:
    return sum(
        1
        for pokemon in player.bench
        if _active_best_damage(pokemon, cards) > 0
        and _energy_shortfall_best_attack(pokemon, cards) <= 0
    )


def _bench_can_attack_next_turn_count(player: PlayerSnapshot, cards: Mapping[int, CardDefinition]) -> int:
    return sum(
        1
        for pokemon in player.bench
        if _active_best_damage(pokemon, cards) > 0
        and _energy_shortfall_best_attack(pokemon, cards) <= 1
    )


def _energy_shortfall_best_attack(
    active: PokemonInPlay | None,
    cards: Mapping[int, CardDefinition],
) -> int:
    if not active:
        return 0
    card = cards.get(active.card_id)
    if not card or not card.attacks:
        return 0
    damaging_costs = [
        attack.energy_cost.total
        for attack in card.attacks
        if parse_damage(attack.damage) == best_damage(card)
    ]
    if not damaging_costs:
        return 0
    return max(0, min(damaging_costs) - active.energy_count)


def _effect_tags(card: CardDefinition | None) -> frozenset[str]:
    if card is None:
        return frozenset()
    tags: set[str] = set()
    for effect in card.effects:
        tags.update(effect.tags)
        tags.add(effect.kind.value)
    for attack in card.attacks:
        for effect in attack.effects:
            tags.update(effect.tags)
            tags.add(effect.kind.value)
    return frozenset(tags)


def _energy_in_play(player: PlayerSnapshot) -> int:
    return sum(pokemon.energy_count for pokemon in _all_pokemon(player))


def _tool_count(player: PlayerSnapshot) -> int:
    return sum(len(pokemon.tools) for pokemon in _all_pokemon(player))


def _tool_open_slots(player: PlayerSnapshot) -> int:
    return sum(1 for pokemon in _all_pokemon(player) if not pokemon.tools)


def _all_pokemon(player: PlayerSnapshot) -> tuple[PokemonInPlay, ...]:
    return tuple(pokemon for pokemon in (player.active, *player.bench) if pokemon is not None)


def _hp_ratio(pokemon: PokemonInPlay | None) -> float:
    if not pokemon or pokemon.max_hp <= 0:
        return 0.0
    return max(0.0, min(1.0, pokemon.hp / pokemon.max_hp))


def _optional_int(value: Any) -> int | None:
    return int(value) if value is not None else None


def _float_or_default(value: Any, default: float = -1.0) -> float:
    return float(default if value is None else value)


def _bool(value: bool) -> float:
    return 1.0 if value else 0.0


__all__ = [
    "build_action_feature_values",
    "build_state_feature_values",
    "resolve_action_card",
]
