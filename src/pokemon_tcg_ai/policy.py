"""Reusable action scoring policies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from .actions import (
    CONTEXT_CHOOSE_NEW_ACTIVE,
    CONTEXT_CHOOSE_PRIZE,
    CONTEXT_CARD_DISCARD_COST,
    CONTEXT_DISCARD_ENERGY,
    CONTEXT_EVOLUTION_EFFECT_CARD,
    CONTEXT_EVOLUTION_EFFECT_SOURCE,
    CONTEXT_RECOVER_FROM_DISCARD,
    CONTEXT_SETUP_ACTIVE,
    CONTEXT_SETUP_BENCH,
    CONTEXT_SWITCH,
    CONTEXT_TO_BENCH,
    ActionKind,
    ActionOption,
)
from .features import build_action_feature_values, build_state_feature_values
from .features_registry import FeatureVector, VectorSpec
from .models import CardDefinition, GameSnapshot


CONTEXT_TO_HAND = 6
CONTEXT_DISCARD = 30
CONTEXT_ATTACH_FROM = 31

Score = tuple[float, ...]


class Predictor(Protocol):
    def predict(self, state: FeatureVector, action: FeatureVector) -> Score:
        ...


@dataclass(frozen=True)
class ActionScore:
    action: ActionOption
    score: Score
    reasons: tuple[str, ...]

    def to_debug_dict(self) -> dict:
        return {
            "index": self.action.index,
            "kind": self.action.kind.value,
            "score": self.score,
            "reasons": self.reasons,
            "select_type": self.action.select_type,
            "context": self.action.context,
            "raw_type": self.action.raw_type,
            "raw": dict(self.action.raw),
        }


class LexicographicPriorityPredictor:
    """Small v1 policy that ranks legal actions by explicit priority tuples."""

    def predict(self, state: FeatureVector, action: FeatureVector) -> Score:
        if self._is_choose_prize_context(action):
            return (self._forced_action_priority(action),)
        if self._is_discard_context(action):
            return self._discard_priority(state, action)
        if self._is_energy_discard_context(action):
            return self._energy_discard_priority(state, action)
        if self._is_promote_context(action):
            return self._promote_priority(state, action)
        if self._is_setup_active_context(action):
            return self._setup_active_priority(state, action)
        if self._is_setup_bench_context(action):
            return self._bench_priority(state, action)
        if self._is_search_or_pick_context(action):
            return self._pick_to_hand_priority(state, action)
        return self._main_priority(state, action)

    def reasons(self, state: FeatureVector, action: FeatureVector) -> tuple[str, ...]:
        score = self.predict(state, action)
        if self._is_choose_prize_context(action):
            names = ("forced_hidden_prize_choice",)
        elif self._is_discard_context(action):
            names = (
                "forced_discard_required",
                "is_low_value_trainer",
                "is_extra_basic_when_bench_full",
                "preserves_energy",
                "preserves_supporter",
                "preserves_tool",
                "preserves_pokemon",
                "preserves_evolution",
            )
        elif self._is_energy_discard_context(action):
            names = (
                "forced_energy_discard_required",
                "discards_excess_energy",
                "discards_wrong_type_energy",
                "preserves_attack_required_energy",
                "preserves_special_energy",
                "preserves_energy_on_key_attacker",
            )
        elif self._is_promote_context(action):
            names = (
                "forced_action_priority",
                "can_attack_now",
                "can_survive_next_attack",
                "has_energy_ready",
                "has_good_hp_ratio",
                "has_useful_attack_damage",
                "is_low_value_pivot",
            )
        elif self._is_setup_active_context(action):
            names = (
                "forced_action_priority",
                "is_basic_pokemon",
                "has_setup_effect",
                "avoids_starting_evolution",
            )
        elif self._is_setup_bench_context(action):
            names = (
                "forced_action_priority",
                "is_basic_pokemon",
                "bench_has_open_slot",
                "develops_basic_pokemon",
                "has_setup_effect",
            )
        elif self._is_search_or_pick_context(action):
            names = (
                "forced_action_priority",
                "picks_basic_if_bench_open",
                "picks_energy_to_attack_now",
                "picks_evolution_for_board",
                "picks_draw_or_search_when_hand_is_bad",
                "picks_switch_or_gust",
                "picks_high_general_value_card",
            )
        else:
            names = (
                "forced_action_priority",
                "wins_now",
                "takes_prize",
                "kos_opp_active",
                "attacks_with_lethal",
                "prevents_loss",
                "guards_against_board_wipe",
                "creates_attack_backup",
                "convert_pressure_attack",
                "not_end_turn",
                "active_attach_enables_attack",
                "plays_hand_refresh_when_hand_is_bad",
                "plays_targeted_search_when_needed",
                "develops_board_when_needed",
                "plays_simple_draw_when_needed",
                "bench_attach_creates_ready_backup",
                "bench_attach_creates_near_backup",
                "safe_retreat",
                "avoids_wasting_once_per_turn_resource",
                "attacks_productively",
            )
        return tuple(name for name, value in zip(names, score, strict=False) if value > 0)

    def _main_priority(self, state: FeatureVector, action: FeatureVector) -> Score:
        forced = self._forced_action_priority(action)
        takes_prize = action["action_would_take_prize"]
        kos_opp_active = action["action_would_ko_opp_active"]
        wins_now = 1.0 if takes_prize and state["opp_prizes_left"] <= 1 else 0.0
        opponent_lethal = state["opp_active_best_attack_is_lethal"]
        retreats = action["action_kind_retreat"]
        retreat_has_bench = 1.0 if state["us_bench_count"] > 0 else 0.0
        useful_retreat = retreats * opponent_lethal * retreat_has_bench
        prevents_loss_by_ko = 1.0 if opponent_lethal and action["action_would_ko_opp_active"] else 0.0
        attacks_with_lethal = action["action_kind_attack"] * state["us_active_best_attack_is_lethal"]
        attaches_energy = action["action_would_consume_manual_energy_attach"]
        target_shortfall = action["action_target_energy_shortfall_best_attack"]
        target_damage = action["action_target_best_attack_damage"]
        active_damage = state["us_active_best_attack_damage"]
        opponent_hp = max(state["opp_active_hp"], 1.0)
        board_wipe_risk = opponent_lethal and state["us_bench_count"] <= 0
        ready_backup_exists = state["us_bench_attack_ready_count"] > 0
        one_attach_backup_exists = (
            state["us_bench_can_attack_next_turn_count"] > state["us_bench_attack_ready_count"]
            and state["us_hand_energy_count"] > 0
        )
        functional_backup_exists = ready_backup_exists or one_attach_backup_exists
        backup_needed = opponent_lethal and not functional_backup_exists
        board_wipe_guard = (
            action["action_would_develop_board"]
            * action["action_card_is_basic_pokemon"]
            * (1.0 if board_wipe_risk else 0.0)
        )
        active_attach_enables_attack = (
            attaches_energy
            and action["action_targets_active"]
            and target_shortfall == 1
            and target_damage > 0
        )
        active_attach_enables_ko = active_attach_enables_attack and target_damage >= opponent_hp
        active_attach_is_high_value = (
            active_attach_enables_ko
            or (active_attach_enables_attack and not state["us_can_attack"])
        )
        bench_attach_creates_ready_backup = (
            attaches_energy
            and action["action_targets_bench"]
            and target_shortfall == 1
            and target_damage > 0
        )
        bench_attach_creates_near_backup = (
            attaches_energy
            and action["action_targets_bench"]
            and target_shortfall == 2
            and target_damage > 0
        )
        bench_attach_is_high_value = (
            (bench_attach_creates_ready_backup and not ready_backup_exists)
            or (bench_attach_creates_near_backup and backup_needed)
        )
        creates_attack_backup = 1.0 if backup_needed and bench_attach_is_high_value else 0.0
        convert_pressure_attack = (
            action["action_kind_attack"]
            * (1.0 - max(wins_now, takes_prize, attacks_with_lethal, prevents_loss_by_ko))
            * (1.0 if state["us_can_attack"] and active_damage > 0 else 0.0)
            * (1.0 if not board_wipe_risk and not backup_needed else 0.0)
        )
        targeted_search = max(
            action["action_card_has_search_effect"],
            action["action_card_has_search_pokemon_effect"],
            action["action_card_has_search_energy_effect"],
        )
        develops_board = action["action_would_develop_board"]
        simple_draw = (
            action["action_card_has_draw_effect"]
            * (1.0 - max(action["action_card_has_hand_refresh_effect"], action["action_card_has_discard_cost_effect"]))
        )
        hand_is_bad = 1.0 if state["us_hand_count"] <= 3 else 0.0
        hand_refresh = action["action_card_has_hand_refresh_effect"] * hand_is_bad
        setup_is_needed = max(
            board_wipe_guard,
            creates_attack_backup,
            hand_is_bad,
            1.0 if not state["us_can_attack"] else 0.0,
            1.0 if backup_needed else 0.0,
        )
        targeted_search_if_needed = targeted_search * setup_is_needed
        develops_board_if_needed = develops_board * setup_is_needed
        simple_draw_if_needed = simple_draw * max(hand_is_bad, 1.0 if not state["us_can_attack"] else 0.0)
        safe_retreat = useful_retreat * (1.0 if not state["us_can_attack"] else 0.0)
        useful_payoff = max(
            wins_now,
            takes_prize,
            kos_opp_active,
            prevents_loss_by_ko,
            board_wipe_guard,
            creates_attack_backup,
            convert_pressure_attack,
            active_attach_is_high_value,
            bench_attach_is_high_value,
            targeted_search_if_needed,
            develops_board_if_needed,
            simple_draw_if_needed,
            hand_refresh,
            safe_retreat,
        )
        consumes_once_per_turn = max(
            action["action_would_consume_manual_energy_attach"],
            action["action_would_consume_supporter"],
            action["action_would_consume_retreat"],
            action["action_would_consume_tool_slot"],
        )
        avoids_waste = 0.0 if consumes_once_per_turn and not useful_payoff else 1.0
        attacks_productively = (
            action["action_kind_attack"]
            * (1.0 - max(attacks_with_lethal, convert_pressure_attack, takes_prize))
            * (1.0 if active_damage > 0 else 0.0)
        )
        not_end_turn = 1.0 - action["action_kind_end_turn"]
        return (
            forced,
            wins_now,
            takes_prize,
            kos_opp_active,
            attacks_with_lethal,
            prevents_loss_by_ko,
            board_wipe_guard,
            creates_attack_backup,
            convert_pressure_attack,
            not_end_turn,
            1.0 if active_attach_is_high_value else 0.0,
            hand_refresh,
            targeted_search_if_needed,
            develops_board_if_needed,
            simple_draw_if_needed,
            1.0 if bench_attach_creates_ready_backup and not ready_backup_exists else 0.0,
            1.0 if bench_attach_creates_near_backup and backup_needed else 0.0,
            safe_retreat,
            avoids_waste,
            attacks_productively,
        )

    def _discard_priority(self, state: FeatureVector, action: FeatureVector) -> Score:
        is_energy = action["action_card_is_energy"]
        is_supporter = action["action_card_is_supporter"]
        is_tool = action["action_card_is_tool"]
        is_evolution = action["action_card_is_evolution"]
        is_basic = action["action_card_is_basic_pokemon"]
        is_pokemon = action["action_card_is_pokemon"]
        is_low_value_trainer = 1.0 if max(action["action_card_is_item"], action["action_card_is_stadium"]) else 0.0
        bench_is_full = state["us_bench_open_slots"] <= 0
        return (
            1.0,
            is_low_value_trainer,
            1.0 if is_basic and bench_is_full else 0.0,
            1.0 - is_energy,
            1.0 - is_supporter,
            1.0 - is_tool,
            1.0 - max(is_pokemon, is_evolution),
            1.0 - is_evolution,
        )

    def _energy_discard_priority(self, state: FeatureVector, action: FeatureVector) -> Score:
        return (
            1.0,
            0.0,
            0.0,
            1.0 if state["us_active_energy_shortfall_best_attack"] <= 0 else 0.0,
            1.0 - action["action_card_is_special_energy"],
            1.0 - action["action_targets_active"],
        )

    def _promote_priority(self, state: FeatureVector, action: FeatureVector) -> Score:
        can_attack = (
            action["action_target_exists"]
            and action["action_target_best_attack_damage"] > 0
            and action["action_target_energy_shortfall_best_attack"] <= 0
        )
        can_survive = (
            action["action_target_exists"]
            and action["action_target_hp"] > state["opp_active_best_attack_damage"]
        )
        low_value_pivot = (
            action["action_target_exists"]
            and action["action_target_energy_count"] <= 0
            and action["action_target_best_attack_damage"] <= 30
        )
        return (
            self._forced_action_priority(action),
            1.0 if can_attack else 0.0,
            1.0 if can_survive else 0.0,
            min(1.0, action["action_target_energy_count"] / 3.0),
            action["action_target_hp_ratio"],
            min(1.0, action["action_target_best_attack_damage"] / 100.0),
            1.0 if low_value_pivot else 0.0,
        )

    def _setup_active_priority(self, state: FeatureVector, action: FeatureVector) -> Score:
        setup_effect = max(action["action_card_has_draw_effect"], action["action_card_has_search_effect"])
        return (
            self._forced_action_priority(action),
            action["action_card_is_basic_pokemon"],
            setup_effect,
            1.0 - action["action_card_is_evolution"],
        )

    def _bench_priority(self, state: FeatureVector, action: FeatureVector) -> Score:
        setup_effect = max(action["action_card_has_draw_effect"], action["action_card_has_search_effect"])
        return (
            self._forced_action_priority(action),
            action["action_card_is_basic_pokemon"],
            1.0 if state["us_bench_open_slots"] > 0 else 0.0,
            action["action_card_is_basic_pokemon"],
            setup_effect,
        )

    def _pick_to_hand_priority(self, state: FeatureVector, action: FeatureVector) -> Score:
        board_is_thin = state["us_bench_count"] <= 1
        hand_is_bad = state["us_hand_count"] <= 3
        active_shortfall = state["us_active_energy_shortfall_best_attack"]
        return (
            self._forced_action_priority(action),
            action["action_card_is_basic_pokemon"] if board_is_thin and state["us_bench_open_slots"] > 0 else 0.0,
            action["action_card_is_energy"] if active_shortfall == 1 or state["us_hand_energy_count"] <= 0 else 0.0,
            action["action_card_is_evolution"] if state["us_bench_count"] > 0 else 0.0,
            max(action["action_card_has_draw_effect"], action["action_card_has_search_effect"]) if hand_is_bad else 0.0,
            max(action["action_card_has_switch_self_effect"], action["action_card_has_gust_opponent_effect"]),
            max(action["action_card_is_supporter"], action["action_card_is_item"], action["action_card_is_energy"]),
        )

    def _forced_action_priority(self, action: FeatureVector) -> float:
        if action["action_kind_setup_active"] or action["action_kind_choose_new_active"]:
            return 100.0
        if action["action_kind_choose_prize"]:
            return 90.0
        if action["action_kind_discard_energy"] or action["action_kind_select_energy"]:
            return 80.0
        if action["action_kind_choose_turn_order"]:
            return 70.0
        if action["action_kind_setup_bench"]:
            return 50.0
        return 0.0

    def _is_discard_context(self, action: FeatureVector) -> bool:
        return int(action["action_context"]) in {CONTEXT_DISCARD, CONTEXT_CARD_DISCARD_COST} and not action["action_kind_discard_energy"]

    def _is_energy_discard_context(self, action: FeatureVector) -> bool:
        return bool(action["action_kind_discard_energy"]) or int(action["action_context"]) == CONTEXT_DISCARD_ENERGY

    def _is_promote_context(self, action: FeatureVector) -> bool:
        return int(action["action_context"]) in {CONTEXT_CHOOSE_NEW_ACTIVE, CONTEXT_SWITCH}

    def _is_setup_active_context(self, action: FeatureVector) -> bool:
        return int(action["action_context"]) == CONTEXT_SETUP_ACTIVE

    def _is_setup_bench_context(self, action: FeatureVector) -> bool:
        return int(action["action_context"]) in {CONTEXT_SETUP_BENCH, CONTEXT_TO_BENCH}

    def _is_search_or_pick_context(self, action: FeatureVector) -> bool:
        context = int(action["action_context"])
        return context in {
            CONTEXT_TO_HAND,
            CONTEXT_ATTACH_FROM,
            CONTEXT_RECOVER_FROM_DISCARD,
            CONTEXT_EVOLUTION_EFFECT_SOURCE,
            CONTEXT_EVOLUTION_EFFECT_CARD,
        }

    def _is_choose_prize_context(self, action: FeatureVector) -> bool:
        return bool(action["action_kind_choose_prize"]) or int(action["action_context"]) == CONTEXT_CHOOSE_PRIZE


def score_actions(
    snapshot: GameSnapshot,
    legal_actions: tuple[ActionOption, ...],
    cards: Mapping[int, CardDefinition],
    vector_spec: VectorSpec,
    predictor: Predictor,
) -> tuple[ActionScore, ...]:
    state_values = build_state_feature_values(snapshot, legal_actions, cards)
    state_vector = vector_spec.state_vector(state_values)
    rows: list[ActionScore] = []
    for action in legal_actions:
        action_values = build_action_feature_values(snapshot, action, cards)
        action_vector = vector_spec.action_vector(action_values)
        score = predictor.predict(state_vector, action_vector)
        reason_fn = getattr(predictor, "reasons", None)
        reasons = tuple(reason_fn(state_vector, action_vector)) if callable(reason_fn) else ()
        rows.append(ActionScore(action=action, score=score, reasons=reasons))
    return tuple(sorted(rows, key=lambda row: (row.score, -row.action.index), reverse=True))


def choose_action(
    snapshot: GameSnapshot,
    legal_actions: tuple[ActionOption, ...],
    cards: Mapping[int, CardDefinition],
    vector_spec: VectorSpec,
    predictor: Predictor | None = None,
) -> ActionOption:
    if not legal_actions:
        raise ValueError("cannot choose from an empty legal action list")
    selected_predictor = predictor or LexicographicPriorityPredictor()
    return score_actions(snapshot, legal_actions, cards, vector_spec, selected_predictor)[0].action


__all__ = [
    "ActionScore",
    "LexicographicPriorityPredictor",
    "Predictor",
    "choose_action",
    "score_actions",
]
