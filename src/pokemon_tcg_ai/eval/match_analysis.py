"""Analyze CABT replay JSON into strategy diagnostics.

The goal of this module is measurement, not gameplay. It reads the saved
`env.steps` structure produced by Kaggle environments and extracts stable facts
we can compare across policy versions.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from pokemon_tcg_ai.actions import OPTION_ATTACH, OPTION_ATTACK, OPTION_END, OPTION_PLAY
from pokemon_tcg_ai.card_db import CardInfo
from pokemon_tcg_ai.card_tags import build_card_tags


LOW_DECK_COUNT = 20
CRITICAL_DECK_COUNT = 10
DESIRED_BENCH_SIZE = 2


@dataclass(frozen=True)
class MatchMetrics:
    player_index: int
    status: str
    reward: int | float | None
    result: str
    likely_reason: str
    final_turn: int
    steps: int
    decisions: int
    final_deck: int | None
    opponent_final_deck: int | None
    final_prizes_left: int | None
    opponent_final_prizes_left: int | None
    final_active: str
    final_bench_count: int
    max_bench_count: int
    first_full_bench_turn: int | None
    first_low_deck_turn: int | None
    first_critical_deck_turn: int | None
    legal_attack_decisions: int
    chosen_attacks: int
    missed_legal_attacks: int
    end_turns: int
    energy_attachments: int
    active_energy_attachments: int
    bench_energy_attachments: int
    play_card_actions: int
    trainer_play_actions: int
    draw_search_after_low_deck: int
    draw_search_after_critical_deck: int
    unpowered_active_promotions: int
    bench_overfill_decisions: int
    flags: tuple[str, ...] = field(default_factory=tuple)


def load_steps(path: Path) -> list[list[dict[str, Any]]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _state_for_player(step: list[dict[str, Any]], player_index: int) -> dict[str, Any] | None:
    if player_index < 0 or player_index >= len(step):
        return None
    return step[player_index]


def _obs(state: dict[str, Any] | None) -> dict[str, Any]:
    return (state or {}).get("observation") or {}


def _current(state: dict[str, Any] | None) -> dict[str, Any] | None:
    return _obs(state).get("current")


def _select(state: dict[str, Any] | None) -> dict[str, Any]:
    return _obs(state).get("select") or {}


def _options(state: dict[str, Any] | None) -> list[dict[str, Any]]:
    return _select(state).get("option") or []


def _action_indices(state: dict[str, Any] | None) -> list[int]:
    action = (state or {}).get("action")
    if not isinstance(action, list):
        return []
    options = _options(state)
    return [value for value in action if isinstance(value, int) and 0 <= value < len(options)]


def _chosen_options(state: dict[str, Any] | None) -> list[dict[str, Any]]:
    options = _options(state)
    return [options[index] for index in _action_indices(state)]


def _option_has_type(state: dict[str, Any] | None, option_type: int) -> bool:
    return any(option.get("type") == option_type for option in _options(state))


def _chosen_has_type(state: dict[str, Any] | None, option_type: int) -> bool:
    return any(option.get("type") == option_type for option in _chosen_options(state))


def _players(current: dict[str, Any] | None) -> list[dict[str, Any]]:
    return (current or {}).get("players") or []


def _player(current: dict[str, Any] | None, player_index: int) -> dict[str, Any] | None:
    players = _players(current)
    if 0 <= player_index < len(players):
        return players[player_index]
    return None


def _deck_count(current: dict[str, Any] | None, player_index: int) -> int | None:
    player = _player(current, player_index)
    if not player:
        return None
    value = player.get("deckCount")
    return int(value) if value is not None else None


def _prizes_left(current: dict[str, Any] | None, player_index: int) -> int | None:
    player = _player(current, player_index)
    if not player:
        return None
    prize = player.get("prize")
    return len(prize) if isinstance(prize, list) else None


def _bench(current: dict[str, Any] | None, player_index: int) -> list[dict[str, Any]]:
    player = _player(current, player_index)
    return (player or {}).get("bench") or []


def _active(current: dict[str, Any] | None, player_index: int) -> dict[str, Any] | None:
    player = _player(current, player_index)
    active = (player or {}).get("active") or []
    return active[0] if active else None


def _turn(current: dict[str, Any] | None) -> int:
    return int((current or {}).get("turn") or 0)


def _pokemon_label(raw: dict[str, Any] | None, cards: dict[int, CardInfo] | None) -> str:
    if not raw:
        return "none"
    card_id = raw.get("id")
    info = cards.get(int(card_id)) if cards and card_id is not None else None
    name = info.name if info else f"card #{card_id}"
    hp = raw.get("hp")
    max_hp = raw.get("maxHp")
    energy_count = len(raw.get("energies") or [])
    return f"{name} ({hp}/{max_hp} HP, {energy_count} energy)"


def _hand_card_for_option(
    current: dict[str, Any] | None,
    player_index: int,
    option: dict[str, Any],
) -> dict[str, Any] | None:
    index = option.get("index")
    if index is None:
        return None
    player = _player(current, player_index)
    hand = (player or {}).get("hand") or []
    index = int(index)
    if 0 <= index < len(hand):
        return hand[index]
    return None


def _card_info_for_hand_option(
    current: dict[str, Any] | None,
    player_index: int,
    option: dict[str, Any],
    cards: dict[int, CardInfo] | None,
) -> CardInfo | None:
    if not cards:
        return None
    card = _hand_card_for_option(current, player_index, option)
    card_id = (card or {}).get("id")
    return cards.get(int(card_id)) if card_id is not None else None


def _is_draw_or_search_play(
    current: dict[str, Any] | None,
    player_index: int,
    option: dict[str, Any],
    cards: dict[int, CardInfo] | None,
) -> bool:
    if option.get("type") != OPTION_PLAY:
        return False
    info = _card_info_for_hand_option(current, player_index, option, cards)
    tags = build_card_tags(info)
    return tags.draws_cards or tags.searches_deck or tags.refreshes_hand


def _is_trainer_play(
    current: dict[str, Any] | None,
    player_index: int,
    option: dict[str, Any],
    cards: dict[int, CardInfo] | None,
) -> bool:
    if option.get("type") != OPTION_PLAY:
        return False
    info = _card_info_for_hand_option(current, player_index, option, cards)
    return bool(info and info.is_trainer)


def _is_unpowered_promotion(
    current: dict[str, Any] | None,
    player_index: int,
    option: dict[str, Any],
) -> bool:
    if option.get("area") != 5 or option.get("playerIndex") != player_index:
        return False
    index = int(option.get("index") or 0)
    bench = _bench(current, player_index)
    if not (0 <= index < len(bench)):
        return False
    return len(bench[index].get("energies") or []) == 0


def _likely_reason(
    status: str,
    reward: int | float | None,
    final_deck: int | None,
    opponent_final_deck: int | None,
    final_prizes_left: int | None,
    opponent_final_prizes_left: int | None,
) -> str:
    if status == "ERROR":
        return "agent error"
    if reward == 1:
        return "win"
    if reward == 0:
        return "draw or unfinished"
    if final_deck == 0:
        return "deckout loss"
    if opponent_final_prizes_left is not None and opponent_final_prizes_left < final_prizes_left:
        return "prize race / knockout loss"
    if opponent_final_deck == 0:
        return "opponent deckout, but reward says loss"
    return "loss, unclear from final state"


def analyze_steps(
    steps: list[list[dict[str, Any]]],
    player_index: int = 0,
    cards: dict[int, CardInfo] | None = None,
) -> MatchMetrics:
    opponent_index = 1 - player_index
    final_state = _state_for_player(steps[-1], player_index) if steps else None
    final_current = _current(final_state)
    reward = (final_state or {}).get("reward")
    status = str((final_state or {}).get("status") or "UNKNOWN")

    decisions = 0
    legal_attack_decisions = 0
    chosen_attacks = 0
    missed_legal_attacks = 0
    end_turns = 0
    energy_attachments = 0
    active_energy_attachments = 0
    bench_energy_attachments = 0
    play_card_actions = 0
    trainer_play_actions = 0
    draw_search_after_low_deck = 0
    draw_search_after_critical_deck = 0
    unpowered_active_promotions = 0
    bench_overfill_decisions = 0
    max_bench_count = 0
    first_full_bench_turn: int | None = None
    first_low_deck_turn: int | None = None
    first_critical_deck_turn: int | None = None

    for step in steps:
        state = _state_for_player(step, player_index)
        current = _current(state)
        if not current:
            continue

        turn = _turn(current)
        deck_count = _deck_count(current, player_index)
        bench_count = len(_bench(current, player_index))
        max_bench_count = max(max_bench_count, bench_count)
        if bench_count >= 5 and first_full_bench_turn is None:
            first_full_bench_turn = turn
        if deck_count is not None and deck_count <= LOW_DECK_COUNT and first_low_deck_turn is None:
            first_low_deck_turn = turn
        if deck_count is not None and deck_count <= CRITICAL_DECK_COUNT and first_critical_deck_turn is None:
            first_critical_deck_turn = turn

        action_indices = _action_indices(state)
        if not action_indices:
            continue
        decisions += 1

        legal_attack = _option_has_type(state, OPTION_ATTACK)
        chose_attack = _chosen_has_type(state, OPTION_ATTACK)
        if legal_attack:
            legal_attack_decisions += 1
            if not chose_attack:
                missed_legal_attacks += 1
        if chose_attack:
            chosen_attacks += 1
        if _chosen_has_type(state, OPTION_END):
            end_turns += 1

        for option in _chosen_options(state):
            option_type = option.get("type")
            if option_type == OPTION_ATTACH:
                energy_attachments += 1
                if option.get("inPlayArea") == 4:
                    active_energy_attachments += 1
                elif option.get("inPlayArea") == 5:
                    bench_energy_attachments += 1
            elif option_type == OPTION_PLAY:
                play_card_actions += 1
                if _is_trainer_play(current, player_index, option, cards):
                    trainer_play_actions += 1
                if _is_draw_or_search_play(current, player_index, option, cards):
                    if deck_count is not None and deck_count <= LOW_DECK_COUNT:
                        draw_search_after_low_deck += 1
                    if deck_count is not None and deck_count <= CRITICAL_DECK_COUNT:
                        draw_search_after_critical_deck += 1

            if _is_unpowered_promotion(current, player_index, option):
                unpowered_active_promotions += 1

        if bench_count > DESIRED_BENCH_SIZE and any(
            option.get("type") == OPTION_PLAY for option in _chosen_options(state)
        ):
            bench_overfill_decisions += 1

    final_deck = _deck_count(final_current, player_index)
    opponent_final_deck = _deck_count(final_current, opponent_index)
    final_prizes_left = _prizes_left(final_current, player_index)
    opponent_final_prizes_left = _prizes_left(final_current, opponent_index)
    likely_reason = _likely_reason(
        status,
        reward,
        final_deck,
        opponent_final_deck,
        final_prizes_left,
        opponent_final_prizes_left,
    )
    result = "win" if reward == 1 else "loss" if reward == -1 else "draw"

    flags: list[str] = []
    if final_deck == 0:
        flags.append("ended with empty deck")
    if draw_search_after_low_deck:
        flags.append("used draw/search after deck was low")
    if missed_legal_attacks:
        flags.append("had legal attacks that were not chosen")
    if max_bench_count > DESIRED_BENCH_SIZE:
        flags.append("bench grew past desired size")
    if unpowered_active_promotions:
        flags.append("promoted Pokemon with no energy")
    if chosen_attacks == 0 and reward != 1:
        flags.append("never attacked")

    return MatchMetrics(
        player_index=player_index,
        status=status,
        reward=reward,
        result=result,
        likely_reason=likely_reason,
        final_turn=_turn(final_current),
        steps=len(steps),
        decisions=decisions,
        final_deck=final_deck,
        opponent_final_deck=opponent_final_deck,
        final_prizes_left=final_prizes_left,
        opponent_final_prizes_left=opponent_final_prizes_left,
        final_active=_pokemon_label(_active(final_current, player_index), cards),
        final_bench_count=len(_bench(final_current, player_index)),
        max_bench_count=max_bench_count,
        first_full_bench_turn=first_full_bench_turn,
        first_low_deck_turn=first_low_deck_turn,
        first_critical_deck_turn=first_critical_deck_turn,
        legal_attack_decisions=legal_attack_decisions,
        chosen_attacks=chosen_attacks,
        missed_legal_attacks=missed_legal_attacks,
        end_turns=end_turns,
        energy_attachments=energy_attachments,
        active_energy_attachments=active_energy_attachments,
        bench_energy_attachments=bench_energy_attachments,
        play_card_actions=play_card_actions,
        trainer_play_actions=trainer_play_actions,
        draw_search_after_low_deck=draw_search_after_low_deck,
        draw_search_after_critical_deck=draw_search_after_critical_deck,
        unpowered_active_promotions=unpowered_active_promotions,
        bench_overfill_decisions=bench_overfill_decisions,
        flags=tuple(flags),
    )


def metrics_row(metrics: MatchMetrics, game_index: int | None = None, seed: int | None = None) -> dict[str, Any]:
    row = asdict(metrics)
    row["flags"] = "; ".join(metrics.flags)
    if game_index is not None:
        row = {"game": game_index, **row}
    if seed is not None:
        row = {"seed": seed, **row}
    return row


def summary_lines(metrics: MatchMetrics) -> list[str]:
    lines = [
        f"Result: {metrics.result} reward={metrics.reward} status={metrics.status}",
        f"Likely reason: {metrics.likely_reason}",
        (
            "Final state: "
            f"turn={metrics.final_turn}, deck={metrics.final_deck}, "
            f"opponent_deck={metrics.opponent_final_deck}, "
            f"prizes_left={metrics.final_prizes_left}, "
            f"opponent_prizes_left={metrics.opponent_final_prizes_left}"
        ),
        f"Final active: {metrics.final_active}",
        (
            "Action counts: "
            f"decisions={metrics.decisions}, attacks={metrics.chosen_attacks}, "
            f"legal_attack_decisions={metrics.legal_attack_decisions}, "
            f"missed_legal_attacks={metrics.missed_legal_attacks}, "
            f"end_turns={metrics.end_turns}"
        ),
        (
            "Resource counts: "
            f"energy_attachments={metrics.energy_attachments} "
            f"(active={metrics.active_energy_attachments}, bench={metrics.bench_energy_attachments}), "
            f"trainer_plays={metrics.trainer_play_actions}, "
            f"draw/search_after_low_deck={metrics.draw_search_after_low_deck}, "
            f"draw/search_after_critical_deck={metrics.draw_search_after_critical_deck}"
        ),
        (
            "Board development: "
            f"final_bench={metrics.final_bench_count}, max_bench={metrics.max_bench_count}, "
            f"first_full_bench_turn={metrics.first_full_bench_turn}, "
            f"unpowered_promotions={metrics.unpowered_active_promotions}"
        ),
    ]
    if metrics.flags:
        lines.append("Main issue flags:")
        lines.extend(f"- {flag}" for flag in metrics.flags)
    else:
        lines.append("Main issue flags: none from current analyzer")
    return lines


def aggregate_metrics(rows: list[MatchMetrics]) -> dict[str, Any]:
    if not rows:
        return {}

    games = len(rows)
    wins = sum(1 for row in rows if row.reward == 1)
    losses = sum(1 for row in rows if row.reward == -1)
    draws = games - wins - losses
    deckout_losses = sum(1 for row in rows if row.reward == -1 and row.final_deck == 0)
    errors = sum(1 for row in rows if row.status == "ERROR")

    def avg(values: list[int | float | None]) -> float:
        real = [value for value in values if value is not None]
        return sum(real) / len(real) if real else 0.0

    return {
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "errors": errors,
        "win_rate": wins / games,
        "deckout_losses": deckout_losses,
        "avg_steps": avg([row.steps for row in rows]),
        "avg_turn": avg([row.final_turn for row in rows]),
        "avg_final_deck": avg([row.final_deck for row in rows]),
        "avg_opponent_final_deck": avg([row.opponent_final_deck for row in rows]),
        "avg_attacks": avg([row.chosen_attacks for row in rows]),
        "avg_missed_legal_attacks": avg([row.missed_legal_attacks for row in rows]),
        "games_with_missed_attacks": sum(1 for row in rows if row.missed_legal_attacks),
        "games_with_low_deck_draw_search": sum(1 for row in rows if row.draw_search_after_low_deck),
        "games_with_full_bench": sum(1 for row in rows if row.max_bench_count >= 5),
        "avg_unpowered_promotions": avg([row.unpowered_active_promotions for row in rows]),
    }


def aggregate_summary_lines(rows: list[MatchMetrics]) -> list[str]:
    summary = aggregate_metrics(rows)
    if not summary:
        return ["No games analyzed."]
    return [
        f"games={summary['games']}",
        f"wins={summary['wins']} losses={summary['losses']} draws={summary['draws']} errors={summary['errors']}",
        f"win_rate={summary['win_rate']:.3f}",
        f"deckout_losses={summary['deckout_losses']}",
        f"avg_steps={summary['avg_steps']:.1f} avg_turn={summary['avg_turn']:.1f}",
        (
            "avg_final_deck="
            f"{summary['avg_final_deck']:.1f} "
            f"avg_opponent_final_deck={summary['avg_opponent_final_deck']:.1f}"
        ),
        (
            "avg_attacks="
            f"{summary['avg_attacks']:.1f} "
            f"avg_missed_legal_attacks={summary['avg_missed_legal_attacks']:.1f}"
        ),
        f"games_with_missed_attacks={summary['games_with_missed_attacks']}",
        f"games_with_low_deck_draw_search={summary['games_with_low_deck_draw_search']}",
        f"games_with_full_bench={summary['games_with_full_bench']}",
        f"avg_unpowered_promotions={summary['avg_unpowered_promotions']:.1f}",
    ]
