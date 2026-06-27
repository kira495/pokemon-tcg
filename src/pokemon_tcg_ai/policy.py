"""Generic v1 heuristic policy.

The policy is deliberately hand-written and explainable. Its job is to create
the same interfaces we will later reuse for search, imitation learning, or RL:
state -> features/intents -> scores -> ordering -> chosen legal action.
"""

from __future__ import annotations

import random
from typing import Any

from .actions import label_actions
from .card_db import CardInfo
from .card_tags import card_info_from_raw
from .features import BoardFeatures, build_features, choose_mode
from .intents import classify_actions
from .models import DecisionTrace, GameSnapshot, PokemonState
from .ordering import multi_select_count, single_select_candidates
from .rules import ScoredAction, score_intent
from .state import parse_snapshot


def _card_name(cards: dict[int, CardInfo], raw_card: dict[str, Any] | None) -> str:
    info = card_info_from_raw(cards, raw_card)
    if info:
        return info.name
    if raw_card and raw_card.get("id") is not None:
        return f"card #{raw_card['id']}"
    return "none"


def _target_name(target: PokemonState | None) -> str:
    if not target:
        return "none"
    return f"{target.name} ({target.hp}/{target.max_hp} HP, {target.energy_count} energy)"


def _format_action(item: ScoredAction, cards: dict[int, CardInfo]) -> str:
    action = item.action
    reason_text = "; ".join(item.reasons) if item.reasons else "no specific reason"
    flags = []
    if item.intent.forced:
        flags.append("forced")
    if item.intent.terminal:
        flags.append("terminal")
    if item.intent.shuffles_hand:
        flags.append("shuffle-hand")
    flag_text = ",".join(flags) if flags else "-"
    return (
        f"  [{action.index}] {action.label:<14} "
        f"intent={item.intent.kind:<14} "
        f"score={item.score:7.1f} "
        f"flags={flag_text:<13} "
        f"card={_card_name(cards, action.card)} "
        f"target={_target_name(action.target)} "
        f"raw={action.raw} "
        f"reasons={reason_text}"
    )


def _snapshot_lines(snapshot: GameSnapshot) -> list[str]:
    us_active = _target_name(snapshot.us.active)
    opp_active = _target_name(snapshot.opponent.active)
    return [
        f"turn={snapshot.turn} current_player={snapshot.current_player}",
        (
            "us: "
            f"active={us_active}, bench={len(snapshot.us.bench)}, "
            f"hand={len(snapshot.us.hand)}, deck={snapshot.us.deck_count}, "
            f"prizes_left={snapshot.us.prizes_left}, discard={len(snapshot.us.discard)}"
        ),
        (
            "opponent: "
            f"active={opp_active}, bench={len(snapshot.opponent.bench)}, "
            f"deck={snapshot.opponent.deck_count}, prizes_left={snapshot.opponent.prizes_left}, "
            f"discard={len(snapshot.opponent.discard)}"
        ),
    ]


def _choose_multi_select(
    scored: list[ScoredAction],
    min_count: int,
    max_count: int,
    features: BoardFeatures,
) -> tuple[list[int], str]:
    ranked = sorted(scored, key=lambda item: item.score, reverse=True)
    count = multi_select_count(ranked, features, min_count, max_count)
    if count <= 0:
        return [], "chosen=[] for optional multi-select"

    chosen = [item.action.index for item in ranked[:count]]
    return chosen, f"chosen={chosen} multi-select required min={min_count} max={max_count}"


def choose_action_with_trace(
    obs: dict[str, Any],
    deck: list[int],
    cards: dict[int, CardInfo],
) -> tuple[list[int], DecisionTrace]:
    if not obs.get("select"):
        trace = DecisionTrace(
            mode=None,
            chosen_indices=tuple(deck),
            lines=("initial deck selection: returning configured 60-card deck",),
        )
        return deck, trace

    select = obs.get("select") or {}
    min_count = int(select.get("minCount") or 0)
    max_count = int(select.get("maxCount") or 0)

    snapshot = parse_snapshot(obs)
    if not snapshot:
        options = select.get("option") or []
        if not options or max_count <= 0:
            trace = DecisionTrace(None, tuple(), ("no current state and no selectable options",))
            return [], trace
        action = random.sample(range(len(options)), min(max_count, len(options)))
        trace = DecisionTrace(
            None,
            tuple(action),
            (
                "no parsed current state; using legal random fallback",
                f"select={select}",
                f"chosen={action}",
            ),
        )
        return action, trace

    actions = label_actions(obs, snapshot)
    if not actions:
        trace = DecisionTrace(None, tuple(), ("no labelled actions available",))
        return [], trace

    features = build_features(snapshot)
    mode = choose_mode(snapshot, features)
    intents = classify_actions(actions, cards)
    scored = [score_intent(intent, snapshot, features, mode) for intent in intents]

    lines = [
        f"mode={mode.value}",
        (
            "select: "
            f"type={select.get('type')} context={select.get('context')} "
            f"min={min_count} max={max_count} options={len(select.get('option') or [])}"
        ),
        *_snapshot_lines(snapshot),
        (
            "features: "
            f"bench={features.bench_count}/{features.desired_bench_size}, "
            f"active_hp_ratio={features.active_hp_ratio:.2f}, "
            f"deck_low={features.deck_low}, "
            f"opponent_vulnerable={features.opponent_active_vulnerable}"
        ),
        "legal actions:",
    ]
    lines.extend(_format_action(item, cards) for item in sorted(scored, key=lambda item: item.score, reverse=True))

    # CABT sometimes requires multiple simultaneous selections, such as setup
    # bench choices or prize cards. This path keeps selection count legality
    # separate from single-action turn ordering.
    if max_count > 1:
        chosen, message = _choose_multi_select(scored, min_count, max_count, features)
        lines.append(message)
        return chosen, DecisionTrace(mode, tuple(chosen), tuple(lines))

    candidates, ordering_message = single_select_candidates(scored, features, mode)
    if ordering_message:
        lines.append(ordering_message)

    best_score = max(item.score for item in candidates)
    best_actions = [item.action for item in candidates if item.score == best_score]
    chosen = random.choice(best_actions)
    lines.append(f"chosen={[chosen.index]} best_score={best_score:.1f}")
    return [chosen.index], DecisionTrace(mode, (chosen.index,), tuple(lines))


def choose_action(obs: dict[str, Any], deck: list[int], cards: dict[int, CardInfo]) -> list[int]:
    action, _trace = choose_action_with_trace(obs, deck, cards)
    return action
