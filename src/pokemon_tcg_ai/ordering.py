"""Turn-order constraints that are separate from action scoring."""

from __future__ import annotations

from .features import BoardFeatures
from .models import Mode
from .rules import ScoredAction


def _has_specific_reason(item: ScoredAction) -> bool:
    return bool(item.reasons)


def is_useful_before_terminal(item: ScoredAction, features: BoardFeatures, mode: Mode) -> bool:
    """Whether an action is worth taking before attack/end-turn.

    Scoring answers "how good is this action?" Ordering answers "should this
    action be allowed to delay a terminal action?" Keeping these separate is
    what prevents random legal moves from blocking attacks.
    """
    intent = item.intent
    if intent.terminal or intent.shuffles_hand:
        return False

    if intent.forced:
        return True

    if intent.kind == "retreat":
        return mode == Mode.SURVIVE and features.active_low_hp

    if intent.fills_bench:
        return not features.bench_is_stable and item.score > 25

    if intent.kind == "attach_energy":
        return item.score > 25

    if intent.kind == "play_trainer":
        return _has_specific_reason(item) and item.score > 25

    return _has_specific_reason(item) and item.score > 25


def _is_high_priority_before_attack(
    item: ScoredAction,
    features: BoardFeatures,
    mode: Mode,
    best_attack_score: float,
) -> bool:
    """Whether a non-attack action should delay an already-legal attack.

    Once CABT offers an attack, the active Pokemon is ready to swing. At that
    point the policy should only spend actions that clearly improve this same
    turn or prevent immediate danger. Long-term setup still has a score, but it
    should not keep pushing the attack away forever.
    """
    intent = item.intent
    if intent.terminal or intent.shuffles_hand:
        return False

    if intent.forced:
        return True

    # The one legal energy attachment can improve the attack we are about to
    # make. After we attach, CABT should stop offering more attachments this
    # turn, so this cannot loop forever under normal rules.
    if intent.kind == "attach_energy":
        return item.score > 25

    if intent.kind == "retreat":
        return mode == Mode.SURVIVE and features.active_low_hp

    if intent.fills_bench:
        return features.bench_is_fragile and item.score > 25

    if intent.kind == "play_trainer":
        if features.bench_is_fragile and (
            intent.tags.benches_basic_pokemon
            or intent.tags.searches_basic_pokemon
            or intent.tags.searches_pokemon
            or intent.tags.draws_cards
            or intent.tags.refreshes_hand
        ):
            return True
        if intent.tags.evolves or intent.tags.accelerates_energy:
            return True
        if (intent.tags.disrupts_opponent or intent.tags.switches_self) and item.score >= best_attack_score:
            return True
        return item.score >= best_attack_score + 25

    return False


def single_select_candidates(
    scored: list[ScoredAction],
    features: BoardFeatures,
    mode: Mode,
) -> tuple[list[ScoredAction], str | None]:
    attack_items = [item for item in scored if item.intent.kind == "attack"]
    if attack_items:
        best_attack_score = max(item.score for item in attack_items)
        pre_attack_items = [
            item
            for item in scored
            if _is_high_priority_before_attack(item, features, mode, best_attack_score)
        ]
        if pre_attack_items:
            return pre_attack_items, "ordering: attack is legal; taking high-priority pre-attack action first"
        return scored, None

    useful_non_terminal = [
        item for item in scored if is_useful_before_terminal(item, features, mode)
    ]
    if useful_non_terminal:
        return useful_non_terminal, "ordering: delaying attack/end and shuffle-hand Supporters until useful setup actions are gone"

    if any(item.intent.shuffles_hand for item in scored):
        non_terminal = [
            item
            for item in scored
            if not item.intent.terminal
            and item.score > 10
        ]
        if non_terminal:
            return non_terminal, "ordering: allowing shuffle-hand Supporter because no better setup action remains"

    return scored, None


def multi_select_count(
    ranked: list[ScoredAction],
    features: BoardFeatures,
    min_count: int,
    max_count: int,
) -> int:
    if all(item.intent.kind == "bench_basic" for item in ranked):
        useful = [item for item in ranked if item.score > 40]
        count = min(max_count, features.bench_slots_needed, len(useful))
        return max(count, min_count) if min_count > 0 else count

    if min_count > 0:
        return min(min_count, len(ranked))

    useful = [item for item in ranked if item.score > 10]
    return min(max_count, len(useful))
