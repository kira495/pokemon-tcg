"""Explainable scoring rules for the v1 heuristic policy."""

from __future__ import annotations

from dataclasses import dataclass

from .card_db import cheapest_attack_cost
from .features import BoardFeatures, hp_ratio
from .intents import ActionIntent
from .models import GameSnapshot, Mode


@dataclass(frozen=True)
class ScoredAction:
    intent: ActionIntent
    score: float
    reasons: tuple[str, ...]

    @property
    def action(self):
        return self.intent.action


def _duplicate_bench_count(intent: ActionIntent, snapshot: GameSnapshot) -> int:
    if not intent.card:
        return 0
    return sum(1 for pokemon in snapshot.us.bench if pokemon.card_id == intent.card.card_id)


def _score_forced_choice(intent: ActionIntent, reasons: list[str]) -> float:
    if intent.kind == "choose_prize":
        reasons.append("required prize selection")
        return 20
    if intent.kind == "select_card":
        reasons.append("generic follow-up card selection")
        return 10
    if intent.kind == "select_opponent_bench":
        reasons.append("selecting opponent bench target can enable disruption")
        return 30
    if intent.kind == "discard_energy":
        reasons.append("required energy discard/payment selection")
        return 15
    if intent.kind == "choose_turn_order":
        reasons.append("opening first-player choice")
        return 5
    return 0


def _active_candidate_score(intent: ActionIntent, reasons: list[str]) -> float:
    if not intent.card:
        return 0

    score = 0.0
    if intent.card.hp:
        score += min(intent.card.hp / 4, 30)
        reasons.append(f"active candidate is durable ({intent.card.hp} HP)")
    if intent.tags.best_damage:
        score += intent.tags.best_damage / 4
        reasons.append("active candidate has attack damage")
    if intent.card.retreat is not None:
        retreat_bonus = max(0, 18 - 6 * intent.card.retreat)
        score += retreat_bonus
        reasons.append(f"active candidate has retreat cost {intent.card.retreat}")

    cheap_cost = cheapest_attack_cost(intent.card)
    if cheap_cost is not None:
        score += max(0, 18 - 5 * cheap_cost)
        reasons.append(f"active candidate has cheapest attack cost {cheap_cost}")
    return score


def _score_promote_active(intent: ActionIntent, reasons: list[str]) -> float:
    if intent.kind != "promote_active":
        return 0

    return 50 + _active_candidate_score(intent, reasons)


def _score_choose_new_active(intent: ActionIntent, reasons: list[str]) -> float:
    if intent.kind != "choose_new_active":
        return 0

    score = 45 + _active_candidate_score(intent, reasons)
    target = intent.action.target
    if target and target.energy_count > 0:
        if intent.card and intent.card.is_stage2:
            score += 70
            reasons.append("promote energized Stage 2 Pokemon")
        elif intent.card and intent.card.is_stage1:
            score += 50
            reasons.append("promote energized Stage 1 Pokemon")
        else:
            score += 20
            reasons.append("promote Pokemon that already has energy")
        score += min(target.energy_count * 8, 32)
        reasons.append(f"candidate already has {target.energy_count} energy")
    else:
        reasons.append("choose a new active Pokemon")
    return score


def _bench_safety_score(features: BoardFeatures, reasons: list[str]) -> float:
    if features.bench_count == 0:
        reasons.append("no bench is dangerous")
        return 80
    if features.bench_count == 1:
        reasons.append("one bench Pokemon is still fragile")
        return 55
    if not features.bench_is_stable:
        reasons.append("build toward a stable bench")
        return 25
    reasons.append("bench is already developed; be selective")
    return -15


def _bench_candidate_score(intent: ActionIntent, snapshot: GameSnapshot, reasons: list[str]) -> float:
    if not intent.card:
        return 0

    score = 0.0
    if intent.tags.is_basic_pokemon:
        score += 15
    if intent.card.hp:
        score += min(intent.card.hp / 12, 18)
    if intent.tags.has_ability:
        score += 20
        reasons.append("Pokemon has an ability")
    if intent.tags.best_damage >= 80:
        score += 15
        reasons.append("Pokemon can become a useful attacker")

    duplicate_count = _duplicate_bench_count(intent, snapshot)
    if duplicate_count:
        score -= 18 * duplicate_count
        reasons.append("duplicate bench Pokemon is less urgent")
    return score


def _score_setup_bench(
    intent: ActionIntent,
    snapshot: GameSnapshot,
    features: BoardFeatures,
    reasons: list[str],
) -> float:
    if intent.kind != "bench_basic":
        return 0
    return _bench_safety_score(features, reasons) + _bench_candidate_score(intent, snapshot, reasons)


def _score_play_basic(
    intent: ActionIntent,
    snapshot: GameSnapshot,
    features: BoardFeatures,
    reasons: list[str],
) -> float:
    if intent.kind != "play_basic":
        return 0

    score = 10.0
    if features.bench_count == 0:
        score += 75
        reasons.append("playing Basic Pokemon prevents empty bench danger")
    elif features.bench_count == 1:
        score += 50
        reasons.append("playing Basic Pokemon improves fragile bench")
    elif not features.bench_is_stable:
        score += 22
        reasons.append("playing Basic Pokemon builds toward stable bench")
    else:
        score -= 145
        reasons.append("bench is already stable; avoid filling slots without a strong reason")

    if intent.card and intent.card.hp:
        score += min(intent.card.hp / 12, 18)
    if intent.tags.has_ability:
        score += 25
        reasons.append("bench candidate has an ability")
    if intent.tags.best_damage >= 80:
        score += 20
        reasons.append("bench candidate can become a useful attacker")

    duplicate_count = _duplicate_bench_count(intent, snapshot)
    if duplicate_count:
        score -= 25 * duplicate_count
        reasons.append("duplicate bench Pokemon is less urgent")
    return score


def _score_attach_energy(
    intent: ActionIntent,
    snapshot: GameSnapshot,
    mode: Mode,
    reasons: list[str],
) -> float:
    if intent.kind != "attach_energy":
        return 0

    target = intent.action.target
    score = 35.0
    if mode == Mode.BUILD:
        score += 15
        reasons.append("energy attachment develops future pressure")
    if target:
        if target == snapshot.us.active:
            score += 15
            reasons.append("active Pokemon may attack sooner")
        if target.energy_count == 0:
            score += 12
            reasons.append("target has no energy yet")
        if hp_ratio(target) < 0.30:
            score -= 25
            reasons.append("target is close to being knocked out")
        score += min(target.max_hp / 20, 18)
    return score


def _score_play_trainer(
    intent: ActionIntent,
    features: BoardFeatures,
    mode: Mode,
    reasons: list[str],
) -> float:
    if intent.kind != "play_trainer":
        return 0

    score = 25.0
    if intent.consumes_supporter:
        score += 8
        if intent.shuffles_hand:
            score -= 15
            reasons.append("shuffle-hand Supporter is better after other useful actions")
    if intent.tags.evolves:
        score += 70
        reasons.append("trainer can accelerate evolution")
    if intent.tags.disrupts_opponent:
        score += 55 if mode == Mode.PRESSURE else 35
        reasons.append("trainer can disrupt opponent active")
    if intent.tags.switches_self:
        score += 35 if mode == Mode.SURVIVE else 20
        reasons.append("trainer can reposition our active")
    if intent.tags.searches_deck:
        score += 35
        reasons.append("trainer searches deck for setup pieces")
    if intent.tags.draws_cards:
        score += 25
        reasons.append("trainer draws cards")
    if intent.tags.accelerates_energy:
        score += 45
        reasons.append("trainer accelerates energy")
    if intent.tags.heals:
        score += 35 if mode == Mode.SURVIVE else 12
        reasons.append("trainer can heal")
    if features.bench_is_fragile:
        if intent.tags.benches_basic_pokemon:
            score += 95 if features.bench_is_empty else 75
            reasons.append("bench danger: trainer can put Basic Pokemon onto the Bench")
        elif intent.tags.searches_basic_pokemon:
            score += 80 if features.bench_is_empty else 60
            reasons.append("bench danger: trainer can find Basic Pokemon")
        elif intent.tags.searches_pokemon:
            score += 60 if features.bench_is_empty else 45
            reasons.append("bench danger: trainer can find Pokemon")
        elif intent.tags.refreshes_hand:
            score += 45 if features.bench_is_empty else 35
            reasons.append("bench danger: trainer refreshes hand to find Pokemon")
        elif intent.tags.draws_cards:
            score += 35 if features.bench_is_empty else 25
            reasons.append("bench danger: trainer draws toward Basic Pokemon")
    if features.deck_critical and (intent.tags.draws_cards or intent.tags.searches_deck):
        score -= 80
        reasons.append("low deck: avoid draw/search")
    return score


def _score_attack(intent: ActionIntent, features: BoardFeatures, mode: Mode, reasons: list[str]) -> float:
    if intent.kind != "attack":
        return 0

    score = 75 if mode == Mode.PRESSURE else 45
    reasons.append("attacking advances the game")
    if features.opponent_active_vulnerable:
        score += 45
        reasons.append("opponent active is already damaged")
    if features.deck_critical:
        score += 20
        reasons.append("low deck: prefer board actions over drawing")
    return score


def _score_retreat(intent: ActionIntent, mode: Mode, reasons: list[str]) -> float:
    if intent.kind != "retreat":
        return 0
    reasons.append("retreat can save or reposition the active Pokemon")
    return 40 if mode == Mode.SURVIVE else 10


def score_intent(
    intent: ActionIntent,
    snapshot: GameSnapshot,
    features: BoardFeatures,
    mode: Mode,
) -> ScoredAction:
    score = 0.0
    reasons: list[str] = []

    if intent.kind == "end_turn":
        score -= 100
        reasons.append("ending turn is fallback only")

    score += _score_forced_choice(intent, reasons)
    score += _score_retreat(intent, mode, reasons)
    score += _score_promote_active(intent, reasons)
    score += _score_choose_new_active(intent, reasons)
    score += _score_setup_bench(intent, snapshot, features, reasons)
    score += _score_play_basic(intent, snapshot, features, reasons)
    score += _score_attach_energy(intent, snapshot, mode, reasons)
    score += _score_play_trainer(intent, features, mode, reasons)
    score += _score_attack(intent, features, mode, reasons)

    if intent.kind == "unknown":
        score += 1
        reasons.append("unknown legal action kept as fallback")

    if intent.kind not in {"end_turn", "unknown"}:
        score += 5

    return ScoredAction(intent=intent, score=score, reasons=tuple(reasons))
