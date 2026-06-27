"""Board-level facts used by policy rules.

This module keeps raw game-state interpretation away from scoring. Later, these
features can also become the first simple feature vector for ML experiments.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import GameSnapshot, Mode, PokemonState


DESIRED_BENCH_SIZE = 2
LOW_DECK_COUNT = 20
CRITICAL_DECK_COUNT = 10


def hp_ratio(pokemon: PokemonState | None) -> float:
    if not pokemon or not pokemon.max_hp:
        return 1.0
    return pokemon.hp / pokemon.max_hp


@dataclass(frozen=True)
class BoardFeatures:
    desired_bench_size: int
    bench_count: int
    bench_slots_needed: int
    bench_is_empty: bool
    bench_is_fragile: bool
    bench_is_stable: bool
    active_hp_ratio: float
    active_in_danger: bool
    active_low_hp: bool
    has_bench_energy: bool
    deck_low: bool
    deck_critical: bool
    losing_deck_race: bool
    opponent_active_hp_ratio: float
    opponent_active_vulnerable: bool
    opponent_deck_low: bool
    opponent_deckout_target: bool


def build_features(snapshot: GameSnapshot) -> BoardFeatures:
    bench_count = len(snapshot.us.bench)
    active_ratio = hp_ratio(snapshot.us.active)
    opponent_ratio = hp_ratio(snapshot.opponent.active)
    return BoardFeatures(
        desired_bench_size=DESIRED_BENCH_SIZE,
        bench_count=bench_count,
        bench_slots_needed=max(0, DESIRED_BENCH_SIZE - bench_count),
        bench_is_empty=bench_count == 0,
        bench_is_fragile=bench_count <= 1,
        bench_is_stable=bench_count >= DESIRED_BENCH_SIZE,
        active_hp_ratio=active_ratio,
        active_in_danger=active_ratio <= 0.35,
        active_low_hp=active_ratio <= 0.45,
        has_bench_energy=any(p.energy_count for p in snapshot.us.bench),
        deck_low=snapshot.us.deck_count <= LOW_DECK_COUNT,
        deck_critical=snapshot.us.deck_count <= CRITICAL_DECK_COUNT,
        losing_deck_race=snapshot.us.deck_count + 12 <= snapshot.opponent.deck_count,
        opponent_active_hp_ratio=opponent_ratio,
        opponent_active_vulnerable=opponent_ratio <= 0.45,
        opponent_deck_low=snapshot.opponent.deck_count <= LOW_DECK_COUNT,
        opponent_deckout_target=(
            snapshot.opponent.deck_count <= LOW_DECK_COUNT
            and snapshot.us.deck_count > snapshot.opponent.deck_count + 6
        ),
    )


def choose_mode(snapshot: GameSnapshot, features: BoardFeatures) -> Mode:
    danger = 0
    pressure = 0

    if features.bench_is_empty:
        danger += 100
    elif features.bench_is_fragile:
        danger += 70

    if features.active_in_danger:
        danger += 35
    if features.deck_low:
        danger += 50
    if features.losing_deck_race:
        danger += 40
    if not features.has_bench_energy:
        danger += 15

    if snapshot.us.active and snapshot.us.active.energy_count > 0:
        pressure += 20 * snapshot.us.active.energy_count
    if features.opponent_active_vulnerable:
        pressure += 50
    if features.opponent_deckout_target:
        pressure += 60

    if danger >= 50:
        return Mode.SURVIVE
    if pressure >= 50:
        return Mode.PRESSURE
    return Mode.BUILD
