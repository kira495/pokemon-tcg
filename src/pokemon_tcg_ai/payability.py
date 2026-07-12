"""Tri-state attack payability from attached energy (addendum §§1-2).

CABT legality authority: an ATTACK option exposed by the engine is legal now,
period — nothing here overrides that. This model answers *hypothetical*
questions only: could this Pokémon attack if promoted, what would one more
attachment enable, what can the opponent's board plausibly pay.

Payability is an interval, not a boolean:

* pessimistic supply — every attached card contributes only what it is
  guaranteed to provide (unknown cards contribute nothing),
* optimistic supply — unknown cards contribute ``unknown_max_provision()``
  units of any type (a conservative DB-wide bound; never assume 1).

``DEFINITELY_PAYABLE`` = payable on the pessimistic supply.
``DEFINITELY_NOT_PAYABLE`` = unpayable even on the optimistic supply.
Everything between is ``UNCERTAIN`` — never silently collapsed to ready.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .card_db import parse_damage
from .models import AttackDefinition, CardDefinition, PokemonInPlay
from .special_energy import ProvisionMode, rule_for, unknown_max_provision


DEFINITELY_PAYABLE = "definitely_payable"
UNCERTAIN = "uncertain"
DEFINITELY_NOT_PAYABLE = "definitely_not_payable"


@dataclass(frozen=True)
class SupplyUnit:
    """One unit of energy provision; ``types`` None means usable as any type."""

    types: frozenset[str] | None


@dataclass(frozen=True)
class EnergySupply:
    pessimistic: tuple[SupplyUnit, ...]
    optimistic: tuple[SupplyUnit, ...]
    has_unknown: bool


@dataclass(frozen=True)
class AttackPayability:
    status: str  # DEFINITELY_PAYABLE | UNCERTAIN | DEFINITELY_NOT_PAYABLE
    exact: bool  # True when no unknown contributions were involved
    shortfall_lower: int  # units short on the optimistic supply (best case)
    shortfall_upper: int  # units short on the pessimistic supply (worst case)


def energy_supply(
    pokemon: PokemonInPlay,
    cards: Mapping[int, CardDefinition],
) -> EnergySupply:
    """Interval supply from a Pokémon's attached energy.

    Attached energy ids come from ``energies`` (card ids, verified against
    replays) with ``energy_cards`` as fallback.
    """
    attached_ids = list(pokemon.energies) or [card.card_id for card in pokemon.energy_cards]
    holder = cards.get(pokemon.card_id)

    pessimistic: list[SupplyUnit] = []
    optimistic: list[SupplyUnit] = []
    has_unknown = False
    unknown_bound = unknown_max_provision()

    for card_id in attached_ids:
        card = cards.get(int(card_id))
        if card is None:
            # Not in the DB at all: guaranteed nothing, plausibly a lot.
            has_unknown = True
            optimistic.extend(SupplyUnit(None) for _ in range(unknown_bound))
            continue
        if card.is_basic_energy:
            unit = SupplyUnit(frozenset({card.energy_type.value}))
            pessimistic.append(unit)
            optimistic.append(unit)
            continue
        if card.is_special_energy:
            rule = rule_for(card.card_id)
            mode = rule.mode_for_holder(holder) if rule is not None else None
            if mode is None:
                # Unmodeled special energy (or undecidable holder):
                # propagate UNCERTAIN with the conservative wide bound.
                has_unknown = True
                optimistic.extend(SupplyUnit(None) for _ in range(unknown_bound))
                continue
            if mode.types == frozenset({"C"}):
                # AUDIT FINDING (2026-07, two independent cards — Neo Upper on
                # a Basic, Mist on Golbat): the engine exposed typed-cost
                # attacks payable with only {C}-providing Special Energy
                # attached. CABT apparently treats "provides {C}" as generic
                # energy. Until a targeted probe settles it: pessimistically
                # these units pay only {C} costs, optimistically any type —
                # payability around them is UNCERTAIN toward typed costs,
                # never definitely-not.
                has_unknown = True
                pessimistic.extend(SupplyUnit(frozenset({"C"})) for _ in range(mode.units))
                optimistic.extend(SupplyUnit(None) for _ in range(mode.units))
                continue
            units = _mode_units(mode)
            pessimistic.extend(units)
            optimistic.extend(units)
            continue
        # A non-energy card in the energy list (engine oddity): contribute
        # nothing pessimistically, one wildcard optimistically.
        has_unknown = True
        optimistic.append(SupplyUnit(None))

    return EnergySupply(
        pessimistic=tuple(pessimistic),
        optimistic=tuple(optimistic),
        has_unknown=has_unknown,
    )


def _mode_units(mode: ProvisionMode) -> list[SupplyUnit]:
    return [SupplyUnit(mode.types) for _ in range(mode.units)]


def can_pay(cost_symbols: tuple[str, ...], units: tuple[SupplyUnit, ...]) -> bool:
    """Exact feasibility via bipartite matching (needs x units).

    A unit covers a typed need when its type set contains the type (or is
    wildcard); a colorless "C" need is covered by any unit.
    """
    needs = list(cost_symbols)
    if len(units) < len(needs):
        return False
    matched: dict[int, int] = {}  # unit index -> need index

    def covers(unit: SupplyUnit, need: str) -> bool:
        return need == "C" or unit.types is None or need in unit.types

    def augment(need_index: int, visited: set[int]) -> bool:
        for unit_index, unit in enumerate(units):
            if unit_index in visited or not covers(unit, needs[need_index]):
                continue
            visited.add(unit_index)
            if unit_index not in matched or augment(matched[unit_index], visited):
                matched[unit_index] = need_index
                return True
        return False

    # Match most-constrained needs first (typed before colorless).
    order = sorted(range(len(needs)), key=lambda i: needs[i] == "C")
    for need_index in order:
        if not augment(need_index, set()):
            return False
    return True


def _max_matching(cost_symbols: tuple[str, ...], units: tuple[SupplyUnit, ...]) -> int:
    """Size of the maximum needs-units matching (for shortfall estimates)."""
    needs = list(cost_symbols)
    matched: dict[int, int] = {}

    def covers(unit: SupplyUnit, need: str) -> bool:
        return need == "C" or unit.types is None or need in unit.types

    def augment(need_index: int, visited: set[int]) -> bool:
        for unit_index, unit in enumerate(units):
            if unit_index in visited or not covers(unit, needs[need_index]):
                continue
            visited.add(unit_index)
            if unit_index not in matched or augment(matched[unit_index], visited):
                matched[unit_index] = need_index
                return True
        return False

    size = 0
    order = sorted(range(len(needs)), key=lambda i: needs[i] == "C")
    for need_index in order:
        if augment(need_index, set()):
            size += 1
    return size


def attack_payability(
    attack: AttackDefinition,
    supply: EnergySupply,
) -> AttackPayability:
    cost = attack.energy_cost.symbols
    payable_worst = can_pay(cost, supply.pessimistic)
    payable_best = can_pay(cost, supply.optimistic)

    if payable_worst:
        status = DEFINITELY_PAYABLE
    elif not payable_best:
        status = DEFINITELY_NOT_PAYABLE
    else:
        status = UNCERTAIN

    return AttackPayability(
        status=status,
        exact=not supply.has_unknown,
        shortfall_lower=max(0, len(cost) - _max_matching(cost, supply.optimistic)),
        shortfall_upper=max(0, len(cost) - _max_matching(cost, supply.pessimistic)),
    )


@dataclass(frozen=True)
class PokemonAttackReadiness:
    """Payability across a Pokémon's damaging attacks."""

    ready_exact: bool          # some damaging attack is definitely payable
    ready_optimistic: bool     # some damaging attack is not definitely unpayable
    uncertain: bool            # optimistic-but-not-exact readiness
    shortfall_lower: int       # best case units short for the cheapest damaging attack
    shortfall_upper: int       # worst case units short for the cheapest damaging attack


def attack_readiness(
    pokemon: PokemonInPlay | None,
    cards: Mapping[int, CardDefinition],
) -> PokemonAttackReadiness:
    if pokemon is None:
        return PokemonAttackReadiness(False, False, False, 0, 0)
    card = cards.get(pokemon.card_id)
    if card is None:
        return PokemonAttackReadiness(False, False, False, 0, 0)
    damaging = [
        attack
        for attack in card.attacks
        if not attack.is_ability and parse_damage(attack.damage) > 0
    ]
    if not damaging:
        return PokemonAttackReadiness(False, False, False, 0, 0)

    supply = energy_supply(pokemon, cards)
    results = [attack_payability(attack, supply) for attack in damaging]
    ready_exact = any(result.status == DEFINITELY_PAYABLE for result in results)
    ready_optimistic = any(result.status != DEFINITELY_NOT_PAYABLE for result in results)
    return PokemonAttackReadiness(
        ready_exact=ready_exact,
        ready_optimistic=ready_optimistic,
        uncertain=ready_optimistic and not ready_exact,
        shortfall_lower=min(result.shortfall_lower for result in results),
        shortfall_upper=min(result.shortfall_upper for result in results),
    )


# --- damage and prize estimates (DERIVED_ESTIMATED unless stated) ------------

WEAKNESS_MULTIPLIER = 2
RESISTANCE_REDUCTION = 30


def damage_estimate(damage: str) -> tuple[int, bool]:
    """(base damage, is_variable). "30x" -> (30, True); "120" -> (120, False)."""
    base = parse_damage(damage)
    text = (damage or "").strip()
    is_variable = bool(text) and text != "n/a" and not text.isdigit()
    return base, is_variable


def modeled_damage_vs(
    attacker: CardDefinition | None,
    defender: CardDefinition | None,
) -> tuple[int, bool]:
    """Best-attack damage adjusted for weakness/resistance card facts.

    ESTIMATED: attack effects and in-play modifiers are not applied; weakness
    is x2 and resistance -30 per the MEG rulebook's standard scheme.
    """
    if attacker is None or not attacker.attacks:
        return 0, False
    best = max(
        (damage_estimate(attack.damage) for attack in attacker.attacks if not attack.is_ability),
        key=lambda pair: pair[0],
        default=(0, False),
    )
    damage, is_variable = best
    if damage <= 0 or defender is None:
        return damage, is_variable
    attacker_type = attacker.card_type.strip("{} ")
    if attacker_type:
        if defender.weakness.strip("{} ") == attacker_type:
            damage *= WEAKNESS_MULTIPLIER
        elif defender.resistance.strip("{} ") == attacker_type:
            damage = max(0, damage - RESISTANCE_REDUCTION)
    return damage, is_variable


def base_prize_worth(card: CardDefinition | None) -> int:
    """DERIVED_EXACT: prizes the opponent takes for KOing this card.

    Rule classes per the MEG rulebook: Mega Pokémon ex -> 3, Pokémon ex -> 2,
    otherwise 1.
    """
    if card is None:
        return 1
    if card.rule == "Mega Pokémon ex":
        return 3
    if card.rule == "Pokémon ex":
        return 2
    # Fallback for future rule-box variants that keep "ex" wording.
    if card.is_ex:
        return 2
    return 1


__all__ = [
    "AttackPayability",
    "DEFINITELY_NOT_PAYABLE",
    "DEFINITELY_PAYABLE",
    "EnergySupply",
    "PokemonAttackReadiness",
    "SupplyUnit",
    "UNCERTAIN",
    "attack_payability",
    "attack_readiness",
    "base_prize_worth",
    "can_pay",
    "damage_estimate",
    "energy_supply",
    "modeled_damage_vs",
]
