"""Card-specific Special Energy provision rules (addendum §2).

Each ``SpecialEnergyRule`` keeps its concerns separated:

* ``attach_restriction`` — who the card may legally be attached to (informational;
  CABT enforces legality, we never re-derive it),
* provision (``base_mode`` + ``conditional_modes`` on decidable holder facts),
* ``unrelated_effects`` — effects that do not change Energy provision (HP buffs,
  prize modifiers, on-attach draws, ...), recorded so they are not silently lost.

Unknown Special Energy propagates UNCERTAIN: pessimistically it provides
nothing, optimistically it provides ``unknown_max_provision()`` units of any
type — a conservative database-wide upper bound, NOT 1. A model must never
conclude "definitely unpayable" from an assumed small provision on a card we
have not modeled.

Legacy Energy note: its every-type/1-at-a-time provision is unconditional
while attached; the once-per-game clause applies to its prize-reduction
effect, which is provision-unrelated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from .models import CardDefinition


# Provision type sets use CSV energy symbols ("G", "R", "W", "L", "P", "F",
# "D", "M", "N", "C"). ``ANY_TYPE`` (None) means the unit can act as every type.
ANY_TYPE = None

# Decidable holder conditions (all resolvable from the holder CardDefinition).
CONDITION_NONE = "none"
CONDITION_HOLDER_IS_STAGE2 = "holder_is_stage2"
CONDITION_HOLDER_IS_BASIC = "holder_is_basic"
CONDITION_HOLDER_IS_EVOLUTION = "holder_is_evolution"
CONDITION_HOLDER_IS_TEAM_ROCKET = "holder_is_team_rocket"

COVERAGE_MODELED = "modeled"
COVERAGE_PARTIAL = "partial"
COVERAGE_UNKNOWN = "unknown"

# Floor for the unknown-card optimistic bound. Some Special Energy provide 2
# or 3 units (Team Rocket's, Neo Upper, Ignition); future sets may exceed the
# current registry, so the bound never drops below this floor.
UNKNOWN_PROVISION_FLOOR = 3


@dataclass(frozen=True)
class ProvisionMode:
    """``units`` Energy at a time, each usable as one of ``types`` (None = any)."""

    units: int
    types: frozenset[str] | None = ANY_TYPE

    def __post_init__(self) -> None:
        if self.units < 0:
            raise ValueError("units must be >= 0")


@dataclass(frozen=True)
class SpecialEnergyRule:
    card_id: int
    name: str
    # None = the base provision is UNDECIDABLE under our model (audit finding
    # or unprobed engine semantics): payability stays UNCERTAIN whenever the
    # base mode would apply.
    base_mode: ProvisionMode | None
    conditional_modes: tuple[tuple[str, ProvisionMode], ...] = ()
    attach_restriction: str | None = None
    unrelated_effects: tuple[str, ...] = ()
    coverage: str = COVERAGE_MODELED

    def mode_for_holder(self, holder: CardDefinition | None) -> ProvisionMode | None:
        """The applicable provision mode, or None when undecidable."""
        if not self.conditional_modes:
            return self.base_mode
        if holder is None:
            return None
        for condition, mode in self.conditional_modes:
            if _condition_holds(condition, holder):
                return mode
        return self.base_mode


def _condition_holds(condition: str, holder: CardDefinition) -> bool:
    if condition == CONDITION_NONE:
        return True
    if condition == CONDITION_HOLDER_IS_STAGE2:
        return holder.is_stage2
    if condition == CONDITION_HOLDER_IS_BASIC:
        return holder.is_basic_pokemon
    if condition == CONDITION_HOLDER_IS_EVOLUTION:
        return holder.is_stage1 or holder.is_stage2
    if condition == CONDITION_HOLDER_IS_TEAM_ROCKET:
        return holder.name.startswith("Team Rocket's")
    raise ValueError(f"unknown special energy condition {condition!r}")


def _single(symbol: str) -> frozenset[str]:
    return frozenset({symbol})


SPECIAL_ENERGY_RULES: Mapping[int, SpecialEnergyRule] = {
    rule.card_id: rule
    for rule in (
        SpecialEnergyRule(
            card_id=9,
            name="Boomerang Energy",
            base_mode=ProvisionMode(1, _single("C")),
            unrelated_effects=("returns_from_discard_after_attack_discard",),
        ),
        SpecialEnergyRule(
            card_id=10,
            name="Neo Upper Energy",
            # AUDIT FINDING (2026-07, feature_set 31fad3a81399): the engine
            # exposed an ATTACK with a typed {R} cost while Neo Upper on a
            # BASIC was this Pokemon's only energy — contradicting a
            # 1x{C}-only base provision. Engine legality is authoritative, so
            # the base mode is UNDECIDABLE until a targeted probe settles
            # whether CABT treats "provides {C}" as generic energy. Payability
            # around this card stays UNCERTAIN off-Stage-2 (never
            # definitely-payable, never definitely-not).
            base_mode=None,
            conditional_modes=(
                (CONDITION_HOLDER_IS_STAGE2, ProvisionMode(2, ANY_TYPE)),
            ),
            coverage=COVERAGE_PARTIAL,
        ),
        SpecialEnergyRule(
            card_id=11,
            name="Mist Energy",
            base_mode=ProvisionMode(1, _single("C")),
            unrelated_effects=("prevents_attack_effects_on_holder",),
        ),
        SpecialEnergyRule(
            card_id=12,
            name="Legacy Energy",
            # Every-type provision is unconditional while attached; only the
            # prize-reduction effect is once-per-game.
            base_mode=ProvisionMode(1, ANY_TYPE),
            unrelated_effects=("prize_modifier_minus_1_once_per_game",),
        ),
        SpecialEnergyRule(
            card_id=13,
            name="Enriching Energy",
            base_mode=ProvisionMode(1, _single("C")),
            unrelated_effects=("draw_4_on_attach_from_hand",),
        ),
        SpecialEnergyRule(
            card_id=14,
            name="Spiky Energy",
            base_mode=ProvisionMode(1, _single("C")),
            unrelated_effects=("counter_2_damage_counters_when_active_damaged",),
        ),
        SpecialEnergyRule(
            card_id=15,
            name="Team Rocket's Energy",
            # Observed attached implies the restriction held at attach time.
            base_mode=ProvisionMode(2, frozenset({"P", "D"})),
            attach_restriction="team_rockets_pokemon_only",
            unrelated_effects=("self_discard_if_holder_not_team_rockets",),
        ),
        SpecialEnergyRule(
            card_id=16,
            name="Prism Energy",
            base_mode=ProvisionMode(1, _single("C")),
            conditional_modes=(
                (CONDITION_HOLDER_IS_BASIC, ProvisionMode(1, ANY_TYPE)),
            ),
        ),
        SpecialEnergyRule(
            card_id=17,
            name="Ignition Energy",
            base_mode=ProvisionMode(1, _single("C")),
            conditional_modes=(
                (CONDITION_HOLDER_IS_EVOLUTION, ProvisionMode(3, _single("C"))),
            ),
            unrelated_effects=("self_discard_at_end_of_turn",),
        ),
        SpecialEnergyRule(
            card_id=18,
            name="Grow Grass Energy",
            base_mode=ProvisionMode(1, _single("G")),
            unrelated_effects=("plus_20_hp_for_grass_holder",),
        ),
        SpecialEnergyRule(
            card_id=19,
            name="Telepath Psychic Energy",
            base_mode=ProvisionMode(1, _single("P")),
            unrelated_effects=("search_2_basic_psychic_on_attach_from_hand",),
        ),
        SpecialEnergyRule(
            card_id=20,
            name="Rock Fighting Energy",
            base_mode=ProvisionMode(1, _single("F")),
            unrelated_effects=("prevents_attack_effects_on_fighting_holder",),
        ),
    )
}


def rule_for(card_id: int) -> SpecialEnergyRule | None:
    return SPECIAL_ENERGY_RULES.get(card_id)


def unknown_max_provision() -> int:
    """Conservative optimistic bound for unmodeled Special Energy.

    Never below ``UNKNOWN_PROVISION_FLOOR``: unknown cards must widen toward
    UNCERTAIN, never toward "definitely unpayable".
    """
    registry_max = max(
        (
            mode.units
            for rule in SPECIAL_ENERGY_RULES.values()
            for mode in (rule.base_mode, *(m for _, m in rule.conditional_modes))
            if mode is not None
        ),
        default=0,
    )
    return max(UNKNOWN_PROVISION_FLOOR, registry_max)


def coverage_report(cards: Mapping[int, CardDefinition]) -> dict:
    """Modeled / partial / unknown counts over the card DB's Special Energy."""
    entries = []
    counts = {COVERAGE_MODELED: 0, COVERAGE_PARTIAL: 0, COVERAGE_UNKNOWN: 0}
    for card in cards.values():
        if not card.is_special_energy:
            continue
        rule = rule_for(card.card_id)
        coverage = rule.coverage if rule is not None else COVERAGE_UNKNOWN
        counts[coverage] += 1
        entries.append({"card_id": card.card_id, "name": card.name, "coverage": coverage})
    return {
        "counts": counts,
        "unknown_max_provision": unknown_max_provision(),
        "cards": sorted(entries, key=lambda entry: entry["card_id"]),
    }


__all__ = [
    "ANY_TYPE",
    "COVERAGE_MODELED",
    "COVERAGE_PARTIAL",
    "COVERAGE_UNKNOWN",
    "ProvisionMode",
    "SPECIAL_ENERGY_RULES",
    "SpecialEnergyRule",
    "coverage_report",
    "rule_for",
    "unknown_max_provision",
]
