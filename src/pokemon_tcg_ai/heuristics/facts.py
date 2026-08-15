"""Belief-independent facts derived from observations and card definitions.

This module intentionally stops before strategic scoring.  It exposes stable
inputs to a future deck profile, heuristic planner, search implementation, or
learned policy without deciding that one attacker or Bench candidate is best.

CABT remains the legality and rules authority.  In particular, printed attack
readiness does not account for effects, prevention, status, or altered costs.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Collection, Mapping
from dataclasses import dataclass

from ..actions import PlayOption
from ..cabt_protocol import SelectContext
from .damage import DamageEstimate, estimate_attack_damage
from ..models import (
    CardDefinitionIndex,
    CardReference,
    EnergyType,
    PlayerIndex,
    PokemonInPlay,
    WireEnergyType,
    WirePlayerIndex,
    Zone,
)
from ..observation import ParsedObservation


@dataclass(frozen=True, kw_only=True)
class BoardPosition:
    """One current board location, not a stable physical identity."""

    player_index: PlayerIndex
    zone: Zone
    index: int


@dataclass(frozen=True, kw_only=True)
class BoardPokemon:
    """A visible Pokémon joined to its exact current board position."""

    position: BoardPosition
    pokemon: PokemonInPlay

    @property
    def reference(self) -> CardReference:
        return CardReference(
            card_id=self.pokemon.card_id,
            serial=self.pokemon.serial,
            player_index=self.pokemon.player_index,
        )


@dataclass(frozen=True, kw_only=True)
class BoardSurvivalFacts:
    """Observed occupancy facts relevant to immediate board survival."""

    player_index: PlayerIndex
    active_occupied: bool
    bench_occupied: int
    visible_bench: int
    bench_capacity: int | None
    bench_available_slots: int | None

    @property
    def active_loss_ends_board(self) -> bool:
        """Whether removing the occupied Active would leave no Pokémon."""

        return self.active_occupied and self.bench_occupied == 0


@dataclass(frozen=True, kw_only=True)
class EnergyCostStatus:
    """Printed-cost coverage by currently observed effective Energy units.

    The lower and upper bounds differ only when a future/unknown Energy enum
    prevents this client from proving compatibility.  This uncertainty is a
    protocol-semantic uncertainty, not a hidden-card belief.
    """

    required_units: tuple[WireEnergyType, ...]
    attached_units: tuple[WireEnergyType, ...]
    minimum_additional_units: int
    maximum_additional_units: int
    unmet_units: tuple[WireEnergyType, ...] | None

    @property
    def is_exact(self) -> bool:
        return self.minimum_additional_units == self.maximum_additional_units

    @property
    def is_ready(self) -> bool | None:
        """True/False when provable, otherwise None."""

        if self.maximum_additional_units == 0:
            return True
        if self.minimum_additional_units > 0:
            return False
        return None


@dataclass(frozen=True, kw_only=True)
class EvolutionPath:
    """One definition-level path, including its source and destination."""

    card_ids: tuple[int, ...]

    @property
    def source_card_id(self) -> int:
        return self.card_ids[0]

    @property
    def target_card_id(self) -> int:
        return self.card_ids[-1]

    @property
    def evolution_steps(self) -> int:
        return len(self.card_ids) - 1


@dataclass(frozen=True, kw_only=True)
class AttackerRoute:
    """Structural requirements for one printed attack from one board Pokémon.

    `evolution_steps`, `energy`, and `requires_promotion` deliberately remain
    separate.  Combining them into "turns until attack" requires assumptions
    about draws, acceleration, switching, evolution effects, and turn order.

    `base_damage` stays the printed CABT-executable value; `damage` is the
    conservative effective-damage interval resolved from exact Effect IR and
    visible state.  Valuation must prefer `effective_damage`.
    """

    board_pokemon: BoardPokemon
    evolution_path: EvolutionPath
    attack_card_id: int
    attack_index: int
    attack_id: int | None
    attack_name: str
    base_damage: int
    energy: EnergyCostStatus
    damage: DamageEstimate | None = None

    @property
    def evolution_steps(self) -> int:
        return self.evolution_path.evolution_steps

    @property
    def requires_promotion(self) -> bool:
        return self.board_pokemon.position.zone == Zone.BENCH

    @property
    def effective_damage(self) -> int:
        return self.damage.likely if self.damage is not None else self.base_damage

    @property
    def damage_ceiling(self) -> int:
        return (
            self.damage.ceiling if self.damage is not None else self.base_damage
        )


@dataclass(frozen=True, kw_only=True)
class LegalBenchCandidate:
    """A Basic Pokémon CABT currently offers as a legal main-phase play."""

    choice_index: int
    hand_index: int
    card_id: int
    runtime_card: CardReference | None


def _resolve_player_index(
    parsed: ParsedObservation,
    player_index: WirePlayerIndex | None,
) -> PlayerIndex | None:
    snapshot = parsed.snapshot
    if snapshot is None:
        return None
    resolved = snapshot.view_player_index if player_index is None else player_index
    if resolved not in (0, 1):
        if player_index is None:
            return None
        raise ValueError(
            f"player index must be 0 or 1, got {player_index}"
        )
    return PlayerIndex(resolved)


def board_pokemon(
    parsed: ParsedObservation,
    *,
    player_index: WirePlayerIndex | None = None,
) -> tuple[BoardPokemon, ...]:
    """Return visible in-play Pokémon in stable Active-then-Bench order."""

    snapshot = parsed.snapshot
    resolved = _resolve_player_index(parsed, player_index)
    if snapshot is None or resolved is None:
        return ()
    player = snapshot.player(resolved)
    found: list[BoardPokemon] = []
    for index, pokemon in enumerate(player.active_slots):
        if pokemon is not None:
            found.append(
                BoardPokemon(
                    position=BoardPosition(
                        player_index=resolved,
                        zone=Zone.ACTIVE,
                        index=index,
                    ),
                    pokemon=pokemon,
                )
            )
    for index, pokemon in enumerate(player.bench):
        if pokemon is not None:
            found.append(
                BoardPokemon(
                    position=BoardPosition(
                        player_index=resolved,
                        zone=Zone.BENCH,
                        index=index,
                    ),
                    pokemon=pokemon,
                )
            )
    return tuple(found)


def board_survival_facts(
    parsed: ParsedObservation,
    *,
    player_index: WirePlayerIndex | None = None,
) -> BoardSurvivalFacts | None:
    """Return occupancy facts without guessing hidden slot identities."""

    snapshot = parsed.snapshot
    resolved = _resolve_player_index(parsed, player_index)
    if snapshot is None or resolved is None:
        return None
    player = snapshot.player(resolved)
    return BoardSurvivalFacts(
        player_index=resolved,
        active_occupied=player.has_active_slot,
        bench_occupied=player.bench_count,
        visible_bench=len(player.visible_bench),
        bench_capacity=player.bench_max,
        bench_available_slots=player.bench_available_slots,
    )


def _energy_compatibility(
    required: WireEnergyType,
    attached: WireEnergyType,
) -> bool | None:
    """Return proven compatibility, incompatibility, or unknown."""

    if required == EnergyType.COLORLESS:
        return True
    if (
        not isinstance(required, EnergyType)
        or required == EnergyType.UNKNOWN
        or not isinstance(attached, EnergyType)
        or attached == EnergyType.UNKNOWN
    ):
        return None
    required_mask = required.engine_mask
    attached_mask = attached.engine_mask
    if required_mask is None or attached_mask is None:
        return None
    return bool(required_mask & attached_mask)


def _requirement_priority(
    unit: WireEnergyType,
    original_index: int,
) -> tuple[int, int, int]:
    if unit == EnergyType.COLORLESS:
        return (3, 0, original_index)
    if isinstance(unit, EnergyType):
        mask = unit.engine_mask
        if mask is not None:
            return (0, mask.bit_count(), original_index)
    return (2, 0, original_index)


def _maximum_energy_matching(
    required: tuple[WireEnergyType, ...],
    attached: tuple[WireEnergyType, ...],
    *,
    allow_unknown: bool,
) -> tuple[int, tuple[WireEnergyType, ...]]:
    """Maximum bipartite matching with typed requirements considered first."""

    attached_to_requirement: list[int | None] = [None] * len(attached)
    requirement_order = sorted(
        range(len(required)),
        key=lambda index: _requirement_priority(required[index], index),
    )

    def augment(requirement_index: int, seen: set[int]) -> bool:
        for attached_index, attached_unit in enumerate(attached):
            if attached_index in seen:
                continue
            compatible = _energy_compatibility(
                required[requirement_index],
                attached_unit,
            )
            if compatible is not True and not (
                allow_unknown and compatible is None
            ):
                continue
            seen.add(attached_index)
            previous = attached_to_requirement[attached_index]
            if previous is None or augment(previous, seen):
                attached_to_requirement[attached_index] = requirement_index
                return True
        return False

    matched = 0
    for requirement_index in requirement_order:
        if augment(requirement_index, set()):
            matched += 1
    matched_requirements = {
        index
        for index in attached_to_requirement
        if index is not None
    }
    unmet = tuple(
        unit
        for index, unit in enumerate(required)
        if index not in matched_requirements
    )
    return matched, unmet


def energy_cost_status(
    required_units: Collection[WireEnergyType],
    attached_units: Collection[WireEnergyType],
) -> EnergyCostStatus:
    """Compare a printed attack cost with observed effective Energy units."""

    required = tuple(required_units)
    attached = tuple(attached_units)
    proven_matched, proven_unmet = _maximum_energy_matching(
        required,
        attached,
        allow_unknown=False,
    )
    possible_matched, _ = _maximum_energy_matching(
        required,
        attached,
        allow_unknown=True,
    )
    has_unknown_semantics = any(
        not isinstance(unit, EnergyType) or unit == EnergyType.UNKNOWN
        for unit in (*required, *attached)
    )
    return EnergyCostStatus(
        required_units=required,
        attached_units=attached,
        minimum_additional_units=len(required) - possible_matched,
        maximum_additional_units=len(required) - proven_matched,
        unmet_units=None if has_unknown_semantics else proven_unmet,
    )


def evolution_paths(
    definitions: CardDefinitionIndex,
    source_card_id: int,
    *,
    allowed_card_ids: Collection[int],
    target_card_ids: Collection[int] | None = None,
) -> tuple[EvolutionPath, ...]:
    """Enumerate deck/pool-restricted descendants of one printed Pokémon.

    The source is always allowed because it may already be in play.  Every
    returned path includes the source, and only paths with at least one
    evolution edge are returned.
    """

    if source_card_id not in definitions.cards:
        return ()
    allowed = frozenset(allowed_card_ids)
    targets = (
        None if target_card_ids is None else frozenset(target_card_ids)
    )
    queue: deque[tuple[int, ...]] = deque([(source_card_id,)])
    found: list[EvolutionPath] = []
    while queue:
        path = queue.popleft()
        for link in definitions.evolution_graph.children_for_card_id(path[-1]):
            child_id = link.child_card_id
            if child_id not in allowed or child_id in path:
                continue
            child_path = (*path, child_id)
            if targets is None or child_id in targets:
                found.append(EvolutionPath(card_ids=child_path))
            queue.append(child_path)
    return tuple(
        sorted(
            found,
            key=lambda path: (path.evolution_steps, path.card_ids),
        )
    )


def attacker_routes(
    parsed: ParsedObservation,
    definitions: CardDefinitionIndex,
    *,
    player_index: WirePlayerIndex | None = None,
    allowed_evolution_card_ids: Collection[int] | None = None,
    deck_card_counts: Mapping[int, int] | None = None,
) -> tuple[AttackerRoute, ...]:
    """Return structural printed-attack routes from the observed board.

    With no `allowed_evolution_card_ids`, only attacks on current forms are
    returned.  Supplying exact-deck or known-pool IDs adds compatible evolution
    routes without assuming that those cards are currently accessible.
    `deck_card_counts` (the full controlled 60-card multiset) enables
    own-deck mill expectations in the effective-damage estimate.
    """

    resolved_player = _resolve_player_index(parsed, player_index)
    routes: list[AttackerRoute] = []
    for board_entry in board_pokemon(
        parsed,
        player_index=player_index,
    ):
        current_path = EvolutionPath(
            card_ids=(board_entry.pokemon.card_id,)
        )
        paths = [current_path]
        if allowed_evolution_card_ids is not None:
            paths.extend(
                evolution_paths(
                    definitions,
                    board_entry.pokemon.card_id,
                    allowed_card_ids=allowed_evolution_card_ids,
                )
            )
        for path in paths:
            definition = definitions.cards.get(path.target_card_id)
            if definition is None:
                continue
            for attack_index, attack in enumerate(definition.attacks):
                routes.append(
                    AttackerRoute(
                        board_pokemon=board_entry,
                        evolution_path=path,
                        attack_card_id=definition.card_id,
                        attack_index=attack_index,
                        attack_id=attack.attack_id,
                        attack_name=attack.name,
                        base_damage=attack.base_damage,
                        energy=energy_cost_status(
                            attack.cost_types,
                            board_entry.pokemon.energy_units,
                        ),
                        damage=(
                            estimate_attack_damage(
                                attack,
                                snapshot=parsed.snapshot,
                                actor=resolved_player,
                                attacker=board_entry.pokemon,
                                definitions=definitions.cards,
                                deck_card_counts=deck_card_counts,
                            )
                            if resolved_player is not None
                            else None
                        ),
                    )
                )
    return tuple(routes)


def legal_bench_candidates(
    parsed: ParsedObservation,
    definitions: CardDefinitionIndex,
) -> tuple[LegalBenchCandidate, ...]:
    """Return Basic Pokémon CABT offers as legal main-phase Play options."""

    prompt = parsed.actionable_prompt
    if prompt is None or prompt.context != SelectContext.MAIN:
        return ()
    if len(prompt.options) != len(parsed.definition_links.options):
        return ()
    candidates: list[LegalBenchCandidate] = []
    for option, option_links in zip(
        prompt.options,
        parsed.definition_links.options,
        strict=True,
    ):
        if not isinstance(option, PlayOption) or option.hand_index is None:
            continue
        subject = option_links.subject
        if subject is None or subject.definition_card_id is None:
            continue
        definition = definitions.cards.get(subject.definition_card_id)
        if definition is None or not definition.is_basic_pokemon:
            continue
        candidates.append(
            LegalBenchCandidate(
                choice_index=option.choice_index,
                hand_index=option.hand_index,
                card_id=definition.card_id,
                runtime_card=subject.runtime_card,
            )
        )
    return tuple(candidates)


__all__ = [
    "AttackerRoute",
    "BoardPokemon",
    "BoardPosition",
    "BoardSurvivalFacts",
    "EnergyCostStatus",
    "EvolutionPath",
    "LegalBenchCandidate",
    "attacker_routes",
    "board_pokemon",
    "board_survival_facts",
    "energy_cost_status",
    "evolution_paths",
    "legal_bench_candidates",
]
