"""Evidence-consistent determinized-world sampling."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from random import Random

from ..heuristics.contracts import DeckProfile
from ..heuristics.deck_profile import build_deck_profile
from ..models import CardDefinition, PlayerIndex
from ..observation import ParsedObservation
from .belief import HiddenWorld, condition_known_cards_in_zone
from .posterior import BeliefState, DeckHypothesis


WORLD_SAMPLER_VERSION = "determinized-worlds.v1"


@dataclass(frozen=True, kw_only=True)
class DeterminizedWorld:
    world_id: str
    posterior_weight: float
    controlled_player: PlayerIndex
    own_deck_order: tuple[int, ...] | None
    own_prize_assignment: tuple[int, ...]
    opponent_deck_profile: DeckProfile | None
    opponent_deck_fingerprint: str
    opponent_deck_order: tuple[int, ...]
    opponent_prize_assignment: tuple[int, ...]
    opponent_hand: tuple[int, ...]
    opponent_hidden_active: tuple[int, ...]
    evidence_fingerprint: str
    sampler_version: str
    evaluation_schedule_group: str
    diagnostics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            not isfinite(self.posterior_weight)
            or self.posterior_weight < 0
        ):
            raise ValueError(
                "world posterior weight must be finite and non-negative"
            )

    @property
    def redacted_summary(self) -> Mapping[str, object]:
        return {
            "world_id": self.world_id,
            "posterior_weight": self.posterior_weight,
            "opponent_deck_fingerprint": self.opponent_deck_fingerprint,
            "zone_lengths": {
                "own_deck": (
                    None
                    if self.own_deck_order is None
                    else len(self.own_deck_order)
                ),
                "own_prize": len(self.own_prize_assignment),
                "opponent_deck": len(self.opponent_deck_order),
                "opponent_prize": len(self.opponent_prize_assignment),
                "opponent_hand": len(self.opponent_hand),
                "opponent_active": len(self.opponent_hidden_active),
            },
            "evidence_fingerprint": self.evidence_fingerprint,
            "sampler_version": self.sampler_version,
            "evaluation_schedule_group": self.evaluation_schedule_group,
            "diagnostics": self.diagnostics,
        }


@dataclass(frozen=True, kw_only=True)
class WorldBatch:
    worlds: tuple[DeterminizedWorld, ...]
    requested_worlds: int
    rejected_samples: int
    posterior_weight_covered: float
    evidence_fingerprint: str
    sampler_version: str
    fingerprint: str
    diagnostics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            not isfinite(self.posterior_weight_covered)
            or self.posterior_weight_covered < 0
            or self.posterior_weight_covered > 1.0 + 1e-9
        ):
            raise ValueError(
                "posterior coverage must be finite and lie in [0, 1]"
            )

    @property
    def is_usable(self) -> bool:
        return bool(self.worlds) and not any(
            diagnostic.startswith("systemic:")
            for diagnostic in self.diagnostics
        )


def _derived_seed(*parts: object) -> int:
    digest = hashlib.sha256(
        json.dumps(parts, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _systematic_hypotheses(
    hypotheses: Sequence[DeckHypothesis],
    weights: Mapping[str, float],
    count: int,
    *,
    offset: float,
) -> tuple[DeckHypothesis, ...]:
    if count <= 0 or not hypotheses:
        return ()
    ordered = sorted(hypotheses, key=lambda item: item.hypothesis_id)
    total = sum(weights.get(item.hypothesis_id, 0.0) for item in ordered)
    if total <= 0:
        return ()
    normalized = [
        weights.get(item.hypothesis_id, 0.0) / total
        for item in ordered
    ]
    selected: list[DeckHypothesis] = []
    cumulative = normalized[0]
    index = 0
    for sample_index in range(count):
        position = (sample_index + offset) / count
        while position > cumulative and index + 1 < len(ordered):
            index += 1
            cumulative += normalized[index]
        selected.append(ordered[index])
    return tuple(selected)


def _zone(
    world: HiddenWorld,
    name: str,
) -> tuple[int, ...]:
    return tuple(world.cards_by_zone.get(name, ()))


def _shape_requirements(
    parsed: ParsedObservation,
    controlled_player: PlayerIndex,
) -> Mapping[str, int | None]:
    snapshot = parsed.snapshot
    if snapshot is None:
        return {}
    own = snapshot.player(controlled_player)
    opponent = snapshot.player(PlayerIndex(1 - controlled_player))
    prompt = parsed.actionable_prompt
    return {
        "own_deck": (
            None
            if prompt is not None and prompt.deck is not None
            else own.deck_count
        ),
        "own_prize": len(own.prize),
        "opponent_deck": opponent.deck_count,
        "opponent_prize": len(opponent.prize),
        "opponent_hand": opponent.hand_count,
        "opponent_active": (
            1
            if len(opponent.active_slots) == 1
            and opponent.active_slots[0] is None
            else 0
        ),
    }


def _validate_shape(
    *,
    requirements: Mapping[str, int | None],
    own_deck: tuple[int, ...] | None,
    own_prize: tuple[int, ...],
    opponent_deck: tuple[int, ...],
    opponent_prize: tuple[int, ...],
    opponent_hand: tuple[int, ...],
    opponent_active: tuple[int, ...],
) -> tuple[str, ...]:
    values = {
        "own_deck": own_deck,
        "own_prize": own_prize,
        "opponent_deck": opponent_deck,
        "opponent_prize": opponent_prize,
        "opponent_hand": opponent_hand,
        "opponent_active": opponent_active,
    }
    diagnostics: list[str] = []
    for name, expected in requirements.items():
        value = values[name]
        if expected is None:
            if value is not None:
                diagnostics.append(
                    f"{name}_must_be_not_applicable"
                )
            continue
        if value is None or len(value) != expected:
            diagnostics.append(
                f"{name}_length:{None if value is None else len(value)}:"
                f"expected:{expected}"
            )
    return tuple(diagnostics)


def _profile_builder(
    definitions: Mapping[int, CardDefinition] | None,
) -> Callable[[Sequence[int]], DeckProfile | None]:
    if definitions is None:
        return lambda _: None

    cache: dict[str, DeckProfile] = {}

    def build(deck: Sequence[int]) -> DeckProfile:
        fingerprint = hashlib.sha256(
            json.dumps(list(deck), separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if fingerprint not in cache:
            cache[fingerprint] = build_deck_profile(deck, definitions)
        return cache[fingerprint]

    return build


def _exposed_deck_ids(parsed: ParsedObservation) -> tuple[int, ...] | None:
    prompt = parsed.actionable_prompt
    if prompt is None or prompt.deck is None:
        return ()
    card_ids: list[int] = []
    for item in prompt.deck:
        if not isinstance(item, Mapping):
            return None
        card_id = item.get("id")
        if (
            isinstance(card_id, bool)
            or not isinstance(card_id, int)
        ):
            return None
        card_ids.append(card_id)
    return tuple(card_ids)


def _definition_diagnostics(
    *,
    definitions: Mapping[int, CardDefinition] | None,
    arrays: Mapping[str, Sequence[int]],
    valid_hidden_active_ids: frozenset[int] | None,
) -> tuple[str, ...]:
    if definitions is None:
        return ()
    valid_ids = definitions.keys()
    diagnostics: list[str] = []
    for name, values in arrays.items():
        for card_id in values:
            if card_id not in valid_ids:
                diagnostics.append(f"{name}_unknown_card_id:{card_id}")
    for card_id in arrays.get("opponent_active", ()):
        if (
            valid_hidden_active_ids is not None
            and card_id not in valid_hidden_active_ids
        ):
            diagnostics.append(
                f"opponent_active_ineligible_card_id:{card_id}"
            )
    return tuple(diagnostics)


def sample_determinized_worlds(
    parsed: ParsedObservation,
    *,
    belief: BeliefState,
    controlled_player: PlayerIndex,
    world_count: int,
    seed: int,
    definitions: Mapping[int, CardDefinition] | None = None,
) -> WorldBatch:
    """Sample a shared, weighted world batch without replacement per world."""

    if world_count < 0:
        raise ValueError("world_count must be non-negative")
    if parsed.snapshot is None:
        return _empty_batch(
            belief,
            world_count,
            diagnostics=("systemic:snapshot_missing",),
        )
    own_constraint = belief.own_hidden_zone_constraints
    if not belief.is_supported:
        return _empty_batch(
            belief,
            world_count,
            diagnostics=("systemic:belief_unsupported",),
        )
    if own_constraint is None or not own_constraint.is_consistent:
        return _empty_batch(
            belief,
            world_count,
            diagnostics=("systemic:own_hidden_constraints_inconsistent",),
        )
    if not belief.opponent_list_hypotheses:
        return _empty_batch(
            belief,
            world_count,
            diagnostics=("systemic:no_supported_opponent_hypothesis",),
        )
    decision_player = parsed.snapshot.decision_player_index
    if (
        decision_player not in (0, 1)
        or int(decision_player) != int(controlled_player)
    ):
        return _empty_batch(
            belief,
            world_count,
            diagnostics=("systemic:controlled_player_orientation_mismatch",),
        )

    exposed_deck_ids = _exposed_deck_ids(parsed)
    if exposed_deck_ids is None:
        return _empty_batch(
            belief,
            world_count,
            diagnostics=("systemic:malformed_exposed_deck",),
        )
    if exposed_deck_ids:
        own_constraint = condition_known_cards_in_zone(
            own_constraint,
            zone="deck",
            card_ids=exposed_deck_ids,
            # An identity already fixed in the deck by public knowledge is by
            # definition among the physically exposed copies of that
            # definition, so existing fixed copies satisfy the exposed lower
            # bound first.  Treating the exposed list as strictly additional
            # copies would exceed the printed count and reject the entire
            # batch exactly on deck-exposing (tutor) prompts.  Merging is the
            # conservative bound: it never claims more copies than either
            # evidence source proves.
            additional_copies=False,
        )
        if not own_constraint.is_consistent:
            return _empty_batch(
                belief,
                world_count,
                diagnostics=tuple(
                    f"systemic:exposed_deck:{item.code}"
                    for item in own_constraint.diagnostics
                ),
            )

    hidden_active_count = _shape_requirements(
        parsed,
        controlled_player,
    ).get("opponent_active", 0)
    valid_hidden_active_ids: frozenset[int] | None = None
    if hidden_active_count:
        if definitions is None:
            return _empty_batch(
                belief,
                world_count,
                diagnostics=(
                    "systemic:hidden_active_requires_definitions",
                ),
            )
        valid_hidden_active_ids = frozenset(
            card_id
            for card_id, definition in definitions.items()
            if definition.can_be_pokemon_in_play
        )
        if not valid_hidden_active_ids:
            return _empty_batch(
                belief,
                world_count,
                diagnostics=("systemic:no_hidden_active_definitions",),
            )

    offset_rng = Random(
        _derived_seed(
            WORLD_SAMPLER_VERSION,
            seed,
            belief.fingerprint,
            "systematic-offset",
        )
    )
    offset = offset_rng.random()
    selected = _systematic_hypotheses(
        belief.opponent_list_hypotheses,
        belief.posterior_weights,
        world_count,
        offset=offset,
    )
    quotas = Counter(item.hypothesis_id for item in selected)
    occurrences: Counter[str] = Counter()
    requirements = _shape_requirements(parsed, controlled_player)
    build_profile = _profile_builder(definitions)
    group = hashlib.sha256(
        (
            f"{belief.evidence_fingerprint}:{seed}:{world_count}:"
            f"{WORLD_SAMPLER_VERSION}"
        ).encode("utf-8")
    ).hexdigest()[:20]

    worlds: list[DeterminizedWorld] = []
    rejected = 0
    diagnostics: list[str] = []
    for schedule_index, hypothesis in enumerate(selected):
        occurrence = occurrences[hypothesis.hypothesis_id]
        occurrences[hypothesis.hypothesis_id] += 1
        opponent_constraint = belief.opponent_hidden_zone_constraints.get(
            hypothesis.hypothesis_id
        )
        if opponent_constraint is None or not opponent_constraint.is_consistent:
            rejected += 1
            diagnostics.append(
                f"opponent_constraint_missing:{hypothesis.hypothesis_id}"
            )
            continue
        sample_seed = _derived_seed(
            WORLD_SAMPLER_VERSION,
            seed,
            belief.evidence_fingerprint,
            hypothesis.hypothesis_id,
            occurrence,
        )
        own_world = own_constraint.sample(rng=Random(sample_seed))
        opponent_world = opponent_constraint.sample(
            rng=Random(sample_seed ^ 0x9E3779B97F4A7C15),
            allowed_card_ids_by_zone=(
                {"active": valid_hidden_active_ids}
                if hidden_active_count
                and valid_hidden_active_ids is not None
                else None
            ),
        )
        if own_world is None or opponent_world is None:
            rejected += 1
            diagnostics.append(
                f"allocation_failed:{hypothesis.hypothesis_id}"
            )
            continue

        own_deck = (
            None
            if requirements.get("own_deck") is None
            else _zone(own_world, "deck")
        )
        own_prize = _zone(own_world, "prize")
        opponent_deck = _zone(opponent_world, "deck")
        opponent_prize = _zone(opponent_world, "prize")
        opponent_hand = _zone(opponent_world, "hand")
        opponent_active = _zone(opponent_world, "active")
        shape_diagnostics = _validate_shape(
            requirements=requirements,
            own_deck=own_deck,
            own_prize=own_prize,
            opponent_deck=opponent_deck,
            opponent_prize=opponent_prize,
            opponent_hand=opponent_hand,
            opponent_active=opponent_active,
        )
        definition_diagnostics = _definition_diagnostics(
            definitions=definitions,
            arrays={
                "own_deck": own_deck or (),
                "own_prize": own_prize,
                "opponent_deck": opponent_deck,
                "opponent_prize": opponent_prize,
                "opponent_hand": opponent_hand,
                "opponent_active": opponent_active,
            },
            valid_hidden_active_ids=valid_hidden_active_ids,
        )
        shape_diagnostics = (
            *shape_diagnostics,
            *definition_diagnostics,
        )
        if shape_diagnostics:
            rejected += 1
            diagnostics.extend(
                f"shape:{hypothesis.hypothesis_id}:{item}"
                for item in shape_diagnostics
            )
            continue

        world_payload = {
            "sampler": WORLD_SAMPLER_VERSION,
            "evidence": belief.evidence_fingerprint,
            "hypothesis": hypothesis.deck_fingerprint,
            "own_deck": own_deck,
            "own_prize": own_prize,
            "opponent_deck": opponent_deck,
            "opponent_prize": opponent_prize,
            "opponent_hand": opponent_hand,
            "opponent_active": opponent_active,
            "occurrence": occurrence,
        }
        world_id = hashlib.sha256(
            json.dumps(
                world_payload,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        quota = quotas[hypothesis.hypothesis_id]
        posterior_weight = (
            belief.posterior_weights[hypothesis.hypothesis_id] / quota
        )
        worlds.append(
            DeterminizedWorld(
                world_id=world_id,
                posterior_weight=posterior_weight,
                controlled_player=controlled_player,
                own_deck_order=own_deck,
                own_prize_assignment=own_prize,
                opponent_deck_profile=build_profile(hypothesis.deck),
                opponent_deck_fingerprint=hypothesis.deck_fingerprint,
                opponent_deck_order=opponent_deck,
                opponent_prize_assignment=opponent_prize,
                opponent_hand=opponent_hand,
                opponent_hidden_active=opponent_active,
                evidence_fingerprint=belief.evidence_fingerprint,
                sampler_version=WORLD_SAMPLER_VERSION,
                evaluation_schedule_group=group,
                diagnostics=(
                    f"schedule_index={schedule_index}",
                    f"hypothesis={hypothesis.hypothesis_id}",
                ),
            )
        )

    covered = sum(world.posterior_weight for world in worlds)
    payload = {
        "version": WORLD_SAMPLER_VERSION,
        "evidence": belief.evidence_fingerprint,
        "worlds": [
            [world.world_id, world.posterior_weight] for world in worlds
        ],
        "requested": world_count,
        "rejected": rejected,
        "diagnostics": diagnostics,
    }
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    return WorldBatch(
        worlds=tuple(worlds),
        requested_worlds=world_count,
        rejected_samples=rejected,
        posterior_weight_covered=covered,
        evidence_fingerprint=belief.evidence_fingerprint,
        sampler_version=WORLD_SAMPLER_VERSION,
        fingerprint=fingerprint,
        diagnostics=tuple(diagnostics),
    )


def _empty_batch(
    belief: BeliefState,
    requested: int,
    *,
    diagnostics: tuple[str, ...],
) -> WorldBatch:
    payload = {
        "version": WORLD_SAMPLER_VERSION,
        "evidence": belief.evidence_fingerprint,
        "requested": requested,
        "diagnostics": diagnostics,
    }
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    return WorldBatch(
        worlds=(),
        requested_worlds=requested,
        rejected_samples=0,
        posterior_weight_covered=0.0,
        evidence_fingerprint=belief.evidence_fingerprint,
        sampler_version=WORLD_SAMPLER_VERSION,
        fingerprint=fingerprint,
        diagnostics=diagnostics,
    )


__all__ = [
    "WORLD_SAMPLER_VERSION",
    "DeterminizedWorld",
    "WorldBatch",
    "sample_determinized_worlds",
]
