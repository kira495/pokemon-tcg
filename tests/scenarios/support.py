"""Shared builders for the documented strategic decision scenarios."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from functools import lru_cache

from pokemon_tcg_ai.card_db import (
    build_card_definition_index,
    load_card_db,
)
from pokemon_tcg_ai.heuristics.baseline import (
    HeuristicBaselineConfig,
    HeuristicBaselineResult,
    run_heuristic_baseline,
)
from pokemon_tcg_ai.heuristics.contracts import (
    DeckEvolutionGraph,
    DeckProfile,
)
from pokemon_tcg_ai.heuristics.deck_profile import build_deck_profile
from pokemon_tcg_ai.links import build_definition_link_index
from pokemon_tcg_ai.models import (
    CardDefinition,
    CardDefinitionIndex,
    PlayerIndex,
)
from pokemon_tcg_ai.observation import ParsedObservation, parse_observation
from pokemon_tcg_ai.search.native import NativeSearchNode

from tests import ROOT
from tests.heuristics import test_planners as planner_fixtures


def selection_prompt(
    options: list[dict],
    *,
    select_type: int = 0,
    context: int = 0,
    minimum: int = 1,
    maximum: int = 1,
) -> dict:
    return {
        "type": select_type,
        "context": context,
        "minCount": minimum,
        "maxCount": maximum,
        "remainDamageCounter": 0,
        "remainEnergyCost": 0,
        "contextCard": None,
        "effect": None,
        "deck": None,
        "option": options,
    }


def synthetic_profile(
    cards: dict[int, CardDefinition],
    *,
    own_card_ids: tuple[int, ...],
    card_counts: dict[int, int] | None = None,
    evolution_paths: dict[int, tuple[tuple[int, ...], ...]] | None = None,
    label: str,
) -> DeckProfile:
    """Extend the small planner profile without hiding scenario semantics."""

    base_cards, _, _ = planner_fixtures._definitions()
    base = planner_fixtures._profile(base_cards)
    counts = (
        dict(card_counts)
        if card_counts is not None
        else {card_id: 1 for card_id in own_card_ids}
    )
    paths = (
        dict(evolution_paths)
        if evolution_paths is not None
        else {card_id: ((card_id,),) for card_id in own_card_ids}
    )
    return replace(
        base,
        deck_fingerprint=f"scenario-deck:{label}",
        profile_fingerprint=f"scenario-profile:{label}",
        definition_fingerprint=f"scenario-definitions:{label}",
        card_counts=counts,
        cards=tuple(cards[card_id] for card_id in own_card_ids),
        evolution_graph=DeckEvolutionGraph(
            edges=(),
            paths_by_target=paths,
        ),
    )


def run_baseline(
    raw: dict,
    *,
    cards: dict[int, CardDefinition] | None = None,
    definitions: CardDefinitionIndex | None = None,
    links=None,
    profile: DeckProfile | None = None,
    config: HeuristicBaselineConfig | None = None,
) -> tuple[ParsedObservation, HeuristicBaselineResult]:
    if cards is None or definitions is None or links is None:
        fixture_cards, fixture_definitions, fixture_links = (
            planner_fixtures._definitions()
        )
        cards = fixture_cards if cards is None else cards
        definitions = (
            fixture_definitions if definitions is None else definitions
        )
        links = fixture_links if links is None else links
    parsed = parse_observation(raw, definition_index=links)
    resolved_profile = profile or planner_fixtures._profile(cards)
    result = run_heuristic_baseline(
        parsed,
        definitions=definitions,
        controlled_deck_profile=resolved_profile,
        root_player=PlayerIndex.PLAYER_0,
        config=config,
    )
    prompt = parsed.actionable_prompt
    assert prompt is not None
    assert not prompt.validate_selection(result.selected_indices)
    return parsed, result


@lru_cache(maxsize=1)
def real_catalog():
    cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
    definitions = build_card_definition_index(cards)
    links = build_definition_link_index(definitions)
    return cards, definitions, links


@lru_cache(maxsize=8)
def real_profile(card_ids: tuple[int, ...]) -> DeckProfile:
    """Build a legal list while respecting the one-ACE-SPEC deck limit."""

    cards, _, links = real_catalog()
    unique = tuple(dict.fromkeys(card_ids))
    non_energy = tuple(card_id for card_id in unique if card_id != 2)
    ace_specs = tuple(
        card_id for card_id in non_energy if cards[card_id].is_ace_spec
    )
    if len(ace_specs) > 1:
        raise ValueError(
            "a legal scenario profile cannot contain multiple ACE SPEC cards"
        )
    deck = [
        card_id
        for card_id in non_energy
        for _ in range(1 if cards[card_id].is_ace_spec else 4)
    ]
    deck.extend([2] * (60 - len(deck)))
    return build_deck_profile(deck, links)


def terminal_raw(result: int) -> dict:
    raw = planner_fixtures._raw_main([])
    raw.pop("select", None)
    raw["current"]["result"] = result
    return raw


class SelectionOutcomeArena:
    """Small FakeArena-compatible arena driven by a selection/world callback."""

    def __init__(self, links, outcome) -> None:
        self.links = links
        self.outcome = outcome
        self.closed = False
        self.close_count = 0
        self.generation = 1
        self._next_id = 0
        self.nodes: list[NativeSearchNode] = []
        self.step_calls: list[tuple[str, tuple[int, ...]]] = []
        self.worlds = {}

    @property
    def live_node_count(self) -> int:
        return sum(not node.released for node in self.nodes)

    def _node(self, parsed, world_id, parent=None, selection=()):
        node = NativeSearchNode(
            search_id=self._next_id,
            parsed_observation=parsed,
            world_id=world_id,
            arena_generation=self.generation,
            parent_search_id=(
                parent.search_id if parent is not None else None
            ),
            incoming_selection=selection,
        )
        self._next_id += 1
        self.nodes.append(node)
        return node

    def begin(self, parsed, world, *, manual_coin=False):
        assert not manual_coin
        self.worlds[world.world_id] = world
        return self._node(parsed, world.world_id)

    def step(self, parent, selected_indices):
        selected = tuple(selected_indices)
        self.step_calls.append((parent.world_id, selected))
        parsed = parse_observation(
            terminal_raw(
                self.outcome(self.worlds[parent.world_id], selected)
            ),
            definition_index=self.links,
        )
        return self._node(
            parsed,
            parent.world_id,
            parent=parent,
            selection=selected,
        )

    def release(self, node):
        node._released = True

    def close(self):
        self.close_count += 1
        for node in self.nodes:
            node._released = True
        self.closed = True


class ScriptedSelectionArena(SelectionOutcomeArena):
    """FakeArena-compatible deterministic multi-prompt scenario flow."""

    def __init__(self, links, transition) -> None:
        super().__init__(links, lambda _world, _selected: 2)
        self.transition = transition
        self.histories: dict[int, tuple[tuple[int, ...], ...]] = {}

    def begin(self, parsed, world, *, manual_coin=False):
        node = super().begin(parsed, world, manual_coin=manual_coin)
        self.histories[node.search_id] = ()
        return node

    def step(self, parent, selected_indices):
        selected = tuple(selected_indices)
        self.step_calls.append((parent.world_id, selected))
        history = (*self.histories[parent.search_id], selected)
        parsed = parse_observation(
            self.transition(self.worlds[parent.world_id], history),
            definition_index=self.links,
        )
        node = self._node(
            parsed,
            parent.world_id,
            parent=parent,
            selection=selected,
        )
        self.histories[node.search_id] = history
        return node


def world_batch(profile: DeckProfile):
    """Reuse the engine fixture's authenticated four-world batch shape."""

    from tests.search import test_engine as search_fixtures

    _, _, _, _, _, batch = search_fixtures._fixture()
    return replace(
        batch,
        worlds=tuple(
            replace(world, opponent_deck_profile=profile)
            for world in batch.worlds
        ),
        fingerprint=hashlib.sha256(
            f"scenario-worlds:{profile.profile_fingerprint}".encode()
        ).hexdigest(),
    )
