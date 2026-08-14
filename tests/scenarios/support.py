"""Shared builders for the documented strategic decision scenarios."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from enum import Enum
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
from pokemon_tcg_ai.heuristics.evaluator import HeuristicAssessment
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


@dataclass(frozen=True, kw_only=True)
class SemanticAction:
    """Prompt-index-independent identity for one action equivalence class.

    A semantic action may match multiple physical candidates, for example two
    copies of the same Energy card.  Tests can therefore describe the play
    they care about without depending on transient CABT option ordering.  A
    matcher may additionally inspect stable card/component references.
    """

    name: str
    required_role_tags: frozenset[str] = frozenset()
    matcher: Callable[[HeuristicAssessment], bool] | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("semantic action name must not be empty")
        object.__setattr__(
            self,
            "required_role_tags",
            frozenset(self.required_role_tags),
        )
        if not self.required_role_tags and self.matcher is None:
            raise ValueError(
                "semantic action needs role tags or a custom matcher"
            )

    def matches(self, assessment: HeuristicAssessment) -> bool:
        roles_match = self.required_role_tags.issubset(
            assessment.candidate.role_tags
        )
        return roles_match and (
            self.matcher is None or self.matcher(assessment)
        )


@dataclass(frozen=True, kw_only=True)
class ActionPreference:
    """One strict edge in a scenario's intentionally partial ordering."""

    better: str
    worse: str
    minimum_margin: float = 0.0

    def __post_init__(self) -> None:
        if self.better == self.worse:
            raise ValueError("a semantic action cannot be preferred to itself")
        if self.minimum_margin < 0.0:
            raise ValueError("minimum_margin must not be negative")


@dataclass(frozen=True, kw_only=True)
class ScenarioTransform:
    """Named, defensive-copy transform for one metamorphic scenario."""

    name: str
    mutate: Callable[[dict], None]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("scenario transform name must not be empty")
        if not callable(self.mutate):
            raise TypeError("scenario transform mutate must be callable")

    def apply(self, raw: dict) -> dict:
        transformed = deepcopy(raw)
        self.mutate(transformed)
        return transformed


def permute_prompt_options(
    order: tuple[int, ...],
    *,
    name: str | None = None,
) -> ScenarioTransform:
    """Build an option-order metamorphism without mutating the fixture."""

    stable_order = tuple(order)

    def mutate(raw: dict) -> None:
        prompt = raw.get("select")
        if not isinstance(prompt, dict):
            raise ValueError("option permutation requires a selection prompt")
        options = prompt.get("option")
        if not isinstance(options, list):
            raise ValueError("selection prompt options must be a list")
        if sorted(stable_order) != list(range(len(options))):
            raise ValueError(
                "option permutation must contain every current index once"
            )
        prompt["option"] = [options[index] for index in stable_order]

    return ScenarioTransform(
        name=name or "options:" + ",".join(map(str, stable_order)),
        mutate=mutate,
    )


def swap_player_seats(*, name: str = "seat-symmetry") -> ScenarioTransform:
    """Swap the two player seats while preserving the acting player's view.

    CABT observations carry seat identity both through the position of each
    player payload and through explicit ``*Index`` fields.  A valid symmetry
    transform must update both; swapping only the player list creates a
    different, internally inconsistent game state.
    """

    seat_keys = {
        "decisionPlayerIndex",
        "firstPlayer",
        "playerIndex",
        "winnerIndex",
        "yourIndex",
    }

    def flip_indices(value: object) -> None:
        if isinstance(value, dict):
            for key, item in tuple(value.items()):
                if key in seat_keys and type(item) is int and item in {0, 1}:
                    value[key] = 1 - item
                else:
                    flip_indices(item)
        elif isinstance(value, list):
            for item in value:
                flip_indices(item)

    def mutate(raw: dict) -> None:
        current = raw.get("current")
        if not isinstance(current, dict):
            raise ValueError("seat symmetry requires a current snapshot")
        players = current.get("players")
        if not isinstance(players, list) or len(players) != 2:
            raise ValueError("seat symmetry requires exactly two players")
        current["players"] = [players[1], players[0]]
        flip_indices(raw)
        result = current.get("result")
        if type(result) is int and result in {0, 1}:
            current["result"] = 1 - result

    return ScenarioTransform(name=name, mutate=mutate)


def renumber_card_serials(
    offset: int = 10_000,
    *,
    name: str | None = None,
) -> ScenarioTransform:
    """Apply a bijective shift to every physical card-instance serial."""

    if not isinstance(offset, int) or isinstance(offset, bool) or offset == 0:
        raise ValueError("serial-renumber offset must be a nonzero integer")

    def mutate(value: object) -> None:
        if isinstance(value, dict):
            for key, item in tuple(value.items()):
                if key == "serial" and type(item) is int:
                    value[key] = item + offset
                else:
                    mutate(item)
        elif isinstance(value, list):
            for item in value:
                mutate(item)

    return ScenarioTransform(
        name=name or f"serials:{offset:+d}",
        mutate=mutate,
    )


def mutate_irrelevant_opponent_hidden_identity(
    replacement_card_id: int,
    *,
    zone: str = "hand",
    index: int = 0,
    name: str | None = None,
) -> ScenarioTransform:
    """Change one opponent hidden-zone card identity, preserving its serial.

    The fixture must deliberately include the otherwise private card payload.
    That makes this a leak detector: a root policy must not change because an
    irrelevant identity happened to be present in simulator-side raw data.
    """

    if not isinstance(replacement_card_id, int) or isinstance(
        replacement_card_id, bool
    ):
        raise ValueError("replacement card ID must be an integer")
    if not zone or index < 0:
        raise ValueError("hidden-zone mutation needs a named zone and index")

    def mutate(raw: dict) -> None:
        current = raw.get("current")
        if not isinstance(current, dict):
            raise ValueError("hidden mutation requires a current snapshot")
        viewer = current.get("yourIndex")
        players = current.get("players")
        if type(viewer) is not int or viewer not in {0, 1}:
            raise ValueError("hidden mutation requires a fixed viewer seat")
        if not isinstance(players, list) or len(players) != 2:
            raise ValueError("hidden mutation requires exactly two players")
        hidden = players[1 - viewer].get(zone)
        if not isinstance(hidden, list) or index >= len(hidden):
            raise ValueError("requested opponent hidden card is unavailable")
        card = hidden[index]
        if not isinstance(card, dict) or "id" not in card:
            raise ValueError("opponent hidden entry is not a card payload")
        card["id"] = replacement_card_id

    return ScenarioTransform(
        name=name
        or f"opponent-hidden-{zone}:{index}->{replacement_card_id}",
        mutate=mutate,
    )


def insert_irrelevant_legal_action(
    option: dict,
    *,
    index: int | None = None,
    name: str = "insert-irrelevant-legal-action",
) -> ScenarioTransform:
    """Insert one simulator-offered legal option without mutating the input."""

    stable_option = deepcopy(option)

    def mutate(raw: dict) -> None:
        prompt = raw.get("select")
        if not isinstance(prompt, dict):
            raise ValueError("legal-action insertion requires a prompt")
        options = prompt.get("option")
        if not isinstance(options, list):
            raise ValueError("selection prompt options must be a list")
        insertion = len(options) if index is None else index
        if not 0 <= insertion <= len(options):
            raise ValueError("legal-action insertion index is out of range")
        options.insert(insertion, deepcopy(stable_option))

    return ScenarioTransform(name=name, mutate=mutate)


def repeat_deterministic_evaluation(
    *,
    repetitions: int = 2,
) -> tuple[ScenarioTransform, ...]:
    """Repeat an unchanged input through an already deterministic evaluator.

    This transform does not own or vary a random seed.  It makes accidental
    non-repeatability visible without implying that test-only seed data was
    inserted into the CABT observation.
    """

    if repetitions < 1:
        raise ValueError("deterministic repetition count must be positive")

    def identity(_raw: dict) -> None:
        return None

    return tuple(
        ScenarioTransform(
            name=f"deterministic-repeat:{repeat_index}",
            mutate=identity,
        )
        for repeat_index in range(1, repetitions + 1)
    )


@dataclass(frozen=True, kw_only=True)
class SemanticDecisionCase:
    """Compact decision-first contract for one strategic position.

    The contract deliberately supports acceptable sets and pairwise ordering
    instead of requiring a single exact golden action.  ``forbidden_actions``
    names catastrophic choices explicitly, while ``must_retain_actions``
    catches candidate-pruning failures before policy scoring is blamed.
    """

    case_id: str
    actions: tuple[SemanticAction, ...]
    acceptable_actions: frozenset[str]
    forbidden_actions: frozenset[str] = frozenset()
    preferences: tuple[ActionPreference, ...] = ()
    must_retain_actions: frozenset[str] = frozenset()
    transforms: tuple[ScenarioTransform, ...] = ()

    def __post_init__(self) -> None:
        if not self.case_id:
            raise ValueError("decision case id must not be empty")
        names = tuple(action.name for action in self.actions)
        if len(set(names)) != len(names):
            raise ValueError(
                "semantic action names must be unique within a case"
            )
        if not names:
            raise ValueError(
                "a decision case needs at least one semantic action"
            )
        object.__setattr__(
            self, "acceptable_actions", frozenset(self.acceptable_actions)
        )
        object.__setattr__(
            self, "forbidden_actions", frozenset(self.forbidden_actions)
        )
        object.__setattr__(
            self, "must_retain_actions", frozenset(self.must_retain_actions)
        )
        known = set(names)
        if not self.acceptable_actions:
            raise ValueError("a decision case needs an acceptable action set")
        referenced = set(self.acceptable_actions)
        referenced.update(self.forbidden_actions)
        referenced.update(self.must_retain_actions)
        referenced.update(
            action
            for preference in self.preferences
            for action in (preference.better, preference.worse)
        )
        if unknown := referenced.difference(known):
            raise ValueError(
                f"decision case references unknown actions: {sorted(unknown)}"
            )
        overlap = self.acceptable_actions.intersection(self.forbidden_actions)
        if overlap:
            raise ValueError(
                "acceptable and forbidden actions must be disjoint: "
                f"{sorted(overlap)}"
            )


@dataclass(frozen=True, kw_only=True)
class SemanticDecisionOutcome:
    case_id: str
    variant: str
    chosen_action: str
    chosen_indices: tuple[int, ...]
    best_scores: tuple[tuple[str, float], ...]
    retained_actions: frozenset[str]

    def score(self, action: str) -> float:
        try:
            return dict(self.best_scores)[action]
        except KeyError as error:
            raise KeyError(f"outcome has no semantic action {action!r}") from error


class SearchDecisionDisposition(str, Enum):
    """Decision-level search outcome with an explicit quality reference.

    These labels deliberately avoid inferring quality from whether search
    merely changed the action.  A scenario's acceptable/forbidden contract is
    the reference: an override may rescue, preserve, or harm the baseline.
    """

    NOT_RUN = "not_run"
    BASELINE_CORRECT = "baseline_already_correct"
    RESCUE = "rescue"
    FAILED_RESCUE = "failed_rescue"
    PRESERVED = "search_preservation"
    NEUTRAL_OVERRIDE = "neutral_override"
    HARMFUL_OVERRIDE = "harmful_override"
    INCONCLUSIVE_FALLBACK = "inconclusive_fallback"
    # Compatibility aliases for the first decision-record vocabulary.
    ABSTAINED = "inconclusive_fallback"


class SearchFailureStage(str, Enum):
    """Closed failure-stage vocabulary for decision-lab attribution."""

    CANDIDATE_RETENTION = "candidate_retention"
    ROOT_PROJECTION = "root_projection"
    CHANCE_CERTIFICATE = "chance_certificate"
    NATIVE = "native"
    AGGREGATION = "aggregation"


@dataclass(frozen=True, kw_only=True)
class SearchDecisionRecord:
    case_id: str
    search_ran: bool
    search_overrode: bool
    fallback: bool
    baseline_acceptable: bool
    selected_acceptable: bool
    failure_stage: SearchFailureStage | None = None

    def __post_init__(self) -> None:
        if not self.case_id:
            raise ValueError("search decision record needs a case ID")
        for field_name in (
            "search_ran",
            "search_overrode",
            "fallback",
            "baseline_acceptable",
            "selected_acceptable",
        ):
            if type(getattr(self, field_name)) is not bool:
                raise TypeError(
                    f"search decision record {field_name} must be a boolean"
                )
        if self.search_overrode and not self.search_ran:
            raise ValueError("search cannot override when it did not run")
        if self.fallback and self.search_overrode:
            raise ValueError("fallback cannot also be a search override")
        if (
            not self.fallback
            and not self.search_overrode
            and self.baseline_acceptable != self.selected_acceptable
        ):
            raise ValueError(
                "without fallback or override, the selected action is the "
                "baseline action and must have the same acceptability"
            )
        if self.failure_stage is not None:
            object.__setattr__(
                self,
                "failure_stage",
                SearchFailureStage(self.failure_stage),
            )
        if self.fallback and self.failure_stage is None:
            raise ValueError("fallback requires a named failure stage")
        if not self.fallback and self.failure_stage is not None:
            raise ValueError(
                "a successful non-fallback decision cannot claim a failure "
                "stage"
            )

    @property
    def disposition(self) -> SearchDecisionDisposition:
        if self.fallback:
            return SearchDecisionDisposition.INCONCLUSIVE_FALLBACK
        if not self.search_ran:
            return (
                SearchDecisionDisposition.BASELINE_CORRECT
                if self.baseline_acceptable and self.selected_acceptable
                else SearchDecisionDisposition.NOT_RUN
            )
        if not self.selected_acceptable:
            return (
                SearchDecisionDisposition.HARMFUL_OVERRIDE
                if self.baseline_acceptable
                else SearchDecisionDisposition.FAILED_RESCUE
            )
        if not self.baseline_acceptable:
            return SearchDecisionDisposition.RESCUE
        if self.search_overrode:
            return SearchDecisionDisposition.NEUTRAL_OVERRIDE
        return SearchDecisionDisposition.PRESERVED


@dataclass(frozen=True, kw_only=True)
class SearchDecisionMetrics:
    opportunities: int
    baseline_correct: int
    searches_run: int
    overrides: int
    rescue_opportunities: int
    rescues: int
    failed_rescues: int
    preservation_opportunities: int
    harmful_overrides: int
    neutral_overrides: int
    preserved: int
    inconclusive_fallbacks: int
    failure_stage_counts: tuple[tuple[str, int], ...]

    @property
    def search_run_rate(self) -> float:
        return self.searches_run / self.opportunities if self.opportunities else 0.0

    @property
    def override_rate(self) -> float:
        return self.overrides / self.searches_run if self.searches_run else 0.0

    @property
    def rescue_rate(self) -> float:
        return (
            self.rescues / self.rescue_opportunities
            if self.rescue_opportunities
            else 0.0
        )

    @property
    def preservation_rate(self) -> float:
        return (
            (self.preserved + self.neutral_overrides)
            / self.preservation_opportunities
            if self.preservation_opportunities
            else 0.0
        )

    @property
    def harmful_override_rate(self) -> float:
        return (
            self.harmful_overrides / self.overrides if self.overrides else 0.0
        )

    @property
    def fallback_rate(self) -> float:
        return (
            self.inconclusive_fallbacks / self.opportunities
            if self.opportunities
            else 0.0
        )

    @property
    def fallbacks(self) -> int:
        """Compatibility alias for the explicit inconclusive category."""

        return self.inconclusive_fallbacks

    @property
    def meets_zero_harmful_override_target(self) -> bool:
        return self.harmful_overrides == 0

    def failure_rate(self, stage: SearchFailureStage | str) -> float:
        """Return failures per decision opportunity for one named stage."""

        normalized = SearchFailureStage(stage).value
        count = dict(self.failure_stage_counts).get(normalized, 0)
        return count / self.opportunities if self.opportunities else 0.0


def summarize_search_decisions(
    records: tuple[SearchDecisionRecord, ...],
) -> SearchDecisionMetrics:
    """Aggregate decision-first search metrics with honest denominators."""

    dispositions = tuple(record.disposition for record in records)
    failure_counts: dict[str, int] = {}
    for record in records:
        if record.failure_stage is not None:
            stage = record.failure_stage.value
            failure_counts[stage] = (
                failure_counts.get(stage, 0) + 1
            )
    return SearchDecisionMetrics(
        opportunities=len(records),
        baseline_correct=sum(record.baseline_acceptable for record in records),
        searches_run=sum(record.search_ran for record in records),
        overrides=sum(record.search_overrode for record in records),
        rescue_opportunities=sum(
            record.search_ran and not record.baseline_acceptable
            for record in records
        ),
        rescues=dispositions.count(SearchDecisionDisposition.RESCUE),
        failed_rescues=dispositions.count(
            SearchDecisionDisposition.FAILED_RESCUE
        ),
        preservation_opportunities=sum(
            record.search_ran and record.baseline_acceptable
            for record in records
        ),
        harmful_overrides=dispositions.count(
            SearchDecisionDisposition.HARMFUL_OVERRIDE
        ),
        neutral_overrides=dispositions.count(
            SearchDecisionDisposition.NEUTRAL_OVERRIDE
        ),
        preserved=dispositions.count(
            SearchDecisionDisposition.PRESERVED
        ),
        inconclusive_fallbacks=dispositions.count(
            SearchDecisionDisposition.INCONCLUSIVE_FALLBACK
        ),
        failure_stage_counts=tuple(sorted(failure_counts.items())),
    )


def assert_semantic_decision(
    case: SemanticDecisionCase,
    baseline: HeuristicBaselineResult,
    *,
    variant: str = "base",
) -> SemanticDecisionOutcome:
    """Resolve semantic classes and assert one baseline decision contract."""

    matched: dict[str, list[HeuristicAssessment]] = {
        action.name: [] for action in case.actions
    }
    owner_by_candidate: dict[str, str] = {}
    for action in case.actions:
        for assessment in baseline.assessments:
            if not action.matches(assessment):
                continue
            candidate_id = assessment.candidate.candidate_id
            previous = owner_by_candidate.get(candidate_id)
            if previous is not None:
                raise AssertionError(
                    f"{case.case_id}/{variant}: candidate {candidate_id} "
                    f"matches both {previous!r} and {action.name!r}"
                )
            owner_by_candidate[candidate_id] = action.name
            matched[action.name].append(assessment)
    missing = sorted(name for name, values in matched.items() if not values)
    if missing:
        raise AssertionError(
            f"{case.case_id}/{variant}: semantic actions did not match: {missing}"
        )

    chosen_id = baseline.selected_candidate.candidate_id
    chosen_action = owner_by_candidate.get(chosen_id)
    if chosen_action is None:
        raise AssertionError(
            f"{case.case_id}/{variant}: chosen candidate {chosen_id} is not "
            "covered by the semantic action contract"
        )
    if chosen_action in case.forbidden_actions:
        raise AssertionError(
            f"{case.case_id}/{variant}: selected forbidden action "
            f"{chosen_action!r}"
        )
    if chosen_action not in case.acceptable_actions:
        raise AssertionError(
            f"{case.case_id}/{variant}: selected {chosen_action!r}; acceptable "
            f"actions are {sorted(case.acceptable_actions)}"
        )

    best_scores = tuple(
        sorted(
            (
                name,
                max(assessment.total_score for assessment in assessments),
            )
            for name, assessments in matched.items()
        )
    )
    score_by_action = dict(best_scores)
    for preference in case.preferences:
        better = score_by_action[preference.better]
        worse = score_by_action[preference.worse]
        required = worse + preference.minimum_margin
        if better <= required:
            raise AssertionError(
                f"{case.case_id}/{variant}: expected {preference.better!r} "
                f"({better}) > {preference.worse!r} ({worse}) + "
                f"{preference.minimum_margin}"
            )

    retained_ids = {
        candidate.candidate_id for candidate in baseline.retained_candidates
    }
    retained_actions = frozenset(
        name
        for name, assessments in matched.items()
        if any(
            assessment.candidate.candidate_id in retained_ids
            for assessment in assessments
        )
    )
    missing_retained = case.must_retain_actions.difference(retained_actions)
    if missing_retained:
        raise AssertionError(
            f"{case.case_id}/{variant}: required semantic actions were pruned: "
            f"{sorted(missing_retained)}"
        )

    return SemanticDecisionOutcome(
        case_id=case.case_id,
        variant=variant,
        chosen_action=chosen_action,
        chosen_indices=baseline.selected_indices,
        best_scores=best_scores,
        retained_actions=retained_actions,
    )


def run_semantic_decision_case(
    case: SemanticDecisionCase,
    raw: dict,
    evaluate: Callable[[dict], HeuristicBaselineResult],
) -> tuple[SemanticDecisionOutcome, ...]:
    """Evaluate the base position and every declared metamorphic variant."""

    observations = (("base", deepcopy(raw)),) + tuple(
        (transform.name, transform.apply(raw)) for transform in case.transforms
    )
    return tuple(
        assert_semantic_decision(
            case,
            evaluate(observation),
            variant=variant,
        )
        for variant, observation in observations
    )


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
    root_player: PlayerIndex = PlayerIndex.PLAYER_0,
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
        root_player=root_player,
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
