"""Structural feature encoding shared by policy-prior and value models."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from enum import Enum
from typing import Any

from .contracts import (
    FEATURE_SCHEMA_VERSION,
    CandidateFeatures,
    LearningContractError,
    SparseFeatures,
)


_TOKEN_PATTERN = re.compile(r"[^a-z0-9]+")
_FORBIDDEN_BEHAVIORAL_NAMES = (
    "deck_fingerprint",
    "profile_fingerprint",
    "archetype_id",
    "deck_id",
)

DECK_PROFILE_FIXED_FEATURES = frozenset(
    {
        "deck.cards.total",
        "deck.cards.unique",
        "deck.attacks.count",
        "deck.attacks.printed_access",
        "deck.attacks.average_cost",
        "deck.attacks.max_cost",
        "deck.attacks.average_base_damage",
        "deck.attacks.max_base_damage",
        "deck.attacks.unknown_semantics",
        "deck.evolution.edges",
        "deck.capability_sources.count",
        "deck.unknown_semantics.count",
        "deck.unknown_semantics.present",
        "deck.prize_liability.total",
        "deck.prize_liability.max_each",
    }
)
OPPONENT_BELIEF_PROFILE_FEATURE = "opponent_belief.profile"
OPPONENT_BELIEF_PROFILE_FIXED_FEATURES = frozenset(
    f"opponent_belief.{name}"
    for name in DECK_PROFILE_FIXED_FEATURES
)
OPPONENT_BELIEF_PROFILE_CORE_FEATURES = frozenset(
    {
        "opponent_belief.deck.cards.total",
        "opponent_belief.deck.cards.unique",
    }
)
OPPONENT_BELIEF_SUMMARY_FEATURE = "opponent_belief.summary"
OPPONENT_BELIEF_SUMMARY_FEATURES = frozenset(
    {
        "opponent_belief.summary.confidence",
        "opponent_belief.summary.hypothesis_count",
        "opponent_belief.summary.effective_hypothesis_count",
        "opponent_belief.summary.unknown_component_weight",
        "opponent_belief.summary.diagnostic_count",
    }
)
OPPONENT_BELIEF_FIXED_FEATURES = frozenset(
    {
        OPPONENT_BELIEF_PROFILE_FEATURE,
        *OPPONENT_BELIEF_PROFILE_FIXED_FEATURES,
        OPPONENT_BELIEF_SUMMARY_FEATURE,
        *OPPONENT_BELIEF_SUMMARY_FEATURES,
    }
)

PUBLIC_HISTORY_AVAILABLE_FEATURE = "public_history.available"
PUBLIC_HISTORY_NUMERIC_FEATURES = frozenset(
    {
        "public_history.observation_count",
        "public_history.event_count",
        "public_history.known_location_count",
        "public_history.known_search_result_count",
        "public_history.contradiction_count",
        "public_history.unsupported_evidence_count",
        "public_history.own_known_location_count",
        "public_history.opponent_known_location_count",
        "public_history.own_known_search_result_count",
        "public_history.opponent_known_search_result_count",
        "public_history.own_visible_copy_count",
        "public_history.opponent_visible_copy_count",
        "public_history.own_visible_card_kind_count",
        "public_history.opponent_visible_card_kind_count",
        "public_history.own_shuffle_count",
        "public_history.opponent_shuffle_count",
        "public_history.own_redacted_movement_count",
        "public_history.opponent_redacted_movement_count",
    }
)
PUBLIC_HISTORY_FIXED_FEATURES = frozenset(
    {
        PUBLIC_HISTORY_AVAILABLE_FEATURE,
        *PUBLIC_HISTORY_NUMERIC_FEATURES,
    }
)


def _token(value: object) -> str:
    if isinstance(value, Enum):
        value = value.value
    text = str(value).strip().lower()
    normalized = _TOKEN_PATTERN.sub("_", text).strip("_")
    return normalized or "unknown"


def _feature_name(namespace: str, name: object) -> str:
    result = f"{namespace}.{_token(name)}"
    if any(forbidden in result for forbidden in _FORBIDDEN_BEHAVIORAL_NAMES):
        raise LearningContractError(
            f"identity metadata is not a behavioral feature: {result!r}"
        )
    return result


def encode_deck_profile(profile: Any) -> SparseFeatures:
    """Encode a deck through reusable mechanics, never its fingerprint.

    The function intentionally uses the public ``DeckProfile`` shape without
    importing it.  This keeps the learning package independent from concrete
    planner implementations while preserving a strict structural vocabulary.
    """

    cards = tuple(profile.cards)
    attacks = tuple(profile.attack_blueprints)
    capability_sources = tuple(profile.capability_sources)
    energy_supply = tuple(profile.energy_supply)
    prize_liabilities = tuple(profile.prize_liabilities)
    evolution_edges = tuple(profile.evolution_graph.edges)
    unknown = tuple(profile.unknown_capabilities)

    values: dict[str, float] = {
        "deck.cards.total": float(sum(profile.card_counts.values())),
        "deck.cards.unique": float(len(profile.card_counts)),
        "deck.attacks.count": float(len(attacks)),
        "deck.evolution.edges": float(len(evolution_edges)),
        "deck.capability_sources.count": float(len(capability_sources)),
        "deck.unknown_semantics.count": float(len(unknown)),
        "deck.unknown_semantics.present": float(bool(unknown)),
    }

    category_counts: Counter[str] = Counter()
    stage_counts: Counter[str] = Counter()
    for card in cards:
        printed_copies = profile.card_counts.get(card.card_id, 0)
        category_counts[_token(card.category)] += printed_copies
        stage_counts[_token(card.stage_label)] += printed_copies
    for category, count in category_counts.items():
        values[f"deck.category.{category}"] = float(count)

    for stage, count in stage_counts.items():
        values[f"deck.stage.{stage}"] = float(count)

    role_sources: Counter[str] = Counter()
    role_printed_copies: Counter[str] = Counter()
    for source in capability_sources:
        role = _token(source.role)
        role_sources[role] += 1
        role_printed_copies[role] += source.printed_copies
    for role, count in role_sources.items():
        values[f"deck.capability.sources.{role}"] = float(count)
        values[f"deck.capability.present.{role}"] = 1.0
        values[f"deck.capability.printed_copies.{role}"] = float(
            role_printed_copies[role]
        )

    energy_counts: Counter[str] = Counter()
    for entry in energy_supply:
        energy_counts[_token(entry.energy_type)] += entry.printed_copies
    for energy_type, count in energy_counts.items():
        values[f"deck.energy.{energy_type}"] = float(count)

    if attacks:
        costs = [len(attack.printed_energy_cost) for attack in attacks]
        damages = [attack.base_damage for attack in attacks]
        values.update(
            {
                "deck.attacks.printed_access": float(
                    sum(attack.printed_copies for attack in attacks)
                ),
                "deck.attacks.average_cost": sum(costs) / len(costs),
                "deck.attacks.max_cost": float(max(costs)),
                "deck.attacks.average_base_damage": (
                    sum(damages) / len(damages)
                ),
                "deck.attacks.max_base_damage": float(max(damages)),
                "deck.attacks.unknown_semantics": float(
                    sum(attack.has_unknown_semantics for attack in attacks)
                ),
            }
        )

    if prize_liabilities:
        values["deck.prize_liability.total"] = float(
            sum(item.total_printed_prizes for item in prize_liabilities)
        )
        values["deck.prize_liability.max_each"] = float(
            max(item.prizes_each for item in prize_liabilities)
        )

    return SparseFeatures.from_mapping(values)


def _optional_numeric_attribute(value: Any, name: str) -> object:
    """Read one intentionally frozen summary attribute.

    Belief summaries are kept as ``Any`` on ``StrategicState`` so the
    heuristic layer does not depend on the search posterior implementation.
    The learning boundary therefore reads only this small, stable allowlist;
    fingerprints, hypothesis IDs, and diagnostic text never become model
    inputs.
    """

    return getattr(value, name, None)


def _validate_finite_number(value: object, name: str) -> None:
    if value is None:
        return
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise LearningContractError(
            f"{name} must be a finite number, not a boolean or string"
        )


def _validate_nonnegative_number(value: object, name: str) -> None:
    _validate_finite_number(value, name)
    if value is not None and float(value) < 0.0:
        raise LearningContractError(f"{name} must be non-negative")


def _validate_nonnegative_integer(value: object, name: str) -> None:
    if value is None:
        return
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
    ):
        raise LearningContractError(
            f"{name} must be a non-negative integer"
        )


def _validate_probability(value: object, name: str) -> None:
    _validate_finite_number(value, name)
    if value is not None and not 0.0 <= float(value) <= 1.0:
        raise LearningContractError(f"{name} must be in [0, 1]")


def _belief_diagnostic_count(diagnostics: object) -> int | None:
    if diagnostics is None:
        return None
    if isinstance(diagnostics, (str, bytes)):
        raise LearningContractError(
            "opponent belief diagnostics must be a collection, not a string"
        )
    try:
        count = len(tuple(diagnostics))
    except TypeError as exc:
        raise LearningContractError(
            "opponent belief diagnostics must be a collection"
        ) from exc
    _validate_nonnegative_integer(
        count,
        "opponent belief diagnostic count",
    )
    return count


def encode_opponent_belief(
    opponent_deck_profile: Any | None,
    *,
    belief_summary: Any | None = None,
) -> SparseFeatures:
    """Encode actor-visible opponent-deck belief without identity metadata.

    A profile is optional because online root decisions usually have only a
    posterior summary.  The ``opponent_belief.profile`` and
    ``opponent_belief.summary`` anchors are observed as one when their family
    is available and explicitly missing otherwise.  This prevents an absent
    posterior from being learned as a zero-confidence, zero-hypothesis
    posterior.
    """

    if opponent_deck_profile is None:
        profile_features = SparseFeatures.from_mapping(
            missing=tuple(
                {
                    OPPONENT_BELIEF_PROFILE_FEATURE,
                    *OPPONENT_BELIEF_PROFILE_FIXED_FEATURES,
                }
            )
        )
    else:
        profile_features = SparseFeatures.from_mapping(
            {OPPONENT_BELIEF_PROFILE_FEATURE: 1.0}
        ).combine(
            encode_deck_profile(opponent_deck_profile).prefixed(
                "opponent_belief"
            )
        )

    if belief_summary is None:
        summary_features = SparseFeatures.from_mapping(
            missing=tuple(
                {
                    OPPONENT_BELIEF_SUMMARY_FEATURE,
                    *OPPONENT_BELIEF_SUMMARY_FEATURES,
                }
            )
        )
        return profile_features.combine(summary_features)

    confidence = _optional_numeric_attribute(
        belief_summary,
        "confidence",
    )
    hypothesis_count = _optional_numeric_attribute(
        belief_summary,
        "hypothesis_count",
    )
    effective_count = _optional_numeric_attribute(
        belief_summary,
        "effective_hypothesis_count",
    )
    unknown_weight = _optional_numeric_attribute(
        belief_summary,
        "unknown_component_weight",
    )
    diagnostics = getattr(belief_summary, "diagnostics", None)
    diagnostic_count = _belief_diagnostic_count(diagnostics)
    _validate_probability(
        confidence,
        "opponent belief confidence",
    )
    _validate_nonnegative_integer(
        hypothesis_count,
        "opponent belief hypothesis count",
    )
    _validate_nonnegative_number(
        effective_count,
        "opponent belief effective hypothesis count",
    )
    if effective_count is not None:
        if hypothesis_count is None:
            raise LearningContractError(
                "opponent belief effective hypothesis count requires an "
                "integer hypothesis count"
            )
        if float(effective_count) > hypothesis_count:
            raise LearningContractError(
                "opponent belief effective hypothesis count must not exceed "
                "hypothesis count"
            )
    _validate_probability(
        unknown_weight,
        "opponent belief unknown-component weight",
    )
    summary_features = SparseFeatures.from_mapping(
        {OPPONENT_BELIEF_SUMMARY_FEATURE: 1.0}
    ).combine(
        encode_numeric_features(
            "opponent_belief.summary",
            {
                "confidence": confidence,
                "hypothesis_count": hypothesis_count,
                "effective_hypothesis_count": effective_count,
                "unknown_component_weight": unknown_weight,
                "diagnostic_count": diagnostic_count,
            },
        )
    )
    return profile_features.combine(summary_features)


def _owner_index(value: object, *, field_name: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise LearningContractError(
            f"{field_name} must identify player 0 or 1"
        ) from exc
    if result not in (0, 1):
        raise LearningContractError(
            f"{field_name} must identify player 0 or 1"
        )
    return result


def encode_public_history(
    public_knowledge: Any | None,
    *,
    perspective_player: object | None,
) -> SparseFeatures:
    """Encode observer-scoped history as actor-relative aggregate counts."""

    if public_knowledge is None:
        return SparseFeatures.from_mapping(
            missing=tuple(PUBLIC_HISTORY_FIXED_FEATURES)
        )
    if perspective_player is None:
        raise LearningContractError(
            "public history requires an explicit observer perspective"
        )

    own = _owner_index(
        perspective_player,
        field_name="public-history perspective",
    )
    opponent = 1 - own
    locations = tuple(public_knowledge.known_card_locations)
    search_results = tuple(public_knowledge.known_search_results)
    visible_copy_counts = public_knowledge.visible_copy_counts
    redacted_movements = public_knowledge.redacted_zone_movements
    shuffle_epochs = tuple(public_knowledge.shuffle_epochs)
    if len(shuffle_epochs) != 2:
        raise LearningContractError(
            "public-history shuffle epochs must contain both players"
        )

    def owner_count(items: Iterable[Any], owner: int) -> int:
        return sum(
            _owner_index(
                item.owner,
                field_name="public-history item owner",
            )
            == owner
            for item in items
        )

    def visible_count(owner: int) -> int:
        return sum(
            int(count)
            for (raw_owner, _), count in visible_copy_counts.items()
            if _owner_index(
                raw_owner,
                field_name="public-history visible owner",
            )
            == owner
        )

    def visible_kind_count(owner: int) -> int:
        return sum(
            int(count) > 0
            for (raw_owner, _), count in visible_copy_counts.items()
            if _owner_index(
                raw_owner,
                field_name="public-history visible owner",
            )
            == owner
        )

    def movement_count(owner: int) -> int:
        return sum(
            int(count)
            for (raw_owner, _, _), count in redacted_movements.items()
            if _owner_index(
                raw_owner,
                field_name="public-history movement owner",
            )
            == owner
        )

    numeric = {
        "observation_count": len(
            public_knowledge.processed_observation_fingerprints
        ),
        "event_count": len(
            public_knowledge.processed_event_fingerprints
        ),
        "known_location_count": len(locations),
        "known_search_result_count": len(search_results),
        "contradiction_count": len(public_knowledge.contradictions),
        "unsupported_evidence_count": len(
            public_knowledge.unsupported_evidence
        ),
        "own_known_location_count": owner_count(locations, own),
        "opponent_known_location_count": owner_count(
            locations,
            opponent,
        ),
        "own_known_search_result_count": owner_count(
            search_results,
            own,
        ),
        "opponent_known_search_result_count": owner_count(
            search_results,
            opponent,
        ),
        "own_visible_copy_count": visible_count(own),
        "opponent_visible_copy_count": visible_count(opponent),
        "own_visible_card_kind_count": visible_kind_count(own),
        "opponent_visible_card_kind_count": visible_kind_count(
            opponent
        ),
        "own_shuffle_count": shuffle_epochs[own],
        "opponent_shuffle_count": shuffle_epochs[opponent],
        "own_redacted_movement_count": movement_count(own),
        "opponent_redacted_movement_count": movement_count(opponent),
    }
    return SparseFeatures.from_mapping(
        {PUBLIC_HISTORY_AVAILABLE_FEATURE: 1.0}
    ).combine(encode_numeric_features("public_history", numeric))


def encode_numeric_features(
    namespace: str,
    values: Mapping[str, int | float | None],
    *,
    missing: Iterable[str] = (),
) -> SparseFeatures:
    """Encode caller-owned numeric facts with explicit missingness."""

    encoded: dict[str, float] = {}
    missing_names = {
        _feature_name(namespace, name) for name in missing
    }
    for name, value in values.items():
        feature_name = _feature_name(namespace, name)
        if value is None:
            missing_names.add(feature_name)
        else:
            encoded[feature_name] = float(value)
    return SparseFeatures.from_mapping(
        encoded,
        missing=tuple(missing_names),
        schema_version=FEATURE_SCHEMA_VERSION,
    )


def encode_categorical_features(
    namespace: str,
    values: Mapping[str, object | Iterable[object] | None],
) -> SparseFeatures:
    """One-hot encode stable semantic categories, roles, and plan kinds."""

    encoded: dict[str, float] = {}
    missing: set[str] = set()
    for name, raw_value in values.items():
        base = _feature_name(namespace, name)
        if raw_value is None:
            missing.add(base)
            continue
        if isinstance(raw_value, (str, bytes, Enum)):
            items = (raw_value,)
        else:
            try:
                items = tuple(raw_value)
            except TypeError:
                items = (raw_value,)
        if not items:
            missing.add(base)
            continue
        for item in items:
            encoded[f"{base}.{_token(item)}"] = 1.0
    return SparseFeatures.from_mapping(encoded, missing=tuple(missing))


def encode_context(
    deck_profile: Any,
    *,
    opponent_deck_profile: Any | None = None,
    belief_summary: Any | None = None,
    public_knowledge: Any | None = None,
    perspective_player: object | None = None,
    numeric: Mapping[str, int | float | None] | None = None,
    categorical: Mapping[
        str,
        object | Iterable[object] | None,
    ]
    | None = None,
    missing: Iterable[str] = (),
) -> SparseFeatures:
    """Build a shared deck-conditioned context vector."""

    result = encode_deck_profile(deck_profile).combine(
        encode_opponent_belief(
            opponent_deck_profile,
            belief_summary=belief_summary,
        ),
        encode_public_history(
            public_knowledge,
            perspective_player=perspective_player,
        ),
    )
    missing_names = tuple(missing)
    if numeric or missing_names:
        result = result.combine(
            encode_numeric_features(
                "state",
                numeric or {},
                missing=missing_names,
            )
        )
    if categorical:
        result = result.combine(
            encode_categorical_features("state", categorical)
        )
    return result


def encode_candidate(
    candidate_id: str,
    *,
    numeric: Mapping[str, int | float | None] | None = None,
    roles: Iterable[object] = (),
    plan_kinds: Iterable[object] = (),
    context: SparseFeatures | None = None,
) -> CandidateFeatures:
    """Encode one legal candidate through semantic roles and score facts."""

    result = encode_numeric_features("candidate", numeric or {})
    role_tokens = tuple(sorted({_token(role) for role in roles}))
    plan_tokens = tuple(sorted({_token(plan) for plan in plan_kinds}))
    result = result.combine(
        SparseFeatures.from_mapping(
            {
                **{
                    f"candidate.role.{role}": 1.0
                    for role in role_tokens
                },
                **{
                    f"candidate.plan.{plan}": 1.0
                    for plan in plan_tokens
                },
            }
        )
    )

    if context is not None:
        if context.schema_version != result.schema_version:
            raise LearningContractError(
                "candidate and context feature schemas must match"
            )
        context_values = dict(context.values)
        interactions: dict[str, float] = {}
        for role in role_tokens:
            availability = context_values.get(
                f"deck.capability.present.{role}",
                0.0,
            )
            if availability:
                interactions[
                    f"interaction.available_role.{role}"
                ] = availability
        result = result.combine(SparseFeatures.from_mapping(interactions))

    return CandidateFeatures(candidate_id=candidate_id, features=result)


def encode_search_candidate(
    candidate_id: str,
    *,
    heuristic_score: int | float,
    heuristic_confidence: int | float,
    selection_count: int,
    unknown_semantics: bool,
    roles: Iterable[object],
    context: SparseFeatures,
    joint_routes_lost: int = 0,
    joint_plans_disabled: int = 0,
    joint_opportunity_cost_count: int = 0,
    joint_conflict_count: int = 0,
    joint_resource_slack_delta: int | None = None,
    joint_deadline_slack_delta: int | None = None,
    joint_categorical: bool = False,
) -> CandidateFeatures:
    """Encode the candidate fields frozen in both search traces and serving.

    Keeping this common subset in one function prevents trace distillation
    from silently training on a different vector than the online advisor.
    """

    return encode_candidate(
        candidate_id,
        numeric={
            "heuristic_score": heuristic_score,
            "heuristic_confidence": heuristic_confidence,
            "selection_count": selection_count,
            "unknown_semantics": float(unknown_semantics),
            "joint_routes_lost": joint_routes_lost,
            "joint_plans_disabled": joint_plans_disabled,
            "joint_opportunity_cost_count": joint_opportunity_cost_count,
            "joint_conflict_count": joint_conflict_count,
            "joint_resource_slack_delta": joint_resource_slack_delta,
            "joint_deadline_slack_delta": joint_deadline_slack_delta,
            "joint_categorical": float(joint_categorical),
        },
        roles=roles,
        context=context,
    )


def encode_leaf_features(
    deck_profile: Any,
    *,
    numeric: Mapping[str, int | float | None],
    opponent_deck_profile: Any | None = None,
    belief_summary: Any | None = None,
    public_knowledge: Any | None = None,
    perspective_player: object | None = None,
    categorical: Mapping[
        str,
        object | Iterable[object] | None,
    ]
    | None = None,
    missing: Iterable[str] = (),
) -> SparseFeatures:
    """Encode a leaf with the same deck-conditioned structural vocabulary."""

    return encode_context(
        deck_profile,
        opponent_deck_profile=opponent_deck_profile,
        belief_summary=belief_summary,
        public_knowledge=public_knowledge,
        perspective_player=perspective_player,
        numeric=numeric,
        categorical=categorical,
        missing=missing,
    )


RANKER_COMPONENT_CODES = (
    "terminal",
    "immediate_prizes",
    "prize_route_progress",
    "current_attack_readiness",
    "next_attack_readiness",
    "survival",
    "board_redundancy",
    "resource_sufficiency",
    "resource_flexibility",
    "mobility",
    "information_gain",
    "opponent_threat_denial",
    "prize_liability",
    "stranded_investment",
    "resource_exhaustion",
    "deck_out_risk",
    "action_window_cost",
    "primitive_preference",
)


def ranker_prompt_token(value: object) -> str:
    """Normalize a prompt enum the same way offline and online.

    ``SelectContext.MAIN.value`` is ``0`` while the replay lake stores the
    member *name* ``"MAIN"``.  Encoding the enum directly would therefore train
    on ``main`` and serve ``0`` -- silently, since both are valid tokens.  Both
    callers route through here instead.
    """

    if isinstance(value, Enum):
        return str(value.name)
    if value is None:
        return "unknown"
    return str(value)


def encode_ranker_context(
    *,
    select_context: object,
    select_type: object,
    candidate_count: int,
) -> SparseFeatures:
    """Encode the prompt-level context shared by every candidate.

    Deliberately small.  ``_combined_features`` crosses every context feature
    with every candidate feature, so a wide context multiplies the parameter
    count without adding prompt-level information -- the deck-conditioned
    vector from :func:`encode_context` belongs in a later revision that can
    afford to fit it.
    """

    categorical = encode_categorical_features(
        "prompt",
        {
            "select_context": ranker_prompt_token(select_context),
            "select_type": ranker_prompt_token(select_type),
        },
    )
    numeric = encode_numeric_features(
        "prompt",
        {
            "candidate_count": float(candidate_count),
            "single_choice": 1.0 if candidate_count <= 1 else 0.0,
            "wide_choice": 1.0 if candidate_count >= 8 else 0.0,
        },
    )
    return categorical.combine(numeric)


def encode_ranker_candidate(
    candidate_id: str,
    *,
    roles: Iterable[object] = (),
    generation_reasons: Iterable[object] = (),
    components: Mapping[str, Mapping[str, float]] | None = None,
    total_score: int | float = 0.0,
    assessment_confidence: int | float = 0.0,
    generation_confidence: int | float = 0.0,
    unknown_semantics: bool = False,
    is_heuristic_top: bool = False,
    score_gap_to_top: int | float = 0.0,
    context: SparseFeatures | None = None,
) -> CandidateFeatures:
    """Encode one retained candidate for the learned ranker.

    Like :func:`encode_search_candidate`, this is the single definition used by
    both offline distillation and the online advisor, so the trained vector and
    the served vector cannot drift apart.

    Every argument is reachable from ``CandidateSelection`` plus
    ``HeuristicAssessment`` alone.  Trace-only facts -- transition action kinds,
    Pareto front, probe disposition, unresolved transition fields -- are
    deliberately excluded: the advisor is not handed them at serving time, so
    training on them would train a vector that can never be served.

    ``is_heuristic_top`` and ``score_gap_to_top`` are what let a linear model
    express "follow the comparator except under these conditions" rather than
    having to relearn the whole evaluator from scratch.
    """

    numeric: dict[str, float | None] = {
        "total_score": float(total_score),
        "assessment_confidence": float(assessment_confidence),
        "generation_confidence": float(generation_confidence),
        "unknown_semantics": float(unknown_semantics),
        "is_heuristic_top": float(is_heuristic_top),
        "score_gap_to_top": float(score_gap_to_top),
    }

    component_values: dict[str, float] = {}
    for code in RANKER_COMPONENT_CODES:
        entry = (components or {}).get(code)
        token = _token(code)
        if entry is None:
            # Absent is not zero: a component the evaluator never produced is
            # exactly the degeneracy the ranker exists to arbitrate.
            component_values[f"candidate.component.absent.{token}"] = 1.0
            continue
        component_values[f"candidate.component.value.{token}"] = float(
            entry.get("normalized_value", 0.0)
        )
        component_values[f"candidate.component.confidence.{token}"] = float(
            entry.get("confidence", 0.0)
        )
        component_values[f"candidate.component.contribution.{token}"] = float(
            entry.get("contribution", 0.0)
        )
        if entry.get("missing"):
            component_values[f"candidate.component.missing.{token}"] = 1.0

    result = encode_candidate(
        candidate_id,
        numeric=numeric,
        roles=roles,
        context=context,
    )
    extra: dict[str, float] = dict(component_values)
    for reason in {_token(item) for item in generation_reasons}:
        extra[f"candidate.generation.{reason}"] = 1.0

    return CandidateFeatures(
        candidate_id=result.candidate_id,
        features=result.features.combine(
            SparseFeatures.from_mapping(extra)
        ),
    )


__all__ = [
    "DECK_PROFILE_FIXED_FEATURES",
    "OPPONENT_BELIEF_FIXED_FEATURES",
    "OPPONENT_BELIEF_PROFILE_CORE_FEATURES",
    "OPPONENT_BELIEF_PROFILE_FEATURE",
    "OPPONENT_BELIEF_PROFILE_FIXED_FEATURES",
    "OPPONENT_BELIEF_SUMMARY_FEATURE",
    "OPPONENT_BELIEF_SUMMARY_FEATURES",
    "RANKER_COMPONENT_CODES",
    "PUBLIC_HISTORY_AVAILABLE_FEATURE",
    "PUBLIC_HISTORY_FIXED_FEATURES",
    "PUBLIC_HISTORY_NUMERIC_FEATURES",
    "encode_candidate",
    "encode_categorical_features",
    "encode_context",
    "encode_deck_profile",
    "encode_leaf_features",
    "encode_numeric_features",
    "encode_opponent_belief",
    "encode_public_history",
    "encode_ranker_candidate",
    "encode_ranker_context",
    "encode_search_candidate",
    "ranker_prompt_token",
]
