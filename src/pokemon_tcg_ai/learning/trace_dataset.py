"""Convert frozen search traces into honest distillation/value examples."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from pokemon_tcg_ai.cabt_protocol import OptionType, SelectContext, SelectType
from pokemon_tcg_ai.heuristics.candidates import prompt_fingerprint
from pokemon_tcg_ai.heuristics.contracts import MechanicRole
from pokemon_tcg_ai.heuristics.deck_profile import (
    recompute_deck_profile_fingerprint,
)
from pokemon_tcg_ai.heuristics.knowledge import (
    recompute_public_knowledge_fingerprint,
)
from pokemon_tcg_ai.heuristics.plans import PlanKind
from pokemon_tcg_ai.heuristics.strategic_state import (
    STRATEGIC_STATE_VERSION,
    StrategicState,
    _fingerprint as recompute_strategic_state_fingerprint,
)
from pokemon_tcg_ai.models import EnergyType, OwnerGroup
from pokemon_tcg_ai.search.trace import LeafTrace, SearchOutcome, SearchTrace

from .advisors import (
    LEARNING_ADVISOR_VERSION,
    SharedCandidatePriorAdvisor,
)
from .contracts import (
    FEATURE_SCHEMA_VERSION,
    CandidateFeatures,
    LearningContractError,
    SparseFeatures,
    canonical_fingerprint,
)
from .dataset import LearningDataset
from .dataset import build_dataset_manifest
from .encoding import (
    DECK_PROFILE_FIXED_FEATURES,
    OPPONENT_BELIEF_FIXED_FEATURES,
    OPPONENT_BELIEF_PROFILE_CORE_FEATURES,
    OPPONENT_BELIEF_PROFILE_FEATURE,
    OPPONENT_BELIEF_PROFILE_FIXED_FEATURES,
    OPPONENT_BELIEF_SUMMARY_FEATURE,
    OPPONENT_BELIEF_SUMMARY_FEATURES,
    PUBLIC_HISTORY_AVAILABLE_FEATURE,
    PUBLIC_HISTORY_FIXED_FEATURES,
    PUBLIC_HISTORY_NUMERIC_FEATURES,
    encode_search_candidate,
)
from .prior import policy_example_from_teacher_values


TRACE_DATASET_BRIDGE_VERSION = "search-trace-dataset-bridge.v6"
TRACE_DATASET_SHARD_VERSION = "search-trace-dataset-shard.v6"
TRACE_CONTEXT_DERIVATION_VERSION = "strategic-state-context.v4"
_FORBIDDEN_SERVING_FEATURE_FRAGMENTS = (
    "archetype_id",
    ".card.",
    "card_id",
    "chosen_candidate",
    "deck_name",
    "deck_id",
    "fingerprint",
    "search_utility",
    "target_utility",
    "teacher_",
    "terminal_outcome",
    "winner",
)
_DECK_CATEGORY_TOKENS = frozenset(
    {
        "n_a",
        "ancient",
        "fossil",
        "future",
        "technical_machine",
        *(
            f"tera_{energy_type}"
            for energy_type in (
                "darkness",
                "dragon",
                "fighting",
                "fire",
                "grass",
                "lightning",
                "stellar",
                "water",
            )
        ),
        *(
            f"trainer_s_pok_mon_{owner.value}"
            for owner in OwnerGroup
        ),
        # Small synthetic profiles commonly use the broad card kind.
        "pokemon",
        "trainer",
        "energy",
    }
)
_DECK_STAGE_TOKENS = frozenset(
    {
        "basic_pokemon",
        "basic_pok_mon",
        "stage_1_pokemon",
        "stage_1_pok_mon",
        "stage_2_pokemon",
        "stage_2_pok_mon",
        "item",
        "supporter",
        "stadium",
        "pokemon_tool",
        "pok_mon_tool",
        "basic_energy",
        "special_energy",
    }
)
_MECHANIC_ROLE_TOKENS = frozenset(role.value for role in MechanicRole)
_ENERGY_TOKENS = frozenset(str(item.value).lower() for item in EnergyType)
_CONTEXT_NUMERIC_FEATURES = frozenset(
    {
        "state.turn",
        "state.turn_action_count",
        "state.own_prizes_left",
        "state.opponent_prizes_left",
        "state.own_deck_count",
        "state.opponent_deck_count",
        "state.active_plan_count",
        "state.obligation_count",
        "state.uncertainty_count",
        "state.joint_goal_count",
        "state.joint_route_count",
        "state.compatible_allocation_count",
        "state.mutually_exclusive_plan_pair_count",
        "state.minimum_joint_resource_slack",
        "state.minimum_joint_deadline_slack",
        "state.joint_graph_truncated",
    }
)
_CONTEXT_CATEGORICAL_FEATURES = frozenset(
    {
        "state.prompt_context",
        "state.prompt_type",
        "state.plan_kinds",
        "state.uncertainty_codes",
        *(
            f"state.prompt_context.{item.value}"
            for item in SelectContext
        ),
        *(f"state.prompt_type.{item.value}" for item in SelectType),
        *(f"state.plan_kinds.{item.value}" for item in PlanKind),
    }
)
_PARSER_UNCERTAINTY_CODES = {
    "observation": frozenset(
        {
            "finished_game_nonzero_prompt",
            "finished_game_wire_zero_prompt",
            "invalid_search_begin_input",
            "result_conflict",
        }
    ),
    "prompt": frozenset(
        {
            "context_select_type_mismatch",
            "internal_or_unobserved_area_on_wire",
            "invalid_count_range",
            "invalid_deck_field",
            "invalid_integer_field",
            "invalid_object_field",
            "invalid_option_shape",
            "invalid_options_field",
            "invalid_select_shape",
            "missing_required_field",
            "negative_max_count",
            "negative_min_count",
            "option_type_mismatch",
            "unknown_area_type",
            "unknown_option_type",
            "unknown_player_index",
            "unknown_select_context",
            "unknown_select_type",
            "unknown_special_condition_type",
        }
    ),
    "snapshot": frozenset(
        {
            "conflicting_special_conditions",
            "invalid_active_slot_count",
            "invalid_array_field",
            "invalid_boolean_field",
            "invalid_card_shape",
            "invalid_energy_unit",
            "invalid_first_player",
            "invalid_integer_field",
            "invalid_player_count",
            "invalid_player_index",
            "invalid_player_shape",
            "invalid_pokemon_shape",
            "invalid_turn_player_override",
            "missing_required_field",
            "turn_player_conflict",
            "turn_start_ignored_during_setup",
            "unknown_game_result",
            "unknown_player_index",
            "unparseable_current",
        }
    ),
    "event": frozenset(
        {
            "internal_or_unobserved_area_on_wire",
            "invalid_boolean_field",
            "invalid_event_shape",
            "invalid_integer_field",
            "invalid_logs_shape",
            "invalid_player_index",
            "missing_required_field",
            "unknown_area_type",
            "unknown_finish_reason",
            "unknown_game_result",
            "unknown_log_type",
        }
    ),
    "link": frozenset(
        {
            "ability_option_has_no_ability_component",
            "attack_component_identity_mismatch",
            "attack_missing_owner",
            "card_mapping_key_mismatch",
            "card_rule_component_identity_mismatch",
            "duplicate_attack_link",
            "duplicate_component_reference",
            "duplicate_effect_id",
            "effect_source_mismatch",
            "invalid_attached_energy_index",
            "invalid_link_card_id",
            "invalid_link_card_serial",
            "invalid_link_player_index",
            "invalid_option_player_index",
            "missing_attack_id",
            "missing_link_card_identity",
            "missing_required_option_player_index",
            "mixed_cabt_identity_fingerprints",
            "skill_component_identity_mismatch",
            "skill_missing_owner",
            "skill_option_has_no_skill_component",
            "unknown_attack_id",
            "unknown_definition_card_id",
            "unknown_effect_component_kind",
            "unresolved_component_link",
        }
    ),
}
_STRATEGIC_UNCERTAINTY_CODES = frozenset(
    {
        "actor_deck_profile_unknown",
        "controlled_deck_belief_unavailable",
        "controlled_profile_unknown_semantics",
        "public_knowledge_contradiction",
    }
)
_FROZEN_UNCERTAINTY_CODE_TOKENS = frozenset(
    {
        *_STRATEGIC_UNCERTAINTY_CODES,
        *(
            f"{layer}_{code}"
            for layer, codes in _PARSER_UNCERTAINTY_CODES.items()
            for code in codes
        ),
    }
)
_CONTEXT_UNCERTAINTY_FEATURES = frozenset(
    {
        "state.uncertainty_codes",
        *(
            f"state.uncertainty_codes.{token}"
            for token in _FROZEN_UNCERTAINTY_CODE_TOKENS
        ),
    }
)
_CONTEXT_CORE_DECK_FEATURES = frozenset(
    {
        "deck.cards.total",
        "deck.cards.unique",
    }
)
_DECK_CONTINUOUS_FEATURES = frozenset(
    {
        "deck.attacks.average_cost",
        "deck.attacks.average_base_damage",
    }
)
_DECK_EXACT_ONE_FEATURES = frozenset(
    {
        "deck.unknown_semantics.present",
    }
)
_PROTOCOL_ROLE_TAGS = frozenset(
    {
        "unknown_semantics",
        *(f"context:{item.name.lower()}" for item in SelectContext),
        *(f"option:{item.name.lower()}" for item in OptionType),
        *(
            f"option_class:{name}"
            for name in (
                "number",
                "yes",
                "no",
                "card",
                "toolcard",
                "energycard",
                "energy",
                "play",
                "attach",
                "evolve",
                "ability",
                "discard",
                "retreat",
                "attack",
                "end",
                "skill",
                "specialcondition",
                "unknown",
            )
        ),
    }
)
_ALLOWED_ROLE_TAGS = _MECHANIC_ROLE_TOKENS.union(_PROTOCOL_ROLE_TAGS)
_REQUIRED_TRACE_VERSION_KEYS = frozenset(
    {
        "evaluator",
        "ontology",
        "oracle",
        "plans",
        "strategic_state",
        "resource_ledger",
        "baseline",
    }
)
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class TraceDatasetError(LearningContractError):
    """Raised when trace evidence is incomplete or internally inconsistent."""


class TeacherEstimateField(str, Enum):
    WEIGHTED_MEAN = "weighted_mean"
    LOWER_QUANTILE = "lower_quantile"
    UNCERTAINTY_LOWER_BOUND = "uncertainty_lower_bound"


@dataclass(frozen=True, kw_only=True)
class TraceDatasetConfig:
    teacher_field: TeacherEstimateField = (
        TeacherEstimateField.WEIGHTED_MEAN
    )
    teacher_temperature: float = 1.0
    policy_weight: float = 1.0
    minimum_paired_worlds: int = 2
    minimum_paired_weight_covered: float = 0.90
    minimum_paired_effective_sample_size: float = 2.0
    bridge_version: str = TRACE_DATASET_BRIDGE_VERSION

    def __post_init__(self) -> None:
        if self.bridge_version != TRACE_DATASET_BRIDGE_VERSION:
            raise TraceDatasetError(
                "unsupported search-trace dataset bridge version"
            )
        if self.teacher_field is not TeacherEstimateField.WEIGHTED_MEAN:
            raise TraceDatasetError(
                "the current bridge only supports recomputable "
                "weighted-mean teachers"
            )
        for name, value in (
            ("teacher temperature", self.teacher_temperature),
            ("policy weight", self.policy_weight),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or value <= 0.0
            ):
                raise TraceDatasetError(
                    f"{name} must be a positive finite number"
                )
        if (
            isinstance(self.minimum_paired_worlds, bool)
            or not isinstance(self.minimum_paired_worlds, int)
            or self.minimum_paired_worlds <= 0
        ):
            raise TraceDatasetError(
                "minimum paired worlds must be a positive integer"
            )
        for name, value in (
            (
                "minimum paired weight coverage",
                self.minimum_paired_weight_covered,
            ),
            (
                "minimum paired effective sample size",
                self.minimum_paired_effective_sample_size,
            ),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or value <= 0.0
            ):
                raise TraceDatasetError(
                    f"{name} must be a positive finite number"
                )
        if self.minimum_paired_weight_covered > 1.0:
            raise TraceDatasetError(
                "minimum paired weight coverage cannot exceed one"
            )


@dataclass(frozen=True, kw_only=True)
class TraceCompatibility:
    representation_fingerprints: tuple[tuple[str, str], ...]
    evaluator_and_ontology_versions: tuple[tuple[str, str], ...]
    aggregation_fingerprint: str
    override_gate_fingerprint: str
    confidence_policy_version: str
    evaluation_schedule: tuple[str, ...]
    search_trace_version: str
    bridge_config_fingerprint: str
    fingerprint: str = ""

    def __post_init__(self) -> None:
        representations = tuple(sorted(self.representation_fingerprints))
        versions = tuple(sorted(self.evaluator_and_ontology_versions))
        representation_keys = tuple(key for key, _ in representations)
        version_keys = tuple(key for key, _ in versions)
        if (
            not representations
            or not versions
            or not self.confidence_policy_version
            or not self.evaluation_schedule
            or not self.search_trace_version
        ):
            raise TraceDatasetError(
                "trace compatibility versions must be explicit"
            )
        if (
            len(set(representation_keys)) != len(representation_keys)
            or any(
                not key or not value
                for key, value in representations
            )
        ):
            raise TraceDatasetError(
                "trace compatibility representation tuple is ambiguous"
            )
        if (
            len(set(version_keys)) != len(version_keys)
            or set(version_keys) != _REQUIRED_TRACE_VERSION_KEYS
            or any(not key or not value for key, value in versions)
        ):
            raise TraceDatasetError(
                "trace compatibility lacks the complete evaluator stack "
                "version tuple"
            )
        object.__setattr__(
            self, "representation_fingerprints", representations
        )
        object.__setattr__(
            self, "evaluator_and_ontology_versions", versions
        )
        expected = canonical_fingerprint(self.fingerprint_payload())
        if self.fingerprint and self.fingerprint != expected:
            raise TraceDatasetError(
                "trace compatibility fingerprint mismatch"
            )
        object.__setattr__(self, "fingerprint", expected)

    def fingerprint_payload(self) -> dict[str, object]:
        return {
            "representation_fingerprints": list(
                self.representation_fingerprints
            ),
            "evaluator_and_ontology_versions": list(
                self.evaluator_and_ontology_versions
            ),
            "aggregation_fingerprint": self.aggregation_fingerprint,
            "override_gate_fingerprint": self.override_gate_fingerprint,
            "confidence_policy_version": self.confidence_policy_version,
            "evaluation_schedule": list(self.evaluation_schedule),
            "search_trace_version": self.search_trace_version,
            "bridge_config_fingerprint": self.bridge_config_fingerprint,
        }


@dataclass(frozen=True, kw_only=True)
class TraceDatasetShard:
    dataset: LearningDataset
    compatibility: TraceCompatibility
    trace_fingerprints: tuple[str, ...]
    shard_version: str = TRACE_DATASET_SHARD_VERSION
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if self.shard_version != TRACE_DATASET_SHARD_VERSION:
            raise TraceDatasetError("unsupported trace dataset shard version")
        traces = tuple(sorted(set(self.trace_fingerprints)))
        if not traces or len(traces) != len(self.trace_fingerprints):
            raise TraceDatasetError(
                "trace shard fingerprints must be non-empty and unique"
            )
        if any(_SHA256_PATTERN.fullmatch(value) is None for value in traces):
            raise TraceDatasetError(
                "trace shard fingerprints must be SHA-256 values"
            )
        object.__setattr__(self, "trace_fingerprints", traces)
        dataset_fingerprint = build_dataset_manifest(
            self.dataset
        ).dataset_fingerprint
        expected = canonical_fingerprint(
            {
                "shard_version": self.shard_version,
                "dataset_fingerprint": dataset_fingerprint,
                "compatibility": self.compatibility.fingerprint,
                "trace_fingerprints": list(traces),
            }
        )
        if self.fingerprint and self.fingerprint != expected:
            raise TraceDatasetError("trace dataset shard fingerprint mismatch")
        object.__setattr__(self, "fingerprint", expected)


def _validate_serving_context(features: SparseFeatures) -> None:
    """Validate the complete, frozen online/training context vocabulary."""

    if features.schema_version != FEATURE_SCHEMA_VERSION:
        raise TraceDatasetError(
            "context uses an incompatible shared feature schema"
        )

    def canonical_deck_feature(
        name: str,
        *,
        namespace: str = "deck.",
    ) -> str | None:
        if not name.startswith(namespace):
            return None
        return "deck." + name.removeprefix(namespace)

    def allowed_deck_feature(
        name: str,
        *,
        namespace: str = "deck.",
    ) -> bool:
        canonical = canonical_deck_feature(
            name,
            namespace=namespace,
        )
        if canonical is None:
            return False
        if canonical in DECK_PROFILE_FIXED_FEATURES:
            return True
        prefix_tokens = (
            ("deck.category.", _DECK_CATEGORY_TOKENS),
            ("deck.stage.", _DECK_STAGE_TOKENS),
            ("deck.energy.", _ENERGY_TOKENS),
            ("deck.capability.sources.", _MECHANIC_ROLE_TOKENS),
            ("deck.capability.present.", _MECHANIC_ROLE_TOKENS),
            (
                "deck.capability.printed_copies.",
                _MECHANIC_ROLE_TOKENS,
            ),
        )
        return any(
            canonical.startswith(prefix)
            and canonical.removeprefix(prefix) in tokens
            for prefix, tokens in prefix_tokens
        )

    def require_nonnegative(name: str, value: float) -> None:
        if value < 0.0:
            raise TraceDatasetError(
                f"context feature {name!r} must be nonnegative"
            )

    def require_discrete(name: str, value: float) -> None:
        if not value.is_integer():
            raise TraceDatasetError(
                f"context count feature {name!r} must be discrete"
            )

    def require_exact_one(name: str, value: float) -> None:
        if value != 1.0:
            raise TraceDatasetError(
                f"context marker {name!r} must equal one"
            )

    names = (
        *(name for name, _ in features.values),
        *features.missing,
    )
    name_set = set(names)
    for name in names:
        lowered = name.lower()
        if any(
            fragment in lowered
            for fragment in _FORBIDDEN_SERVING_FEATURE_FRAGMENTS
        ):
            raise TraceDatasetError(
                f"context feature {name!r} contains identity/target leakage"
            )
        if name != lowered:
            raise TraceDatasetError(
                f"context feature {name!r} is outside the serving schema"
            )
        allowed = (
            allowed_deck_feature(name)
            or allowed_deck_feature(
                name,
                namespace="opponent_belief.deck.",
            )
            or name in OPPONENT_BELIEF_FIXED_FEATURES
            or name in PUBLIC_HISTORY_FIXED_FEATURES
            or name in (
                _CONTEXT_NUMERIC_FEATURES
                | _CONTEXT_CATEGORICAL_FEATURES
            )
            or name in _CONTEXT_UNCERTAINTY_FEATURES
        )
        if not allowed:
            raise TraceDatasetError(
                f"context feature {name!r} is outside the serving schema"
            )
    required = _CONTEXT_CORE_DECK_FEATURES | frozenset(
        {
            OPPONENT_BELIEF_PROFILE_FEATURE,
            OPPONENT_BELIEF_SUMMARY_FEATURE,
            PUBLIC_HISTORY_AVAILABLE_FEATURE,
        }
    )
    missing_required = required.difference(name_set)
    if missing_required:
        raise TraceDatasetError(
            "context binding is partial; missing serving features: "
            + ", ".join(sorted(missing_required))
        )
    for prefix in (
        "deck.category.",
        "deck.stage.",
        "state.prompt_context",
        "state.prompt_type",
        "state.plan_kinds",
        "state.uncertainty_codes",
    ):
        if not any(
            name == prefix or name.startswith(prefix)
            for name in name_set
        ):
            raise TraceDatasetError(
                "context binding is partial; missing serving feature "
                f"family {prefix!r}"
            )

    values = dict(features.values)
    missing = set(features.missing)
    availability_markers = (
        OPPONENT_BELIEF_PROFILE_FEATURE,
        OPPONENT_BELIEF_SUMMARY_FEATURE,
        PUBLIC_HISTORY_AVAILABLE_FEATURE,
    )
    for marker in availability_markers:
        if marker in values:
            require_exact_one(marker, values[marker])

    categorical_bases = frozenset(
        {
            "state.prompt_context",
            "state.prompt_type",
            "state.plan_kinds",
            "state.uncertainty_codes",
        }
    )
    categorical_prefixes = tuple(
        f"{base}." for base in categorical_bases
    )
    for name, value in values.items():
        if name in categorical_bases:
            raise TraceDatasetError(
                f"context categorical base {name!r} must be a missing mask"
            )
        if name.startswith(categorical_prefixes):
            require_exact_one(name, value)

        canonical_deck = canonical_deck_feature(name)
        if canonical_deck is None:
            canonical_deck = canonical_deck_feature(
                name,
                namespace="opponent_belief.deck.",
            )
        if canonical_deck is None:
            continue
        require_nonnegative(name, value)
        if (
            canonical_deck in _DECK_EXACT_ONE_FEATURES
            or canonical_deck.startswith("deck.capability.present.")
        ):
            require_exact_one(name, value)
        elif canonical_deck not in _DECK_CONTINUOUS_FEATURES:
            require_discrete(name, value)

    for name in _CONTEXT_NUMERIC_FEATURES:
        if name not in values:
            continue
        require_nonnegative(name, values[name])
        require_discrete(name, values[name])

    probability_features = (
        "opponent_belief.summary.confidence",
        "opponent_belief.summary.unknown_component_weight",
    )
    for name in probability_features:
        if name in values and not 0.0 <= values[name] <= 1.0:
            raise TraceDatasetError(
                f"context probability feature {name!r} must be in [0, 1]"
            )

    discrete_summary_counts = (
        "opponent_belief.summary.hypothesis_count",
        "opponent_belief.summary.diagnostic_count",
    )
    for name in discrete_summary_counts:
        if name not in values:
            continue
        require_nonnegative(name, values[name])
        require_discrete(name, values[name])

    effective_count_feature = (
        "opponent_belief.summary.effective_hypothesis_count"
    )
    if effective_count_feature in values:
        require_nonnegative(
            effective_count_feature,
            values[effective_count_feature],
        )
    hypothesis_count = values.get(
        "opponent_belief.summary.hypothesis_count",
        0.0,
    )
    effective_count = values.get(effective_count_feature, 0.0)
    if effective_count > hypothesis_count:
        raise TraceDatasetError(
            "opponent belief effective hypothesis count cannot exceed "
            "hypothesis count"
        )

    for name in PUBLIC_HISTORY_NUMERIC_FEATURES:
        if name not in values:
            continue
        require_nonnegative(name, values[name])
        require_discrete(name, values[name])

    history_subtotals = (
        (
            "public_history.known_location_count",
            "public_history.own_known_location_count",
            "public_history.opponent_known_location_count",
        ),
        (
            "public_history.known_search_result_count",
            "public_history.own_known_search_result_count",
            "public_history.opponent_known_search_result_count",
        ),
    )
    for total_name, own_name, opponent_name in history_subtotals:
        total = values.get(total_name, 0.0)
        own = values.get(own_name, 0.0)
        opponent = values.get(opponent_name, 0.0)
        if own > total or opponent > total or own + opponent > total:
            raise TraceDatasetError(
                "public-history own/opponent subtotals cannot exceed "
                f"{total_name!r}"
            )

    opponent_deck_values = {
        name
        for name in values
        if name.startswith("opponent_belief.deck.")
    }
    opponent_deck_missing = {
        name
        for name in missing
        if name.startswith("opponent_belief.deck.")
    }
    if OPPONENT_BELIEF_PROFILE_FEATURE in missing:
        if opponent_deck_values:
            raise TraceDatasetError(
                "missing opponent profile cannot carry profile features"
            )
        if (
            opponent_deck_missing
            != OPPONENT_BELIEF_PROFILE_FIXED_FEATURES
        ):
            absent_fixed = (
                OPPONENT_BELIEF_PROFILE_FIXED_FEATURES
                - opponent_deck_missing
            )
            extra_masks = (
                opponent_deck_missing
                - OPPONENT_BELIEF_PROFILE_FIXED_FEATURES
            )
            details = (
                *(f"absent {name}" for name in sorted(absent_fixed)),
                *(f"unexpected {name}" for name in sorted(extra_masks)),
            )
            raise TraceDatasetError(
                "missing opponent profile must use exactly the frozen fixed "
                "masks: "
                + ", ".join(details)
            )
    else:
        if opponent_deck_missing:
            raise TraceDatasetError(
                "known opponent profile cannot mark opponent-deck "
                "features missing: "
                + ", ".join(sorted(opponent_deck_missing))
            )
        absent_core = (
            OPPONENT_BELIEF_PROFILE_CORE_FEATURES
            - opponent_deck_values
        )
        if absent_core:
            raise TraceDatasetError(
                "known opponent profile is missing observed core features: "
                + ", ".join(sorted(absent_core))
            )

    if OPPONENT_BELIEF_SUMMARY_FEATURE in missing:
        absent_masks = OPPONENT_BELIEF_SUMMARY_FEATURES.difference(
            missing
        )
        if absent_masks:
            raise TraceDatasetError(
                "missing opponent summary lacks explicit masks: "
                + ", ".join(sorted(absent_masks))
            )
    elif OPPONENT_BELIEF_SUMMARY_FEATURES.intersection(missing):
        raise TraceDatasetError(
            "known opponent summary cannot be partially missing"
        )

    if PUBLIC_HISTORY_AVAILABLE_FEATURE in missing:
        absent_masks = PUBLIC_HISTORY_NUMERIC_FEATURES.difference(
            missing
        )
        if absent_masks:
            raise TraceDatasetError(
                "unavailable public history lacks explicit masks: "
                + ", ".join(sorted(absent_masks))
            )
    elif PUBLIC_HISTORY_NUMERIC_FEATURES.intersection(missing):
        raise TraceDatasetError(
            "available public history cannot be partially missing"
        )


def validate_serving_context(features: SparseFeatures) -> None:
    """Public wrapper around the frozen serving-context validator."""

    _validate_serving_context(features)


def _context_from_strategic_state(
    trace: SearchTrace,
    state: StrategicState,
) -> SparseFeatures:
    """Recompute the online-serving context from authenticated root state."""

    if not isinstance(state, StrategicState):
        raise TraceDatasetError(
            "trace conversion requires the exact StrategicState root object"
        )
    if state.version != STRATEGIC_STATE_VERSION:
        raise TraceDatasetError(
            "strategic state uses an unsupported schema version"
        )
    if any(
        candidate.joint_plan_graph_fingerprint
        != state.plan_graph.fingerprint
        for candidate in trace.candidates
    ):
        raise TraceDatasetError(
            "trace candidate joint-plan graph does not match root state"
        )
    recomputed_state_fingerprint = recompute_strategic_state_fingerprint(
        state.observation,
        root_player=state.root_player,
        decision_player=state.decision_player,
        deck_profile=state.controlled_deck_profile,
        controlled_deck_belief=state.controlled_deck_belief,
        actor_deck_profile=state.actor_deck_profile,
        opponent_deck_profile=state.opponent_deck_profile,
        public_knowledge=state.public_knowledge,
        belief_summary=state.belief_summary,
        opponent_scenarios=state.opponent_scenarios,
        control_projection=state.control_projection,
        # Slots are observer-scoped: the builder fingerprints the root
        # observer's full ledger plus the redacted opponent-observer ledger,
        # never the decision-routed property view.
        ledger=state.resource_ledgers[int(state.root_player)],
        opponent_ledger=state.resource_ledgers[1 - int(state.root_player)],
        plans=state.plans,
        obligations=state.obligations,
        plan_graphs=state.plan_graphs,
        uncertainty=state.uncertainty,
        transition_surface=state.transition_surface,
    )
    for label, profile in (
        ("controlled", state.controlled_deck_profile),
        ("actor", state.actor_deck_profile),
        ("opponent", state.opponent_deck_profile),
    ):
        if (
            profile is not None
            and profile.profile_fingerprint
            != recompute_deck_profile_fingerprint(profile)
        ):
            raise TraceDatasetError(
                f"{label} deck profile does not authenticate its "
                "structural payload"
            )
    if (
        state.public_knowledge.update_fingerprint
        != recompute_public_knowledge_fingerprint(
            state.public_knowledge
        )
    ):
        raise TraceDatasetError(
            "public knowledge does not authenticate its structural payload"
        )
    try:
        recomputed_prompt_fingerprint = prompt_fingerprint(
            state.observation
        )
    except (TypeError, ValueError) as exc:
        raise TraceDatasetError(
            "strategic state does not contain the traced actionable prompt"
        ) from exc
    if (
        state.fingerprint != recomputed_state_fingerprint
        or trace.strategic_state_fingerprint
        != recomputed_state_fingerprint
        or trace.root_observation_fingerprint
        != recomputed_prompt_fingerprint
        or trace.deck_profile_fingerprint
        != state.controlled_deck_profile.profile_fingerprint
        or trace.public_knowledge_fingerprint
        != state.public_knowledge.update_fingerprint
    ):
        raise TraceDatasetError(
            "strategic state does not authenticate this search trace root"
        )
    version_map = dict(trace.evaluator_and_ontology_versions)
    if version_map.get("strategic_state") != state.version:
        raise TraceDatasetError(
            "trace evaluator stack disagrees with strategic state version"
        )
    context = SharedCandidatePriorAdvisor.encode_context(state)
    _validate_serving_context(context)
    return context


def _validate_trace_versions(trace: SearchTrace) -> None:
    representations = tuple(trace.representation_fingerprints)
    representation_keys = tuple(key for key, _ in representations)
    versions = tuple(trace.evaluator_and_ontology_versions)
    version_keys = tuple(key for key, _ in versions)
    if (
        not representations
        or len(set(representation_keys)) != len(representation_keys)
        or any(not key or not value for key, value in representations)
    ):
        raise TraceDatasetError(
            "trace representation tuple must be non-empty and unambiguous"
        )
    if (
        len(set(version_keys)) != len(version_keys)
        or set(version_keys) != _REQUIRED_TRACE_VERSION_KEYS
        or any(not key or not value for key, value in versions)
    ):
        raise TraceDatasetError(
            "trace lacks the complete evaluator stack version tuple"
        )


def _validate_trace_quality(
    trace: SearchTrace,
    config: TraceDatasetConfig,
) -> None:
    _validate_trace_versions(trace)
    if trace.outcome not in {
        SearchOutcome.HEURISTIC_RETAINED,
        SearchOutcome.SEARCH_OVERRIDE,
    }:
        raise TraceDatasetError(
            f"trace outcome {trace.outcome.value!r} is not distillation-safe"
        )
    if trace.native_failures:
        raise TraceDatasetError(
            "traces with native failures are excluded from training"
        )
    if "world-major" not in trace.evaluation_schedule:
        raise TraceDatasetError(
            "distillation requires a common world-major evaluation schedule"
        )
    worlds = tuple(trace.sampled_world_summaries)
    world_ids = tuple(world.world_id for world in worlds)
    if (
        not worlds
        or len(set(world_ids)) != len(world_ids)
        or any(
            isinstance(world.posterior_weight, bool)
            or not isinstance(world.posterior_weight, (int, float))
            or not math.isfinite(float(world.posterior_weight))
            or world.posterior_weight <= 0.0
            for world in worlds
        )
    ):
        raise TraceDatasetError(
            "trace sampled worlds must be unique with positive finite weights"
        )
    if trace.budget_usage.worlds_completed != len(worlds):
        raise TraceDatasetError(
            "completed-world usage differs from sampled world evidence"
        )
    candidate_ids = tuple(
        candidate.candidate_id for candidate in trace.candidates
    )
    if (
        not candidate_ids
        or len(set(candidate_ids)) != len(candidate_ids)
        or any(not candidate_id for candidate_id in candidate_ids)
    ):
        raise TraceDatasetError(
            "trace candidate IDs must be non-empty and unique"
        )
    for candidate in trace.candidates:
        if (
            isinstance(candidate.heuristic_score, bool)
            or not isinstance(candidate.heuristic_score, (int, float))
            or not math.isfinite(float(candidate.heuristic_score))
            or isinstance(candidate.heuristic_confidence, bool)
            or not isinstance(
                candidate.heuristic_confidence, (int, float)
            )
            or not math.isfinite(float(candidate.heuristic_confidence))
            or not 0.0 <= float(candidate.heuristic_confidence) <= 1.0
            or not isinstance(candidate.unknown_semantics, bool)
            or any(
                isinstance(index, bool)
                or not isinstance(index, int)
                or index < 0
                for index in candidate.selected_indices
            )
            or len(set(candidate.selected_indices))
            != len(candidate.selected_indices)
        ):
            raise TraceDatasetError(
                "trace candidate numeric/selection fields are outside "
                "their serving domains"
            )
    expected_leaf_keys = {
        (world_id, candidate_id)
        for world_id in world_ids
        for candidate_id in candidate_ids
    }
    successful_leaves: dict[tuple[str, str], float] = {}
    leaf_by_key: dict[tuple[str, str], LeafTrace] = {}
    committed_evaluator = dict(
        trace.evaluator_and_ontology_versions
    )["evaluator"]
    terminal_utilities = {
        "win": 1.0,
        "draw": 0.0,
        "loss": -1.0,
    }
    for leaf in trace.leaf_evaluations:
        key = (leaf.world_id, leaf.candidate_id)
        terminal_utility = terminal_utilities.get(leaf.terminal_result)
        terminal_invalid = (
            leaf.terminal_result is not None
            and (
                terminal_utility is None
                or leaf.utility != terminal_utility
                or leaf.confidence != 1.0
            )
        )
        if (
            key in successful_leaves
            or leaf.failure_code is not None
            or leaf.utility is None
            or isinstance(leaf.utility, bool)
            or not isinstance(leaf.utility, (int, float))
            or not math.isfinite(float(leaf.utility))
            or not -1.0 <= float(leaf.utility) <= 1.0
            or (
                leaf.terminal_result is None
                and not -1.0 < float(leaf.utility) < 1.0
            )
            or isinstance(leaf.confidence, bool)
            or not isinstance(leaf.confidence, (int, float))
            or not math.isfinite(float(leaf.confidence))
            or not 0.0 <= float(leaf.confidence) <= 1.0
            or leaf.evaluator_version != committed_evaluator
            or terminal_invalid
        ):
            raise TraceDatasetError(
                "distillation requires one successful in-domain leaf per "
                "candidate and sampled world from the committed evaluator; "
                "terminal labels must use exact win/draw/loss utilities"
            )
        successful_leaves[key] = float(leaf.utility)
        leaf_by_key[key] = leaf
    if set(successful_leaves) != expected_leaf_keys:
        raise TraceDatasetError(
            "leaf evidence does not cover the candidate/world product"
        )
    if len(worlds) < config.minimum_paired_worlds:
        raise TraceDatasetError(
            "trace completed too few worlds for distillation"
        )
    weight_by_world = {
        world.world_id: float(world.posterior_weight) for world in worlds
    }
    total_weight = sum(weight_by_world.values())
    if total_weight > 1.0 + 1e-9:
        raise TraceDatasetError(
            "sampled posterior weights cannot exceed total mass one"
        )
    expected_ess = total_weight * total_weight / sum(
        weight * weight for weight in weight_by_world.values()
    )
    estimates = {
        estimate.candidate_id: estimate
        for estimate in trace.candidate_estimates
    }
    if (
        len(estimates) != len(trace.candidate_estimates)
        or set(estimates) != set(candidate_ids)
    ):
        raise TraceDatasetError(
            "trace estimates must exactly cover all candidates"
        )
    if trace.heuristic_baseline not in set(candidate_ids):
        raise TraceDatasetError(
            "trace heuristic baseline is absent from candidate evidence"
        )
    paired_world_counts: set[int] = set()
    for candidate_id in candidate_ids:
        estimate = estimates[candidate_id]
        for name, value in (
            (
                "paired terminal loss rate",
                estimate.paired_terminal_loss_rate,
            ),
            (
                "paired baseline terminal loss rate",
                estimate.paired_baseline_terminal_loss_rate,
            ),
            (
                "paired leaf confidence",
                estimate.paired_leaf_confidence,
            ),
        ):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not 0.0 <= float(value) <= 1.0
            ):
                raise TraceDatasetError(
                    f"{name} must be finite in [0, 1] or None"
                )
        if (
            isinstance(estimate.paired_worlds, bool)
            or not isinstance(estimate.paired_worlds, int)
        ):
            raise TraceDatasetError(
                "paired world counts must be integers"
            )
        paired_world_counts.add(estimate.paired_worlds)
        if estimate.paired_worlds < config.minimum_paired_worlds:
            raise TraceDatasetError(
                f"candidate {estimate.candidate_id!r} has too few "
                "paired worlds"
            )
        if (
            isinstance(estimate.paired_weight_covered, bool)
            or not isinstance(
                estimate.paired_weight_covered, (int, float)
            )
            or not math.isfinite(
                float(estimate.paired_weight_covered)
            )
            or
            estimate.paired_weight_covered
            < config.minimum_paired_weight_covered
        ):
            raise TraceDatasetError(
                f"candidate {estimate.candidate_id!r} has insufficient "
                "paired posterior coverage"
            )
        if (
            isinstance(
                estimate.paired_effective_sample_size, bool
            )
            or not isinstance(
                estimate.paired_effective_sample_size, (int, float)
            )
            or not math.isfinite(
                float(estimate.paired_effective_sample_size)
            )
            or
            estimate.paired_effective_sample_size
            < config.minimum_paired_effective_sample_size
        ):
            raise TraceDatasetError(
                f"candidate {estimate.candidate_id!r} has insufficient "
                "paired effective sample size"
            )
        expected_mean = sum(
            weight_by_world[world_id]
            * successful_leaves[(world_id, candidate_id)]
            for world_id in world_ids
        ) / total_weight
        expected_terminal_loss_rate = sum(
            weight_by_world[world_id]
            for world_id in world_ids
            if leaf_by_key[
                (world_id, candidate_id)
            ].terminal_result
            == "loss"
        ) / total_weight
        expected_baseline_terminal_loss_rate = sum(
            weight_by_world[world_id]
            for world_id in world_ids
            if leaf_by_key[
                (world_id, trace.heuristic_baseline)
            ].terminal_result
            == "loss"
        ) / total_weight
        expected_paired_leaf_confidence = sum(
            weight_by_world[world_id]
            * min(
                float(
                    leaf_by_key[
                        (world_id, candidate_id)
                    ].confidence
                ),
                float(
                    leaf_by_key[
                        (world_id, trace.heuristic_baseline)
                    ].confidence
                ),
            )
            for world_id in world_ids
        ) / total_weight
        if (
            estimate.paired_worlds != len(worlds)
            or not math.isclose(
                float(estimate.paired_weight_covered),
                total_weight,
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
            or not math.isclose(
                float(estimate.paired_effective_sample_size),
                expected_ess,
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
            or estimate.weighted_mean is None
            or not math.isclose(
                float(estimate.weighted_mean),
                expected_mean,
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
            or estimate.paired_terminal_loss_rate is None
            or not math.isclose(
                float(estimate.paired_terminal_loss_rate),
                expected_terminal_loss_rate,
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
            or estimate.paired_baseline_terminal_loss_rate is None
            or not math.isclose(
                float(estimate.paired_baseline_terminal_loss_rate),
                expected_baseline_terminal_loss_rate,
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
            or estimate.paired_leaf_confidence is None
            or not math.isclose(
                float(estimate.paired_leaf_confidence),
                expected_paired_leaf_confidence,
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
        ):
            raise TraceDatasetError(
                f"candidate {candidate_id!r} estimate differs from "
                "sampled-world leaf evidence"
            )
    if len(paired_world_counts) != 1:
        raise TraceDatasetError(
            "candidate estimates do not share one paired-world count"
        )


def _estimate_values(
    trace: SearchTrace,
    field: TeacherEstimateField,
) -> dict[str, float]:
    candidate_ids = tuple(
        candidate.candidate_id for candidate in trace.candidates
    )
    if len(set(candidate_ids)) != len(candidate_ids):
        raise TraceDatasetError("trace candidate IDs must be unique")
    estimates = {
        estimate.candidate_id: estimate
        for estimate in trace.candidate_estimates
    }
    if len(estimates) != len(trace.candidate_estimates):
        raise TraceDatasetError("trace estimate candidate IDs must be unique")
    if set(estimates) != set(candidate_ids):
        raise TraceDatasetError(
            "policy distillation requires one estimate for every candidate"
        )
    values: dict[str, float] = {}
    for candidate_id in candidate_ids:
        raw_value = getattr(estimates[candidate_id], field.value)
        if (
            raw_value is None
            or isinstance(raw_value, bool)
            or not isinstance(raw_value, (int, float))
            or not math.isfinite(float(raw_value))
        ):
            raise TraceDatasetError(
                f"candidate {candidate_id!r} has no finite "
                f"{field.value} teacher value"
            )
        values[candidate_id] = float(raw_value)
    return values


def _candidate_features(
    trace: SearchTrace,
    *,
    context: SparseFeatures,
) -> tuple[CandidateFeatures, ...]:
    result: list[CandidateFeatures] = []
    for candidate in trace.candidates:
        unknown_roles = set(candidate.role_tags).difference(
            _ALLOWED_ROLE_TAGS
        )
        if unknown_roles:
            raise TraceDatasetError(
                "trace candidate has role tags outside the frozen semantic "
                "vocabulary: "
                + ", ".join(sorted(unknown_roles))
            )
        generated = encode_search_candidate(
            candidate.candidate_id,
            heuristic_score=candidate.heuristic_score,
            heuristic_confidence=candidate.heuristic_confidence,
            selection_count=len(candidate.selected_indices),
            unknown_semantics=candidate.unknown_semantics,
            roles=candidate.role_tags,
            context=context,
            joint_routes_lost=len(candidate.joint_plan_routes_lost),
            joint_plans_disabled=len(candidate.joint_plan_plans_disabled),
            joint_opportunity_cost_count=(
                candidate.joint_plan_opportunity_cost_count
            ),
            joint_conflict_count=candidate.joint_plan_conflict_count,
            joint_resource_slack_delta=(
                candidate.joint_plan_resource_slack_delta
            ),
            joint_deadline_slack_delta=(
                candidate.joint_plan_deadline_slack_delta
            ),
            joint_categorical=candidate.joint_plan_categorical,
        )
        result.append(generated)
    return tuple(result)


def _search_trace_to_dataset(
    trace: SearchTrace,
    *,
    group_id: str,
    strategic_state: StrategicState,
    config: TraceDatasetConfig | None = None,
) -> LearningDataset:
    """Build policy distillation data from recomputable search evidence.

    The serving context is recomputed from the exact authenticated strategic
    root. The current search trace does not serialize nonterminal leaf
    features, so this bridge deliberately emits no value examples rather than
    accepting unauthenticated caller-owned leaf vectors.
    """

    if not group_id:
        raise TraceDatasetError("trace dataset group ID is required")
    resolved = config or TraceDatasetConfig()
    _validate_trace_quality(trace, resolved)
    context = _context_from_strategic_state(trace, strategic_state)
    candidates = _candidate_features(
        trace,
        context=context,
    )
    teacher_values = _estimate_values(trace, resolved.teacher_field)
    policy_id = "policy:" + canonical_fingerprint(
        {
            "bridge_version": resolved.bridge_version,
            "trace": trace.fingerprint,
            "teacher_field": resolved.teacher_field.value,
            "temperature": resolved.teacher_temperature,
            "strategic_state": strategic_state.fingerprint,
            "context": context.fingerprint,
        }
    )
    policy = policy_example_from_teacher_values(
        example_id=policy_id,
        group_id=group_id,
        deck_fingerprint=trace.deck_profile_fingerprint,
        context=context,
        candidates=candidates,
        teacher_values=teacher_values,
        temperature=resolved.teacher_temperature,
        trace_fingerprint=trace.fingerprint,
        weight=resolved.policy_weight,
    )
    return LearningDataset(
        policy_examples=(policy,),
        value_examples=(),
    )


def _trace_compatibility(
    trace: SearchTrace,
    config: TraceDatasetConfig,
) -> TraceCompatibility:
    config_fingerprint = canonical_fingerprint(
        {
            "bridge_version": config.bridge_version,
            "advisor_version": LEARNING_ADVISOR_VERSION,
            "context_derivation_version": (
                TRACE_CONTEXT_DERIVATION_VERSION
            ),
            "teacher_field": config.teacher_field.value,
            "teacher_temperature": config.teacher_temperature,
            "policy_weight": config.policy_weight,
            "minimum_paired_worlds": config.minimum_paired_worlds,
            "minimum_paired_weight_covered": (
                config.minimum_paired_weight_covered
            ),
            "minimum_paired_effective_sample_size": (
                config.minimum_paired_effective_sample_size
            ),
        }
    )
    return TraceCompatibility(
        representation_fingerprints=trace.representation_fingerprints,
        evaluator_and_ontology_versions=(
            trace.evaluator_and_ontology_versions
        ),
        aggregation_fingerprint=canonical_fingerprint(
            trace.aggregation_config
        ),
        override_gate_fingerprint=canonical_fingerprint(
            trace.override_gate_config
        ),
        confidence_policy_version=trace.confidence_policy_version,
        evaluation_schedule=trace.evaluation_schedule,
        search_trace_version=trace.trace_version,
        bridge_config_fingerprint=config_fingerprint,
    )


def search_trace_to_shard(
    trace: SearchTrace,
    *,
    group_id: str,
    strategic_state: StrategicState,
    config: TraceDatasetConfig | None = None,
) -> TraceDatasetShard:
    """Create a dataset shard carrying merge-critical trace versions."""

    resolved = config or TraceDatasetConfig()
    dataset = _search_trace_to_dataset(
        trace,
        group_id=group_id,
        strategic_state=strategic_state,
        config=resolved,
    )
    return TraceDatasetShard(
        dataset=dataset,
        compatibility=_trace_compatibility(trace, resolved),
        trace_fingerprints=(trace.fingerprint,),
    )


def merge_trace_shards(
    shards: Iterable[TraceDatasetShard],
) -> TraceDatasetShard:
    """Merge only shards with identical representation/evaluator contracts."""

    ordered = tuple(sorted(shards, key=lambda item: item.fingerprint))
    if not ordered:
        raise TraceDatasetError("cannot merge an empty trace shard set")
    compatibility = ordered[0].compatibility
    if any(
        shard.compatibility.fingerprint != compatibility.fingerprint
        for shard in ordered[1:]
    ):
        raise TraceDatasetError(
            "trace shards use incompatible representation/evaluator versions"
        )
    trace_fingerprints = tuple(
        fingerprint
        for shard in ordered
        for fingerprint in shard.trace_fingerprints
    )
    if len(set(trace_fingerprints)) != len(trace_fingerprints):
        raise TraceDatasetError("trace shards contain duplicate source traces")
    dataset = LearningDataset(
        policy_examples=tuple(
            example
            for shard in ordered
            for example in shard.dataset.policy_examples
        ),
        value_examples=tuple(
            example
            for shard in ordered
            for example in shard.dataset.value_examples
        ),
    )
    return TraceDatasetShard(
        dataset=dataset,
        compatibility=compatibility,
        trace_fingerprints=trace_fingerprints,
    )


__all__ = [
    "TRACE_DATASET_BRIDGE_VERSION",
    "TRACE_DATASET_SHARD_VERSION",
    "TRACE_CONTEXT_DERIVATION_VERSION",
    "TeacherEstimateField",
    "TraceDatasetConfig",
    "TraceDatasetError",
    "TraceDatasetShard",
    "TraceCompatibility",
    "merge_trace_shards",
    "search_trace_to_shard",
    "validate_serving_context",
]
