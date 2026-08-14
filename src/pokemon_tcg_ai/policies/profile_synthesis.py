"""Static per-deck strategy synthesis for data-driven archetype policies.

This module turns one validated 60-card deck into a reviewable strategy
artifact: a meta-benchmarked analysis, a static plan graph with named plan
paths (attack lines, disruption, support engines), and an
:class:`~pokemon_tcg_ai.policies.archetype_notebooks.ArchetypeProfile`
weight payload consumable by ``ReviewedArchetypePolicy``.

Everything here is a policies-layer concern.  Artifacts are keyed by deck
content fingerprint; archetype names are carried as display provenance only,
so the heuristics core stays free of named-deck dispatch.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from ..component_identity import ComponentKind
from ..effects.ir import canonical_json
from ..heuristics.contracts import (
    AttackBlueprint,
    CapabilitySource,
    DeckProfile,
    MechanicRole,
)
from ..heuristics.deck_profile import build_deck_profile
from ..models import (
    CardDefinition,
    EnergyType,
    PrintedDamageKind,
)
from ..search.deck_profiles import (
    DeckVariantProfile,
    catalog_capability_roles,
)
from .archetype_notebooks import ArchetypeProfile


POLICY_SCHEMA_VERSION = "deck-policy.v1"
PLAN_GRAPH_SCHEMA_VERSION = "deck-plan-graph.v1"
ANALYSIS_SCHEMA_VERSION = "deck-analysis.v1"
MANIFEST_SCHEMA_VERSION = "deck-policy-manifest.v1"
SYNTHESIS_VERSION = "deck-policy-synthesis.v1"

_QUANTILES: tuple[tuple[str, float], ...] = (
    ("p25", 0.25),
    ("p50", 0.50),
    ("p75", 0.75),
    ("p90", 0.90),
)

PLAN_PATH_ROLES = (
    "primary-line",
    "secondary-line",
    "fallback",
    "disruption",
    "support-engine",
)

PLAN_NODE_KINDS = (
    "play_basic",
    "evolve",
    "attach_energy",
    "use_ability",
    "use_trainer_engine",
    "attack",
)

_NODE_KIND_ORDER = {kind: index for index, kind in enumerate(PLAN_NODE_KINDS)}

# Attack roles that define a strategy on their own (mirrors the catalog's
# _STRATEGY_DEFINING_ATTACK_ROLES plus scaling).
_STRATEGY_ATTACK_ROLES = frozenset(
    {
        MechanicRole.DIRECT_KNOCKOUT,
        MechanicRole.SPREAD_DAMAGE,
        MechanicRole.DAMAGE_COUNTER_PLACEMENT,
        MechanicRole.ATTACK_SCALING,
    }
)

_PRESSURE_ATTACK_ROLES = frozenset(
    {
        MechanicRole.HAND_DISRUPTION,
        MechanicRole.DECK_DISRUPTION,
        MechanicRole.RESOURCE_DENIAL,
        MechanicRole.ATTACK_LOCK,
        MechanicRole.ABILITY_LOCK,
        MechanicRole.MOVEMENT_LOCK,
        MechanicRole.STATUS,
        MechanicRole.ENERGY_ACCELERATION,
        MechanicRole.GUST,
    }
)

_DISRUPTION_ROLES = frozenset(
    {
        MechanicRole.GUST,
        MechanicRole.HAND_DISRUPTION,
        MechanicRole.DECK_DISRUPTION,
        MechanicRole.RESOURCE_DENIAL,
        MechanicRole.ATTACK_LOCK,
        MechanicRole.ABILITY_LOCK,
        MechanicRole.MOVEMENT_LOCK,
    }
)

_ENGINE_ROLES = frozenset(
    {
        MechanicRole.DRAW,
        MechanicRole.TUTOR,
        MechanicRole.LOOK_OR_REORDER,
        MechanicRole.ENERGY_ACCELERATION,
    }
)

_RECOVERY_ROLES = frozenset(
    {
        MechanicRole.ENERGY_RECOVERY,
        MechanicRole.POKEMON_RECOVERY,
        MechanicRole.GENERAL_RECOVERY,
    }
)

_SITUATIONAL_ROLES = frozenset(
    {
        MechanicRole.HEAL,
        MechanicRole.SWITCH_SELF,
        MechanicRole.RETREAT_SUPPORT,
        MechanicRole.STATUS_RECOVERY,
    }
)

_ENGINE_GROUPS: tuple[tuple[str, frozenset[MechanicRole]], ...] = (
    ("draw", frozenset({MechanicRole.DRAW, MechanicRole.LOOK_OR_REORDER})),
    ("tutor", frozenset({MechanicRole.TUTOR})),
    (
        "energy_acceleration",
        frozenset({MechanicRole.ENERGY_ACCELERATION}),
    ),
    ("gust", frozenset({MechanicRole.GUST})),
    (
        "disruption",
        frozenset(
            {
                MechanicRole.HAND_DISRUPTION,
                MechanicRole.DECK_DISRUPTION,
                MechanicRole.RESOURCE_DENIAL,
                MechanicRole.ATTACK_LOCK,
                MechanicRole.ABILITY_LOCK,
                MechanicRole.MOVEMENT_LOCK,
            }
        ),
    ),
    ("recovery", _RECOVERY_ROLES),
)


def _round4(value: float) -> float:
    return round(float(value), 4)


def _slug(name: str) -> str:
    return "".join(
        char if char.isalnum() else "-" for char in name.lower()
    ).strip("-")


def deck_content_fingerprint(deck: Sequence[int]) -> str:
    """Fingerprint one deck's card multiset.

    Mirrors the deck fingerprint used by ``build_deck_profile`` so policy
    artifacts resolve against runtime deck profiles without rebuilding one.
    """

    card_counts = tuple(sorted(Counter(int(card) for card in deck).items()))
    return hashlib.sha256(
        canonical_json(card_counts).encode("utf-8")
    ).hexdigest()


def _payload_fingerprint(payload: object) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _nearest_rank(sorted_values: Sequence[int], share: float) -> int:
    if not sorted_values:
        return 0
    index = max(0, math.ceil(share * len(sorted_values)) - 1)
    return int(sorted_values[min(index, len(sorted_values) - 1)])


def _estimate_attack_damage(
    base_damage: int,
    printed_amount: int | None,
    printed_kind: PrintedDamageKind,
    roles: frozenset[MechanicRole],
) -> int:
    # Damage conventions mirror search/deck_profiles.py::_single_attack_potential
    # (multiplier x3 capped at 360; counter placement 160; spread 140;
    # direct KO 240) so plan metrics agree with catalog damage bands.
    damage = base_damage
    if printed_amount is not None:
        if printed_kind == PrintedDamageKind.MULTIPLIER:
            damage = max(damage, min(360, printed_amount * 3))
        else:
            damage = max(damage, printed_amount)
    if MechanicRole.DAMAGE_COUNTER_PLACEMENT in roles:
        damage = max(damage, 160)
    elif MechanicRole.SPREAD_DAMAGE in roles:
        damage = max(damage, 140)
    if MechanicRole.DIRECT_KNOCKOUT in roles:
        damage = max(damage, 240)
    return damage


def _card_damage_potential(card: CardDefinition) -> int:
    roles = catalog_capability_roles(card)
    return max(
        (
            _estimate_attack_damage(
                attack.base_damage,
                attack.printed_damage.amount,
                attack.printed_damage.kind,
                roles,
            )
            for attack in card.attacks
        ),
        default=0,
    )


@dataclass(frozen=True, kw_only=True)
class MetaBenchmarks:
    """Corpus-level opponents' shape every deck's plans are scored against."""

    deck_count: int
    primary_hp_quantiles: Mapping[str, int]
    primary_damage_quantiles: Mapping[str, int]
    weakness_frequency: Mapping[str, float]
    prize_worth_mode: int
    prize_worth_distribution: Mapping[int, float]
    setup_floor_distribution: Mapping[int, float]
    fingerprint: str

    def __post_init__(self) -> None:
        for name in (
            "primary_hp_quantiles",
            "primary_damage_quantiles",
            "weakness_frequency",
            "prize_worth_distribution",
            "setup_floor_distribution",
        ):
            object.__setattr__(
                self,
                name,
                MappingProxyType(dict(sorted(getattr(self, name).items()))),
            )


def meta_benchmarks_payload(meta: MetaBenchmarks) -> dict[str, object]:
    return {
        "deck_count": meta.deck_count,
        "primary_hp_quantiles": dict(meta.primary_hp_quantiles),
        "primary_damage_quantiles": dict(meta.primary_damage_quantiles),
        "weakness_frequency": {
            key: _round4(value)
            for key, value in meta.weakness_frequency.items()
        },
        "prize_worth_mode": meta.prize_worth_mode,
        "prize_worth_distribution": {
            str(key): _round4(value)
            for key, value in meta.prize_worth_distribution.items()
        },
        "setup_floor_distribution": {
            str(key): _round4(value)
            for key, value in meta.setup_floor_distribution.items()
        },
        "fingerprint": meta.fingerprint,
    }


def build_meta_benchmarks(
    variants: Mapping[str, DeckVariantProfile],
    definitions: Mapping[int, CardDefinition],
) -> MetaBenchmarks:
    """Summarize the corpus's primary threats for KO and prize-trade math."""

    hp_values: list[int] = []
    damage_values: list[int] = []
    weakness_decks: Counter[str] = Counter()
    prize_counts: Counter[int] = Counter()
    setup_counts: Counter[int] = Counter()
    deck_count = len(variants)

    for _, variant in sorted(variants.items()):
        attacker_ids = tuple(
            variant.primary_attacker_ids
            or variant.strategic_core_attacker_ids
        )
        setup_counts[variant.setup_turn_floor] += 1
        deck_hp = 0
        deck_damage = 0
        deck_prize = 1
        weaknesses: set[str] = set()
        for card_id in attacker_ids:
            card = definitions.get(card_id)
            if card is None:
                continue
            deck_hp = max(deck_hp, card.hp or 0)
            deck_damage = max(deck_damage, _card_damage_potential(card))
            deck_prize = max(deck_prize, card.prize_worth)
            if (
                card.weakness_type is not None
                and card.weakness_type != EnergyType.UNKNOWN
            ):
                weaknesses.add(card.weakness_type.value)
        if attacker_ids:
            hp_values.append(deck_hp)
            damage_values.append(deck_damage)
            prize_counts[deck_prize] += 1
            for weakness in weaknesses:
                weakness_decks[weakness] += 1

    hp_values.sort()
    damage_values.sort()
    denominator = max(1, len(hp_values))
    prize_distribution = {
        prize: count / denominator
        for prize, count in sorted(prize_counts.items())
    }
    prize_mode = max(
        prize_counts,
        key=lambda prize: (prize_counts[prize], prize),
        default=1,
    )
    payload = {
        "deck_count": deck_count,
        "primary_hp_quantiles": {
            key: _nearest_rank(hp_values, share) for key, share in _QUANTILES
        },
        "primary_damage_quantiles": {
            key: _nearest_rank(damage_values, share)
            for key, share in _QUANTILES
        },
        "weakness_frequency": {
            weakness: _round4(count / denominator)
            for weakness, count in sorted(weakness_decks.items())
        },
        "prize_worth_mode": prize_mode,
        "prize_worth_distribution": {
            str(key): _round4(value)
            for key, value in prize_distribution.items()
        },
        "setup_floor_distribution": {
            str(key): _round4(value / max(1, deck_count))
            for key, value in sorted(setup_counts.items())
        },
    }
    return MetaBenchmarks(
        deck_count=deck_count,
        primary_hp_quantiles=payload["primary_hp_quantiles"],
        primary_damage_quantiles=payload["primary_damage_quantiles"],
        weakness_frequency={
            key: count / denominator
            for key, count in sorted(weakness_decks.items())
        },
        prize_worth_mode=prize_mode,
        prize_worth_distribution=prize_distribution,
        setup_floor_distribution={
            key: value / max(1, deck_count)
            for key, value in sorted(setup_counts.items())
        },
        fingerprint=_payload_fingerprint(payload),
    )


@dataclass(frozen=True, kw_only=True)
class DeckPlanNode:
    node_id: str
    kind: str
    turn_estimate: int
    note: str = ""
    card_id: int | None = None
    target_card_id: int | None = None
    attack_id: int | None = None
    attach_index: int | None = None
    energy_type: str | None = None
    component: str | None = None


@dataclass(frozen=True, kw_only=True)
class DeckPlanEdge:
    from_id: str
    to_id: str
    relation: str = "requires"


@dataclass(frozen=True, kw_only=True)
class DeckPlanPath:
    path_id: str
    role: str
    display_name: str
    node_ids: tuple[str, ...]
    metrics: Mapping[str, object] = field(default_factory=dict)
    attacker_card_id: int | None = None
    attack_id: int | None = None

    def __post_init__(self) -> None:
        if self.role not in PLAN_PATH_ROLES:
            raise ValueError(f"unknown plan path role: {self.role}")
        object.__setattr__(
            self,
            "metrics",
            MappingProxyType(dict(sorted(self.metrics.items()))),
        )


@dataclass(frozen=True, kw_only=True)
class DeckPlanGraph:
    nodes: tuple[DeckPlanNode, ...]
    edges: tuple[DeckPlanEdge, ...]
    paths: tuple[DeckPlanPath, ...]
    schema_version: str = PLAN_GRAPH_SCHEMA_VERSION


@dataclass(frozen=True, kw_only=True)
class DeckPolicyArtifact:
    provenance: Mapping[str, object]
    profile: ArchetypeProfile
    plan_graph: DeckPlanGraph
    analysis: Mapping[str, object]
    schema_version: str = POLICY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "provenance",
            MappingProxyType(dict(sorted(self.provenance.items()))),
        )


class DeckPolicySynthesisError(ValueError):
    """Raised when one deck cannot produce a coherent policy artifact."""


@dataclass(frozen=True, kw_only=True)
class _AttackAssessment:
    blueprint: AttackBlueprint
    damage_potential: int
    cost_total: int
    stage: int
    online_turn: int
    weakness_hit_rate: float
    one_shot_rate: float
    two_shot_rate: float
    hits_to_ko: Mapping[str, int]
    prize_trade_score: float
    quality: float


@dataclass(frozen=True, kw_only=True)
class _RankedAttacker:
    card_id: int
    tier: str
    score: float
    best: _AttackAssessment


def _positive_roles_by_card(
    profile: DeckProfile,
) -> dict[int, frozenset[MechanicRole]]:
    roles: dict[int, set[MechanicRole]] = {}
    for source in profile.capability_sources:
        if not source.is_positive_capability:
            continue
        roles.setdefault(source.card_id, set()).add(source.role)
    return {
        card_id: frozenset(values) for card_id, values in roles.items()
    }


def _acceleration_copies(
    profile: DeckProfile,
    definitions: Mapping[int, CardDefinition],
) -> int:
    # The catalog-level role filter is deliberately stricter than raw role
    # evidence: plain Energy supply must not count as an acceleration engine.
    return sum(
        copies
        for card_id, copies in profile.card_counts.items()
        if MechanicRole.ENERGY_ACCELERATION
        in catalog_capability_roles(definitions[card_id])
    )


def _evolution_material_ids(profile: DeckProfile) -> frozenset[int]:
    return frozenset(
        edge.parent_card_id for edge in profile.evolution_graph.edges
    )


def _shortest_evolution_path(
    blueprint: AttackBlueprint,
) -> tuple[int, ...]:
    options = blueprint.evolution_path_options
    if not options:
        return (blueprint.source_card_id,)
    return min(options, key=lambda path: (len(path), path))


def _assess_blueprint(
    blueprint: AttackBlueprint,
    *,
    card: CardDefinition,
    meta: MetaBenchmarks,
    attach_rate: float,
) -> _AttackAssessment:
    roles = blueprint.mechanic_roles
    damage = _estimate_attack_damage(
        blueprint.base_damage,
        blueprint.printed_damage.amount,
        blueprint.printed_damage.kind,
        roles,
    )
    cost_total = len(blueprint.printed_energy_cost)
    stage = card.stage_level or 0
    online_turn = max(
        1 + stage,
        math.ceil(cost_total / attach_rate) if cost_total else 1,
        1,
    )
    attacker_type = card.energy_type
    weakness_hit_rate = (
        meta.weakness_frequency.get(attacker_type.value, 0.0)
        if attacker_type != EnergyType.UNKNOWN
        else 0.0
    )

    hits_to_ko: dict[str, int] = {}
    one_shot_share = 0.0
    two_shot_share = 0.0
    quantile_weight = 1.0 / len(_QUANTILES)
    effective_floor = max(damage, 10)
    for key, _ in _QUANTILES:
        hp_quantile = meta.primary_hp_quantiles.get(key, 0)
        hits = max(1, math.ceil(hp_quantile / effective_floor)) if hp_quantile else 1
        hits_to_ko[key] = hits
        plain_one_shot = 1.0 if damage >= hp_quantile else 0.0
        weak_one_shot = 1.0 if damage * 2 >= hp_quantile else 0.0
        one_shot_share += quantile_weight * (
            weakness_hit_rate * weak_one_shot
            + (1.0 - weakness_hit_rate) * plain_one_shot
        )
        two_shot_share += quantile_weight * (1.0 if hits <= 2 else 0.0)

    meta_damage_p50 = max(meta.primary_damage_quantiles.get("p50", 0), 10)
    our_hp = card.hp or 60
    opponent_hits_to_ko_us = max(1, math.ceil(our_hp / meta_damage_p50))
    prizes_conceded = blueprint.prize_worth_when_exposed
    prize_trade_score = (
        meta.prize_worth_mode / hits_to_ko["p50"]
        - prizes_conceded / opponent_hits_to_ko_us
    )

    if roles & _STRATEGY_ATTACK_ROLES:
        role_bonus = 1.0
    elif roles & _PRESSURE_ATTACK_ROLES:
        role_bonus = 0.5
    else:
        role_bonus = 0.0
    quality = (
        0.45 * min(1.0, damage / 240)
        + 0.35 * one_shot_share
        + 0.20 * role_bonus
        - 0.05 * max(0, cost_total - 2)
        - 0.05 * max(0, stage - 1)
    )
    quality = min(1.0, max(0.0, quality))

    return _AttackAssessment(
        blueprint=blueprint,
        damage_potential=damage,
        cost_total=cost_total,
        stage=stage,
        online_turn=online_turn,
        weakness_hit_rate=_round4(weakness_hit_rate),
        one_shot_rate=_round4(one_shot_share),
        two_shot_rate=_round4(two_shot_share),
        hits_to_ko=MappingProxyType(hits_to_ko),
        prize_trade_score=_round4(prize_trade_score),
        quality=_round4(quality),
    )


def _rank_attackers(
    profile: DeckProfile,
    variant: DeckVariantProfile,
    definitions: Mapping[int, CardDefinition],
    assessments: Mapping[int, tuple[_AttackAssessment, ...]],
) -> tuple[_RankedAttacker, ...]:
    material = _evolution_material_ids(profile)
    candidates = set(variant.primary_attacker_ids)
    candidates.update(variant.backup_attacker_ids)
    candidates.update(variant.strategic_core_attacker_ids)
    for card_id, card_assessments in assessments.items():
        if any(item.damage_potential >= 120 for item in card_assessments):
            candidates.add(card_id)
    candidates -= material
    candidates = {
        card_id
        for card_id in candidates
        if assessments.get(card_id)
        # Tools can grant attacks; the granted attack is ranked separately
        # because a card that cannot sit in play is never an attacker.
        and definitions[card_id].can_be_pokemon_in_play
    }

    if not candidates:
        # Guaranteed non-empty ranking: fall back to the highest-damage
        # blueprint owner even if it doubles as evolution material.
        fallback_pool = sorted(
            (
                (max(items, key=lambda item: item.quality), card_id)
                for card_id, items in assessments.items()
                if items and definitions[card_id].can_be_pokemon_in_play
            ),
            key=lambda pair: (
                -pair[0].damage_potential,
                _slug(definitions[pair[1]].name),
                pair[1],
            ),
        )
        if not fallback_pool:
            raise DeckPolicySynthesisError(
                "deck has no attack blueprint with a usable attack id"
            )
        best, card_id = fallback_pool[0]
        return (
            _RankedAttacker(
                card_id=card_id,
                tier="primary",
                score=best.quality,
                best=best,
            ),
        )

    scored: list[tuple[float, int, _AttackAssessment]] = []
    for card_id in candidates:
        card = definitions[card_id]
        best = max(
            assessments[card_id],
            key=lambda item: (
                item.quality,
                item.damage_potential,
                -(item.blueprint.attack_id or 0),
            ),
        )
        copies = profile.card_counts.get(card_id, 0)
        line_complete = (
            1.0
            if best.stage == 0 or best.blueprint.evolution_path_options
            else 0.0
        )
        score = (
            0.5 * best.quality
            + 0.2 * min(1.0, copies / 3)
            + 0.15 * line_complete
            + 0.15 * (1.0 - min(best.online_turn - 1, 4) / 4)
            - 0.1 * (card.prize_worth - 1) / 2
        )
        scored.append((_round4(score), card_id, best))

    scored.sort(
        key=lambda item: (
            -item[0],
            _slug(definitions[item[1]].name),
            item[1],
        )
    )

    ranked: list[_RankedAttacker] = []
    primary_cutoff = 1
    if len(scored) > 1 and scored[0][0] - scored[1][0] <= 0.05:
        primary_cutoff = 2
    for index, (score, card_id, best) in enumerate(scored):
        if index < primary_cutoff:
            tier = "primary"
        elif index < primary_cutoff + 2:
            tier = "secondary"
        else:
            prize_worth = definitions[card_id].prize_worth
            if best.quality >= 0.25 or (
                prize_worth == 1 and best.quality >= 0.15
            ):
                tier = "fallback"
            else:
                continue
        if tier == "fallback" and sum(
            1 for item in ranked if item.tier == "fallback"
        ) >= 3:
            continue
        ranked.append(
            _RankedAttacker(
                card_id=card_id,
                tier=tier,
                score=score,
                best=best,
            )
        )
    return tuple(ranked)


def _utility_attacker_ids(
    profile: DeckProfile,
    definitions: Mapping[int, CardDefinition],
    assessments: Mapping[int, tuple[_AttackAssessment, ...]],
    ranked_ids: frozenset[int],
    line_ids: frozenset[int],
) -> tuple[int, ...]:
    """Cheap basics that can attack or disrupt without dedicated investment."""

    utility: list[int] = []
    for card_id, card_assessments in sorted(assessments.items()):
        if card_id in ranked_ids or card_id in line_ids:
            continue
        card = definitions[card_id]
        if not card.can_be_pokemon_in_play:
            continue
        if (card.stage_level or 0) != 0:
            continue
        for assessment in card_assessments:
            roles = assessment.blueprint.mechanic_roles
            if assessment.cost_total <= 1 and (
                assessment.damage_potential >= 10
                or roles & (_STRATEGY_ATTACK_ROLES | _PRESSURE_ATTACK_ROLES)
            ):
                utility.append(card_id)
                break
    return tuple(utility)


class _PlanGraphBuilder:
    def __init__(self, definitions: Mapping[int, CardDefinition]) -> None:
        self._definitions = definitions
        self._nodes: dict[tuple[object, ...], dict[str, object]] = {}
        self._edges: set[tuple[tuple[object, ...], tuple[object, ...]]] = set()

    def _name(self, card_id: int | None) -> str:
        if card_id is None:
            return "?"
        card = self._definitions.get(card_id)
        return card.name if card is not None else str(card_id)

    def ensure_node(
        self,
        *,
        kind: str,
        turn_estimate: int,
        card_id: int | None = None,
        target_card_id: int | None = None,
        attack_id: int | None = None,
        attach_index: int | None = None,
        energy_type: str | None = None,
        component: str | None = None,
        note: str = "",
    ) -> tuple[object, ...]:
        key = (kind, card_id, target_card_id, attack_id, attach_index)
        existing = self._nodes.get(key)
        if existing is None:
            self._nodes[key] = {
                "kind": kind,
                "turn_estimate": turn_estimate,
                "card_id": card_id,
                "target_card_id": target_card_id,
                "attack_id": attack_id,
                "attach_index": attach_index,
                "energy_type": energy_type,
                "component": component,
                "note": note,
            }
        else:
            existing["turn_estimate"] = min(
                int(existing["turn_estimate"]), turn_estimate
            )
        return key

    def add_edge(
        self,
        from_key: tuple[object, ...],
        to_key: tuple[object, ...],
    ) -> None:
        if from_key != to_key:
            self._edges.add((from_key, to_key))

    def evolution_chain(
        self,
        path: Sequence[int],
    ) -> list[tuple[object, ...]]:
        keys: list[tuple[object, ...]] = []
        previous: tuple[object, ...] | None = None
        for depth, card_id in enumerate(path):
            if depth == 0:
                key = self.ensure_node(
                    kind="play_basic",
                    turn_estimate=1,
                    card_id=card_id,
                    note=f"Bench {self._name(card_id)}",
                )
            else:
                key = self.ensure_node(
                    kind="evolve",
                    turn_estimate=1 + depth,
                    card_id=card_id,
                    target_card_id=path[depth - 1],
                    note=(
                        f"Evolve {self._name(path[depth - 1])} into "
                        f"{self._name(card_id)}"
                    ),
                )
            if previous is not None:
                self.add_edge(previous, key)
            keys.append(key)
            previous = key
        return keys

    def finalize(self) -> tuple[
        tuple[DeckPlanNode, ...],
        tuple[DeckPlanEdge, ...],
        Mapping[tuple[object, ...], str],
    ]:
        def sort_key(
            item: tuple[tuple[object, ...], dict[str, object]],
        ) -> tuple[int, int, int, int, int]:
            key, node = item
            return (
                int(node["turn_estimate"]),
                _NODE_KIND_ORDER.get(str(node["kind"]), 99),
                int(node["card_id"] or 0),
                int(node["target_card_id"] or 0),
                int(node["attach_index"] or 0),
            )

        ordered = sorted(self._nodes.items(), key=sort_key)
        ids = {
            key: f"n{index + 1:02d}" for index, (key, _) in enumerate(ordered)
        }
        nodes = tuple(
            DeckPlanNode(
                node_id=ids[key],
                kind=str(node["kind"]),
                turn_estimate=int(node["turn_estimate"]),
                note=str(node["note"]),
                card_id=node["card_id"],
                target_card_id=node["target_card_id"],
                attack_id=node["attack_id"],
                attach_index=node["attach_index"],
                energy_type=node["energy_type"],
                component=node["component"],
            )
            for key, node in ordered
        )
        edges = tuple(
            sorted(
                (
                    DeckPlanEdge(from_id=ids[source], to_id=ids[target])
                    for source, target in self._edges
                ),
                key=lambda edge: (edge.from_id, edge.to_id),
            )
        )
        return nodes, edges, ids


def _energy_requirement_types(
    blueprint: AttackBlueprint,
) -> tuple[EnergyType, ...]:
    units: list[EnergyType] = []
    for unit in blueprint.printed_energy_cost:
        if isinstance(unit, EnergyType):
            units.append(unit)
        else:
            units.append(EnergyType.UNKNOWN)
    # Typed requirements first so scarce colors get the earliest attachments.
    units.sort(
        key=lambda unit: (
            unit in {EnergyType.COLORLESS, EnergyType.ANY, EnergyType.UNKNOWN},
            unit.value,
        )
    )
    return tuple(units)


def _energy_card_for(
    requirement: EnergyType,
    profile: DeckProfile,
) -> tuple[int | None, EnergyType]:
    supply = sorted(
        profile.energy_supply,
        key=lambda entry: (-entry.printed_copies, entry.card_id),
    )
    if not supply:
        return None, requirement

    def matches(entry_type: EnergyType) -> bool:
        if requirement in {
            EnergyType.COLORLESS,
            EnergyType.ANY,
            EnergyType.UNKNOWN,
        }:
            return True
        if requirement == EnergyType.PSYCHIC_DARKNESS:
            return entry_type in {
                EnergyType.PSYCHIC,
                EnergyType.DARKNESS,
                EnergyType.PSYCHIC_DARKNESS,
                EnergyType.ANY,
            }
        return entry_type in {requirement, EnergyType.ANY}

    for entry in supply:
        if matches(entry.energy_type):
            return entry.card_id, entry.energy_type
    top = supply[0]
    return top.card_id, top.energy_type


def _build_attack_path(
    builder: _PlanGraphBuilder,
    *,
    ranked: _RankedAttacker,
    profile: DeckProfile,
    definitions: Mapping[int, CardDefinition],
    attach_rate: float,
) -> tuple[list[tuple[object, ...]], tuple[object, ...]]:
    assessment = ranked.best
    blueprint = assessment.blueprint
    chain = _shortest_evolution_path(blueprint)
    keys = builder.evolution_chain(chain)
    attack_target = chain[-1]

    attach_keys: list[tuple[object, ...]] = []
    for index, requirement in enumerate(
        _energy_requirement_types(blueprint),
        start=1,
    ):
        energy_card_id, resolved = _energy_card_for(requirement, profile)
        turn = max(1, math.ceil(index / attach_rate))
        attach_keys.append(
            builder.ensure_node(
                kind="attach_energy",
                turn_estimate=turn,
                card_id=energy_card_id,
                target_card_id=attack_target,
                attach_index=index,
                energy_type=resolved.value,
                note=(
                    f"Attach {builder._name(energy_card_id)} to "
                    f"{builder._name(attack_target)}"
                ),
            )
        )

    attack_key = builder.ensure_node(
        kind="attack",
        turn_estimate=assessment.online_turn,
        card_id=blueprint.source_card_id,
        attack_id=blueprint.attack_id,
        component=blueprint.source_component.stable_id,
        note=(
            f"Attack with {builder._name(blueprint.source_card_id)} - "
            f"{blueprint.attack_name}"
        ),
    )
    builder.add_edge(keys[-1], attack_key)
    for attach_key in attach_keys:
        builder.add_edge(attach_key, attack_key)
    return [*keys, *attach_keys, attack_key], attack_key


def _tier_role(tier: str) -> str:
    return {
        "primary": "primary-line",
        "secondary": "secondary-line",
        "fallback": "fallback",
    }[tier]


def _path_metrics(assessment: _AttackAssessment) -> dict[str, object]:
    return {
        "online_turn_estimate": assessment.online_turn,
        "energy_cost_total": assessment.cost_total,
        "expected_damage": assessment.damage_potential,
        "damage_with_weakness": assessment.damage_potential * 2,
        "meta_weakness_hit_rate": assessment.weakness_hit_rate,
        "hits_to_ko_meta": dict(assessment.hits_to_ko),
        "one_shot_rate": assessment.one_shot_rate,
        "two_shot_rate": assessment.two_shot_rate,
        "prizes_conceded_on_ko": assessment.blueprint.prize_worth_when_exposed,
        "prize_trade_score": assessment.prize_trade_score,
        "quality": assessment.quality,
    }


def _build_plan_graph(
    *,
    profile: DeckProfile,
    definitions: Mapping[int, CardDefinition],
    ranked_attackers: tuple[_RankedAttacker, ...],
    attach_rate: float,
    roles_by_card: Mapping[int, frozenset[MechanicRole]],
) -> DeckPlanGraph:
    builder = _PlanGraphBuilder(definitions)
    raw_paths: list[dict[str, object]] = []

    for ranked in ranked_attackers:
        keys, _ = _build_attack_path(
            builder,
            ranked=ranked,
            profile=profile,
            definitions=definitions,
            attach_rate=attach_rate,
        )
        card = definitions[ranked.card_id]
        raw_paths.append(
            {
                "path_id": (
                    f"{ranked.tier}:{ranked.card_id}:"
                    f"{ranked.best.blueprint.attack_id}"
                ),
                "role": _tier_role(ranked.tier),
                "display_name": (
                    f"{card.name} - {ranked.best.blueprint.attack_name}"
                ),
                "attacker_card_id": ranked.card_id,
                "attack_id": ranked.best.blueprint.attack_id,
                "keys": keys,
                "metrics": _path_metrics(ranked.best),
            }
        )

    def source_order(source: CapabilitySource) -> tuple[int, int, str]:
        return (
            -source.printed_copies,
            source.card_id,
            source.source_component.stable_id,
        )

    disruption_sources = sorted(
        (
            source
            for source in profile.capability_sources
            if source.is_positive_capability
            and source.role in _DISRUPTION_ROLES
            and source.source_component.kind != ComponentKind.ATTACK
        ),
        key=source_order,
    )
    seen_cards: set[int] = set()
    disruption_keys: list[tuple[object, ...]] = []
    disruption_copies = 0
    for source in disruption_sources:
        if source.card_id in seen_cards:
            continue
        if len(seen_cards) >= 4:
            break
        seen_cards.add(source.card_id)
        card = definitions[source.card_id]
        if source.source_component.kind == ComponentKind.ABILITY:
            chain_paths = profile.evolution_graph.paths_to(source.card_id)
            chain = (
                min(chain_paths, key=lambda path: (len(path), path))
                if chain_paths
                else (source.card_id,)
            )
            chain_keys = builder.evolution_chain(chain)
            key = builder.ensure_node(
                kind="use_ability",
                turn_estimate=len(chain),
                card_id=source.card_id,
                component=source.source_component.stable_id,
                note=f"Use {card.name} ability ({source.role.value})",
            )
            builder.add_edge(chain_keys[-1], key)
            disruption_keys.extend(chain_keys)
        else:
            key = builder.ensure_node(
                kind="use_trainer_engine",
                turn_estimate=2,
                card_id=source.card_id,
                component=source.source_component.stable_id,
                note=f"Play {card.name} ({source.role.value})",
            )
        disruption_keys.append(key)
        disruption_copies += source.printed_copies
    if disruption_keys:
        raw_paths.append(
            {
                "path_id": "disruption",
                "role": "disruption",
                "display_name": "Disruption package",
                "attacker_card_id": None,
                "attack_id": None,
                "keys": disruption_keys,
                "metrics": {
                    "source_count": len(seen_cards),
                    "total_copies": disruption_copies,
                },
            }
        )

    engine_sources = sorted(
        (
            source
            for source in profile.capability_sources
            if source.is_positive_capability
            and source.role in _ENGINE_ROLES
            and source.source_component.kind == ComponentKind.ABILITY
            and definitions[source.card_id].is_pokemon
        ),
        key=source_order,
    )
    engine_keys: list[tuple[object, ...]] = []
    engine_cards: set[int] = set()
    for source in engine_sources:
        if source.card_id in engine_cards:
            continue
        if len(engine_cards) >= 3:
            break
        engine_cards.add(source.card_id)
        card = definitions[source.card_id]
        chain_paths = profile.evolution_graph.paths_to(source.card_id)
        chain = (
            min(chain_paths, key=lambda path: (len(path), path))
            if chain_paths
            else (source.card_id,)
        )
        chain_keys = builder.evolution_chain(chain)
        key = builder.ensure_node(
            kind="use_ability",
            turn_estimate=len(chain),
            card_id=source.card_id,
            component=source.source_component.stable_id,
            note=f"Use {card.name} ability ({source.role.value})",
        )
        builder.add_edge(chain_keys[-1], key)
        engine_keys.extend(chain_keys)
        engine_keys.append(key)
    if engine_keys:
        raw_paths.append(
            {
                "path_id": "support-engine",
                "role": "support-engine",
                "display_name": "Board support engine",
                "attacker_card_id": None,
                "attack_id": None,
                "keys": engine_keys,
                "metrics": {"source_count": len(engine_cards)},
            }
        )

    nodes, edges, ids = builder.finalize()
    paths = tuple(
        DeckPlanPath(
            path_id=str(raw["path_id"]),
            role=str(raw["role"]),
            display_name=str(raw["display_name"]),
            attacker_card_id=raw["attacker_card_id"],
            attack_id=raw["attack_id"],
            node_ids=tuple(
                dict.fromkeys(ids[key] for key in raw["keys"])
            ),
            metrics=dict(raw["metrics"]),
        )
        for raw in raw_paths
    )
    return DeckPlanGraph(nodes=nodes, edges=edges, paths=paths)


_TRAINER_CLASS_PLAY_PRIORITY = {
    "draw_supporter": 940,
    "evolution_support": 910,
    "tutor": 900,
    "attack_grant": 890,
    "energy_acceleration": 880,
    "draw_item": 860,
    "gust": 840,
    "disruption": 800,
    "recovery": 760,
    "stadium": 700,
    "situational": 640,
    "other": 640,
}

_TRAINER_CLASS_CARD_PRIORITY = {
    "draw_supporter": 820,
    "evolution_support": 810,
    "tutor": 800,
    "draw_item": 800,
    "attack_grant": 790,
    "energy_acceleration": 780,
    "gust": 760,
    "disruption": 720,
    "recovery": 690,
    "stadium": 660,
    "situational": 640,
    "other": 650,
}


def _trainer_class(
    card: CardDefinition,
    roles: frozenset[MechanicRole],
) -> str:
    if card.attacks:
        # A Tool that grants an attack is a plan piece, not generic support.
        return "attack_grant"
    if card.is_supporter and MechanicRole.DRAW in roles:
        return "draw_supporter"
    if roles & {
        MechanicRole.EVOLUTION_SUPPORT,
        MechanicRole.BENCH_DEVELOPMENT,
    }:
        return "evolution_support"
    if MechanicRole.TUTOR in roles:
        return "tutor"
    if MechanicRole.ENERGY_ACCELERATION in roles:
        return "energy_acceleration"
    if MechanicRole.DRAW in roles:
        return "draw_item"
    if MechanicRole.GUST in roles:
        return "gust"
    if roles & _DISRUPTION_ROLES:
        return "disruption"
    if roles & _RECOVERY_ROLES:
        return "recovery"
    if card.is_stadium:
        return "stadium"
    if roles & _SITUATIONAL_ROLES:
        return "situational"
    return "other"


def _derive_profile(
    *,
    profile: DeckProfile,
    variant: DeckVariantProfile,
    definitions: Mapping[int, CardDefinition],
    ranked_attackers: tuple[_RankedAttacker, ...],
    utility_ids: tuple[int, ...],
    assessments: Mapping[int, tuple[_AttackAssessment, ...]],
    roles_by_card: Mapping[int, frozenset[MechanicRole]],
) -> ArchetypeProfile:
    counts = profile.card_counts
    ranked_by_id = {item.card_id: item for item in ranked_attackers}
    primary_ids = [
        item.card_id for item in ranked_attackers if item.tier == "primary"
    ]
    secondary_ids = [
        item.card_id for item in ranked_attackers if item.tier == "secondary"
    ]

    # Evolution-line membership, per final attacker tier.  Ranked attackers
    # iterate primary -> secondary -> fallback, so the first claim on a
    # shared line member is also its highest tier.
    line_members: dict[int, tuple[str, int, int]] = {}
    for ranked in ranked_attackers:
        chain = _shortest_evolution_path(ranked.best.blueprint)
        final_stage = len(chain) - 1
        for depth, card_id in enumerate(chain[:-1]):
            line_members.setdefault(
                card_id,
                (ranked.tier, final_stage - depth, depth),
            )

    engine_pokemon: set[int] = set()
    for card_id, roles in roles_by_card.items():
        card = definitions[card_id]
        if card.is_pokemon and roles & _ENGINE_ROLES and card.has_ability:
            engine_pokemon.add(card_id)

    preferred_active: dict[int, int] = {}
    preferred_bench: dict[int, int] = {}
    card_priority: dict[int, int] = {}
    play_priority: dict[int, int] = {}
    attach_priority: dict[int, int] = {}
    attack_priority: dict[int, int] = {}
    keep_priority: dict[int, int] = {}

    for ranked in ranked_attackers:
        card_id = ranked.card_id
        quality = ranked.best.quality
        preferred_active[card_id] = 600 + round(450 * quality)
        preferred_bench[card_id] = 750
        card_priority[card_id] = 800 + round(300 * quality)
        if ranked.tier == "primary":
            attach_priority[card_id] = min(
                1200, 900 + 50 * ranked.best.cost_total
            )
        elif ranked.tier == "secondary":
            attach_priority[card_id] = 650
        else:
            attach_priority[card_id] = 500

    for card_id, (tier, stage_gap, depth) in sorted(line_members.items()):
        card = definitions[card_id]
        is_basic = (card.stage_level or 0) == 0
        if is_basic:
            preferred_bench[card_id] = 950 if tier == "primary" else 850
            preferred_active.setdefault(
                card_id, 450 + 50 * max(0, 3 - stage_gap)
            )
        else:
            preferred_bench[card_id] = 800 if tier == "primary" else 750
        card_priority.setdefault(card_id, 850 - 50 * stage_gap)
        if tier == "primary":
            attach_priority.setdefault(card_id, 550 - 50 * (stage_gap - 1))
        else:
            attach_priority.setdefault(card_id, 400 - 50 * (stage_gap - 1))

    for card_id in sorted(engine_pokemon):
        roles = roles_by_card.get(card_id, frozenset())
        is_draw = bool(
            roles & {MechanicRole.DRAW, MechanicRole.TUTOR}
        )
        preferred_bench.setdefault(card_id, 600 if is_draw else 500)
        card_priority.setdefault(card_id, 700)

    for card_id in utility_ids:
        card = definitions[card_id]
        best = max(
            assessments[card_id],
            key=lambda item: (item.quality, item.damage_potential),
        )
        roles = best.blueprint.mechanic_roles
        if roles & (_DISRUPTION_ROLES | {MechanicRole.STATUS}):
            preferred_active.setdefault(
                card_id, 700 + 50 * counts.get(card_id, 0)
            )
        preferred_bench.setdefault(card_id, 450)
        card_priority.setdefault(card_id, 600)
        attach_priority.setdefault(card_id, 100)

    for card_id in sorted(counts):
        card = definitions[card_id]
        if not card.can_be_pokemon_in_play:
            continue
        if card_id in preferred_active or card_id in line_members:
            continue
        if card_id in ranked_by_id or card_id in engine_pokemon:
            continue
        if card_id in utility_ids:
            continue
        preferred_active.setdefault(
            card_id, 150 if card.prize_worth > 1 else 300
        )
        preferred_bench.setdefault(card_id, 300)
        card_priority.setdefault(card_id, 400)

    total_energy = sum(
        entry.printed_copies for entry in profile.energy_supply
    )
    energy_priority = 700 if total_energy <= 10 else 680
    for entry in profile.energy_supply:
        card_priority.setdefault(entry.card_id, energy_priority)

    for card_id in sorted(counts):
        card = definitions[card_id]
        if not card.is_trainer:
            continue
        roles = roles_by_card.get(card_id, frozenset())
        trainer_class = _trainer_class(card, roles)
        play_value = _TRAINER_CLASS_PLAY_PRIORITY[trainer_class]
        if counts.get(card_id, 0) == 1:
            play_value -= 40
        play_priority[card_id] = play_value
        card_priority.setdefault(
            card_id, _TRAINER_CLASS_CARD_PRIORITY[trainer_class]
        )

    for ranked in ranked_attackers:
        chosen = ranked.best.blueprint
        quality = ranked.best.quality
        if ranked.tier == "primary":
            chosen_value = 350 + round(850 * quality)
        elif ranked.tier == "secondary":
            chosen_value = 350 + round(650 * quality)
        else:
            chosen_value = 350 + round(500 * quality)
        if chosen.attack_id is not None:
            attack_priority[chosen.attack_id] = max(
                attack_priority.get(chosen.attack_id, 0), chosen_value
            )
        for assessment in assessments.get(ranked.card_id, ()):
            attack_id = assessment.blueprint.attack_id
            if attack_id is None or attack_id == chosen.attack_id:
                continue
            attack_priority.setdefault(
                attack_id, max(350, chosen_value - 250)
            )
    for card_id, (tier, _, _) in sorted(line_members.items()):
        for assessment in assessments.get(card_id, ()):
            attack_id = assessment.blueprint.attack_id
            if attack_id is not None:
                attack_priority.setdefault(attack_id, 450)
    for card_id in utility_ids:
        for assessment in assessments.get(card_id, ()):
            attack_id = assessment.blueprint.attack_id
            if attack_id is not None:
                attack_priority.setdefault(attack_id, 500)
    for card_id, card_assessments in sorted(assessments.items()):
        if definitions[card_id].can_be_pokemon_in_play:
            continue
        # Granted attacks (Tool-provided) stay ranked even though the
        # granting card itself can never be an attacker on the board.
        for assessment in card_assessments:
            attack_id = assessment.blueprint.attack_id
            if attack_id is not None:
                attack_priority.setdefault(attack_id, 600)

    keep_ids = set(ranked_by_id) | set(line_members)
    for card_id in sorted(keep_ids):
        base = card_priority.get(card_id, 500)
        keep_priority[card_id] = base + (
            100 if counts.get(card_id, 0) <= 2 else 0
        )
    draw_trainers = sorted(
        (
            card_id
            for card_id in counts
            if definitions[card_id].is_trainer
            and _trainer_class(
                definitions[card_id],
                roles_by_card.get(card_id, frozenset()),
            )
            == "draw_supporter"
        ),
        key=lambda card_id: (-counts.get(card_id, 0), card_id),
    )
    if draw_trainers:
        top_draw = draw_trainers[0]
        keep_priority[top_draw] = card_priority.get(top_draw, 650) + 50

    attacker_ids = (
        set(ranked_by_id) | set(line_members) | set(utility_ids)
    )
    setup_line_ids = {
        card_id
        for card_id, (tier, _, _) in line_members.items()
        if tier in {"primary", "secondary"}
    }
    setup_line_ids.update(primary_ids)
    setup_line_ids.update(secondary_ids)
    setup_ids = setup_line_ids | engine_pokemon

    has_deck_disruption = any(
        MechanicRole.DECK_DISRUPTION in roles
        for roles in roles_by_card.values()
    )
    is_control = variant.family_id == "family:control"

    return ArchetypeProfile(
        preferred_active=preferred_active,
        preferred_bench=preferred_bench,
        card_priority=card_priority,
        play_priority=play_priority,
        attach_priority=attach_priority,
        attack_priority=attack_priority,
        keep_priority=keep_priority,
        attacker_ids=frozenset(attacker_ids),
        setup_ids=frozenset(setup_ids),
        energy_card_ids=frozenset(
            entry.card_id for entry in profile.energy_supply
        ),
        go_first=not is_control,
        low_deck_threshold=10 if is_control and has_deck_disruption else 7,
    )


def _win_conditions(
    *,
    variant: DeckVariantProfile,
    ranked_attackers: tuple[_RankedAttacker, ...],
    roles_by_card: Mapping[int, frozenset[MechanicRole]],
) -> list[dict[str, object]]:
    conditions: list[dict[str, object]] = []
    primary_ids = sorted(
        item.card_id for item in ranked_attackers if item.tier == "primary"
    )
    chosen_roles: set[MechanicRole] = set()
    for item in ranked_attackers:
        chosen_roles.update(item.best.blueprint.mechanic_roles)

    control_ids = sorted(
        card_id
        for card_id, roles in roles_by_card.items()
        if roles & _DISRUPTION_ROLES
    )
    alternate_ids = sorted(
        card_id
        for card_id, roles in roles_by_card.items()
        if MechanicRole.ALTERNATE_WIN in roles
    )
    deck_out_ids = sorted(
        card_id
        for card_id, roles in roles_by_card.items()
        if MechanicRole.DECK_DISRUPTION in roles
    )

    is_control = variant.family_id == "family:control"
    conditions.append(
        {
            "kind": "prize-race",
            "description": (
                "Take six prizes by repeatedly attacking with the ranked "
                "attackers before the opponent completes their own trade."
            ),
            "evidence_card_ids": primary_ids,
        }
    )
    if variant.family_id == "family:spread-pressure" or chosen_roles & {
        MechanicRole.SPREAD_DAMAGE,
        MechanicRole.DAMAGE_COUNTER_PLACEMENT,
    }:
        conditions.append(
            {
                "kind": "spread-accumulation",
                "description": (
                    "Bank damage across the opponent's board so later turns "
                    "convert multiple knockouts at once."
                ),
                "evidence_card_ids": primary_ids,
            }
        )
    if is_control or len(control_ids) >= 3:
        conditions.append(
            {
                "kind": "control-lock",
                "description": (
                    "Deny the opponent's plan with the disruption package "
                    "until their resources run out."
                ),
                "evidence_card_ids": control_ids[:8],
            }
        )
    if is_control and deck_out_ids:
        conditions.append(
            {
                "kind": "deck-out",
                "description": (
                    "Win by exhausting the opponent's deck while stalling."
                ),
                "evidence_card_ids": deck_out_ids[:8],
            }
        )
    if alternate_ids:
        conditions.append(
            {
                "kind": "alternate-win",
                "description": (
                    "An alternate win condition is printed in this deck; "
                    "its requirements override normal prize math when close."
                ),
                "evidence_card_ids": alternate_ids[:8],
            }
        )
    return conditions


def _engine_tables(
    profile: DeckProfile,
    definitions: Mapping[int, CardDefinition],
) -> dict[str, list[dict[str, object]]]:
    tables: dict[str, list[dict[str, object]]] = {}
    for label, roles in _ENGINE_GROUPS:
        grouped: dict[int, dict[str, object]] = {}
        for source in profile.capability_sources:
            if not source.is_positive_capability or source.role not in roles:
                continue
            entry = grouped.setdefault(
                source.card_id,
                {
                    "card_id": source.card_id,
                    "card_name": definitions[source.card_id].name,
                    "copies": source.printed_copies,
                    "component_kinds": set(),
                    "confidence": 0.0,
                },
            )
            entry["component_kinds"].add(source.source_component.kind.value)
            entry["confidence"] = max(
                float(entry["confidence"]), source.confidence
            )
        tables[label] = [
            {
                "card_id": entry["card_id"],
                "card_name": entry["card_name"],
                "copies": entry["copies"],
                "component_kinds": sorted(entry["component_kinds"]),
                "confidence": _round4(float(entry["confidence"])),
            }
            for _, entry in sorted(grouped.items())
        ]
    return tables


def _build_analysis(
    *,
    profile: DeckProfile,
    variant: DeckVariantProfile,
    definitions: Mapping[int, CardDefinition],
    meta: MetaBenchmarks,
    ranked_attackers: tuple[_RankedAttacker, ...],
    plan_graph: DeckPlanGraph,
    attach_rate: float,
    roles_by_card: Mapping[int, frozenset[MechanicRole]],
    skipped_attacks: tuple[str, ...],
) -> dict[str, object]:
    counts = profile.card_counts
    primary = ranked_attackers[0]
    primary_card = definitions[primary.card_id]

    meta_damage_quantiles = dict(meta.primary_damage_quantiles)
    our_hp = primary_card.hp or 60
    meta_one_shots_us = _round4(
        sum(
            1.0
            for key, _ in _QUANTILES
            if meta_damage_quantiles.get(key, 0) >= our_hp
        )
        / len(_QUANTILES)
    )

    pokemon_copies = 0
    weighted_prizes = 0
    basics_copies = 0
    for card_id, copies in counts.items():
        card = definitions[card_id]
        if card.is_pokemon:
            pokemon_copies += copies
            weighted_prizes += copies * card.prize_worth
            if card.is_basic_pokemon:
                basics_copies += copies
    avg_prizes_conceded = _round4(
        weighted_prizes / pokemon_copies if pokemon_copies else 0.0
    )

    liabilities = [
        {
            "card_id": liability.card_id,
            "card_name": definitions[liability.card_id].name,
            "copies": liability.printed_copies,
            "prizes_each": liability.prizes_each,
        }
        for liability in sorted(
            profile.prize_liabilities,
            key=lambda item: (-item.prizes_each, item.card_id),
        )
    ]

    energy_by_type: Counter[str] = Counter()
    total_energy = 0
    for entry in profile.energy_supply:
        energy_by_type[entry.energy_type.value] += entry.printed_copies
        total_energy += entry.printed_copies

    primary_path = plan_graph.paths[0]
    schedule = [
        {
            "turn": node.turn_estimate,
            "target_card_id": node.target_card_id,
            "energy_type": node.energy_type,
        }
        for node in plan_graph.nodes
        if node.kind == "attach_energy" and node.node_id in primary_path.node_ids
    ]

    mulligan_rate = _round4(
        math.comb(60 - basics_copies, 7) / math.comb(60, 7)
        if basics_copies < 60
        else 0.0
    )

    max_cost = max(
        (item.best.cost_total for item in ranked_attackers),
        default=0,
    )
    draw_supporter_copies = sum(
        copies
        for card_id, copies in counts.items()
        if definitions[card_id].is_trainer
        and _trainer_class(
            definitions[card_id],
            roles_by_card.get(card_id, frozenset()),
        )
        == "draw_supporter"
    )

    risks: list[str] = []
    top_liability_prizes = sum(
        item["copies"] * item["prizes_each"] for item in liabilities[:3]
    )
    if top_liability_prizes >= 6:
        risks.append(
            f"Top prize liabilities expose {top_liability_prizes} prizes "
            "across at most three card names; guard the bench."
        )
    if draw_supporter_copies < 6:
        risks.append(
            f"Only {draw_supporter_copies} draw-supporter copies; dead "
            "hands recover slowly."
        )
    if total_energy < max_cost * 2 + 4:
        risks.append(
            f"Energy supply is tight ({total_energy} cards against a "
            f"{max_cost}-cost ranked attack); every attachment matters."
        )
    if any(
        item.best.blueprint.has_unknown_semantics for item in ranked_attackers
    ):
        risks.append(
            "A chosen attack carries unknown effect semantics; its printed "
            "damage understates or misstates its real value."
        )
    if skipped_attacks:
        risks.append(
            "Attacks without engine attack ids were skipped: "
            + ", ".join(skipped_attacks)
            + "."
        )
    if mulligan_rate > 0.10:
        risks.append(
            f"Mulligan rate {mulligan_rate:.1%} with only "
            f"{basics_copies} Basic Pokemon."
        )

    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "win_conditions": _win_conditions(
            variant=variant,
            ranked_attackers=ranked_attackers,
            roles_by_card=roles_by_card,
        ),
        "meta_benchmarks": {
            "meta_deck_count": meta.deck_count,
            "meta_fingerprint": meta.fingerprint,
            "meta_primary_hp_quantiles": dict(meta.primary_hp_quantiles),
            "meta_primary_damage_quantiles": meta_damage_quantiles,
            "one_shot_rate_primary": primary.best.one_shot_rate,
            "two_shot_rate_primary": primary.best.two_shot_rate,
            "meta_one_shots_us_rate": meta_one_shots_us,
        },
        "prize_trade": {
            "prize_liabilities": liabilities,
            "avg_prizes_conceded_per_ko": avg_prizes_conceded,
            "prizes_taken_per_ko_typical": meta.prize_worth_mode,
            "summary": (
                f"Primary attacker trades {meta.prize_worth_mode} prizes "
                f"per {primary.best.hits_to_ko['p50']}-hit knockout while "
                f"giving up {primary.best.blueprint.prize_worth_when_exposed} "
                "when knocked out."
            ),
        },
        "engines": _engine_tables(profile, definitions),
        "energy": {
            "total_energy_cards": total_energy,
            "by_type": dict(sorted(energy_by_type.items())),
            "attach_rate_estimate": _round4(attach_rate),
            "schedule": schedule,
        },
        "setup": {
            "basics_count": basics_copies,
            "mulligan_rate": mulligan_rate,
            "setup_turn_floor": variant.setup_turn_floor,
            "primary_online_turn_estimate": primary.best.online_turn,
        },
        "attackers": [
            {
                "card_id": item.card_id,
                "card_name": definitions[item.card_id].name,
                "tier": item.tier,
                "score": item.score,
                "attack_id": item.best.blueprint.attack_id,
                "attack_name": item.best.blueprint.attack_name,
                "quality": item.best.quality,
            }
            for item in ranked_attackers
        ],
        "risks": risks,
    }


def synthesize_deck_policy(
    deck: Sequence[int],
    definitions: Mapping[int, CardDefinition],
    *,
    deck_file: str,
    display_name: str,
    archetype_slug: str,
    meta: MetaBenchmarks,
    variant: DeckVariantProfile,
) -> DeckPolicyArtifact:
    """Synthesize one deck's policy artifact against the corpus benchmarks."""

    profile = build_deck_profile(deck, definitions)
    if variant.deck_fingerprint != profile.deck_fingerprint:
        raise DeckPolicySynthesisError(
            "variant profile fingerprint does not match the deck: "
            f"{variant.deck_fingerprint} != {profile.deck_fingerprint}"
        )

    accel_copies = _acceleration_copies(profile, definitions)
    attach_rate = 1.0 + min(1.0, accel_copies / 4)
    roles_by_card = _positive_roles_by_card(profile)

    assessments: dict[int, list[_AttackAssessment]] = {}
    skipped_attacks: list[str] = []
    for blueprint in profile.attack_blueprints:
        card = definitions[blueprint.source_card_id]
        if blueprint.attack_id is None:
            skipped_attacks.append(
                f"{card.name} - {blueprint.attack_name}"
            )
            continue
        assessments.setdefault(blueprint.source_card_id, []).append(
            _assess_blueprint(
                blueprint,
                card=card,
                meta=meta,
                attach_rate=attach_rate,
            )
        )
    frozen_assessments = {
        card_id: tuple(items) for card_id, items in assessments.items()
    }

    ranked_attackers = _rank_attackers(
        profile, variant, definitions, frozen_assessments
    )
    ranked_ids = frozenset(item.card_id for item in ranked_attackers)
    line_ids = frozenset(
        card_id
        for item in ranked_attackers
        for card_id in _shortest_evolution_path(item.best.blueprint)[:-1]
    )
    utility_ids = _utility_attacker_ids(
        profile, definitions, frozen_assessments, ranked_ids, line_ids
    )

    plan_graph = _build_plan_graph(
        profile=profile,
        definitions=definitions,
        ranked_attackers=ranked_attackers,
        attach_rate=attach_rate,
        roles_by_card=roles_by_card,
    )
    archetype_profile = _derive_profile(
        profile=profile,
        variant=variant,
        definitions=definitions,
        ranked_attackers=ranked_attackers,
        utility_ids=utility_ids,
        assessments=frozen_assessments,
        roles_by_card=roles_by_card,
    )
    analysis = _build_analysis(
        profile=profile,
        variant=variant,
        definitions=definitions,
        meta=meta,
        ranked_attackers=ranked_attackers,
        plan_graph=plan_graph,
        attach_rate=attach_rate,
        roles_by_card=roles_by_card,
        skipped_attacks=tuple(sorted(skipped_attacks)),
    )
    provenance = {
        "deck_file": deck_file,
        "deck_fingerprint": profile.deck_fingerprint,
        "definition_fingerprint": profile.definition_fingerprint,
        "ontology_version": profile.ontology_version,
        "generator_version": SYNTHESIS_VERSION,
        "meta_snapshot_fingerprint": meta.fingerprint,
        "archetype_display_name": display_name,
        "archetype_slug": archetype_slug,
        "variant_archetype_id": variant.archetype_id,
        "family_id": variant.family_id,
    }
    return DeckPolicyArtifact(
        provenance=provenance,
        profile=archetype_profile,
        plan_graph=plan_graph,
        analysis=analysis,
    )


def _weight_payload(weights: Mapping[int, float]) -> dict[str, int]:
    return {
        str(card_id): int(round(value))
        for card_id, value in sorted(weights.items())
    }


def profile_to_payload(profile: ArchetypeProfile) -> dict[str, object]:
    return {
        "preferred_active": _weight_payload(profile.preferred_active),
        "preferred_bench": _weight_payload(profile.preferred_bench),
        "card_priority": _weight_payload(profile.card_priority),
        "play_priority": _weight_payload(profile.play_priority),
        "attach_priority": _weight_payload(profile.attach_priority),
        "attack_priority": _weight_payload(profile.attack_priority),
        "keep_priority": _weight_payload(profile.keep_priority),
        "attacker_ids": sorted(profile.attacker_ids),
        "setup_ids": sorted(profile.setup_ids),
        "energy_card_ids": sorted(profile.energy_card_ids),
        "go_first": profile.go_first,
        "low_deck_threshold": profile.low_deck_threshold,
    }


def profile_from_payload(payload: Mapping[str, object]) -> ArchetypeProfile:
    def weights(name: str) -> dict[int, float]:
        raw = payload.get(name, {})
        if not isinstance(raw, Mapping):
            raise ValueError(f"profile field {name} must be a mapping")
        return {int(key): float(value) for key, value in raw.items()}

    def id_set(name: str) -> frozenset[int]:
        raw = payload.get(name, ())
        if isinstance(raw, (str, bytes)) or not isinstance(
            raw, (list, tuple, frozenset, set)
        ):
            raise ValueError(f"profile field {name} must be a list of ids")
        return frozenset(int(value) for value in raw)

    return ArchetypeProfile(
        preferred_active=weights("preferred_active"),
        preferred_bench=weights("preferred_bench"),
        card_priority=weights("card_priority"),
        play_priority=weights("play_priority"),
        attach_priority=weights("attach_priority"),
        attack_priority=weights("attack_priority"),
        keep_priority=weights("keep_priority"),
        attacker_ids=id_set("attacker_ids"),
        setup_ids=id_set("setup_ids"),
        energy_card_ids=id_set("energy_card_ids"),
        go_first=bool(payload.get("go_first", True)),
        low_deck_threshold=int(payload.get("low_deck_threshold", 7)),
    )


def _node_payload(node: DeckPlanNode) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": node.node_id,
        "kind": node.kind,
        "turn_estimate": node.turn_estimate,
        "note": node.note,
    }
    for name in (
        "card_id",
        "target_card_id",
        "attack_id",
        "attach_index",
        "energy_type",
        "component",
    ):
        value = getattr(node, name)
        if value is not None:
            payload[name] = value
    return payload


def artifact_to_payload(artifact: DeckPolicyArtifact) -> dict[str, object]:
    return {
        "schema_version": artifact.schema_version,
        "provenance": dict(artifact.provenance),
        "profile": profile_to_payload(artifact.profile),
        "plan_graph": {
            "schema_version": artifact.plan_graph.schema_version,
            "nodes": [
                _node_payload(node) for node in artifact.plan_graph.nodes
            ],
            "edges": [
                {
                    "from": edge.from_id,
                    "to": edge.to_id,
                    "relation": edge.relation,
                }
                for edge in artifact.plan_graph.edges
            ],
            "paths": [
                {
                    "path_id": path.path_id,
                    "role": path.role,
                    "display_name": path.display_name,
                    "attacker_card_id": path.attacker_card_id,
                    "attack_id": path.attack_id,
                    "node_ids": list(path.node_ids),
                    "metrics": dict(path.metrics),
                }
                for path in artifact.plan_graph.paths
            ],
        },
        "analysis": dict(artifact.analysis),
    }


def parse_policy_payload(payload: Mapping[str, object]) -> DeckPolicyArtifact:
    if payload.get("schema_version") != POLICY_SCHEMA_VERSION:
        raise ValueError(
            "unsupported policy schema version: "
            f"{payload.get('schema_version')!r}"
        )
    graph_payload = payload.get("plan_graph")
    if not isinstance(graph_payload, Mapping):
        raise ValueError("policy payload is missing its plan_graph")
    if graph_payload.get("schema_version") != PLAN_GRAPH_SCHEMA_VERSION:
        raise ValueError(
            "unsupported plan graph schema version: "
            f"{graph_payload.get('schema_version')!r}"
        )
    nodes = tuple(
        DeckPlanNode(
            node_id=str(node["id"]),
            kind=str(node["kind"]),
            turn_estimate=int(node["turn_estimate"]),
            note=str(node.get("note", "")),
            card_id=node.get("card_id"),
            target_card_id=node.get("target_card_id"),
            attack_id=node.get("attack_id"),
            attach_index=node.get("attach_index"),
            energy_type=node.get("energy_type"),
            component=node.get("component"),
        )
        for node in graph_payload.get("nodes", ())
    )
    edges = tuple(
        DeckPlanEdge(
            from_id=str(edge["from"]),
            to_id=str(edge["to"]),
            relation=str(edge.get("relation", "requires")),
        )
        for edge in graph_payload.get("edges", ())
    )
    paths = tuple(
        DeckPlanPath(
            path_id=str(path["path_id"]),
            role=str(path["role"]),
            display_name=str(path["display_name"]),
            attacker_card_id=path.get("attacker_card_id"),
            attack_id=path.get("attack_id"),
            node_ids=tuple(str(node_id) for node_id in path["node_ids"]),
            metrics=dict(path.get("metrics", {})),
        )
        for path in graph_payload.get("paths", ())
    )
    profile_payload = payload.get("profile")
    if not isinstance(profile_payload, Mapping):
        raise ValueError("policy payload is missing its profile")
    provenance = payload.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("policy payload is missing its provenance")
    analysis = payload.get("analysis")
    if not isinstance(analysis, Mapping):
        raise ValueError("policy payload is missing its analysis")
    return DeckPolicyArtifact(
        provenance=dict(provenance),
        profile=profile_from_payload(profile_payload),
        plan_graph=DeckPlanGraph(nodes=nodes, edges=edges, paths=paths),
        analysis=dict(analysis),
    )


def validate_plan_graph(graph: DeckPlanGraph) -> tuple[str, ...]:
    """Structural validation; returns human-readable problem strings."""

    problems: list[str] = []
    node_ids = {node.node_id for node in graph.nodes}
    if len(node_ids) != len(graph.nodes):
        problems.append("duplicate node ids")
    adjacency: dict[str, set[str]] = {node_id: set() for node_id in node_ids}
    indegree: dict[str, int] = {node_id: 0 for node_id in node_ids}
    for edge in graph.edges:
        if edge.from_id not in node_ids or edge.to_id not in node_ids:
            problems.append(
                f"edge references unknown node: {edge.from_id}->{edge.to_id}"
            )
            continue
        if edge.to_id not in adjacency[edge.from_id]:
            adjacency[edge.from_id].add(edge.to_id)
            indegree[edge.to_id] += 1
    frontier = sorted(
        node_id for node_id, degree in indegree.items() if degree == 0
    )
    visited = 0
    while frontier:
        current = frontier.pop()
        visited += 1
        for neighbor in sorted(adjacency[current]):
            indegree[neighbor] -= 1
            if indegree[neighbor] == 0:
                frontier.append(neighbor)
    if visited != len(node_ids):
        problems.append("plan graph contains a cycle")
    for path in graph.paths:
        missing = [
            node_id for node_id in path.node_ids if node_id not in node_ids
        ]
        if missing:
            problems.append(
                f"path {path.path_id} references unknown nodes: {missing}"
            )
    if not any(path.role == "primary-line" for path in graph.paths):
        problems.append("no primary-line path")
    return tuple(problems)


def build_policy_manifest(
    entries: Sequence[Mapping[str, object]],
    *,
    definition_fingerprint: str,
    meta: MetaBenchmarks,
) -> dict[str, object]:
    policies = {
        str(entry["deck_fingerprint"]): {
            key: entry[key]
            for key in (
                "policy_file",
                "plan_file",
                "deck_file",
                "archetype_display_name",
                "primary_attacker_ids",
                "go_first",
                "path_count",
            )
        }
        for entry in entries
    }
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "generator_version": SYNTHESIS_VERSION,
        "definition_fingerprint": definition_fingerprint,
        "meta_snapshot_fingerprint": meta.fingerprint,
        "meta_benchmarks": meta_benchmarks_payload(meta),
        "policy_count": len(policies),
        "policies": dict(sorted(policies.items())),
    }


def _md_escape(value: object) -> str:
    return str(value).replace("|", "\\|")


def render_plan_markdown(
    artifact: DeckPolicyArtifact,
    definitions: Mapping[int, CardDefinition],
) -> str:
    """Render one deck's strategy write-up from its policy artifact."""

    provenance = artifact.provenance
    analysis = artifact.analysis
    graph = artifact.plan_graph
    profile = artifact.profile

    def name(card_id: object) -> str:
        if not isinstance(card_id, int):
            return "-"
        card = definitions.get(card_id)
        return card.name if card is not None else str(card_id)

    lines: list[str] = []
    lines.append(f"# {provenance['archetype_display_name']} - deck plan")
    lines.append("")
    lines.append(
        f"Generated by `{provenance['generator_version']}` from "
        f"`{provenance['deck_file']}`."
    )
    lines.append("")

    setup = analysis["setup"]
    meta_section = analysis["meta_benchmarks"]
    lines.append("## Overview")
    lines.append("")
    lines.append("| Field | Value |")
    lines.append("| --- | --- |")
    overview_rows = (
        ("Archetype", provenance["archetype_display_name"]),
        ("Family", provenance["family_id"]),
        ("Deck fingerprint", str(provenance["deck_fingerprint"])[:16]),
        ("Go first", "yes" if profile.go_first else "no"),
        ("Basics / mulligan rate", (
            f"{setup['basics_count']} / {setup['mulligan_rate']:.2%}"
        )),
        ("Setup turn floor", setup["setup_turn_floor"]),
        (
            "Primary online turn",
            setup["primary_online_turn_estimate"],
        ),
        (
            "One-shot rate vs meta",
            f"{meta_section['one_shot_rate_primary']:.0%}",
        ),
        (
            "Meta one-shots us",
            f"{meta_section['meta_one_shots_us_rate']:.0%}",
        ),
    )
    for label, value in overview_rows:
        lines.append(f"| {_md_escape(label)} | {_md_escape(value)} |")
    lines.append("")

    lines.append("## Win conditions")
    lines.append("")
    for condition in analysis["win_conditions"]:
        evidence = ", ".join(
            name(card_id) for card_id in condition["evidence_card_ids"]
        )
        lines.append(
            f"- **{condition['kind']}** - {condition['description']}"
            + (f" Evidence: {evidence}." if evidence else "")
        )
    lines.append("")

    lines.append("## Attackers")
    lines.append("")
    lines.append("| Tier | Card | Attack | Quality | Score |")
    lines.append("| --- | --- | --- | --- | --- |")
    for attacker in analysis["attackers"]:
        lines.append(
            f"| {attacker['tier']} | {_md_escape(attacker['card_name'])} | "
            f"{_md_escape(attacker['attack_name'])} | "
            f"{attacker['quality']:.2f} | {attacker['score']:.2f} |"
        )
    lines.append("")

    lines.append("## Plan paths")
    node_by_id = {node.node_id: node for node in graph.nodes}
    for path in graph.paths:
        lines.append("")
        lines.append(f"### {path.display_name} ({path.role})")
        lines.append("")
        metrics = path.metrics
        if "expected_damage" in metrics:
            hits = metrics.get("hits_to_ko_meta", {})
            lines.append(
                f"Online turn ~{metrics['online_turn_estimate']}, "
                f"{metrics['energy_cost_total']} energy, "
                f"~{metrics['expected_damage']} damage "
                f"(one-shot rate {metrics['one_shot_rate']:.0%}, "
                f"hits to KO median meta threat: {hits.get('p50', '-')}). "
                f"Prize trade score {metrics['prize_trade_score']:+.2f} "
                f"(concedes {metrics['prizes_conceded_on_ko']} on KO)."
            )
            lines.append("")
        ordered_nodes = sorted(
            (node_by_id[node_id] for node_id in path.node_ids),
            key=lambda node: (
                node.turn_estimate,
                _NODE_KIND_ORDER.get(node.kind, 99),
                node.node_id,
            ),
        )
        for node in ordered_nodes:
            lines.append(
                f"- T{node.turn_estimate}: {node.note or node.kind} "
                f"({node.node_id})"
            )
    lines.append("")

    lines.append("## Energy")
    lines.append("")
    energy = analysis["energy"]
    by_type = ", ".join(
        f"{key}: {value}" for key, value in energy["by_type"].items()
    )
    lines.append(
        f"{energy['total_energy_cards']} energy cards ({by_type}); "
        f"attach-rate estimate {energy['attach_rate_estimate']:.2f}/turn."
    )
    if energy["schedule"]:
        lines.append("")
        lines.append("| Turn | Target | Type |")
        lines.append("| --- | --- | --- |")
        for item in energy["schedule"]:
            lines.append(
                f"| {item['turn']} | {name(item['target_card_id'])} | "
                f"{item['energy_type']} |"
            )
    lines.append("")

    lines.append("## Sequencing priorities")
    lines.append("")
    weight_maps = (
        ("Preferred active", profile.preferred_active),
        ("Preferred bench", profile.preferred_bench),
        ("Play priority", profile.play_priority),
        ("Attach priority", profile.attach_priority),
    )
    for label, mapping in weight_maps:
        top = sorted(mapping.items(), key=lambda item: (-item[1], item[0]))[:8]
        rendered = ", ".join(
            f"{name(card_id)} ({int(value)})" for card_id, value in top
        )
        lines.append(f"- **{label}:** {rendered}")
    lines.append("")

    lines.append("## Prize trade")
    lines.append("")
    trade = analysis["prize_trade"]
    lines.append(trade["summary"])
    if trade["prize_liabilities"]:
        lines.append("")
        lines.append("| Card | Copies | Prizes each |")
        lines.append("| --- | --- | --- |")
        for item in trade["prize_liabilities"]:
            lines.append(
                f"| {_md_escape(item['card_name'])} | {item['copies']} | "
                f"{item['prizes_each']} |"
            )
    lines.append("")

    lines.append("## Risks")
    lines.append("")
    risks = analysis["risks"]
    if risks:
        for risk in risks:
            lines.append(f"- {risk}")
    else:
        lines.append("- No structural risks flagged.")
    lines.append("")
    lines.append(
        "*`go_first` is a heuristic default (control decks decline the "
        "first turn); it is per-deck data and safe to hand-tune.*"
    )
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "ANALYSIS_SCHEMA_VERSION",
    "DeckPlanEdge",
    "DeckPlanGraph",
    "DeckPlanNode",
    "DeckPlanPath",
    "DeckPolicyArtifact",
    "DeckPolicySynthesisError",
    "MANIFEST_SCHEMA_VERSION",
    "MetaBenchmarks",
    "PLAN_GRAPH_SCHEMA_VERSION",
    "PLAN_NODE_KINDS",
    "PLAN_PATH_ROLES",
    "POLICY_SCHEMA_VERSION",
    "SYNTHESIS_VERSION",
    "artifact_to_payload",
    "build_meta_benchmarks",
    "build_policy_manifest",
    "deck_content_fingerprint",
    "meta_benchmarks_payload",
    "parse_policy_payload",
    "profile_from_payload",
    "profile_to_payload",
    "render_plan_markdown",
    "synthesize_deck_policy",
    "validate_plan_graph",
]
