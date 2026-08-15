"""Effective attack-damage intervals from printed values and exact Effect IR.

Discovery-v1 evidence: attack valuation, productivity, prize routes, and
probe eligibility all read printed ``base_damage``, so every multiplier and
effect-derived attack looked like a zero-damage attack (Bellowing Thunder,
Hammer-lanche, Riptide) and weakness was never applied anywhere.

This module produces a conservative ``DamageEstimate`` interval instead:

- printed damage stays the exact floor for FIXED attacks;
- exact-compiled Effect IR amounts are resolved against VISIBLE state only
  (attached cards, board counts, discard piles, prize counts, hand counts);
- own-deck mill expectations use the controlled deck composition and are
  explicitly ``chance_driven``;
- anything else keeps the printed floor and is tagged ``scaling_unresolved``
  so coverage remains measurable.

Estimates are soft evidence with explicit confidence and provenance.  They
never become certificates: only executed CABT probe line outcomes remain
categorical.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..effects.ir import (
    CompilationStatus,
    EntityQuery,
    Literal,
    Operation,
    OperationKind,
    ValueExpr,
    VarRef,
)
from ..models import (
    AttackDefinition,
    CardDefinition,
    CardInstance,
    EnergyType,
    GameSnapshot,
    PlayerIndex,
    PlayerSnapshot,
    PokemonInPlay,
)


DAMAGE_ESTIMATE_VERSION = "damage-estimate.v1"

_ACTIVE_TARGETS = frozenset({"opponent_active", None})
_SELF_ATTACHMENT_SOURCES = frozenset(
    {"all_self_pokemon_attachments", "self_pokemon_attachments"}
)
_SELF_DECK_SOURCES = frozenset({"self_deck", "self_deck_top"})


@dataclass(frozen=True, kw_only=True)
class DamageEstimate:
    """Conservative interval for one attack's damage to the Active target."""

    floor: int
    likely: int
    ceiling: int
    confidence: float
    provenance: tuple[str, ...]
    chance_driven: bool = False
    scaling_unresolved: bool = False

    def __post_init__(self) -> None:
        floor = max(0, int(self.floor))
        likely = max(floor, int(self.likely))
        ceiling = max(likely, int(self.ceiling))
        object.__setattr__(self, "floor", floor)
        object.__setattr__(self, "likely", likely)
        object.__setattr__(self, "ceiling", ceiling)
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("damage-estimate confidence must be in [0, 1]")
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(
            self,
            "provenance",
            tuple(sorted(set(self.provenance))),
        )

    @property
    def productive(self) -> bool:
        return self.likely > 0

    @property
    def potentially_productive(self) -> bool:
        return self.ceiling > 0


def printed_estimate(base_damage: int) -> DamageEstimate:
    return DamageEstimate(
        floor=base_damage,
        likely=base_damage,
        ceiling=base_damage,
        confidence=1.0,
        provenance=("printed",),
    )


@dataclass(frozen=True, kw_only=True)
class _Interval:
    floor: int
    likely: float
    ceiling: int
    confidence: float
    tags: tuple[str, ...] = ()
    chance: bool = False
    unresolved: bool = False

    @staticmethod
    def exact(value: int, *tags: str) -> "_Interval":
        return _Interval(
            floor=value,
            likely=float(value),
            ceiling=value,
            confidence=1.0,
            tags=tags,
        )

    @staticmethod
    def failed(*tags: str, chance: bool = False) -> "_Interval":
        return _Interval(
            floor=0,
            likely=0.0,
            ceiling=0,
            confidence=0.0,
            tags=tags,
            chance=chance,
            unresolved=True,
        )


def _energy_type_from_name(name: object) -> EnergyType | None:
    if not isinstance(name, str):
        return None
    try:
        return EnergyType[name.upper()]
    except KeyError:
        return None


def _matches_traits(
    definition: CardDefinition | None,
    traits: tuple[str, ...],
) -> bool | None:
    """Match one definition against IR traits; ``None`` means unsupported."""

    if definition is None:
        return None
    for trait in traits:
        key, _, value = trait.partition(":")
        if key == "category":
            if value == "any_card":
                continue
            matched = {
                "energy": definition.is_energy,
                "pokemon": definition.is_pokemon,
                "trainer": definition.is_trainer,
                "supporter": definition.is_supporter,
                "item": definition.is_item,
                "stadium": definition.is_stadium,
            }.get(value)
            if matched is None:
                return None
            if not matched:
                return False
        elif key == "energy_class":
            if value != "basic":
                return None
            if not definition.is_basic_energy:
                return False
        elif key in {"energy_type", "pokemon_type"}:
            required = _energy_type_from_name(value)
            if required is None:
                return None
            if definition.energy_type != required:
                return False
        elif key == "stage":
            matched = {
                "basic": definition.is_basic_pokemon,
                "stage_1": definition.is_stage1,
                "stage_2": definition.is_stage2,
                "evolution": definition.is_stage1 or definition.is_stage2,
            }.get(value)
            if matched is None:
                return None
            if not matched:
                return False
        else:
            return None
    return True


class _AmountResolver:
    """Resolve the closed damage-amount vocabulary against visible state."""

    def __init__(
        self,
        *,
        snapshot: GameSnapshot | None,
        actor: PlayerIndex,
        attacker: PokemonInPlay | None,
        definitions: Mapping[int, CardDefinition],
        deck_card_counts: Mapping[int, int] | None,
        bindings: Mapping[str, Operation],
    ) -> None:
        self.snapshot = snapshot
        self.actor = actor
        self.attacker = attacker
        self.definitions = definitions
        self.deck_card_counts = deck_card_counts
        self.bindings = bindings

    def _player(self, owner: str) -> PlayerSnapshot | None:
        if self.snapshot is None:
            return None
        if owner == "self":
            return self.snapshot.player(self.actor)
        if owner == "opponent":
            return self.snapshot.player(PlayerIndex(1 - int(self.actor)))
        return None

    def _board(self, owner: str, zones: tuple[str, ...]) -> tuple[PokemonInPlay, ...]:
        owners = ("self", "opponent") if owner == "both" else (owner,)
        found: list[PokemonInPlay] = []
        for resolved_owner in owners:
            player = self._player(resolved_owner)
            if player is None:
                continue
            include_active = not zones or "in_play" in zones
            include_bench = not zones or "in_play" in zones or "bench" in zones
            if include_active:
                found.extend(
                    pokemon
                    for pokemon in player.active_slots
                    if pokemon is not None
                )
            if include_bench:
                found.extend(
                    pokemon for pokemon in player.bench if pokemon is not None
                )
        return tuple(found)

    def _target_pokemon(self, target: str) -> tuple[PokemonInPlay, ...] | None:
        if target == "source_pokemon":
            return (self.attacker,) if self.attacker is not None else None
        if target == "opponent_active":
            player = self._player("opponent")
            active = player.active if player is not None else None
            return (active,) if active is not None else None
        if target == "self_active":
            player = self._player("self")
            active = player.active if player is not None else None
            return (active,) if active is not None else None
        if target == "all_self_pokemon":
            return self._board("self", ("in_play",))
        if target == "all_opponent_pokemon":
            return self._board("opponent", ("in_play",))
        if target == "both_active_pokemon":
            found = []
            for owner in ("self", "opponent"):
                player = self._player(owner)
                if player is not None and player.active is not None:
                    found.append(player.active)
            return tuple(found)
        return None

    def _attached_cards(
        self,
        query: EntityQuery | None,
    ) -> tuple[CardInstance, ...] | None:
        """Visible attached cards on the actor's board matching a filter."""

        player = self._player("self")
        if player is None:
            return None
        found: list[CardInstance] = []
        for pokemon in self._board("self", ("in_play",)):
            for card in pokemon.energy_cards:
                if card is None:
                    continue
                matched = (
                    True
                    if query is None
                    else _matches_traits(
                        self.definitions.get(card.card_id),
                        query.traits,
                    )
                )
                if matched is None:
                    return None
                if matched:
                    found.append(card)
        return tuple(found)

    def _visible_matching(self, query: EntityQuery) -> int | None:
        """Count controlled-deck copies already visible to the actor."""

        player = self._player("self")
        if player is None:
            return None
        total = 0
        instances: list[CardInstance | None] = list(player.discard)
        if player.hand is not None:
            instances.extend(player.hand)
        for pokemon in self._board("self", ("in_play",)):
            instances.extend(pokemon.energy_cards)
            instances.extend(pokemon.tools)
            instances.extend(pokemon.evolution_stack)
        for card in instances:
            if card is None:
                continue
            matched = _matches_traits(
                self.definitions.get(card.card_id),
                query.traits,
            )
            if matched is None:
                return None
            if matched:
                total += 1
        return total

    def resolve(self, value: object) -> _Interval:
        if isinstance(value, Literal):
            if isinstance(value.value, bool) or not isinstance(value.value, int):
                return _Interval.failed("non_integer_literal")
            return _Interval.exact(value.value)
        if isinstance(value, int) and not isinstance(value, bool):
            return _Interval.exact(value)
        if isinstance(value, VarRef):
            return self._resolve_binding(value.binding, query=None)
        if isinstance(value, ValueExpr):
            return self._resolve_expr(value)
        return _Interval.failed("unsupported_amount_node")

    def _resolve_expr(self, expr: ValueExpr) -> _Interval:
        operator = expr.operator
        if operator in {"multiply", "modify_printed_attack_damage", "add"}:
            return self._resolve_arithmetic(expr)
        if operator == "cardinality":
            if len(expr.args) == 1 and isinstance(expr.args[0], VarRef):
                return self._resolve_binding(expr.args[0].binding, query=None)
            return _Interval.failed("cardinality_arg_unsupported")
        if operator == "matching_card_count":
            references = tuple(
                arg for arg in expr.args if isinstance(arg, VarRef)
            )
            queries = tuple(
                arg for arg in expr.args if isinstance(arg, EntityQuery)
            )
            if not references or len(queries) != 1:
                return _Interval.failed("matching_card_count_unsupported")
            resolved = tuple(
                self._resolve_binding(reference.binding, query=queries[0])
                for reference in references
            )
            if any(item.unresolved for item in resolved):
                return _Interval.failed(
                    "matching_card_count_unresolved",
                    chance=any(item.chance for item in resolved),
                )
            return _Interval(
                floor=sum(item.floor for item in resolved),
                likely=sum(item.likely for item in resolved),
                ceiling=sum(item.ceiling for item in resolved),
                confidence=min(item.confidence for item in resolved),
                tags=tuple(tag for item in resolved for tag in item.tags),
                chance=any(item.chance for item in resolved),
            )
        if operator == "attached_energy_count":
            return self._resolve_attached_energy(expr)
        if operator == "entity_count":
            return self._resolve_entity_count(expr)
        if operator == "card_count":
            return self._resolve_card_count(expr)
        if operator == "damage_counter_count":
            return self._resolve_damage_counters(expr)
        if operator == "prize_card_count":
            return self._resolve_prize_count(expr)
        if operator == "special_condition_count":
            return self._resolve_special_conditions(expr)
        if operator == "random_result_field" or "random" in operator:
            return _Interval.failed("chance_driven_amount", chance=True)
        return _Interval.failed(f"operator_unsupported:{operator}")

    def _resolve_arithmetic(self, expr: ValueExpr) -> _Interval:
        parts = tuple(self.resolve(arg) for arg in expr.args)
        if not parts:
            return _Interval.failed("empty_arithmetic")
        chance = any(part.chance for part in parts)
        tags = tuple(tag for part in parts for tag in part.tags)
        if expr.operator == "multiply":
            if any(part.unresolved for part in parts):
                return _Interval.failed(
                    "scaling_factor_unresolved",
                    *tags,
                    chance=chance,
                )
            floor = 1
            likely = 1.0
            ceiling = 1
            for part in parts:
                floor *= part.floor
                likely *= part.likely
                ceiling *= part.ceiling
            return _Interval(
                floor=floor,
                likely=likely,
                ceiling=ceiling,
                confidence=min(part.confidence for part in parts),
                tags=tags,
                chance=chance,
            )
        # modify_printed_attack_damage / add: additive; an unresolved addend
        # conservatively contributes zero while keeping resolved parts.
        resolved = tuple(part for part in parts if not part.unresolved)
        if not resolved:
            return _Interval.failed("addend_unresolved", *tags, chance=chance)
        unresolved_present = len(resolved) != len(parts)
        interval = _Interval(
            floor=sum(part.floor for part in resolved),
            likely=sum(part.likely for part in resolved),
            ceiling=sum(part.ceiling for part in resolved),
            confidence=min(part.confidence for part in resolved),
            tags=tags + (("addend_unresolved",) if unresolved_present else ()),
            chance=chance,
            unresolved=False,
        )
        return interval

    def _resolve_binding(
        self,
        name: str,
        *,
        query: EntityQuery | None,
    ) -> _Interval:
        if "coin" in name or "random" in name:
            return _Interval.failed("chance_driven_amount", chance=True)
        producer = self.bindings.get(name)
        if producer is None:
            return _Interval.failed(f"binding_unresolved:{name}")
        source = producer.source if isinstance(producer.source, str) else None
        if (
            producer.kind == OperationKind.MOVE_CARDS
            and source in _SELF_ATTACHMENT_SOURCES
        ):
            filter_query = query
            minimum = 0
            for key, value in producer.parameters:
                if key == "filter" and isinstance(value, EntityQuery):
                    filter_query = value if query is None else query
                if (
                    key == "minimum"
                    and isinstance(value, Literal)
                    and isinstance(value.value, int)
                ):
                    minimum = max(0, value.value)
            cards = self._attached_cards(filter_query)
            if cards is None:
                return _Interval.failed("attachment_filter_unresolved")
            count = len(cards)
            return _Interval(
                floor=min(minimum, count),
                likely=float(count),
                ceiling=count,
                confidence=0.75,
                tags=("effect_scaling_visible_attachments",),
            )
        if (
            producer.kind == OperationKind.MOVE_CARDS
            and source in _SELF_DECK_SOURCES
        ):
            return self._resolve_self_mill(producer, query)
        return _Interval.failed(f"binding_producer_unsupported:{name}")

    def _resolve_self_mill(
        self,
        producer: Operation,
        query: EntityQuery | None,
    ) -> _Interval:
        player = self._player("self")
        deck_count = player.deck_count if player is not None else None
        amount = producer.amount
        if (
            not isinstance(amount, Literal)
            or isinstance(amount.value, bool)
            or not isinstance(amount.value, int)
        ):
            return _Interval.failed("mill_amount_unresolved")
        milled = amount.value
        if deck_count is not None:
            milled = min(milled, deck_count)
        if query is None:
            return _Interval(
                floor=0,
                likely=float(milled),
                ceiling=milled,
                confidence=0.8,
                tags=("self_mill_count",),
                chance=True,
            )
        if self.deck_card_counts is None or deck_count in (None, 0):
            return _Interval.failed("deck_composition_unavailable", chance=True)
        matching_total = 0
        for card_id, copies in self.deck_card_counts.items():
            matched = _matches_traits(self.definitions.get(card_id), query.traits)
            if matched is None:
                return _Interval.failed("mill_filter_unresolved", chance=True)
            if matched:
                matching_total += copies
        visible_matching = self._visible_matching(query)
        if visible_matching is None:
            return _Interval.failed("mill_visible_scan_unresolved", chance=True)
        unseen_matching = max(0, matching_total - visible_matching)
        expectation = milled * unseen_matching / deck_count
        return _Interval(
            floor=0,
            likely=expectation,
            ceiling=min(milled, unseen_matching),
            confidence=0.4,
            tags=("self_mill_deck_expectation",),
            chance=True,
        )

    def _resolve_attached_energy(self, expr: ValueExpr) -> _Interval:
        if not expr.args:
            return _Interval.failed("attached_energy_target_missing")
        target = expr.args[0]
        if not isinstance(target, str):
            return _Interval.failed("attached_energy_target_unsupported")
        pokemon = self._target_pokemon(target)
        if pokemon is None:
            return _Interval.failed("attached_energy_target_unresolved")
        type_filter: EnergyType | None = None
        if len(expr.args) > 1:
            literal = expr.args[1]
            name = literal.value if isinstance(literal, Literal) else literal
            type_filter = _energy_type_from_name(name)
            if type_filter is None:
                return _Interval.failed("attached_energy_type_unresolved")
        total = 0
        for entry in pokemon:
            for unit in entry.energy_units:
                if type_filter is None or unit == type_filter:
                    total += 1
        return _Interval(
            floor=total,
            likely=float(total),
            ceiling=total,
            confidence=0.9,
            tags=("attached_energy_count",),
        )

    def _resolve_entity_count(self, expr: ValueExpr) -> _Interval:
        queries = tuple(arg for arg in expr.args if isinstance(arg, EntityQuery))
        if len(queries) != 1:
            return _Interval.failed("entity_count_query_missing")
        query = queries[0]
        board = self._board(query.owner, query.zones)
        if self.snapshot is None:
            return _Interval.failed("entity_count_snapshot_missing")
        total = 0
        for pokemon in board:
            matched = _matches_traits(
                self.definitions.get(pokemon.card_id),
                query.traits,
            )
            if matched is None:
                return _Interval.failed("entity_count_trait_unresolved")
            if matched:
                total += 1
        return _Interval(
            floor=total,
            likely=float(total),
            ceiling=total,
            confidence=0.9,
            tags=("visible_entity_count",),
        )

    def _resolve_card_count(self, expr: ValueExpr) -> _Interval:
        literals = tuple(
            arg.value if isinstance(arg, Literal) else arg
            for arg in expr.args
            if isinstance(arg, (Literal, str))
        )
        queries = tuple(arg for arg in expr.args if isinstance(arg, EntityQuery))
        owner = next(
            (item for item in literals if item in {"self", "opponent"}),
            None,
        )
        zone = next(
            (
                item
                for item in literals
                if item in {"discard", "hand", "deck"}
            ),
            None,
        )
        if owner is None or zone is None or len(queries) != 1:
            return _Interval.failed("card_count_args_unsupported")
        query = queries[0]
        player = self._player(owner)
        if player is None:
            return _Interval.failed("card_count_player_missing")
        trivial = all(trait == "category:any_card" for trait in query.traits)
        if zone == "discard":
            total = 0
            for card in player.discard:
                if card is None:
                    continue
                matched = _matches_traits(
                    self.definitions.get(card.card_id),
                    query.traits,
                )
                if matched is None:
                    return _Interval.failed("card_count_trait_unresolved")
                if matched:
                    total += 1
            return _Interval.exact(total, "visible_discard_count")
        if zone == "hand":
            if player.hand is not None:
                total = 0
                for card in player.hand:
                    if card is None:
                        if not trivial:
                            return _Interval.failed(
                                "hand_identity_unavailable"
                            )
                        total += 1
                        continue
                    matched = _matches_traits(
                        self.definitions.get(card.card_id),
                        query.traits,
                    )
                    if matched is None:
                        return _Interval.failed("card_count_trait_unresolved")
                    if matched:
                        total += 1
                return _Interval.exact(total, "visible_hand_count")
            if trivial and player.hand_count is not None:
                return _Interval.exact(player.hand_count, "hand_size_count")
            if player.hand_count is not None:
                return _Interval(
                    floor=0,
                    likely=0.0,
                    ceiling=player.hand_count,
                    confidence=0.2,
                    tags=("hidden_hand_filter_bounded",),
                    unresolved=False,
                )
            return _Interval.failed("hand_count_unavailable")
        if zone == "deck" and trivial and player.deck_count is not None:
            return _Interval.exact(player.deck_count, "deck_size_count")
        return _Interval.failed("card_count_zone_unsupported")

    def _resolve_damage_counters(self, expr: ValueExpr) -> _Interval:
        if not expr.args:
            return _Interval.failed("damage_counter_target_missing")
        target = expr.args[0]
        if isinstance(target, EntityQuery):
            board = self._board(target.owner, target.zones)
            total = 0
            for pokemon in board:
                matched = _matches_traits(
                    self.definitions.get(pokemon.card_id),
                    target.traits,
                )
                if matched is None:
                    return _Interval.failed("damage_counter_trait_unresolved")
                if matched and pokemon.damage is not None:
                    total += pokemon.damage // 10
            return _Interval.exact(total, "visible_damage_counters")
        if not isinstance(target, str):
            return _Interval.failed("damage_counter_target_unsupported")
        pokemon = self._target_pokemon(target)
        if pokemon is None:
            return _Interval.failed("damage_counter_target_unresolved")
        total = 0
        for entry in pokemon:
            if entry.damage is None:
                return _Interval.failed("damage_counter_hp_unavailable")
            total += entry.damage // 10
        return _Interval.exact(total, "visible_damage_counters")

    def _resolve_prize_count(self, expr: ValueExpr) -> _Interval:
        literals = tuple(
            arg.value if isinstance(arg, Literal) else arg
            for arg in expr.args
            if isinstance(arg, (Literal, str))
        )
        owner = next(
            (item for item in literals if item in {"self", "opponent"}),
            None,
        )
        which = next(
            (item for item in literals if item in {"taken", "remaining"}),
            None,
        )
        if owner is None or which is None:
            return _Interval.failed("prize_count_args_unsupported")
        player = self._player(owner)
        remaining = player.prizes_left if player is not None else None
        if remaining is None:
            return _Interval.failed("prize_count_unavailable")
        value = remaining if which == "remaining" else max(0, 6 - remaining)
        return _Interval.exact(value, "visible_prize_count")

    def _resolve_special_conditions(self, expr: ValueExpr) -> _Interval:
        if not expr.args or expr.args[0] != "opponent_active":
            return _Interval.failed("special_condition_target_unsupported")
        player = self._player("opponent")
        if player is None:
            return _Interval.failed("special_condition_player_missing")
        conditions = player.active_special_conditions
        total = sum(
            1
            for flag in (
                conditions.asleep,
                conditions.burned,
                conditions.confused,
                conditions.paralyzed,
                conditions.poisoned,
            )
            if flag is True
        )
        return _Interval.exact(total, "visible_special_conditions")


def _walk_nodes(node: object, out: list) -> None:
    if node is None:
        return
    if isinstance(node, (list, tuple)):
        for item in node:
            _walk_nodes(item, out)
        return
    if getattr(node, "operation", None) is not None:
        out.append(node)
    for attr in (
        "children",
        "effect",
        "body",
        "then",
        "otherwise",
        "options",
        "activation_costs",
    ):
        _walk_nodes(getattr(node, attr, None), out)


def estimate_attack_damage(
    attack: AttackDefinition,
    *,
    snapshot: GameSnapshot | None,
    actor: PlayerIndex,
    attacker: PokemonInPlay | None,
    definitions: Mapping[int, CardDefinition],
    deck_card_counts: Mapping[int, int] | None = None,
) -> DamageEstimate:
    """Estimate this attack's damage to the opposing Active Pokémon.

    Defender-independent: weakness and resistance are applied separately by
    :func:`apply_defender_modifiers` because routes are built before any
    defender is fixed.
    """

    printed = printed_estimate(attack.base_damage)
    exact_effects = tuple(
        effect
        for effect in attack.semantic_effects
        if getattr(effect, "quality", None) is not None
        and effect.quality.status == CompilationStatus.EXACT
    )
    printed_understates = attack.printed_damage.kind.value in {
        "multiplier",
        "plus",
        "unknown",
    }
    if not exact_effects:
        if printed_understates:
            return DamageEstimate(
                floor=attack.base_damage,
                likely=attack.base_damage,
                ceiling=attack.base_damage,
                confidence=0.3,
                provenance=("printed", "scaling_unresolved"),
                scaling_unresolved=True,
            )
        return printed

    nodes: list = []
    for effect in exact_effects:
        _walk_nodes(effect.body, nodes)
    bindings: dict[str, Operation] = {}
    for node in nodes:
        bind = getattr(node, "bind", None)
        if bind is not None and getattr(bind, "name", None):
            bindings[bind.name] = node.operation

    resolver = _AmountResolver(
        snapshot=snapshot,
        actor=actor,
        attacker=attacker,
        definitions=definitions,
        deck_card_counts=deck_card_counts,
        bindings=bindings,
    )

    primary: list[_Interval] = []
    effect_active: list[_Interval] = []
    for node in nodes:
        operation = node.operation
        target = (
            operation.target if isinstance(operation.target, str) else None
        )
        if operation.kind == OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE:
            if target in _ACTIVE_TARGETS and operation.amount is not None:
                primary.append(resolver.resolve(operation.amount))
        elif operation.kind == OperationKind.DEAL_EFFECT_DAMAGE:
            if target in _ACTIVE_TARGETS and operation.amount is not None:
                effect_active.append(resolver.resolve(operation.amount))

    if not primary and not effect_active:
        if printed_understates:
            return DamageEstimate(
                floor=attack.base_damage,
                likely=attack.base_damage,
                ceiling=attack.base_damage,
                confidence=0.3,
                provenance=("printed", "scaling_unresolved"),
                scaling_unresolved=True,
            )
        return printed

    chance = any(item.chance for item in (*primary, *effect_active))
    tags: list[str] = ["printed"]
    for item in (*primary, *effect_active):
        tags.extend(item.tags)

    resolved_primary = [item for item in primary if not item.unresolved]
    unresolved_primary = len(resolved_primary) != len(primary)
    if primary and not resolved_primary:
        # Every primary formula failed to resolve; keep the printed floor.
        return DamageEstimate(
            floor=attack.base_damage,
            likely=attack.base_damage,
            ceiling=attack.base_damage,
            confidence=0.3,
            provenance=(*tags, "scaling_unresolved"),
            chance_driven=chance,
            scaling_unresolved=True,
        )
    if resolved_primary:
        best = max(resolved_primary, key=lambda item: item.likely)
        floor = max(
            best.floor,
            attack.base_damage if not printed_understates else 0,
        )
        likely = max(float(floor), best.likely)
        ceiling = max(
            best.ceiling,
            max(item.ceiling for item in resolved_primary),
        )
        confidence = best.confidence
        tags.append("effect_formula")
    else:
        floor = printed.floor
        likely = float(printed.likely)
        ceiling = printed.ceiling
        confidence = printed.confidence

    resolved_effect = [item for item in effect_active if not item.unresolved]
    if resolved_effect:
        addition = sum(item.likely for item in resolved_effect)
        likely += addition
        ceiling += sum(item.ceiling for item in resolved_effect)
        confidence = min(
            confidence,
            *(item.confidence for item in resolved_effect),
        )
        tags.append("effect_damage_added")

    unresolved_any = unresolved_primary or len(resolved_effect) != len(
        effect_active
    )
    if unresolved_any:
        tags.append("scaling_partially_unresolved")

    return DamageEstimate(
        floor=int(floor),
        likely=int(round(likely)),
        ceiling=int(ceiling),
        confidence=max(0.0, min(1.0, confidence)),
        provenance=tuple(tags),
        chance_driven=chance,
        scaling_unresolved=unresolved_any and likely <= floor,
    )


def primary_per_unit_damage(attack: AttackDefinition) -> int | None:
    """Literal damage per self-chosen bound card, when that shape applies.

    Returns the literal multiplier for primary formulas of the form
    ``multiply(literal, cardinality(binding))`` or
    ``multiply(literal, matching_card_count(binding, query))`` — the shapes
    where a later discard/quantity prompt directly controls the damage.
    """

    for effect in attack.semantic_effects:
        if (
            getattr(effect, "quality", None) is None
            or effect.quality.status != CompilationStatus.EXACT
        ):
            continue
        nodes: list = []
        _walk_nodes(effect.body, nodes)
        for node in nodes:
            operation = node.operation
            if operation.kind != OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE:
                continue
            amount = operation.amount
            if (
                not isinstance(amount, ValueExpr)
                or amount.operator != "multiply"
                or len(amount.args) != 2
            ):
                continue
            literal, factor = amount.args
            if not isinstance(literal, Literal) or not isinstance(
                literal.value, int
            ):
                continue
            if isinstance(factor, ValueExpr) and factor.operator in {
                "cardinality",
                "matching_card_count",
            }:
                return literal.value
    return None


def apply_defender_modifiers(
    estimate: DamageEstimate,
    *,
    attacker_definition: CardDefinition | None,
    defender_definition: CardDefinition | None,
) -> DamageEstimate:
    """Apply printed weakness (×2) and resistance (−30) for one defender."""

    if attacker_definition is None or defender_definition is None:
        return estimate
    attack_type = attacker_definition.energy_type
    if attack_type in (None, EnergyType.UNKNOWN):
        return estimate

    def adjust(value: int) -> int:
        if value <= 0:
            return 0
        adjusted = value
        if defender_definition.weakness_type == attack_type:
            adjusted *= 2
        if defender_definition.resistance_type == attack_type:
            adjusted = max(0, adjusted - 30)
        return adjusted

    if (
        defender_definition.weakness_type != attack_type
        and defender_definition.resistance_type != attack_type
    ):
        return estimate
    tags = list(estimate.provenance)
    if defender_definition.weakness_type == attack_type:
        tags.append("weakness_applied")
    if defender_definition.resistance_type == attack_type:
        tags.append("resistance_applied")
    return DamageEstimate(
        floor=adjust(estimate.floor),
        likely=adjust(estimate.likely),
        ceiling=adjust(estimate.ceiling),
        confidence=min(estimate.confidence, 0.9),
        provenance=tuple(tags),
        chance_driven=estimate.chance_driven,
        scaling_unresolved=estimate.scaling_unresolved,
    )


__all__ = [
    "DAMAGE_ESTIMATE_VERSION",
    "DamageEstimate",
    "apply_defender_modifiers",
    "estimate_attack_damage",
    "primary_per_unit_damage",
    "printed_estimate",
]
