"""Effect text classification for card definitions.

This is intentionally a taxonomy, not a full rules engine. It turns raw card
text into stable, searchable tags before we implement card-specific execution
semantics.
"""

from __future__ import annotations

from .models import EffectDefinition, EffectKind, EffectTiming


_KIND_PATTERNS: tuple[tuple[EffectKind, tuple[str, ...]], ...] = (
    (EffectKind.GUST, ("switch in 1 of your opponent", "opponent's benched", "opponent’s benched")),
    (EffectKind.SWITCH, ("switch your active", "switch this pokemon", "switch this pokémon")),
    (EffectKind.ATTACH_ENERGY, ("attach", "energy card from your discard", "provides")),
    (EffectKind.EVOLVE, ("evolve", "stage 1", "stage 2", "rare candy")),
    (EffectKind.SEARCH, ("search your deck", "look at the top", "look at the bottom")),
    (EffectKind.DRAW, ("draw",)),
    (EffectKind.HEAL, ("heal", "remove damage counters")),
    (EffectKind.DISCARD, ("discard",)),
    (EffectKind.RECOVER, ("from your discard pile into your hand", "put up to", "into your hand")),
    (EffectKind.BENCH, ("put them onto your bench", "put it onto your bench", "onto their bench")),
    (EffectKind.STATUS_CONDITION, ("poisoned", "burned", "asleep", "paralyzed", "confused")),
    (EffectKind.PREVENT_DAMAGE, ("prevent all damage", "takes less damage", "take less damage")),
    (EffectKind.RETREAT_MODIFIER, ("retreat cost", "no retreat cost")),
    (EffectKind.PRIZE_MODIFIER, ("prize card", "prize cards", "take 1 more prize")),
    (EffectKind.DAMAGE_MODIFIER, ("more damage", "less damage", "damage counters")),
    (EffectKind.DECK_MANIPULATION, ("shuffle", "top of your deck", "bottom of your deck")),
)


_TAG_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("draw", ("draw",)),
    ("search_deck", ("search your deck",)),
    ("search_energy", ("search your deck", "energy")),
    ("attach_energy", ("attach", "energy")),
    ("accelerate_energy", ("attach", "from your deck", "from your discard pile")),
    ("recover_discard", ("discard pile", "into your hand")),
    ("hand_refresh", ("shuffle your hand",)),
    ("hand_refresh", ("discard your hand",)),
    ("discard_cost", ("only if you discard", "discard another card", "discard your hand")),
    ("discard_opponent", ("opponent discards", "discard up to", "from your opponent")),
    ("evolve", ("evolve",)),
    ("switch_self", ("switch your active",)),
    ("gust_opponent", ("switch in 1 of your opponent",)),
    ("heal", ("heal",)),
    ("status_condition", ("poisoned", "burned", "asleep", "paralyzed", "confused")),
    ("coin_flip", ("flip a coin",)),
    ("damage_modifier", ("more damage", "less damage")),
    ("damage_counter", ("damage counter", "damage counters")),
    ("prevent_damage", ("prevent all damage",)),
    ("retreat_modifier", ("retreat cost",)),
    ("tool_removal", ("discard", "tool")),
    ("prize_modifier", ("prize card", "prize cards")),
    ("once_per_turn", ("once during",)),
    ("passive", ("as long as", "whenever", "during pokemon checkup", "during pokémon checkup")),
    ("turn_ends", ("your turn ends",)),
)


def _contains_all(text: str, needles: tuple[str, ...]) -> bool:
    return all(needle in text for needle in needles)


def infer_effect_kind(raw_text: str) -> EffectKind:
    text = raw_text.lower()
    for kind, patterns in _KIND_PATTERNS:
        if any(pattern in text for pattern in patterns):
            return kind
    return EffectKind.UNKNOWN


def infer_effect_timing(raw_text: str, source_kind: str) -> EffectTiming:
    text = raw_text.lower()
    source = source_kind.lower()
    if "once during" in text:
        return EffectTiming.ONCE_PER_TURN
    if "when you attach" in text:
        return EffectTiming.ON_ATTACH
    if "when you play" in text:
        return EffectTiming.ON_PLAY
    if "is knocked out" in text or "knocked out by damage" in text:
        return EffectTiming.ON_KNOCKOUT
    if "is damaged by an attack" in text:
        return EffectTiming.ON_DAMAGE
    if "at the end of your turn" in text:
        return EffectTiming.END_OF_TURN
    if "pokemon checkup" in text or "pokémon checkup" in text:
        return EffectTiming.CHECKUP
    if "as long as" in text or "whenever" in text or source in {"stadium", "pokemon tool", "pokémon tool", "special energy"}:
        return EffectTiming.PASSIVE
    if source in {"attack", "ability"}:
        return EffectTiming.ON_ATTACK if source == "attack" else EffectTiming.PASSIVE
    return EffectTiming.IMMEDIATE


def infer_effect_tags(raw_text: str) -> tuple[str, ...]:
    text = raw_text.lower()
    tags: list[str] = []

    def add(tag: str) -> None:
        if tag not in tags:
            tags.append(tag)

    for tag, pattern_group in _TAG_PATTERNS:
        if _contains_all(text, pattern_group):
            add(tag)
    if "search your deck" in text and ("pokemon" in text or "pokémon" in text):
        add("search_pokemon")
    if "search your deck" in text and ("basic pokemon" in text or "basic pokémon" in text):
        add("search_basic_pokemon")
    if ("basic pokemon" in text or "basic pokémon" in text) and "onto your bench" in text:
        add("bench_basic")
    if "shuffle your hand" in text or "discard your hand" in text:
        add("hand_refresh")
    if "discard" in text and ("pokemon tool" in text or "pokémon tool" in text):
        add("tool_removal")
    return tuple(tags)


def classify_effect(
    source_card_id: int,
    source_name: str,
    source_kind: str,
    raw_text: str,
) -> EffectDefinition:
    kind = infer_effect_kind(raw_text)
    return EffectDefinition(
        source_card_id=source_card_id,
        source_name=source_name,
        source_kind=source_kind,
        raw_text=raw_text,
        kind=kind,
        timing=infer_effect_timing(raw_text, source_kind),
        tags=infer_effect_tags(raw_text),
        confidence="inferred" if kind != EffectKind.UNKNOWN else "needs_review",
    )


def build_effect_catalog(cards) -> tuple[EffectDefinition, ...]:
    effects: list[EffectDefinition] = []
    for card in cards.values():
        effects.extend(card.effects)
        for attack in card.attacks:
            effects.extend(attack.effects)
    return tuple(effects)
