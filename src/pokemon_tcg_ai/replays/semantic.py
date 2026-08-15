"""Policy-independent semantic extraction for one replay episode.

Builds compact lake rows from CABT wire observations without changing any
policy behavior.  Decision alignment remains observation[t] + action[t+1].
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from pokemon_tcg_ai.actions import (
    AbilityOption,
    AttachOption,
    AttackOption,
    CardOption,
    DiscardOption,
    EnergyCardOption,
    EnergyOption,
    EvolveOption,
    LegalActionOption,
    NumberOption,
    PlayOption,
    SelectionPrompt,
    SkillOption,
    SpecialConditionOption,
    ToolCardOption,
    UnknownOption,
    parse_selection_prompt,
)
from pokemon_tcg_ai.arena.schedule import deck_fingerprint as submission_deck_fingerprint
from pokemon_tcg_ai.cabt_protocol import wire_value
from pokemon_tcg_ai.learning.contracts import canonical_fingerprint, canonical_json
from pokemon_tcg_ai.models import CardDefinition, CardInstance, PokemonInPlay
from pokemon_tcg_ai.observation import ParsedObservation, parse_observation
from pokemon_tcg_ai.replays.archetypes import classify_archetype
from pokemon_tcg_ai.replays.decisions import (
    _agent_metadata,
    _is_deck_action,
    _observation,
    _seat_entry,
    extract_decklists,
    first_player_seat,
    winner_seat_from_rewards,
)
from pokemon_tcg_ai.replays.lake_paths import EXTRACTION_VERSION
from pokemon_tcg_ai.replays.store import sha256_bytes

_ENUM_NAME = lambda value: (  # noqa: E731
    value.name if isinstance(value, Enum) else None
)


def exact_deck_fingerprint(deck: Sequence[int] | None) -> str | None:
    """Multiset fingerprint: sorted (card_id, count). Order-independent."""

    if deck is None:
        return None
    counts = Counter(int(card_id) for card_id in deck)
    payload = tuple(sorted(counts.items()))
    return hashlib.sha256(
        canonical_json(payload).encode("utf-8")
    ).hexdigest()


def _enum_or_raw(value: Any) -> dict[str, Any]:
    return {
        "name": _ENUM_NAME(value),
        "wire": wire_value(value) if value is not None else None,
    }


def _card_ref(card: CardInstance | None) -> dict[str, Any] | None:
    if card is None:
        return None
    return {
        "card_id": card.card_id,
        "serial": card.serial,
        "known": True,
    }


def _pokemon_ref(pokemon: PokemonInPlay | None) -> dict[str, Any] | None:
    if pokemon is None:
        return None
    return {
        "card_id": pokemon.card_id,
        "serial": pokemon.serial,
        "hp": pokemon.hp,
        "max_hp": pokemon.max_hp,
        "damage": pokemon.damage,
        "energy_count": pokemon.energy_count,
        "tool_count": len(pokemon.known_tools),
        "zone": pokemon.zone.value if pokemon.zone is not None else None,
        "index": pokemon.index,
    }


def serialize_option(
    option: LegalActionOption,
    *,
    decision_id: str,
    episode_id: str,
    seat: int,
    step_index: int,
    decision_seq: int,
) -> dict[str, Any]:
    """Flatten one legal option into a lake row with semantic identity fields."""

    row: dict[str, Any] = {
        "decision_id": decision_id,
        "episode_id": episode_id,
        "seat": seat,
        "step_index": step_index,
        "decision_seq": decision_seq,
        "choice_index": option.choice_index,
        "option_type": _enum_or_raw(option.option_type)["name"],
        "option_type_wire": _enum_or_raw(option.option_type)["wire"],
        "card_id": None,
        "serial": None,
        "owner_player": None,
        "source_area": None,
        "source_area_wire": None,
        "source_index": None,
        "target_area": None,
        "target_area_wire": None,
        "target_index": None,
        "attack_id": None,
        "tool_index": None,
        "energy_index": None,
        "energy_count": None,
        "number": None,
        "hand_index": None,
        "special_condition_type": None,
        "special_condition_type_wire": None,
        "unknown_reason": None,
        "issue_codes": tuple(issue.code for issue in option.issues),
    }

    if isinstance(option, NumberOption):
        row["number"] = option.number
    elif isinstance(option, CardOption):
        row["source_area"] = _ENUM_NAME(option.area)
        row["source_area_wire"] = wire_value(option.area)
        row["source_index"] = option.area_index
        row["owner_player"] = option.player_index
    elif isinstance(option, ToolCardOption):
        row["source_area"] = _ENUM_NAME(option.area)
        row["source_area_wire"] = wire_value(option.area)
        row["source_index"] = option.area_index
        row["owner_player"] = option.player_index
        row["tool_index"] = option.tool_index
    elif isinstance(option, EnergyCardOption):
        row["source_area"] = _ENUM_NAME(option.area)
        row["source_area_wire"] = wire_value(option.area)
        row["source_index"] = option.area_index
        row["owner_player"] = option.player_index
        row["energy_index"] = option.energy_index
    elif isinstance(option, EnergyOption):
        row["source_area"] = _ENUM_NAME(option.area)
        row["source_area_wire"] = wire_value(option.area)
        row["source_index"] = option.area_index
        row["owner_player"] = option.player_index
        row["energy_index"] = option.energy_index
        row["energy_count"] = option.count
    elif isinstance(option, PlayOption):
        row["hand_index"] = option.hand_index
    elif isinstance(option, AttachOption):
        row["source_area"] = _ENUM_NAME(option.card_area)
        row["source_area_wire"] = wire_value(option.card_area)
        row["source_index"] = option.card_index
        row["target_area"] = _ENUM_NAME(option.in_play_area)
        row["target_area_wire"] = wire_value(option.in_play_area)
        row["target_index"] = option.in_play_index
    elif isinstance(option, EvolveOption):
        row["source_area"] = _ENUM_NAME(option.evolution_area)
        row["source_area_wire"] = wire_value(option.evolution_area)
        row["source_index"] = option.evolution_index
        row["target_area"] = _ENUM_NAME(option.in_play_area)
        row["target_area_wire"] = wire_value(option.in_play_area)
        row["target_index"] = option.in_play_index
    elif isinstance(option, AbilityOption):
        row["source_area"] = _ENUM_NAME(option.area)
        row["source_area_wire"] = wire_value(option.area)
        row["source_index"] = option.area_index
    elif isinstance(option, DiscardOption):
        row["source_area"] = _ENUM_NAME(option.area)
        row["source_area_wire"] = wire_value(option.area)
        row["source_index"] = option.area_index
    elif isinstance(option, AttackOption):
        row["attack_id"] = option.attack_id
    elif isinstance(option, SkillOption):
        row["card_id"] = option.card_id
        row["serial"] = option.serial
    elif isinstance(option, SpecialConditionOption):
        row["special_condition_type"] = _ENUM_NAME(option.special_condition_type)
        row["special_condition_type_wire"] = wire_value(
            option.special_condition_type
        )
    elif isinstance(option, UnknownOption):
        row["unknown_reason"] = option.reason

    row["semantic_option_id"] = canonical_fingerprint(
        {
            "option_type": row["option_type_wire"],
            "card_id": row["card_id"],
            "serial": row["serial"],
            "owner_player": row["owner_player"],
            "source_area": row["source_area_wire"],
            "source_index": row["source_index"],
            "target_area": row["target_area_wire"],
            "target_index": row["target_index"],
            "attack_id": row["attack_id"],
            "tool_index": row["tool_index"],
            "energy_index": row["energy_index"],
            "energy_count": row["energy_count"],
            "number": row["number"],
            "hand_index": row["hand_index"],
            "special_condition_type": row["special_condition_type_wire"],
            "unknown_reason": row["unknown_reason"],
        }
    )
    return row


def _resolve_zone_card(
    parsed: ParsedObservation,
    area_wire: int | None,
    area_index: int | None,
    owner: int | None,
) -> CardInstance | PokemonInPlay | None:
    """Best-effort lookup of a runtime card from area coordinates."""

    if parsed.snapshot is None or area_wire is None or area_index is None:
        return None
    players = parsed.snapshot.players
    if owner not in (0, 1) or owner >= len(players):
        # Many options omit owner and are relative to the selecting/view player.
        owner = parsed.snapshot.view_player_index
        if owner is None:
            owner = parsed.snapshot.decision_player_index
    if owner not in (0, 1) or owner is None or owner >= len(players):
        return None
    player = players[owner]
    # AreaType: HAND=2 DISCARD=3 ACTIVE=4 BENCH=5 PRIZE=6
    if area_wire == 2 and player.hand is not None:
        if 0 <= area_index < len(player.hand):
            return player.hand[area_index]
    if area_wire == 3 and 0 <= area_index < len(player.discard):
        return player.discard[area_index]
    if area_wire == 4 and 0 <= area_index < len(player.active_slots):
        return player.active_slots[area_index]
    if area_wire == 5 and 0 <= area_index < len(player.bench):
        return player.bench[area_index]
    if area_wire == 6 and 0 <= area_index < len(player.prize):
        return player.prize[area_index]
    return None


def enrich_option_identities(
    option_row: dict[str, Any],
    parsed: ParsedObservation,
) -> dict[str, Any]:
    """Attach card_id/serial from the seat-visible snapshot when missing."""

    if option_row["card_id"] is not None:
        return option_row
    entity = _resolve_zone_card(
        parsed,
        option_row["source_area_wire"],
        option_row["source_index"],
        option_row["owner_player"],
    )
    if isinstance(entity, CardInstance):
        option_row["card_id"] = entity.card_id
        option_row["serial"] = entity.serial
    elif isinstance(entity, PokemonInPlay):
        option_row["card_id"] = entity.card_id
        option_row["serial"] = entity.serial
    # Recompute semantic id after enrichment.
    option_row["semantic_option_id"] = canonical_fingerprint(
        {
            "option_type": option_row["option_type_wire"],
            "card_id": option_row["card_id"],
            "serial": option_row["serial"],
            "owner_player": option_row["owner_player"],
            "source_area": option_row["source_area_wire"],
            "source_index": option_row["source_index"],
            "target_area": option_row["target_area_wire"],
            "target_index": option_row["target_index"],
            "attack_id": option_row["attack_id"],
            "tool_index": option_row["tool_index"],
            "energy_index": option_row["energy_index"],
            "energy_count": option_row["energy_count"],
            "number": option_row["number"],
            "hand_index": option_row["hand_index"],
            "special_condition_type": option_row["special_condition_type_wire"],
            "unknown_reason": option_row["unknown_reason"],
        }
    )
    return option_row


def actor_relative_state_summary(
    parsed: ParsedObservation,
    actor_seat: int,
) -> dict[str, Any]:
    """Compact actor/opponent public+private-visible summary for one seat."""

    snapshot = parsed.snapshot
    if snapshot is None or actor_seat not in (0, 1):
        return {
            "actor_seat": actor_seat,
            "available": False,
            "missing_reason": "no_snapshot",
            "actor": None,
            "opponent": {"hand_card_ids": None},
        }
    opponent_seat = 1 - actor_seat
    players = snapshot.players
    if len(players) < 2:
        return {
            "actor_seat": actor_seat,
            "available": False,
            "missing_reason": "invalid_player_count",
            "actor": None,
            "opponent": {"hand_card_ids": None},
        }
    actor = players[actor_seat]
    opponent = players[opponent_seat]
    summary = {
        "actor_seat": actor_seat,
        "available": True,
        "turn": snapshot.turn,
        "turn_player": snapshot.turn_player_index,
        "decision_player": snapshot.decision_player_index,
        "result_state": snapshot.result_state.value,
        "actor": {
            "prizes_left": actor.prizes_left,
            "hand_count": actor.hand_count,
            "hand_visible": actor.hand_visible,
            "deck_count": actor.deck_count,
            "discard_count": actor.discard_count,
            "bench_count": actor.bench_count,
            "active": _pokemon_ref(actor.active),
            "bench": [
                _pokemon_ref(pokemon) for pokemon in actor.visible_bench
            ],
            "hand_card_ids": [
                card.card_id for card in actor.hand_cards
            ],
        },
        "opponent": {
            "prizes_left": opponent.prizes_left,
            "hand_count": opponent.hand_count,
            "hand_visible": opponent.hand_visible,
            "deck_count": opponent.deck_count,
            "discard_count": opponent.discard_count,
            "bench_count": opponent.bench_count,
            "active": _pokemon_ref(opponent.active),
            "bench": [
                _pokemon_ref(pokemon) for pokemon in opponent.visible_bench
            ],
            # Never include opponent private hand identities even if present.
            "hand_card_ids": None,
        },
    }
    return summary


def state_fingerprints(summary: Mapping[str, Any]) -> dict[str, str | None]:
    if not summary.get("available"):
        return {"exact_state_fp": None, "coarse_state_fp": None}
    exact = canonical_fingerprint(summary)
    coarse_payload = {
        "turn": summary.get("turn"),
        "actor_prizes": summary["actor"]["prizes_left"],
        "opp_prizes": summary["opponent"]["prizes_left"],
        "actor_active_card": (summary["actor"]["active"] or {}).get("card_id"),
        "opp_active_card": (summary["opponent"]["active"] or {}).get("card_id"),
        "actor_bench_cards": [
            (row or {}).get("card_id") for row in summary["actor"]["bench"]
        ],
        "opp_bench_cards": [
            (row or {}).get("card_id") for row in summary["opponent"]["bench"]
        ],
        "actor_hand_count": summary["actor"]["hand_count"],
        "opp_hand_count": summary["opponent"]["hand_count"],
        "actor_deck_count": summary["actor"]["deck_count"],
        "opp_deck_count": summary["opponent"]["deck_count"],
    }
    return {
        "exact_state_fp": exact,
        "coarse_state_fp": canonical_fingerprint(coarse_payload),
    }


def decision_id_for(
    episode_id: str, seat: int, step_index: int, decision_seq: int
) -> str:
    return f"{episode_id}:{seat}:{step_index}:{decision_seq}"


@dataclass(frozen=True, kw_only=True)
class EpisodeExtraction:
    episode: dict[str, Any]
    seats: list[dict[str, Any]]
    decks: list[dict[str, Any]]
    deck_cards: list[dict[str, Any]]
    observations: list[dict[str, Any]]
    decisions: list[dict[str, Any]]
    options: list[dict[str, Any]]
    selections: list[dict[str, Any]]
    events: list[dict[str, Any]]
    transitions: list[dict[str, Any]]
    state_fingerprints: list[dict[str, Any]]
    quarantine: list[dict[str, Any]]


def _actor_visible_observation(
    observation: Mapping[str, Any],
    *,
    actor_seat: int,
) -> dict[str, Any]:
    """Persist a replayable actor-visible wire view without native tokens.

    CABT's opaque ``search_begin_input`` is intentionally omitted: it cannot
    be safely restored later and must not be mistaken for a durable native
    search state.  Renderer-only fields are excluded after preserving the
    event logs that are required to rebuild actor-local public knowledge.
    """

    # Replay observations are JSON-compatible wire mappings. Canonical JSON
    # both deep-copies the payload and makes later storage deterministic.
    payload = json.loads(canonical_json(observation))
    if not isinstance(payload, dict):
        return {}
    payload.pop("search_begin_input", None)
    for key in ("visualize", "visualization", "renderer"):
        payload.pop(key, None)

    current = payload.get("current")
    if isinstance(current, dict):
        players = current.get("players")
        if isinstance(players, list):
            for index, player in enumerate(players):
                if index == actor_seat or not isinstance(player, dict):
                    continue
                # An actor's stored view may retain opponent counts but never
                # opponent hidden card identities.
                player["hand"] = None
    return payload


def _prompt_meta(prompt: SelectionPrompt | None) -> dict[str, Any]:
    if prompt is None:
        return {
            "select_type": None,
            "select_type_wire": None,
            "select_context": None,
            "select_context_wire": None,
            "min_count": None,
            "max_count": None,
            "option_count": 0,
            "prompt_state": None,
            "context_card_id": None,
            "context_card_serial": None,
            "effect_present": False,
            "unknown_select_type": False,
            "unknown_select_context": False,
            "prompt_issue_codes": (),
        }
    context_card = prompt.context_card or {}
    return {
        "select_type": _ENUM_NAME(prompt.select_type),
        "select_type_wire": wire_value(prompt.select_type),
        "select_context": _ENUM_NAME(prompt.context),
        "select_context_wire": wire_value(prompt.context),
        "min_count": prompt.min_count,
        "max_count": prompt.max_count,
        "option_count": len(prompt.options),
        "prompt_state": prompt.state.value,
        "context_card_id": context_card.get("cardId"),
        "context_card_serial": context_card.get("serial"),
        "effect_present": prompt.effect is not None,
        "unknown_select_type": not prompt.is_known_type,
        "unknown_select_context": not prompt.is_known_context,
        "prompt_issue_codes": tuple(issue.code for issue in prompt.issues),
    }


def extract_episode(
    episode_id: str,
    document: Mapping[str, Any] | None,
    *,
    date: str,
    source_zip: str,
    source_zip_sha256: str,
    payload: bytes | None = None,
    cards: Mapping[int, CardDefinition] | None = None,
    definition_index: Any = None,
) -> EpisodeExtraction:
    """Extract one episode into lake table rows; quarantine on hard failure."""

    quarantine: list[dict[str, Any]] = []
    content_sha = sha256_bytes(payload) if payload is not None else None
    if document is None:
        quarantine.append(
            {
                "episode_id": str(episode_id),
                "date": date,
                "source_zip": source_zip,
                "source_zip_sha256": source_zip_sha256,
                "content_sha256": content_sha,
                "reason": "malformed_json_or_non_object",
                "extraction_version": EXTRACTION_VERSION,
            }
        )
        return EpisodeExtraction(
            episode={},
            seats=[],
            decks=[],
            deck_cards=[],
            observations=[],
            decisions=[],
            options=[],
            selections=[],
            events=[],
            transitions=[],
            state_fingerprints=[],
            quarantine=quarantine,
        )

    try:
        return _extract_episode_body(
            episode_id=str(episode_id),
            document=document,
            date=date,
            source_zip=source_zip,
            source_zip_sha256=source_zip_sha256,
            content_sha=content_sha,
            cards=cards,
            definition_index=definition_index,
            quarantine=quarantine,
        )
    except Exception as exc:  # noqa: BLE001 - quarantine, do not abort shard
        quarantine.append(
            {
                "episode_id": str(episode_id),
                "date": date,
                "source_zip": source_zip,
                "source_zip_sha256": source_zip_sha256,
                "content_sha256": content_sha,
                "reason": "extraction_exception",
                "detail": f"{type(exc).__name__}: {exc}",
                "extraction_version": EXTRACTION_VERSION,
            }
        )
        return EpisodeExtraction(
            episode={},
            seats=[],
            decks=[],
            deck_cards=[],
            observations=[],
            decisions=[],
            options=[],
            selections=[],
            events=[],
            transitions=[],
            state_fingerprints=[],
            quarantine=quarantine,
        )


def _extract_episode_body(
    *,
    episode_id: str,
    document: Mapping[str, Any],
    date: str,
    source_zip: str,
    source_zip_sha256: str,
    content_sha: str | None,
    cards: Mapping[int, CardDefinition] | None,
    definition_index: Any,
    quarantine: list[dict[str, Any]],
) -> EpisodeExtraction:
    steps = document.get("steps")
    steps = steps if isinstance(steps, Sequence) else ()
    rewards = document.get("rewards")
    rewards = rewards if isinstance(rewards, Sequence) else ()
    agents = _agent_metadata(document)
    deck_0, deck_1 = extract_decklists(steps)
    decks_by_seat = {0: deck_0, 1: deck_1}
    winner = winner_seat_from_rewards(rewards)
    first_player = first_player_seat(steps)
    configuration = document.get("configuration")
    step_limit = None
    if isinstance(configuration, Mapping):
        raw_limit = configuration.get("episodeSteps")
        if isinstance(raw_limit, int) and not isinstance(raw_limit, bool):
            step_limit = raw_limit

    unknown_cards = 0
    for deck in (deck_0, deck_1):
        if deck is None or cards is None:
            continue
        unknown_cards += sum(1 for card_id in deck if card_id not in cards)

    seats_rows: list[dict[str, Any]] = []
    decks_rows: list[dict[str, Any]] = []
    deck_card_rows: list[dict[str, Any]] = []
    for seat in (0, 1):
        agent = agents[seat] if seat < len(agents) else {}
        deck = decks_by_seat[seat]
        exact_fp = exact_deck_fingerprint(deck)
        submission_fp = (
            submission_deck_fingerprint(deck) if deck is not None else None
        )
        archetype = (
            classify_archetype(deck, cards)
            if cards is not None
            else None
        )
        seats_rows.append(
            {
                "episode_id": episode_id,
                "date": date,
                "seat": seat,
                "team_name": agent.get("team_name"),
                "submission_id": agent.get("submission_id"),
                "team_id": agent.get("team_id"),
                "initial_score": agent.get("initial_score"),
                "updated_score": agent.get("updated_score"),
                "reward": (
                    float(rewards[seat])
                    if seat < len(rewards) and rewards[seat] is not None
                    else None
                ),
                "is_winner": None if winner is None else seat == winner,
                "went_first": (
                    None if first_player is None else seat == first_player
                ),
                "exact_deck_fingerprint": exact_fp,
                "submission_deck_fingerprint": submission_fp,
                "archetype": archetype,
                "deck_missing": deck is None,
            }
        )
        if deck is not None and exact_fp is not None:
            decks_rows.append(
                {
                    "exact_deck_fingerprint": exact_fp,
                    "submission_deck_fingerprint": submission_fp,
                    "card_count": len(deck),
                    "unique_cards": len(set(deck)),
                    "archetype": archetype,
                    "extraction_version": EXTRACTION_VERSION,
                }
            )
            for card_id, count in sorted(Counter(deck).items()):
                deck_card_rows.append(
                    {
                        "exact_deck_fingerprint": exact_fp,
                        "card_id": int(card_id),
                        "count": int(count),
                        "known_card": cards is None or card_id in cards,
                    }
                )

    decisions: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    options: list[dict[str, Any]] = []
    selections: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    transitions: list[dict[str, Any]] = []
    fingerprints: list[dict[str, Any]] = []
    decision_seq_by_seat = [0, 0]
    last_decision_id_by_seat: list[str | None] = [None, None]
    last_step_index_by_seat: list[int | None] = [None, None]
    parse_error_count = 0
    has_search_begin = False
    missing_rewards = len(rewards) != 2
    unfinished = False

    for step_index in range(len(steps) - 1):
        for seat in (0, 1):
            entry = _seat_entry(steps[step_index], seat)
            observation = _observation(entry)
            select = observation.get("select")
            if not isinstance(select, Mapping):
                continue
            following = _seat_entry(steps[step_index + 1], seat)
            action = following.get("action") if following else None
            if (
                not isinstance(action, Sequence)
                or isinstance(action, (str, bytes))
                or not action
                or _is_deck_action(action)
            ):
                continue
            try:
                chosen = tuple(int(value) for value in action)
            except (TypeError, ValueError):
                quarantine.append(
                    {
                        "episode_id": episode_id,
                        "date": date,
                        "seat": seat,
                        "step_index": step_index,
                        "reason": "non_integer_action",
                        "extraction_version": EXTRACTION_VERSION,
                    }
                )
                continue

            try:
                parsed = parse_observation(
                    observation,
                    cards,
                    definition_index=definition_index,
                )
            except Exception as exc:  # noqa: BLE001
                parse_error_count += 1
                # Fall back to prompt-only parse so options are not lost.
                parsed = None
                prompt = parse_selection_prompt(observation)
                quarantine.append(
                    {
                        "episode_id": episode_id,
                        "date": date,
                        "seat": seat,
                        "step_index": step_index,
                        "reason": "observation_parse_exception",
                        "detail": f"{type(exc).__name__}: {exc}",
                        "extraction_version": EXTRACTION_VERSION,
                    }
                )
            else:
                prompt = parsed.prompt
                if parsed.search_begin_input:
                    has_search_begin = True
                for issue in parsed.issues:
                    if issue.severity.value == "error":
                        parse_error_count += 1

            decision_seq = decision_seq_by_seat[seat]
            decision_seq_by_seat[seat] += 1
            decision_id = decision_id_for(
                episode_id, seat, step_index, decision_seq
            )
            prompt_meta = _prompt_meta(prompt)
            option_count = prompt_meta["option_count"]
            chosen_in_range = all(
                0 <= index < option_count for index in chosen
            )
            selection_issues = ()
            if prompt is not None:
                selection_issues = tuple(
                    issue.code for issue in prompt.validate_selection(chosen)
                )

            state_summary = (
                actor_relative_state_summary(parsed, seat)
                if parsed is not None
                else {
                    "actor_seat": seat,
                    "available": False,
                    "missing_reason": "parse_failed",
                    "actor": None,
                    "opponent": {"hand_card_ids": None},
                }
            )
            fps = state_fingerprints(state_summary)
            fingerprints.append(
                {
                    "decision_id": decision_id,
                    "episode_id": episode_id,
                    "seat": seat,
                    "step_index": step_index,
                    "exact_state_fp": fps["exact_state_fp"],
                    "coarse_state_fp": fps["coarse_state_fp"],
                }
            )

            if parsed is not None:
                for event in parsed.events:
                    events.append(
                        {
                            "decision_id": decision_id,
                            "episode_id": episode_id,
                            "seat": seat,
                            "step_index": step_index,
                            "sequence_index": getattr(
                                event, "sequence_index", None
                            ),
                            "event_type": type(event).__name__,
                            "visibility": getattr(
                                getattr(event, "visibility", None),
                                "value",
                                None,
                            ),
                            "evidence_kind": getattr(
                                getattr(event, "evidence", None),
                                "value",
                                None,
                            ),
                        }
                    )

            legal_options = prompt.options if prompt is not None else ()
            for option in legal_options:
                option_row = serialize_option(
                    option,
                    decision_id=decision_id,
                    episode_id=episode_id,
                    seat=seat,
                    step_index=step_index,
                    decision_seq=decision_seq,
                )
                if parsed is not None:
                    option_row = enrich_option_identities(option_row, parsed)
                options.append(option_row)

            chosen_semantic_ids = []
            for index in chosen:
                if 0 <= index < len(legal_options):
                    # Find matching serialized option for this choice index.
                    match = next(
                        (
                            row
                            for row in options[::-1]
                            if row["decision_id"] == decision_id
                            and row["choice_index"] == index
                        ),
                        None,
                    )
                    chosen_semantic_ids.append(
                        None if match is None else match["semantic_option_id"]
                    )
                else:
                    chosen_semantic_ids.append(None)

            forced = option_count <= 1 or (
                prompt is not None
                and prompt.min_count is not None
                and prompt.max_count is not None
                and prompt.min_count == prompt.max_count == option_count
            )
            current = observation.get("current")
            turn = (
                current.get("turn")
                if isinstance(current, Mapping)
                else None
            )
            decisions.append(
                {
                    "decision_id": decision_id,
                    "episode_id": episode_id,
                    "date": date,
                    "seat": seat,
                    "step_index": step_index,
                    "decision_seq": decision_seq,
                    "turn": turn if isinstance(turn, int) else None,
                    **prompt_meta,
                    "chosen_indices": list(chosen),
                    "chosen_count": len(chosen),
                    "chosen_in_range": chosen_in_range,
                    "selection_valid": len(selection_issues) == 0,
                    "selection_issue_codes": list(selection_issues),
                    "chosen_semantic_option_ids": chosen_semantic_ids,
                    "forced_decision": bool(forced),
                    "has_search_begin_input": bool(
                        parsed.search_begin_input
                        if parsed is not None
                        else observation.get("search_begin_input")
                    ),
                    "search_begin_input_present": bool(
                        (
                            parsed.search_begin_input
                            if parsed is not None
                            else observation.get("search_begin_input")
                        )
                    ),
                    "actor_state_json": canonical_json(state_summary),
                    "exact_state_fp": fps["exact_state_fp"],
                    "coarse_state_fp": fps["coarse_state_fp"],
                    "observation_issue_codes": (
                        [issue.code for issue in parsed.issues]
                        if parsed is not None
                        else ["observation_parse_exception"]
                    ),
                    "extraction_version": EXTRACTION_VERSION,
                }
            )
            actor_visible_observation = _actor_visible_observation(
                observation,
                actor_seat=seat,
            )
            observations.append(
                {
                    "observation_id": decision_id,
                    "decision_id": decision_id,
                    "episode_id": episode_id,
                    "date": date,
                    "seat": seat,
                    "step_index": step_index,
                    "decision_seq": decision_seq,
                    "observation_json": canonical_json(actor_visible_observation),
                    "observation_fingerprint": canonical_fingerprint(
                        actor_visible_observation
                    ),
                    "has_search_begin_input": bool(
                        parsed.search_begin_input
                        if parsed is not None
                        else observation.get("search_begin_input")
                    ),
                    "extraction_version": EXTRACTION_VERSION,
                }
            )
            selections.append(
                {
                    "decision_id": decision_id,
                    "episode_id": episode_id,
                    "seat": seat,
                    "step_index": step_index,
                    "chosen_indices": list(chosen),
                    "chosen_semantic_option_ids": chosen_semantic_ids,
                    "chosen_in_range": chosen_in_range,
                    "selection_valid": len(selection_issues) == 0,
                    "selection_issue_codes": list(selection_issues),
                }
            )
            prev = last_decision_id_by_seat[seat]
            prev_step = last_step_index_by_seat[seat]
            if prev is not None:
                transitions.append(
                    {
                        "episode_id": episode_id,
                        "seat": seat,
                        "from_decision_id": prev,
                        "to_decision_id": decision_id,
                        "from_step_index": prev_step,
                        "to_step_index": step_index,
                    }
                )
            last_decision_id_by_seat[seat] = decision_id
            last_step_index_by_seat[seat] = step_index

    # Terminal / unfinished diagnostics from final seat statuses.
    if steps:
        final = steps[-1]
        statuses = []
        for seat in (0, 1):
            entry = _seat_entry(final, seat)
            if entry is not None:
                statuses.append(entry.get("status"))
        # CABT commonly uses DONE; treat other non-null statuses as unfinished.
        unfinished = any(
            isinstance(status, str)
            and status.upper() not in {"DONE", "FINISHED"}
            for status in statuses
            if status is not None
        )

    finish_reason = None
    if winner is not None:
        finish_reason = "decisive"
    elif not missing_rewards:
        finish_reason = "draw_or_zero"
    if step_limit is not None and len(steps) >= step_limit:
        finish_reason = "episode_step_limit"

    episode_row = {
        "episode_id": episode_id,
        "date": date,
        "source_zip": source_zip,
        "source_zip_sha256": source_zip_sha256,
        "content_sha256": content_sha,
        "extraction_version": EXTRACTION_VERSION,
        "schema_version": document.get("schema_version"),
        "module_version": document.get("module_version"),
        "step_count": len(steps),
        "step_limit": step_limit,
        "reward_0": float(rewards[0]) if len(rewards) > 0 and rewards[0] is not None else None,
        "reward_1": float(rewards[1]) if len(rewards) > 1 and rewards[1] is not None else None,
        "winner_seat": winner,
        "first_player_seat": first_player,
        "missing_rewards": missing_rewards,
        "missing_deck_0": deck_0 is None,
        "missing_deck_1": deck_1 is None,
        "missing_first_player": first_player is None,
        "unknown_card_count": unknown_cards,
        "decision_count_0": decision_seq_by_seat[0],
        "decision_count_1": decision_seq_by_seat[1],
        "decision_count_total": sum(decision_seq_by_seat),
        "parse_error_count": parse_error_count,
        "has_search_begin_input": has_search_begin,
        "unfinished": unfinished,
        "finish_reason": finish_reason,
        "exact_deck_fingerprint_0": exact_deck_fingerprint(deck_0),
        "exact_deck_fingerprint_1": exact_deck_fingerprint(deck_1),
    }

    return EpisodeExtraction(
        episode=episode_row,
        seats=seats_rows,
        decks=decks_rows,
        deck_cards=deck_card_rows,
        observations=observations,
        decisions=decisions,
        options=options,
        selections=selections,
        events=events,
        transitions=transitions,
        state_fingerprints=fingerprints,
        quarantine=quarantine,
    )


def content_fingerprint_rows(rows: Sequence[Mapping[str, Any]]) -> str:
    """Stable fingerprint over a list of row mappings."""

    return canonical_fingerprint(list(rows))


__all__ = [
    "EpisodeExtraction",
    "actor_relative_state_summary",
    "content_fingerprint_rows",
    "decision_id_for",
    "enrich_option_identities",
    "exact_deck_fingerprint",
    "extract_episode",
    "serialize_option",
    "state_fingerprints",
]
