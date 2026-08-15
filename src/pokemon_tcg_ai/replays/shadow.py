"""Versioned offline shadowing of the unchanged heuristic on lake observations."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from pokemon_tcg_ai.card_db import build_card_definition_index, load_card_db
from pokemon_tcg_ai.heuristics import (
    PublicKnowledgeState,
    build_deck_profile,
    run_heuristic_baseline,
)
from pokemon_tcg_ai.links import build_definition_link_index
from pokemon_tcg_ai.models import PlayerIndex
from pokemon_tcg_ai.observation import parse_observation
from pokemon_tcg_ai.replays.lake_paths import SHADOW_ROOT, SHADOW_TRACE_VERSION
from pokemon_tcg_ai.replays.lake_write import atomic_write_parquet


def _deck_lists(deck_cards: pd.DataFrame) -> dict[str, list[int]]:
    """Expand fingerprint inventories to card-id multisets.

    ``deck_cards`` is date-partitioned, so the same fingerprint can appear once
    per date with identical ``(card_id, count)`` rows. Collapse those duplicates
    before expanding or ``build_deck_profile`` sees 38×/59× inflated decks.
    """
    lists: dict[str, list[int]] = {}
    for fingerprint, group in deck_cards.groupby("exact_deck_fingerprint"):
        collapsed = (
            group.groupby("card_id", as_index=False)["count"].max()
            if "count" in group.columns
            else group.drop_duplicates(subset=["card_id"])
        )
        cards: list[int] = []
        for row in collapsed.itertuples(index=False):
            count = int(getattr(row, "count", 1))
            cards.extend([int(row.card_id)] * count)
        lists[str(fingerprint)] = cards
    return lists


def _semantic_for_indices(
    options: pd.DataFrame,
    decision_id: str,
    indices: tuple[int, ...],
) -> tuple[str | None, ...]:
    relevant = options[options["decision_id"] == decision_id]
    by_index = {
        int(row.choice_index): row.semantic_option_id
        for row in relevant.itertuples(index=False)
    }
    return tuple(by_index.get(index) for index in indices)


def shadow_heuristic(
    observations: pd.DataFrame,
    decisions: pd.DataFrame,
    options: pd.DataFrame,
    seats: pd.DataFrame,
    deck_cards: pd.DataFrame,
    *,
    card_db_path: Path = Path("data/EN_Card_Data.csv"),
    include_forced: bool = False,
    max_rows: int | None = None,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> pd.DataFrame:
    """Run stateful shadow trajectories without changing policy behavior.

    ``max_rows`` stops after that many shadowed decisions (whole trajectories
    are still processed, so the cap is a floor, not an exact count).
    ``on_progress`` is called with ``(episode_id, seat, rows_so_far)`` after
    each finished trajectory.
    """

    cards = load_card_db(card_db_path)
    definitions = build_card_definition_index(cards)
    definition_links = build_definition_link_index(cards)
    decks = _deck_lists(deck_cards)
    observation_by_id = observations.set_index("decision_id")
    seat_by_key = seats.set_index(["episode_id", "seat"])
    rows: list[dict[str, Any]] = []

    ordered = decisions.sort_values(["episode_id", "seat", "decision_seq"])
    for (episode_id, seat), trajectory in ordered.groupby(["episode_id", "seat"]):
        try:
            seat_row = seat_by_key.loc[(episode_id, seat)]
        except KeyError:
            continue
        own_fp = str(seat_row.get("exact_deck_fingerprint"))
        opp_key = (episode_id, 1 - int(seat))
        try:
            opp_fp = str(seat_by_key.loc[opp_key].get("exact_deck_fingerprint"))
        except KeyError:
            opp_fp = ""
        if own_fp not in decks:
            continue
        try:
            own_profile = build_deck_profile(decks[own_fp], definitions)
            opp_profile = (
                build_deck_profile(decks[opp_fp], definitions)
                if opp_fp in decks
                else None
            )
        except Exception as exc:
            # Invalid/corrupt inventories must not abort the whole date shard.
            rows.append(
                {
                    "decision_id": f"{episode_id}:{seat}:deck_profile",
                    "episode_id": episode_id,
                    "seat": int(seat),
                    "decision_seq": -1,
                    "shadow_version": SHADOW_TRACE_VERSION,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        knowledge = PublicKnowledgeState.empty(f"{episode_id}:{seat}")
        for decision in trajectory.itertuples(index=False):
            if not include_forced and bool(getattr(decision, "forced_decision", False)):
                continue
            if decision.decision_id not in observation_by_id.index:
                continue
            raw = observation_by_id.loc[decision.decision_id].observation_json
            try:
                parsed = parse_observation(
                    json.loads(raw),
                    cards,
                    definition_index=definition_links,
                )
                knowledge = knowledge.update(
                    parsed,
                    observation_id=str(decision.decision_id),
                )
                result = run_heuristic_baseline(
                    parsed,
                    definitions=definitions,
                    controlled_deck_profile=own_profile,
                    root_player=PlayerIndex(int(seat)),
                    public_knowledge=knowledge,
                    actor_deck_profile=own_profile,
                    opponent_deck_profile=opp_profile,
                    trace_id=f"shadow:{decision.decision_id}",
                )
                recorded_indices = tuple(int(x) for x in decision.chosen_indices)
                recorded_in_generated = any(
                    candidate.selected_indices == recorded_indices
                    for candidate in result.generated_candidates
                )
                recorded_in_retained = any(
                    candidate.selected_indices == recorded_indices
                    for candidate in result.retained_candidates
                )
                chosen_semantics = _semantic_for_indices(
                    options,
                    str(decision.decision_id),
                    tuple(result.selected_indices),
                )
                recorded_semantics = tuple(
                    decision.chosen_semantic_option_ids or ()
                )
                trace = (
                    result.decision_trace.to_data()
                    if result.decision_trace is not None
                    else None
                )
                rows.append(
                    {
                        "decision_id": decision.decision_id,
                        "episode_id": episode_id,
                        "seat": int(seat),
                        "decision_seq": int(decision.decision_seq),
                        "select_type": decision.select_type,
                        "select_context": decision.select_context,
                        "recorded_indices": list(recorded_indices),
                        "heuristic_indices": list(result.selected_indices),
                        "recorded_semantic_option_ids": list(recorded_semantics),
                        "heuristic_semantic_option_ids": list(chosen_semantics),
                        "semantic_agreement": recorded_semantics == chosen_semantics,
                        "exact_agreement": recorded_indices
                        == tuple(result.selected_indices),
                        "recorded_candidate_generated": recorded_in_generated,
                        "recorded_candidate_retained": recorded_in_retained,
                        "generated_candidate_count": len(result.generated_candidates),
                        "retained_candidate_count": len(result.retained_candidates),
                        "heuristic_trace_json": json.dumps(
                            trace, sort_keys=True
                        )
                        if trace is not None
                        else None,
                        "shadow_version": SHADOW_TRACE_VERSION,
                        "status": "completed",
                    }
                )
            except Exception as exc:  # diagnostics belong in the output
                rows.append(
                    {
                        "decision_id": decision.decision_id,
                        "episode_id": episode_id,
                        "seat": int(seat),
                        "decision_seq": int(decision.decision_seq),
                        "select_type": decision.select_type,
                        "select_context": decision.select_context,
                        "shadow_version": SHADOW_TRACE_VERSION,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        if on_progress is not None:
            on_progress(str(episode_id), int(seat), len(rows))
        if max_rows is not None and len(rows) >= max_rows:
            break
    return pd.DataFrame(rows)


def write_shadow(
    rows: pd.DataFrame,
    *,
    root: Path = SHADOW_ROOT,
) -> Path:
    """Atomically publish a policy-versioned shadow shard."""

    path = root / "shadow-date=derived" / "heuristic-shadow.parquet"
    atomic_write_parquet(rows, path)
    return path


def shadow_summary(rows: pd.DataFrame) -> dict[str, Any]:
    completed = rows[rows["status"] == "completed"]
    counts = Counter(completed.get("select_type", []))
    return {
        "report_version": "replay-heuristic-shadow-report.v1",
        "shadow_version": SHADOW_TRACE_VERSION,
        "rows": len(rows),
        "completed": len(completed),
        "failed": int((rows["status"] == "failed").sum()),
        "candidate_generation_recall": float(
            completed.get(
                "recorded_candidate_generated", pd.Series(dtype=bool)
            ).mean()
        )
        if len(completed)
        else None,
        "candidate_retention_recall": float(
            completed.get(
                "recorded_candidate_retained", pd.Series(dtype=bool)
            ).mean()
        )
        if len(completed)
        else None,
        "semantic_agreement": float(
            completed.get("semantic_agreement", pd.Series(dtype=bool)).mean()
        )
        if len(completed)
        else None,
        "exact_agreement": float(
            completed.get("exact_agreement", pd.Series(dtype=bool)).mean()
        )
        if len(completed)
        else None,
        "by_select_type": dict(sorted(counts.items())),
    }


__all__ = ["shadow_heuristic", "shadow_summary", "write_shadow"]
