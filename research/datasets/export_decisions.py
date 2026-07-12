"""Replay -> training-dataset exporter (roadmap Iteration 4, schema E.9).

Reconstructs BOTH seats' decisions from ``replay.json`` through the same
``DecisionEncoder`` the live agent uses, joins the immutable game/outcome
table on ``game_id``, and emits dense feature rows under a frozen feature-set
manifest. The joint encoder is rebuilt FROM the manifest's serialized
expression trees, so datasets stay reproducible even after
``INTERACTION_SPECS`` evolves in code.

Continuous online==offline gate: with ``verify_against_traces=True`` every
battle that has live trace-v2 records is cross-checked feature-by-feature
(and chosen-action) against the offline reconstruction; any mismatch aborts
the export. This runs at every export, not just in CI.

Output is deterministic (sorted battles, gzip mtime=0) so re-exporting the
same inputs yields byte-identical shards — pinned by the dataset manifest's
``output_sha256``.
"""

from __future__ import annotations

import gzip
import io
import json
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pokemon_tcg_ai.feature_schema import feature_set_id as manifest_id
from pokemon_tcg_ai.features_joint import InteractionSpec, JointFeatureEncoder
from pokemon_tcg_ai.features_registry import VectorSpec
from pokemon_tcg_ai.policies import DecisionEncoder

from research.stores.game_store import file_sha256, games_by_id
from research.stores.trace_v2 import read_decisions


DATASET_SCHEMA_VERSION = 1


def deck_family_from_source(source: str | None) -> str:
    """Stable deck-family key from a deck source path."""
    if not source:
        return "unknown"
    stem = Path(str(source)).stem
    if stem == "deck":  # kaggle_agents/<agent>/deck.csv
        return Path(str(source)).parent.name
    stem = re.sub(r"^(quality|coverage)_\d+_", "", stem)
    return stem or "unknown"


def joint_encoder_from_manifest(manifest: Mapping[str, Any]) -> JointFeatureEncoder:
    """Rebuild the joint encoder from the manifest — the manifest is
    authoritative, not the current code's INTERACTION_SPECS."""
    specs = tuple(
        InteractionSpec(
            name=entry["name"],
            expr=entry["expr"],
            classification=entry["classification"],
            limitations=entry.get("limitations", ""),
        )
        for entry in manifest["interactions"]
    )
    action_names = tuple(entry["name"] for entry in manifest["action"])
    return JointFeatureEncoder(action_names, specs)


def _read_replay(battle_dir: Path) -> dict | None:
    for name in ("replay.json", "replay.json.gz"):
        path = battle_dir / name
        if path.exists():
            if name.endswith(".gz"):
                with gzip.open(path, "rt", encoding="utf-8") as handle:
                    return json.load(handle)
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def _seat_outcome(winner: str, winner_reason: str, seat: int) -> dict[str, Any]:
    me, them = (f"p{seat}", f"p{1 - seat}")
    if winner == me:
        result = "clean_win"
    elif winner == them:
        result = "clean_loss"
    elif winner == "draw":
        result = "draw"
    elif winner == f"{me}_error_win":
        result = "opponent_error"
    elif winner == f"{them}_error_win":
        result = "our_error"
    else:
        result = "unknown"
    adjudicated = winner_reason != "reward"
    return {
        "result": result,
        "winner": winner,
        "winner_reason": winner_reason,
        "adjudicated": adjudicated,
        # Outcome-derived labels must exclude adjudicated/unknown games (H8).
        "usable_for_outcome_labels": (not adjudicated) and result in {"clean_win", "clean_loss", "draw"},
    }


@dataclass
class ExportStats:
    rows: int = 0
    games: int = 0
    skipped_unparseable: int = 0
    verified_decisions: int = 0
    composition: Counter = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.composition is None:
            self.composition = Counter()


class DecisionExporter:
    def __init__(
        self,
        cards: Mapping[int, Any],
        manifest: Mapping[str, Any],
    ) -> None:
        self.manifest = manifest
        self.feature_set_id = manifest_id(manifest)
        state_names = tuple(entry["name"] for entry in manifest["state"])
        action_names = tuple(entry["name"] for entry in manifest["action"])
        self.encoder = DecisionEncoder(
            VectorSpec(state_names, action_names),
            cards,
            joint_encoder=joint_encoder_from_manifest(manifest),
        )

    def export_run(
        self,
        run_dir: Path,
        verify_against_traces: bool = True,
        run_label: str | None = None,
    ) -> tuple[Iterator[dict], ExportStats]:
        """``run_label`` must be unique across all runs in one dataset —
        recorded game_ids use only the run dir basename, which can collide
        across nested run layouts (callers pass a path-derived label)."""
        games = games_by_id(run_dir / "games.jsonl")
        label = run_label or run_dir.name
        stats = ExportStats()

        def rows() -> Iterator[dict]:
            for battle_dir in sorted(run_dir.glob("battle_*")):
                recorded_id = f"{run_dir.name}:{battle_dir.name}"
                game = games.get(recorded_id)
                if game is None:
                    continue
                replay = _read_replay(battle_dir)
                if replay is None:
                    continue
                stats.games += 1
                traces = (
                    self._load_traces(battle_dir) if verify_against_traces else {}
                )
                game_id = f"{label}:{battle_dir.name}"
                yield from self._export_game(game_id, game, replay, traces, stats)

        return rows(), stats

    def _load_traces(self, battle_dir: Path) -> dict[tuple[int, int], dict]:
        by_key: dict[tuple[int, int], dict] = {}
        for seat in (0, 1):
            path = battle_dir / f"p{seat}_trace_v2.jsonl.gz"
            if not path.exists():
                continue
            for record in read_decisions(path):
                by_key[(seat, int(record["decision_ordinal"]))] = record
        return by_key

    def _export_game(
        self,
        game_id: str,
        game: Mapping[str, Any],
        replay: Mapping[str, Any],
        traces: Mapping[tuple[int, int], dict],
        stats: ExportStats,
    ) -> Iterator[dict]:
        seats = game.get("seats") or {}
        ordinals = {0: 0, 1: 0}
        steps = replay.get("steps") or []
        for step_index, step in enumerate(steps):
            for seat, agent_state in enumerate(step):
                # A decision = the agent is ACTIVE on a select-bearing
                # observation. Kaggle replays record the agent's answer at
                # the NEXT step (verified against live trace-v2 ordinals:
                # steps[t+1][seat].action responds to steps[t][seat].obs).
                if agent_state.get("status") != "ACTIVE":
                    continue
                obs = agent_state.get("observation") or {}
                select = obs.get("select")
                if not isinstance(select, Mapping) or not select.get("option"):
                    continue
                if int(select.get("maxCount") or 0) <= 0:
                    continue
                if step_index + 1 >= len(steps):
                    stats.skipped_unparseable += 1
                    continue
                action = steps[step_index + 1][seat].get("action")
                if not isinstance(action, list):
                    continue
                enc = self.encoder.encode(obs)
                if enc is None:
                    stats.skipped_unparseable += 1
                    continue
                ordinal = ordinals[seat]
                ordinals[seat] += 1

                trace = traces.get((seat, ordinal))
                behavior_scores = None
                behavior_probabilities = None
                behavior_sampler = None
                if trace is not None:
                    self._verify_against_trace(game_id, seat, ordinal, enc, action, trace)
                    stats.verified_decisions += 1
                    # Behavior-policy evidence (position-aligned; alignment is
                    # guaranteed by the identity-digest verification above).
                    # Equal scores encode the behavior policy's tie set —
                    # the input to tie-aware pair construction (D.1).
                    behavior_scores = [option["score"] for option in trace["options"]]
                    behavior_probabilities = trace["selection"].get("probabilities")
                    behavior_sampler = trace["selection"].get("sampler")

                seat_info = seats.get(str(seat)) or {}
                opp_info = seats.get(str(1 - seat)) or {}
                deck_family = deck_family_from_source(seat_info.get("deck_source"))
                behavior_policy = seat_info.get("policy", "unknown")
                chosen_kinds = sorted(
                    {
                        option.kind.value
                        for option in enc.options
                        if option.index in set(action)
                    }
                )
                option_bucket = _bucket(len(enc.options))
                stats.rows += 1
                stats.composition[
                    (
                        enc.context_key,
                        option_bucket,
                        behavior_policy,
                        deck_family,
                        ",".join(chosen_kinds) or "none",
                    )
                ] += 1

                yield {
                    "dataset_schema": DATASET_SCHEMA_VERSION,
                    "decision_id": f"{game_id}:{seat}:{ordinal}",
                    "game_id": game_id,
                    "seat": seat,
                    "turn": enc.turn,
                    "decision_ordinal": ordinal,
                    "context_key": enc.context_key,
                    "select_header": {
                        "type": select.get("type"),
                        "context": select.get("context"),
                        "max_count": int(select.get("maxCount") or 0),
                        "min_count": int(select.get("minCount") or 0),
                    },
                    "features": {
                        "feature_set_id": self.feature_set_id,
                        "state": list(enc.state.values),
                        "actions": [list(vector.values) for vector in enc.actions],
                        "joint": [list(vector.values) for vector in (enc.joint or ())],
                    },
                    "options": [
                        {
                            "index": option.index,
                            "kind": option.kind.value,
                            "identity_digest": enc.identity_digests[pos],
                            "raw": dict(option.raw),
                        }
                        for pos, option in enumerate(enc.options)
                    ],
                    "behavior": {
                        "chosen_indices": list(action),
                        "policy": behavior_policy,
                        "scores": behavior_scores,
                        "probabilities": behavior_probabilities,
                        "sampler": behavior_sampler,
                    },
                    "outcome": _seat_outcome(
                        str(game.get("winner")), str(game.get("winner_reason")), seat
                    ),
                    "provenance": {
                        "run_id": game.get("run_id"),
                        "source": "replay",
                        "behavior_policy": behavior_policy,
                        "opponent_policy": opp_info.get("policy", "unknown"),
                        "deck_source": seat_info.get("deck_source"),
                        "deck_family": deck_family,
                        "opp_deck_family": deck_family_from_source(opp_info.get("deck_source")),
                        "replay_path": game.get("replay_path"),
                        "replay_sha256": game.get("replay_sha256"),
                        "step_index": step_index,
                    },
                }

    def _verify_against_trace(
        self,
        game_id: str,
        seat: int,
        ordinal: int,
        enc,
        action: list[int],
        trace: Mapping[str, Any],
    ) -> None:
        """Online==offline: recomputed values must match the live trace exactly."""
        where = f"{game_id} seat {seat} ordinal {ordinal}"
        if list(trace["selection"]["indices"]) != list(action):
            raise ExportVerificationError(
                f"{where}: replay action {action} != live selection "
                f"{trace['selection']['indices']}"
            )
        offline_state = dict(zip(enc.state.names, enc.state.values))
        for name, live_value in trace["state_features"].items():
            offline_value = offline_state.get(name)
            if offline_value is None:
                continue  # live trace may use a different (v1) feature subset
            if offline_value != live_value:
                raise ExportVerificationError(
                    f"{where}: state feature {name} offline={offline_value} "
                    f"live={live_value}"
                )
        live_options = trace["options"]
        if len(live_options) != len(enc.options):
            raise ExportVerificationError(
                f"{where}: option count offline={len(enc.options)} live={len(live_options)}"
            )
        for pos, live_option in enumerate(live_options):
            if live_option["identity_digest"] != enc.identity_digests[pos]:
                raise ExportVerificationError(
                    f"{where}: option {pos} identity digest mismatch"
                )
            offline_action = dict(zip(enc.actions[pos].names, enc.actions[pos].values))
            for name, live_value in live_option["action_features"].items():
                offline_value = offline_action.get(name)
                if offline_value is not None and offline_value != live_value:
                    raise ExportVerificationError(
                        f"{where}: option {pos} action feature {name} "
                        f"offline={offline_value} live={live_value}"
                    )


class ExportVerificationError(RuntimeError):
    """Online and offline encodings disagree — the export is invalid."""


def _bucket(option_count: int) -> str:
    if option_count <= 1:
        return "1"
    if option_count <= 3:
        return "2-3"
    if option_count <= 8:
        return "4-8"
    return "9+"


def write_dataset(
    out_path: Path,
    rows: Iterator[dict],
) -> str:
    """Write rows to deterministic gzip JSONL; returns sha256 of the output."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as gz:
        for row in rows:
            gz.write((json.dumps(row, sort_keys=True) + "\n").encode("utf-8"))
    out_path.write_bytes(buffer.getvalue())
    return file_sha256(out_path)


def composition_report(stats: ExportStats) -> dict:
    by_context: Counter = Counter()
    by_policy: Counter = Counter()
    by_family: Counter = Counter()
    by_bucket: Counter = Counter()
    detailed = []
    for (context, bucket, policy, family, kinds), count in sorted(stats.composition.items()):
        by_context[context] += count
        by_policy[policy] += count
        by_family[family] += count
        by_bucket[bucket] += count
        detailed.append(
            {
                "context_key": context,
                "option_bucket": bucket,
                "behavior_policy": policy,
                "deck_family": family,
                "chosen_kinds": kinds,
                "count": count,
            }
        )
    return {
        "rows": stats.rows,
        "games": stats.games,
        "skipped_unparseable": stats.skipped_unparseable,
        "verified_decisions": stats.verified_decisions,
        "by_context_key": dict(by_context.most_common()),
        "by_behavior_policy": dict(by_policy.most_common()),
        "by_deck_family": dict(by_family.most_common()),
        "by_option_bucket": dict(by_bucket.most_common()),
        "cells": detailed,
    }


__all__ = [
    "DATASET_SCHEMA_VERSION",
    "DecisionExporter",
    "ExportVerificationError",
    "composition_report",
    "deck_family_from_source",
    "joint_encoder_from_manifest",
    "write_dataset",
]
