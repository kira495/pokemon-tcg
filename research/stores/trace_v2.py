"""Trace schema v2: immutable per-decision records with full feature vectors.

Decision records are append-only gzipped JSONL, one file per (game, seat).
Outcomes live in the separate game/outcome table (``game_store``); dataset
export joins the two on ``game_id`` — nothing is ever backfilled in place
(ADR-0008).
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from pokemon_tcg_ai.policies import (
    ActionSelection,
    DecisionTraceHook,
    EncodedDecision,
    GameMetadata,
)


TRACE_SCHEMA_VERSION = 2


class TraceV2Writer(DecisionTraceHook):
    """Streams decision records for one agent seat across one battle.

    Never raises into the agent: write failures are counted and swallowed so a
    tracing problem can never change game behavior.
    """

    def __init__(
        self,
        path: str | Path,
        game_id: str,
        policy_meta: Mapping[str, Any],
        feature_set_id: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.game_id = game_id
        self.policy_meta = dict(policy_meta)
        self.feature_set_id = feature_set_id
        self.write_errors = 0
        self.fallback_reasons: list[str] = []
        self._file: gzip.GzipFile | None = None

    def on_game_start(self, metadata: GameMetadata) -> None:
        try:
            self._ensure_open()
            self._write(
                {
                    "schema": TRACE_SCHEMA_VERSION,
                    "record": "game_start",
                    "game_id": self.game_id,
                    "deck": list(metadata.deck),
                    "policy": self.policy_meta,
                    "feature_set_id": self.feature_set_id,
                }
            )
        except Exception:
            self.write_errors += 1

    def on_decision(
        self,
        enc: EncodedDecision,
        selection: ActionSelection,
        select_header: Mapping[str, Any],
        decision_ordinal: int,
        timing_ms: float,
    ) -> None:
        try:
            self._ensure_open()
            chosen = set(selection.indices)
            record = {
                "schema": TRACE_SCHEMA_VERSION,
                "record": "decision",
                "game_id": self.game_id,
                "seat": enc.seat,
                "turn": enc.turn,
                "decision_ordinal": decision_ordinal,
                "context_key": enc.context_key,
                "select_header": dict(select_header),
                "state_features": enc.state.to_dict(),
                "options": [
                    {
                        "index": option.index,
                        "identity_digest": enc.identity_digests[pos],
                        "kind": option.kind.value,
                        "action_features": enc.actions[pos].to_dict(),
                        "score": selection.scores[pos],
                        "chosen": option.index in chosen,
                        "raw": dict(option.raw),
                    }
                    for pos, option in enumerate(enc.options)
                ],
                "selection": {
                    "indices": list(selection.indices),
                    "probabilities": (
                        list(selection.probabilities)
                        if selection.probabilities is not None
                        else None
                    ),
                    "sampler": {
                        "mode": selection.sampler.mode,
                        "temperature": selection.sampler.temperature,
                        "seed_digest": selection.sampler.seed_digest,
                        "tie_group_size": selection.sampler.tie_group_size,
                        "propensity_semantics": selection.sampler.propensity_semantics,
                    },
                    # Copied passively from the acting policy (never computed
                    # here): which scorer/selector route produced this choice.
                    "annotations": dict(selection.annotations or {}),
                },
                "policy_handled_by": (selection.annotations or {}).get(
                    "policy_handled_by"
                ),
                "policy": self.policy_meta,
                "feature_set_id": self.feature_set_id,
                "timing_ms": round(timing_ms, 3),
            }
            self._write(record)
        except Exception:
            self.write_errors += 1

    def on_fallback(self, reason: str) -> None:
        self.fallback_reasons.append(reason)
        try:
            self._ensure_open()
            self._write(
                {
                    "schema": TRACE_SCHEMA_VERSION,
                    "record": "fallback",
                    "game_id": self.game_id,
                    "reason": reason,
                }
            )
        except Exception:
            self.write_errors += 1

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def _ensure_open(self) -> None:
        if self._file is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = gzip.open(self.path, "at", encoding="utf-8")

    def _write(self, record: Mapping[str, Any]) -> None:
        assert self._file is not None
        self._file.write(json.dumps(record, sort_keys=True) + "\n")


def read_trace_v2(path: str | Path) -> Iterator[dict[str, Any]]:
    """Iterate all records (game_start, decision, fallback) in one trace file."""
    with gzip.open(Path(path), "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_decisions(path: str | Path) -> Iterator[dict[str, Any]]:
    for record in read_trace_v2(path):
        if record.get("record") == "decision":
            yield record


__all__ = [
    "TRACE_SCHEMA_VERSION",
    "TraceV2Writer",
    "read_decisions",
    "read_trace_v2",
]
