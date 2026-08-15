"""The frozen ``v1`` lexicographic agent, adapted to main's policy contract.

This is the only module allowed to import :mod:`pokemon_tcg_ai.compat.v1`.  It
is an adapter and nothing else: every decision is produced by the vendored
predictor, and the translation is confined to the two ends —
:attr:`ParsedObservation.raw` goes in, a :class:`Decision` comes out.

Why the raw observation rather than the parsed one: branch ``v1``'s pipeline
(``state`` → ``features`` → ``policy``) consumes the CABT observation mapping
directly, and ``ParsedObservation`` retains that mapping verbatim.  Feeding it
straight through keeps the historical agent bit-exact, whereas re-deriving its
feature surface from main's typed layer would silently drift from the recorded
fixtures.  ``freeze_json`` leaves the payload as ``MappingProxyType`` and
``FrozenList``, which satisfy the vendored parsers' ``Mapping``/sequence use.

The card database is v1's own: main's ``CardDefinition`` is a different type
with different semantics (Mega-ex prize values, corrected blank retreat), so
the ``cards`` argument from the policy contract is deliberately unused here.
Loading is cached per CSV path — the parse is ~1,200 cards and the arena builds
one policy instance per seat per match.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..compat.v1.card_db import load_card_db
from ..compat.v1.features_registry import VectorSpec, load_vector_spec
from ..compat.v1.policies.encoding import DecisionEncoder
from ..compat.v1.policies.lexicographic import LexicographicScoringPolicy
from ..compat.v1.policies.selection import TIE_BREAK_CABT_INDEX, ActionSelector
from ..models import CardDefinition
from ..observation import ParsedObservation
from .base import Decision, Policy, RankedOption, legal_fallback


_REPO_ROOT = Path(__file__).resolve().parents[3]

CARD_DB_ENV = "POKEMON_V1_CARD_DB"
DEFAULT_CARD_DB = _REPO_ROOT / "data" / "EN_Card_Data.csv"
STATE_FEATURES = _REPO_ROOT / "configs" / "features" / "v1_state.txt"
ACTION_FEATURES = _REPO_ROOT / "configs" / "features" / "v1_action.txt"

#: SHA-256 of the card CSV the 352-decision parity gate last passed against.
#:
#: This is pinned *from* a passing parity run, not asserted ahead of one: the
#: CSV is untracked on every branch, so no fingerprint survives from when the
#: fixtures were recorded.  The fixtures are the ground truth; this constant
#: records which card data reproduced them, so a later CSV edit that would
#: silently change historical behavior is caught at load.
PARITY_CARD_DB_SHA256 = (
    "5e35f8b783bee0a292e6dd163a53b584aaede8ce8ea73481534c1ab74f34790a"
)


def card_db_path() -> Path:
    """The card CSV this comparator reads, overridable for fixtures."""

    override = os.environ.get(CARD_DB_ENV)
    return Path(override) if override else DEFAULT_CARD_DB


def card_db_fingerprint(path: str | Path | None = None) -> str:
    """SHA-256 over the card CSV bytes."""

    target = Path(path) if path is not None else card_db_path()
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=4)
def _v1_cards(path: str) -> Mapping[int, Any]:
    return load_card_db(path)


@lru_cache(maxsize=1)
def _vector_spec() -> VectorSpec:
    return load_vector_spec(STATE_FEATURES, ACTION_FEATURES)


class V1LexicographicPolicy(Policy):
    """Branch ``v1``'s frozen lexicographic priority agent.

    Byte-identical to the agent on ``v0-architecture-reset`` — same blob at the
    same path, and that branch's feature layer is the strict subset this one
    was written against — so the two branches need only this one registration.

    Ties resolve to the lowest CABT option index, the historical mode.  It
    decides a large share of decisions, so changing it would not be a tuning
    choice but a different agent.
    """

    name = "v1_lexicographic"
    provenance = "branch:v1 policy.py@ca6a0096 (frozen); identical on branch:v0-architecture-reset"

    def __init__(
        self,
        *,
        deck: Sequence[int],
        cards: Mapping[int, CardDefinition],
        seed: int,
        seat: int,
        verify_card_db: bool = True,
    ) -> None:
        super().__init__(deck=deck, cards=cards, seed=seed, seat=seat)
        path = card_db_path()
        self._card_db_sha256 = card_db_fingerprint(path)
        if verify_card_db and self._card_db_sha256 != PARITY_CARD_DB_SHA256:
            raise ValueError(
                f"card database {path} has fingerprint {self._card_db_sha256}, "
                f"but the v1 comparator's parity evidence was recorded against "
                f"{PARITY_CARD_DB_SHA256}. Re-run the 352-decision parity gate "
                f"and re-pin PARITY_CARD_DB_SHA256 before trusting this agent."
            )
        self._encoder = DecisionEncoder(_vector_spec(), _v1_cards(str(path)))
        self._scorer = LexicographicScoringPolicy()
        self._selector = ActionSelector(tie_break=TIE_BREAK_CABT_INDEX)
        self._ordinal = 0

    def decide(self, parsed: ParsedObservation) -> Decision:
        self._ordinal += 1
        try:
            encoded = self._encoder.encode(parsed.raw)
        except Exception as error:  # noqa: BLE001 - fidelity, see below
            return self._fallback(parsed, f"encode_failed:{type(error).__name__}")
        if encoded is None:
            return self._fallback(parsed, "no_encodable_decision")

        try:
            scores = self._scorer.score(encoded)
            selection = self._selector.select(encoded, scores, self._ordinal)
            order = self._selector._deterministic_order(encoded, scores, self._ordinal)
        except Exception as error:  # noqa: BLE001
            return self._fallback(parsed, f"score_failed:{type(error).__name__}")

        ranked = tuple(
            RankedOption(
                choice_index=encoded.options[position].index,
                score=scores[position],
                reason=self._reason(encoded, position),
            )
            for position in order
        )
        return Decision(
            selected_indices=tuple(
                encoded.options[position].index for position in selection.indices
            ),
            ranked_options=ranked,
            diagnostics={
                "policy": self.name,
                "provenance": self.provenance,
                "card_db_sha256": self._card_db_sha256,
                "context_key": encoded.context_key,
                "tie_break": TIE_BREAK_CABT_INDEX,
                "tie_group_size": selection.sampler.tie_group_size,
                "decision_ordinal": self._ordinal,
                "fallback": False,
            },
        )

    def _reason(self, encoded: Any, position: int) -> str:
        reasons = self._scorer.attribution(encoded, position)
        return ",".join(name for name, _weight in reasons) or "no_priority_fired"

    def _fallback(self, parsed: ParsedObservation, reason: str) -> Decision:
        """Branch ``v1``'s first-k fallback, surfaced instead of swallowed.

        The original agent absorbed these into a silent first-k choice, which
        is how a broken port can look healthy for a whole tournament.  Main's
        contract makes the fallback explicit, so it lands in arena telemetry
        and the comparison can be thrown out if it ever fires.
        """

        prompt = parsed.prompt
        indices = legal_fallback(prompt) if prompt is not None else ()
        return Decision(
            selected_indices=indices,
            ranked_options=(),
            diagnostics={
                "policy": self.name,
                "provenance": self.provenance,
                "card_db_sha256": self._card_db_sha256,
                "decision_ordinal": self._ordinal,
                "fallback": True,
                "fallback_reason": reason,
            },
        )


__all__ = [
    "CARD_DB_ENV",
    "PARITY_CARD_DB_SHA256",
    "V1LexicographicPolicy",
    "card_db_fingerprint",
    "card_db_path",
]
