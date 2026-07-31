"""Conservative tactical facts with explicit proof status."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..cabt_protocol import GameResult
from ..frozen_json import freeze_json
from ..models import CardDefinition, CardReference, PlayerIndex
from ..observation import ParsedObservation
from .knowledge import ResourceLedger, ResourceQuery
from .plans import AttackState


ORACLE_VERSION = "tactical-oracles.v2"


class OracleStatus(str, Enum):
    PROVEN_TRUE = "proven_true"
    PROVEN_FALSE = "proven_false"
    UNKNOWN = "unknown"


@dataclass(frozen=True, kw_only=True)
class OracleResult:
    status: OracleStatus
    fact: str
    value: Any = None
    evidence: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    confidence: float = 1.0
    diagnostics: tuple[str, ...] = ()
    version: str = ORACLE_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", freeze_json(self.value))
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("oracle confidence must be in [0, 1]")

    @property
    def is_true(self) -> bool:
        return self.status == OracleStatus.PROVEN_TRUE


def terminal_result_oracle(
    parsed: ParsedObservation,
    *,
    root_player: PlayerIndex,
) -> OracleResult:
    snapshot = parsed.snapshot
    if snapshot is None:
        return OracleResult(
            status=OracleStatus.UNKNOWN,
            fact="terminal_result",
            confidence=0.0,
            diagnostics=("snapshot_missing",),
        )
    if snapshot.result == GameResult.IN_PROGRESS:
        return OracleResult(
            status=OracleStatus.PROVEN_FALSE,
            fact="terminal_result",
            value={"terminal": False},
            evidence=("current.result=in_progress",),
        )
    if snapshot.result == GameResult.DRAW:
        return OracleResult(
            status=OracleStatus.PROVEN_TRUE,
            fact="terminal_result",
            value={"terminal": True, "utility": 0.0, "outcome": "draw"},
            evidence=("current.result=draw",),
        )
    winner = snapshot.winner_index
    if winner is not None:
        won = winner == root_player
        return OracleResult(
            status=OracleStatus.PROVEN_TRUE,
            fact="terminal_result",
            value={
                "terminal": True,
                "utility": 1.0 if won else -1.0,
                "outcome": "win" if won else "loss",
                "winner": int(winner),
            },
            evidence=(f"current.result={int(snapshot.result)}",),
        )
    return OracleResult(
        status=OracleStatus.UNKNOWN,
        fact="terminal_result",
        confidence=0.0,
        diagnostics=(f"unknown_result={snapshot.result!r}",),
    )


def immediate_no_board_loss_oracle(
    parsed: ParsedObservation,
    *,
    player: PlayerIndex,
) -> OracleResult:
    """Prove a no-board loss only from a terminal snapshot.

    An empty Active during setup or a promotion prompt is not itself a loss.
    """

    snapshot = parsed.snapshot
    if snapshot is None:
        return OracleResult(
            status=OracleStatus.UNKNOWN,
            fact="immediate_no_board_loss",
            confidence=0.0,
            diagnostics=("snapshot_missing",),
        )
    board = snapshot.player(player)
    occupied = board.has_active_slot or board.bench_count > 0
    if occupied:
        return OracleResult(
            status=OracleStatus.PROVEN_FALSE,
            fact="immediate_no_board_loss",
            value={"player": int(player), "has_board": True},
            evidence=(
                f"active_occupied={board.has_active_slot}",
                f"bench_occupied={board.bench_count}",
            ),
        )
    terminal = terminal_result_oracle(parsed, root_player=player)
    if (
        terminal.status == OracleStatus.PROVEN_TRUE
        and isinstance(terminal.value, Mapping)
        and terminal.value.get("outcome") == "loss"
    ):
        return OracleResult(
            status=OracleStatus.PROVEN_TRUE,
            fact="immediate_no_board_loss",
            value={"player": int(player), "has_board": False},
            evidence=(
                "terminal_loss",
                "active_unoccupied",
                "bench_empty",
            ),
        )
    return OracleResult(
        status=OracleStatus.UNKNOWN,
        fact="immediate_no_board_loss",
        value={"player": int(player), "has_board": False},
        confidence=0.5,
        diagnostics=("empty_board_can_be_transient_before_terminal",),
    )


def concrete_deck_out_oracle(
    parsed: ParsedObservation,
    *,
    player: PlayerIndex,
    required_draws: int,
) -> OracleResult:
    """Evaluate a concrete, mandatory draw count against the observed deck."""

    if required_draws < 0:
        raise ValueError("required_draws must be non-negative")
    snapshot = parsed.snapshot
    if snapshot is None:
        return OracleResult(
            status=OracleStatus.UNKNOWN,
            fact="concrete_self_deck_out",
            confidence=0.0,
            diagnostics=("snapshot_missing",),
        )
    deck_count = snapshot.player(player).deck_count
    if deck_count is None:
        return OracleResult(
            status=OracleStatus.UNKNOWN,
            fact="concrete_self_deck_out",
            value={"required_draws": required_draws},
            confidence=0.0,
            diagnostics=("deck_count_unknown",),
        )
    loses = required_draws > deck_count
    return OracleResult(
        status=(
            OracleStatus.PROVEN_TRUE
            if loses
            else OracleStatus.PROVEN_FALSE
        ),
        fact="concrete_self_deck_out",
        value={
            "player": int(player),
            "deck_count": deck_count,
            "required_draws": required_draws,
        },
        evidence=("observed_deck_count", "mandatory_draw_count"),
    )


def printed_attack_readiness_oracle(
    state: AttackState,
) -> OracleResult:
    ready = state.printed_ready
    if ready is None:
        return OracleResult(
            status=OracleStatus.UNKNOWN,
            fact="printed_attack_cost_ready",
            value={
                "attack_id": state.route.attack_id,
                "card_id": state.route.attack_card_id,
            },
            confidence=state.confidence,
            diagnostics=("energy_compatibility_unknown",),
            assumptions=(
                "printed costs only; runtime modifiers and locks excluded",
            ),
        )
    return OracleResult(
        status=(
            OracleStatus.PROVEN_TRUE
            if ready
            else OracleStatus.PROVEN_FALSE
        ),
        fact="printed_attack_cost_ready",
        value={
            "attack_id": state.route.attack_id,
            "card_id": state.route.attack_card_id,
            "minimum_additional_units": (
                state.route.energy.minimum_additional_units
            ),
        },
        evidence=(
            "printed_attack_cost",
            "observed_effective_energy_units",
        ),
        assumptions=(
            "does not prove CABT currently offers or permits the attack",
        ),
        confidence=state.confidence,
    )


def known_prize_award_oracle(
    defender: CardReference,
    definitions: dict[int, CardDefinition] | Any,
) -> OracleResult:
    """Expose printed Prize value without claiming a live-state award.

    Card text and attached effects can modify the number of Prizes awarded.
    A card definition therefore establishes only the printed baseline; CABT
    successor evidence (or a future complete installed-effect proof) is
    required to prove the current award.
    """

    if defender.card_id is None:
        return OracleResult(
            status=OracleStatus.UNKNOWN,
            fact="known_prize_award",
            confidence=0.0,
            diagnostics=("defender_card_id_unknown",),
        )
    definition = definitions.get(defender.card_id)
    if definition is None:
        return OracleResult(
            status=OracleStatus.UNKNOWN,
            fact="known_prize_award",
            value={"card_id": defender.card_id},
            confidence=0.0,
            diagnostics=("definition_missing",),
        )
    return OracleResult(
        status=OracleStatus.UNKNOWN,
        fact="known_prize_award",
        value={
            "card_id": defender.card_id,
            "printed_prizes": definition.prize_worth,
        },
        evidence=("definition_printed_prize_worth",),
        assumptions=("live prize modifiers are not evaluated statically",),
        confidence=0.5,
        diagnostics=("cabt_successor_required_for_exact_prize_award",),
    )


def exact_resource_count_oracle(
    ledger: ResourceLedger,
    query: ResourceQuery,
    *,
    minimum: int,
) -> OracleResult:
    if minimum < 0:
        raise ValueError("minimum must be non-negative")
    count = ledger.query(query)
    payload = {
        "minimum": minimum,
        "proven_available": count.proven_available,
        "possibly_available": count.possibly_available,
    }
    if minimum == 0:
        return OracleResult(
            status=OracleStatus.PROVEN_TRUE,
            fact="resource_count_at_least",
            value=payload,
            evidence=("resource_counts_are_nonnegative",),
        )
    if count.proven_available >= minimum and count.confidence == 1.0:
        return OracleResult(
            status=OracleStatus.PROVEN_TRUE,
            fact="resource_count_at_least",
            value=payload,
            evidence=tuple(item.code for item in count.evidence),
            confidence=count.confidence,
        )
    if count.possibly_available < minimum and count.confidence == 1.0:
        return OracleResult(
            status=OracleStatus.PROVEN_FALSE,
            fact="resource_count_at_least",
            value=payload,
            evidence=tuple(item.code for item in count.evidence),
        )
    return OracleResult(
        status=OracleStatus.UNKNOWN,
        fact="resource_count_at_least",
        value=payload,
        evidence=tuple(item.code for item in count.evidence),
        confidence=count.confidence,
        diagnostics=("hidden_or_uncertain_resource_count",),
    )


def successor_wins_oracle(
    successor: ParsedObservation,
    *,
    root_player: PlayerIndex,
) -> OracleResult:
    """Use an actually executed CABT successor as an immediate-win proof."""

    terminal = terminal_result_oracle(successor, root_player=root_player)
    if (
        terminal.status == OracleStatus.PROVEN_TRUE
        and isinstance(terminal.value, Mapping)
        and terminal.value.get("outcome") == "win"
    ):
        return OracleResult(
            status=OracleStatus.PROVEN_TRUE,
            fact="immediate_legal_winning_line",
            value=terminal.value,
            evidence=("cabt_successor_terminal_win",),
        )
    if terminal.status == OracleStatus.PROVEN_FALSE:
        return OracleResult(
            status=OracleStatus.PROVEN_FALSE,
            fact="immediate_legal_winning_line",
            value={"terminal": False},
            evidence=("cabt_successor_nonterminal",),
        )
    return OracleResult(
        status=OracleStatus.UNKNOWN,
        fact="immediate_legal_winning_line",
        value=terminal.value,
        confidence=terminal.confidence,
        diagnostics=terminal.diagnostics,
    )


__all__ = [
    "ORACLE_VERSION",
    "OracleResult",
    "OracleStatus",
    "concrete_deck_out_oracle",
    "exact_resource_count_oracle",
    "immediate_no_board_loss_oracle",
    "known_prize_award_oracle",
    "printed_attack_readiness_oracle",
    "successor_wins_oracle",
    "terminal_result_oracle",
]
