"""Draw and information-gathering action annotations.

Discovery-v1 evidence: a flat information bonus made hand-reset loops (Burst
Roar seven times in one loss) beat legal damage attacks.  Information value
now scales with the expected *net* new cards, charges the visible destructive
cost of hand replacement, and applies deck-out pressure well before literal
deck-out.  It stays a soft, actor-visible economics signal: no hidden
identities are invented.
"""

from __future__ import annotations

from ...effects.ir import (
    Literal,
    OperationKind,
)
from ..candidates import CandidateSelection
from ..contracts import MechanicRole
from .base import (
    PlannerAnnotation,
    PlannerContext,
    annotation,
    discard_obligation_impact,
    signal,
    transition_has_role,
)


_THIN_DECK_THRESHOLD = 8


def _literal_nonnegative_int(value: object) -> int | None:
    if isinstance(value, Literal):
        value = value.value
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _targets_self(value: object) -> bool:
    if isinstance(value, Literal):
        value = value.value
    if isinstance(value, str):
        label = value.lower()
        return "self" in label and "opponent" not in label
    return False


class InformationPlanner:
    """Value actor-visible information without inventing hidden identities."""

    code = "information"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        transition = context.transition_for(candidate)
        draws = transition_has_role(context, candidate, MechanicRole.DRAW)
        looks = transition_has_role(
            context,
            candidate,
            MechanicRole.LOOK_OR_REORDER,
        )
        if not (draws or looks):
            return None

        tags = ["information_action"]
        reasons = []
        if draws:
            tags.append("draw_action")
            reasons.append("candidate_draws_actor_visible_cards")
        if looks:
            tags.append("look_or_reorder_action")
            reasons.append("candidate_reveals_or_reorders_actor_visible_cards")

        snapshot = context.snapshot
        player = (
            snapshot.player(context.actor) if snapshot is not None else None
        )
        deck_count = player.deck_count if player is not None else None
        hand_count = player.hand_count if player is not None else None

        draw_amounts: list[int] = []
        draw_amount_unresolved = False
        replaces_hand = False
        for change in transition.state_changes:
            operation = change.operation
            if operation is None:
                continue
            if operation.kind == OperationKind.DRAW_CARDS and _targets_self(
                operation.target
            ):
                amount = _literal_nonnegative_int(operation.amount)
                if amount is None:
                    draw_amount_unresolved = True
                else:
                    draw_amounts.append(amount)
            if (
                operation.kind == OperationKind.MOVE_CARDS
                and isinstance(operation.source, str)
                and "self_hand" in operation.source
                and isinstance(operation.destination, str)
                and ("discard" in operation.destination
                     or "deck" in operation.destination)
            ):
                replaces_hand = True

        expected_draws = sum(draw_amounts)
        if deck_count is not None:
            expected_draws = min(expected_draws, deck_count)

        # Replacement waste: a hand reset replaces the current hand, so
        # drawing six over a five-card hand retains one sixth of the gross
        # information.  A plain draw keeps full value; the thin-deck ramp
        # below separately prices deck depletion.
        if draw_amounts and not draw_amount_unresolved and expected_draws > 0:
            replaced = (
                hand_count
                if replaces_hand and hand_count is not None
                else 0
            )
            net_new = expected_draws - replaced
            scale = max(0.05, min(1.0, net_new / expected_draws))
        elif draws and replaces_hand and draw_amount_unresolved:
            # A hand reset with an unresolved refill keeps a moderate value:
            # the replacement waste is real but unquantified.
            scale = 0.5
        else:
            scale = 1.0

        base_value = 0.8 if draws and looks else 0.65 if draws else 0.4
        information_value = base_value * scale
        signals = [
            signal(
                "information_gain",
                information_value,
                candidate.generation_confidence,
                "candidate_produces_actor_visible_information",
                f"expected_draws={expected_draws}",
                f"net_scale={round(scale, 2)}",
            )
        ]

        if replaces_hand and player is not None and player.hand is not None:
            hand_card_ids = tuple(
                card.card_id
                for card in player.hand
                if card is not None
            )
            if hand_card_ids:
                impact = discard_obligation_impact(context, hand_card_ids)
                signals.append(
                    signal(
                        "resource_flexibility",
                        -min(
                            1.0,
                            0.08 * len(hand_card_ids)
                            + impact.unique_loss_value,
                        ),
                        min(0.7, impact.confidence),
                        "hand_reset_discards_visible_resources",
                        f"discarded={len(hand_card_ids)}",
                    )
                )
                reasons.append("information_action_charges_hand_replacement")
                if impact.damaged:
                    tags.append("obligation_damaging_information_action")

        mandatory_draws = sum(
            _literal_nonnegative_int(change.operation.amount) or 0
            for change in transition.state_changes
            if change.guaranteed
            and change.operation is not None
            and change.operation.kind == OperationKind.DRAW_CARDS
            and _targets_self(change.operation.target)
        )
        if (
            mandatory_draws > 0
            and deck_count is not None
            and mandatory_draws > deck_count
        ):
            tags.append("concrete_self_deck_out")
            reasons.append("mandatory_draw_exceeds_observed_deck")
            signals.append(
                signal(
                    "deck_out_risk",
                    1.0,
                    1.0,
                    "candidate_concretely_decks_out",
                    f"mandatory_draws={mandatory_draws}",
                    f"deck_count={deck_count}",
                )
            )
        elif (
            expected_draws > 0
            and deck_count is not None
            and deck_count - expected_draws < _THIN_DECK_THRESHOLD
        ):
            remaining = max(0, deck_count - expected_draws)
            signals.append(
                signal(
                    "deck_out_risk",
                    0.3 + 0.7 * (1.0 - remaining / _THIN_DECK_THRESHOLD),
                    0.8,
                    "draw_depletes_thin_deck",
                    f"remaining_after={remaining}",
                )
            )
            reasons.append("draw_valued_against_thin_deck")

        return annotation(
            candidate,
            planner=self.code,
            role_tags=tags,
            signals=signals,
            reason_codes=reasons,
        )


__all__ = ["InformationPlanner"]
