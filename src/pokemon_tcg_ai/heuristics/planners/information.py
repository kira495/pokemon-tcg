"""Draw and information-gathering action annotations."""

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
    signal,
    transition_has_role,
)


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

        information_value = 0.8 if draws and looks else 0.65 if draws else 0.4
        signals = [
            signal(
                "information_gain",
                information_value,
                candidate.generation_confidence,
                "candidate_produces_actor_visible_information",
            )
        ]

        mandatory_draws = sum(
            _literal_nonnegative_int(change.operation.amount) or 0
            for change in transition.state_changes
            if change.guaranteed
            and change.operation is not None
            and change.operation.kind == OperationKind.DRAW_CARDS
            and _targets_self(change.operation.target)
        )
        snapshot = context.snapshot
        deck_count = (
            snapshot.player(context.actor).deck_count
            if snapshot is not None
            else None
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

        return annotation(
            candidate,
            planner=self.code,
            role_tags=tags,
            signals=signals,
            reason_codes=reasons,
        )


__all__ = ["InformationPlanner"]
