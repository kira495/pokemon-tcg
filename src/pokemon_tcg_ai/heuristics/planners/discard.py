"""Joint discard-set annotations with obligation shadow costs."""

from __future__ import annotations

from ..candidates import CandidateSelection
from ..contracts import MechanicRole
from ..transitions import ActionKind
from .base import (
    DiscardResource,
    PlannerAnnotation,
    PlannerContext,
    annotation,
    discard_obligation_impact,
    signal,
    transition_card_references,
    transition_has_action,
    transition_has_code,
    transition_has_role,
)


_DISCARD_CODES = (
    "context:DISCARD",
    "context:DISCARD_ENERGY_CARD",
    "context:DISCARD_TOOL_CARD",
    "context:DISCARD_CARD_OR_ATTACHED_CARD",
    "context:DISCARD_ENERGY",
)
_ENERGY_DISCARD_CODES = frozenset(
    {
        "context:DISCARD_ENERGY_CARD",
        "context:DISCARD_ENERGY",
        "context:DISCARD_CARD_OR_ATTACHED_CARD",
    }
)
_ATTACK_INTENT_PREFIX = "attack_intent:"


def _attack_intent_payload(intent) -> dict[str, str]:
    """Parse the semantic attack-resolution payload from intent role targets."""

    if intent is None:
        return {}
    payload: dict[str, str] = {}
    for target in intent.role_targets:
        if target.startswith(_ATTACK_INTENT_PREFIX):
            key, _, value = target[len(_ATTACK_INTENT_PREFIX) :].partition("=")
            payload[key] = value
    return payload


def _payload_int(payload: dict[str, str], key: str) -> int | None:
    value = payload.get(key)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


class DiscardPlanner:
    code = "discard"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        if not (
            transition_has_code(context, candidate, *_DISCARD_CODES)
            or transition_has_action(context, candidate, ActionKind.PAY_COST)
            and transition_has_role(
                context,
                candidate,
                MechanicRole.DISCARD_COST,
            )
        ):
            return None

        transition = context.transition_for(candidate)
        references = transition_card_references(context, candidate)
        card_ids = tuple(
            reference.card_id
            for reference in references
            if reference.card_id is not None
        )
        discard_resources = tuple(
            DiscardResource(
                card_id=reference.card_id,
                serial=reference.serial,
                player_index=reference.player_index,
                zone=(binding.source_zones[0] if binding.source_zones else None),
            )
            for binding in transition.option_bindings
            for reference in binding.source_entities
            if reference.card_id is not None
        )
        impact = discard_obligation_impact(context, discard_resources)
        tuple_size = len(candidate.selected_indices)
        signals = []
        graph_plans = context.strategic_state.plan_graph.plans
        actor_plans = tuple(
            plan
            for plan in context.strategic_state.plans
            if plan.actor == context.actor
        )
        if actor_plans != graph_plans:
            # Compatibility for hand-authored planner contexts that replace
            # legacy Plan tuples without rebuilding the canonical graph.
            signals.append(
                signal(
                    "resource_flexibility",
                    -impact.unique_loss_value,
                    impact.confidence,
                    "legacy_stale_graph_discard_obligation_loss",
                )
            )
            if not impact.damaged:
                signals.append(
                    signal(
                        "resource_flexibility",
                        0.25,
                        impact.confidence,
                        "legacy_stale_graph_redundant_discard",
                    )
                )
        tags = ["joint_discard_set"]
        reasons = [
            "discard_tuple_scored_jointly",
            "plan_preservation_cost_owned_by_joint_allocator",
            f"discard_tuple_size:{tuple_size}",
        ]
        if impact.damaged:
            tags.extend(
                (
                    "obligation_damaging_discard",
                    "unique_obligation_resource_at_risk",
                )
            )
            reasons.append("discard_removes_required_satisfier")
            if impact.preserved:
                tags.append("obligation_preserving_discard")
                reasons.append(
                    "discard_preserves_other_known_plan_requirements"
                )
        else:
            tags.append("obligation_preserving_discard")
            reasons.append("discard_preserves_known_plan_requirements")

        energy_cards = sum(
            (
                definition is not None and definition.is_energy
            )
            for card_id in card_ids
            for definition in (context.definitions.get(card_id),)
        )
        if energy_cards:
            tags.append("energy_discard")
            reasons.append("discard_contains_physical_energy")

        payload = _attack_intent_payload(context.active_intent)
        snapshot = context.snapshot
        intent_turn = (
            context.active_intent.created_turn
            if context.active_intent is not None
            else None
        )
        if (
            payload
            and snapshot is not None
            and intent_turn is not None
            and intent_turn != snapshot.turn
        ):
            # A stale attack payload from an earlier turn must not steer an
            # unrelated discard prompt.
            payload = {}
        if payload and transition_has_code(
            context,
            candidate,
            *_ENERGY_DISCARD_CODES,
        ):
            count = len(candidate.selected_indices)
            required = _payload_int(payload, "required_units")
            principle = payload.get("principle")
            tags.append("attack_resolution_discard")
            if required is not None and required > 0:
                if count >= required:
                    signals.append(
                        signal(
                            "immediate_prizes",
                            1.0,
                            0.7,
                            "discard_sufficient_for_intended_knockout",
                            f"count={count}",
                            f"required={required}",
                        )
                    )
                    reasons.append(
                        "discard_meets_root_attack_knockout_requirement"
                    )
                    excess = count - required
                    if excess > 0:
                        signals.append(
                            signal(
                                "stranded_investment",
                                min(1.0, 0.34 * excess),
                                0.7,
                                "discard_exceeds_knockout_requirement",
                                f"excess={excess}",
                            )
                        )
                        reasons.append(
                            "discard_spends_more_than_knockout_needs"
                        )
                else:
                    signals.append(
                        signal(
                            "immediate_prizes",
                            0.3 * (count / required),
                            0.6,
                            "discard_insufficient_for_intended_knockout",
                            f"count={count}",
                            f"required={required}",
                        )
                    )
                    reasons.append(
                        "discard_falls_short_of_root_attack_requirement"
                    )
            elif principle == "max_pressure":
                per_unit = _payload_int(payload, "per_unit")
                required_damage = _payload_int(payload, "required_damage")
                if per_unit and required_damage:
                    # Reward is proportional to the damage the discard buys,
                    # not the discard size; the shadow-cost machinery charges
                    # the resource loss, so bad trades stay net negative.
                    value = 0.5 * min(
                        1.0,
                        (count * per_unit) / required_damage,
                    )
                    signals.append(
                        signal(
                            "immediate_prizes",
                            value,
                            0.6,
                            "discard_buys_attack_pressure",
                            f"count={count}",
                            f"per_unit={per_unit}",
                        )
                    )
                    reasons.append("discard_presses_attack_damage")

        return annotation(
            candidate,
            planner=self.code,
            role_tags=tags,
            signals=signals,
            reason_codes=reasons,
            obligations_preserved=impact.preserved,
            obligations_damaged=impact.damaged,
            plans_enabled=impact.plans_enabled,
            plans_disabled=impact.plans_disabled,
            confidence=impact.confidence,
        )


__all__ = ["DiscardPlanner"]
