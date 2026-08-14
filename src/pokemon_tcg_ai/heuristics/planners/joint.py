"""Candidate-local joint-plan allocation impact."""

from __future__ import annotations

from ..candidates import CandidateSelection
from ..plan_graphs import analyze_candidate_plan_impact
from .base import PlannerAnnotation, PlannerContext, annotation, signal


class JointPlanPlanner:
    """Own shared-resource opportunity-cost and slack signals."""

    code = "joint_plan"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        transition = context.transition_for(candidate)
        impact = analyze_candidate_plan_impact(
            context.strategic_state.plan_graph,
            transition,
        )
        signals = []
        reasons = ["joint_plan_allocation_evaluated"]
        if impact.routes_lost:
            signals.append(
                signal(
                    "resource_flexibility",
                    -min(1.0, 0.20 * len(impact.routes_lost)),
                    impact.confidence,
                    "joint_plan_alternative_routes_lost",
                    *(f"route:{route_id}" for route_id in impact.routes_lost),
                )
            )
            reasons.append("joint_plan_alternative_route_lost")
        if impact.opportunity_costs:
            urgency = max(cost.urgency for cost in impact.opportunity_costs)
            signals.append(
                signal(
                    "resource_sufficiency",
                    -min(1.0, urgency),
                    impact.confidence,
                    "joint_plan_explicit_opportunity_cost",
                    *(f"plan:{cost.plan_id}" for cost in impact.opportunity_costs),
                )
            )
            reasons.append("joint_plan_opportunity_cost_recorded")
        if (
            impact.resource_slack_delta is not None
            and not impact.opportunity_costs
        ):
            delta = max(-1.0, min(1.0, impact.resource_slack_delta / 2.0))
            if delta:
                signals.append(
                    signal(
                        "resource_sufficiency",
                        delta,
                        impact.confidence,
                        "joint_plan_resource_slack_delta",
                        f"delta={impact.resource_slack_delta}",
                    )
                )
        if impact.deadline_slack_delta is not None:
            delta = max(-1.0, min(1.0, impact.deadline_slack_delta / 2.0))
            if delta:
                signals.append(
                    signal(
                        "tempo",
                        delta,
                        impact.confidence,
                        "joint_plan_deadline_slack_delta",
                        f"delta={impact.deadline_slack_delta}",
                    )
                )
        if impact.plans_disabled:
            reasons.append(
                "joint_plan_exact_disable"
                if impact.categorical
                else "joint_plan_disable_unresolved"
            )
        return annotation(
            candidate,
            planner=self.code,
            signals=signals,
            reason_codes=reasons,
            # ``plans_enabled`` retains its legacy meaning: plans advanced by
            # this action. Preservation is carried losslessly by plan_impact.
            plans_enabled=(),
            plans_disabled=(
                impact.plans_disabled if impact.categorical else ()
            ),
            confidence=impact.confidence,
            plan_impact=impact,
        )


__all__ = ["JointPlanPlanner"]
