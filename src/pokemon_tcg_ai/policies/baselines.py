"""Small reference policies used to prove the runner and trace contract."""

from __future__ import annotations

from ..observation import ParsedObservation
from .base import Decision, Policy, RankedOption, legal_fallback


class FirstLegalPolicy(Policy):
    name = "first_legal"

    def decide(self, parsed: ParsedObservation) -> Decision:
        prompt = parsed.actionable_prompt
        if prompt is None:
            raise ValueError("FirstLegalPolicy requires an actionable prompt")
        selected = legal_fallback(prompt)
        return Decision(
            selected_indices=selected,
            ranked_options=tuple(
                RankedOption(
                    choice_index=option.choice_index,
                    score=-float(option.choice_index),
                    reason="stable option order",
                )
                for option in prompt.options
            ),
        )


class RandomPolicy(Policy):
    name = "random"

    def decide(self, parsed: ParsedObservation) -> Decision:
        prompt = parsed.actionable_prompt
        if prompt is None:
            raise ValueError("RandomPolicy requires an actionable prompt")
        maximum = prompt.max_count or 0
        minimum = max(0, prompt.min_count or 0)
        if not prompt.options or maximum <= 0:
            selected: tuple[int, ...] = ()
        else:
            count = min(max(minimum, 1), maximum, len(prompt.options))
            selected = tuple(
                self.rng.sample(range(len(prompt.options)), count)
            )
        ranking = list(range(len(prompt.options)))
        self.rng.shuffle(ranking)
        return Decision(
            selected_indices=selected,
            ranked_options=tuple(
                RankedOption(
                    choice_index=index,
                    score=float(len(ranking) - rank),
                    reason="seeded random rank",
                )
                for rank, index in enumerate(ranking)
            ),
            diagnostics={"seed": self.seed},
        )


__all__ = ["FirstLegalPolicy", "RandomPolicy"]
