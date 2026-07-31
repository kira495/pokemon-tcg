from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping

from kaggle_environments import make

from pokemon_tcg_ai.cabt_protocol import (
    CABT_ADVISORY_FINGERPRINT,
    CABT_PROTOCOL_FINGERPRINT,
    wire_value,
)
from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.links import build_definition_link_index
from pokemon_tcg_ai.observation import (
    ObservationIssueSeverity,
    parse_observation,
)


def main() -> None:
    cards = load_card_db("data/EN_Card_Data.csv")
    definition_index = build_definition_link_index(cards)
    env = make("cabt", debug=True)
    steps = env.run(["random", "random"])
    final = steps[-1]
    statuses = [agent.status for agent in final]
    rewards = [agent.reward for agent in final]

    if statuses != ["DONE", "DONE"]:
        raise RuntimeError(f"CABT smoke match did not finish: {statuses}")

    prompt_counts: Counter[str] = Counter()
    event_counts: Counter[str] = Counter()
    prompt_count = 0
    terminal_prompt_count = 0
    snapshot_count = 0
    event_count = 0
    redacted_event_count = 0
    link_status_counts: Counter[str] = Counter()
    option_link_counts: Counter[str] = Counter()
    area_counts: Counter[str] = Counter()
    for step in steps:
        for agent in step:
            observation = agent.observation
            if not isinstance(observation, Mapping):
                continue
            parsed = parse_observation(
                observation,
                definition_index=definition_index,
            )
            material_issues = tuple(
                issue
                for issue in parsed.issues
                if issue.severity != ObservationIssueSeverity.INFO
            )
            if material_issues:
                details = [
                    {
                        "layer": issue.layer,
                        "code": issue.code,
                        "path": issue.path,
                        "raw_value": issue.raw_value,
                    }
                    for issue in material_issues
                ]
                raise RuntimeError(
                    f"CABT representation mismatch in live observation: {details}"
                )

            if observation.get("current") is not None:
                if parsed.snapshot is None:
                    raise RuntimeError(
                        "non-null CABT current did not produce a snapshot"
                    )
                snapshot_count += 1

            if observation.get("select") is None:
                prompt = None
            else:
                prompt = parsed.actionable_prompt
            if (
                observation.get("select") is not None
                and parsed.prompt is None
            ):
                raise RuntimeError("non-null CABT select did not produce a prompt")
            if parsed.prompt is not None and not parsed.prompt.is_actionable:
                terminal_prompt_count += 1
            if prompt is not None:
                prompt_count += 1
                prompt_counts[
                    f"{prompt.select_type.name}/{prompt.context.name}"
                ] += 1
                for option in prompt.options:
                    for field_name in (
                        "area",
                        "card_area",
                        "evolution_area",
                        "in_play_area",
                    ):
                        area = getattr(option, field_name, None)
                        value = wire_value(area)
                        if value is not None:
                            area_counts[
                                f"option/{field_name}/{value}"
                            ] += 1

            event_count += len(parsed.events)
            redacted_event_count += len(parsed.redacted_events)
            for event in parsed.events:
                event_counts[type(event).__name__] += 1
                for field_name in ("from_area", "to_area"):
                    area = getattr(event, field_name, None)
                    value = wire_value(area)
                    if value is not None:
                        area_counts[f"event/{field_name}/{value}"] += 1
            for option_link in parsed.definition_links.options:
                for relation in option_link.links:
                    link_status_counts[
                        f"{relation.role.value}/{relation.status.value}"
                    ] += 1
                option_link_counts[
                    f"{type(parsed.prompt.options[option_link.choice_index]).__name__}/"
                    f"{option_link.link.status.value}"
                ] += 1
            for event_link in parsed.definition_links.events:
                for relation in event_link.links:
                    link_status_counts[
                        f"{relation.role.value}/{relation.status.value}"
                    ] += 1
            for prompt_link in (
                parsed.definition_links.prompt_context,
                parsed.definition_links.prompt_effect,
            ):
                if prompt_link is not None:
                    link_status_counts[
                        f"prompt/{prompt_link.status.value}"
                    ] += 1

    if prompt_count == 0:
        raise RuntimeError("CABT smoke match exposed no selection prompts")

    print(
        json.dumps(
            {
                "steps": len(steps),
                "statuses": statuses,
                "rewards": rewards,
                "protocol_fingerprint": CABT_PROTOCOL_FINGERPRINT,
                "protocol_advisory_fingerprint": (
                    CABT_ADVISORY_FINGERPRINT
                ),
                "definition_link_fingerprint": (
                    definition_index.link_fingerprint
                ),
                "parsed_snapshots": snapshot_count,
                "parsed_prompts": prompt_count,
                "terminal_prompts": terminal_prompt_count,
                "parsed_events": event_count,
                "redacted_events": redacted_event_count,
                "prompt_kinds": dict(sorted(prompt_counts.items())),
                "event_kinds": dict(sorted(event_counts.items())),
                "observed_area_values": dict(sorted(area_counts.items())),
                "definition_link_statuses": dict(
                    sorted(link_status_counts.items())
                ),
                "option_link_statuses": dict(
                    sorted(option_link_counts.items())
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
