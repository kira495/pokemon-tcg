from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


AgentFn = Callable[[dict], list[int]]


@dataclass(frozen=True)
class AgentSpec:
    name: str
    display_name: str
    module: str
    deck_path: Path
    source_url: str
    description: str
    function: str = "agent"
    requires_cg_api: bool = True


ROOT = Path(__file__).resolve().parent


AGENTS: dict[str, AgentSpec] = {
    "mega_lucario_ex": AgentSpec(
        name="mega_lucario_ex",
        display_name="Mega Lucario ex",
        module="kaggle_agents.mega_lucario_ex.agent",
        deck_path=ROOT / "mega_lucario_ex" / "deck.csv",
        source_url="https://www.kaggle.com/code/kiyotah/a-sample-rule-based-agent-mega-lucario-ex-deck",
        description="Intermediate sample agent built around Mega Lucario ex.",
    ),
    "iono": AgentSpec(
        name="iono",
        display_name="Iono's deck",
        module="kaggle_agents.iono.agent",
        deck_path=ROOT / "iono" / "deck.csv",
        source_url="https://www.kaggle.com/code/kiyotah/a-sample-rule-based-agent-iono-s-deck",
        description="Intermediate sample agent built around Iono's Lightning deck.",
    ),
    "dragapult_ex": AgentSpec(
        name="dragapult_ex",
        display_name="Dragapult ex",
        module="kaggle_agents.dragapult_ex.agent",
        deck_path=ROOT / "dragapult_ex" / "deck.csv",
        source_url="https://www.kaggle.com/code/kiyotah/a-sample-rule-based-agent-dragapult-ex-deck",
        description="Advanced sample agent built around Dragapult ex.",
    ),
    "mega_abomasnow_ex": AgentSpec(
        name="mega_abomasnow_ex",
        display_name="Mega Abomasnow ex",
        module="kaggle_agents.mega_abomasnow_ex.agent",
        deck_path=ROOT / "mega_abomasnow_ex" / "deck.csv",
        source_url="https://www.kaggle.com/code/kiyotah/a-sample-rule-based-agent-mega-abomasnow-ex-deck",
        description="Beginner-friendly sample agent built around Mega Abomasnow ex.",
    ),
}


def list_agent_specs() -> tuple[AgentSpec, ...]:
    return tuple(AGENTS[name] for name in sorted(AGENTS))


def get_agent_spec(name: str) -> AgentSpec:
    try:
        return AGENTS[name]
    except KeyError as exc:
        known = ", ".join(sorted(AGENTS))
        raise KeyError(f"unknown Kaggle agent {name!r}; known agents: {known}") from exc


def load_agent(name: str) -> tuple[AgentSpec, AgentFn]:
    spec = get_agent_spec(name)
    try:
        module = importlib.import_module(spec.module)
    except ModuleNotFoundError as exc:
        missing_root = (exc.name or "").split(".", 1)[0]
        if spec.requires_cg_api and missing_root == "cg":
            raise RuntimeError(
                f"{spec.display_name} requires cg.api, which is not available in this Python runtime. "
                "Run inside a CABT/Kaggle runtime that provides cg.api, or choose random/first."
            ) from exc
        raise

    fn = getattr(module, spec.function, None)
    if not callable(fn):
        raise RuntimeError(f"{spec.module} does not expose callable {spec.function!r}")
    return spec, fn
