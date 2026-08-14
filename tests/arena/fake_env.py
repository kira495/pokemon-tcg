"""Fake CABT environments importable by spawned executor workers."""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any


class FakeEnvironment:
    """Terminal DONE/DONE game where seat 0 always wins in 40 steps."""

    def __init__(self, *, steps: int = 40) -> None:
        self._steps = steps

    def run(self, agents: Any) -> list[tuple[Any, Any]]:
        assert len(agents) == 2
        return [
            (
                SimpleNamespace(status="DONE", reward=1),
                SimpleNamespace(status="DONE", reward=-1),
            )
        ] * self._steps


def make(*_args: Any, **_kwargs: Any) -> FakeEnvironment:
    return FakeEnvironment()


def make_flaky(*_args: Any, **_kwargs: Any) -> FakeEnvironment:
    raise RuntimeError("injected flaky environment factory")


def make_slow(*_args: Any, **_kwargs: Any) -> FakeEnvironment:
    time.sleep(30.0)
    return FakeEnvironment()
