from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
import time
from collections.abc import Mapping
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kaggle_agents.registry import AGENTS, AgentSpec, list_agent_specs, load_agent
from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.decks import BASIC_ENERGY_IDS, load_deck, validate_deck, write_deck
from pokemon_tcg_ai.features_registry import load_vector_spec
from pokemon_tcg_ai.policies import (
    ActionSelector,
    DecisionEncoder,
    LexicographicScoringPolicy,
    ScoredAgentPolicy,
    TIE_BREAK_CABT_INDEX,
    TIE_BREAK_STABLE,
    make_agent,
)
from research.stores.game_store import GameRecordV2, append_game, file_sha256
from research.stores.trace_v2 import TraceV2Writer
from render_battle import write_viewer


AgentFn = Callable[[dict[str, Any]], list[int]]


@dataclass(frozen=True)
class AgentChoice:
    name: str
    fn: AgentFn | None
    deck_path: Path | None = None
    kaggle_spec: AgentSpec | None = None
    factory: Any = None  # builder(deck) -> (AgentFn, [TraceV2Writer]); handles deck itself
    handles_deck: bool = False


@dataclass(frozen=True)
class BattleInputs:
    p0_agent: AgentChoice
    p1_agent: AgentChoice
    p0_deck: list[int]
    p1_deck: list[int]
    p0_deck_source: str
    p1_deck_source: str
    trace_writers: tuple[Any, ...] = ()


@dataclass(frozen=True)
class ClassifiedResult:
    winner: str
    reason: str
    adjudication_step: int | None = None
    adjudication_score: dict[str, Any] | None = None


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _builtin_random_agent(rng: random.Random) -> AgentFn:
    def agent(obs: dict[str, Any]) -> list[int]:
        select = obs.get("select")
        if select is None:
            raise RuntimeError("deck wrapper should handle initial deck selection")
        count = int(select["maxCount"])
        return rng.sample(list(range(len(select["option"]))), count)

    return agent


def _builtin_first_agent() -> AgentFn:
    def agent(obs: dict[str, Any]) -> list[int]:
        select = obs.get("select")
        if select is None:
            raise RuntimeError("deck wrapper should handle initial deck selection")
        return list(range(int(select["maxCount"])))

    return agent


def _v1_vector_spec():
    return load_vector_spec(
        ROOT / "configs" / "features" / "v1_state.txt",
        ROOT / "configs" / "features" / "v1_action.txt",
    )


def _v1_feature_set_id(vector_spec) -> str:
    import hashlib

    payload = "\n".join(vector_spec.state_names) + "|" + "\n".join(vector_spec.action_names)
    return "v1files-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


class _MultiHook:
    """Fan a decision to several trace hooks."""

    def __init__(self, hooks: list[Any]) -> None:
        self.hooks = hooks

    def on_game_start(self, metadata: Any) -> None:
        for hook in self.hooks:
            hook.on_game_start(metadata)

    def on_decision(self, *args: Any, **kwargs: Any) -> None:
        for hook in self.hooks:
            hook.on_decision(*args, **kwargs)

    def on_fallback(self, reason: str) -> None:
        for hook in self.hooks:
            hook.on_fallback(reason)


class _LegacyDebugHook:
    """Writes the legacy --debug-policy JSONL record format (pX_policy.jsonl).

    Keeps trace_store / analyze_losses / mine_unknown_actions working
    unchanged while v1 runs through the new policies pipeline.
    """

    def __init__(self, path: Path, scoring: LexicographicScoringPolicy) -> None:
        self.path = path
        self.scoring = scoring

    def on_game_start(self, metadata: Any) -> None:
        return None

    def on_fallback(self, reason: str) -> None:
        return None

    def on_decision(
        self,
        enc: Any,
        selection: Any,
        select_header: dict[str, Any],
        decision_ordinal: int,
        timing_ms: float,
    ) -> None:
        tuples = [self.scoring.priority_tuple(enc, pos) for pos in range(len(enc.options))]
        ranked_positions = sorted(
            range(len(enc.options)),
            key=lambda pos: (tuples[pos], -enc.options[pos].index),
            reverse=True,
        )
        ranked_actions = []
        for pos in ranked_positions:
            option = enc.options[pos]
            reasons = tuple(name for name, _ in self.scoring.attribution(enc, pos))
            ranked_actions.append(
                {
                    "index": option.index,
                    "kind": option.kind.value,
                    "score": tuples[pos],
                    "reasons": reasons,
                    "select_type": option.select_type,
                    "context": option.context,
                    "raw_type": option.raw_type,
                    "raw": dict(option.raw),
                }
            )
        record = {
            "turn": enc.turn,
            "active_player": enc.active_player,
            "your_index": enc.seat,
            "select": {
                "type": select_header.get("type"),
                "context": select_header.get("context"),
                "max_count": select_header.get("max_count"),
            },
            "chosen": list(selection.indices),
            "ranked_actions": ranked_actions,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True, default=_json_default) + "\n")


def _policy_agent_factory(
    cards: dict[int, Any],
    tie_break: str,
    debug_path: Path | None = None,
    trace_v2_path: Path | None = None,
    game_id: str = "",
):
    """Return a builder(deck) -> (AgentFn, [TraceV2Writer]) for the v1 policy."""
    vector_spec = _v1_vector_spec()
    encoder = DecisionEncoder(vector_spec, cards)
    scoring = LexicographicScoringPolicy()
    feature_set_id = _v1_feature_set_id(vector_spec)

    def build(deck: list[int]) -> tuple[AgentFn, list[TraceV2Writer]]:
        selector = ActionSelector(tie_break=tie_break, seed_key=game_id)
        agent_policy = ScoredAgentPolicy(scoring, selector)
        hooks: list[Any] = []
        writers: list[TraceV2Writer] = []
        if trace_v2_path is not None:
            writer = TraceV2Writer(
                trace_v2_path,
                game_id,
                {"name": scoring.name, "version": scoring.version, "tie_break": tie_break},
                feature_set_id=feature_set_id,
            )
            hooks.append(writer)
            writers.append(writer)
        if debug_path is not None:
            hooks.append(_LegacyDebugHook(debug_path, scoring))
        hook = _MultiHook(hooks) if hooks else None
        return make_agent(agent_policy, encoder, deck, hook, game_id), writers

    return build


POLICY_AGENT_TIE_BREAKS = {
    "v1": TIE_BREAK_CABT_INDEX,
    "v1-stable-ties": TIE_BREAK_STABLE,
}

# Self-play flywheel exploration (flywheel_gen1): epsilon-greedy around v1 on
# routed contexts, logging propensity + v1 counterfactual into TraceV2.
EXPLORE_ELIGIBLE_CONTEXTS = frozenset({"main", "promote", "discard"})
EXPLORE_EPSILON = 0.25


def _explore_agent_factory(
    cards: dict[int, Any],
    trace_v2_path: Path | None = None,
    game_id: str = "",
):
    from pokemon_tcg_ai.policies.exploration import EpsilonExplorationPolicy

    vector_spec = _v1_vector_spec()
    encoder = DecisionEncoder(vector_spec, cards)
    scoring = LexicographicScoringPolicy()
    feature_set_id = _v1_feature_set_id(vector_spec)

    def build(deck: list[int]) -> tuple[AgentFn, list[TraceV2Writer]]:
        selector = ActionSelector(tie_break=TIE_BREAK_CABT_INDEX, seed_key=game_id)
        agent_policy = EpsilonExplorationPolicy(
            scoring, selector, EXPLORE_ELIGIBLE_CONTEXTS, EXPLORE_EPSILON, game_id
        )
        writers: list[TraceV2Writer] = []
        hook = None
        if trace_v2_path is not None:
            writer = TraceV2Writer(
                trace_v2_path,
                game_id,
                {"name": "v1-explore", "version": scoring.version,
                 "epsilon": EXPLORE_EPSILON, "tie_break": TIE_BREAK_CABT_INDEX},
                feature_set_id=feature_set_id,
            )
            hook = writer
            writers.append(writer)
        return make_agent(agent_policy, encoder, deck, hook, game_id), writers

    return build


def _artifact_agent_factory(
    deploy_path: Path,
    cards: dict[int, Any],
    trace_v2_path: Path | None = None,
    game_id: str = "",
):
    """Builder for learned-policy agents from a .deploy.json manifest.

    Constructs a HybridAgentPolicy: routing-eligible contexts run the learned
    scorer with stable identity-digest ties; every other context runs the
    complete frozen-v1 behavior surface (v1 feature view + cabt_index ties).
    The encoder comes from the single manifest-driven construction path
    (decision_encoder_from_manifest) with the v1 fallback view attached.
    """
    from pokemon_tcg_ai.feature_schema import load_manifest
    from pokemon_tcg_ai.features_registry import load_vector_spec
    from pokemon_tcg_ai.policies import (
        HybridAgentPolicy,
        LexicographicScoringPolicy,
        decision_encoder_from_manifest,
        load_deploy_manifest,
        load_policy,
        load_policy_artifact,
    )

    deploy, artifact_path = load_deploy_manifest(deploy_path)
    artifact = load_policy_artifact(artifact_path)
    if not artifact.feature_set_id:
        raise ValueError(f"{artifact_path}: artifact has no feature_set_id")
    feature_manifest, set_id = load_manifest(
        ROOT / "configs" / "features" / "manifests", artifact.feature_set_id
    )
    scoring = load_policy(artifact_path)
    v1_spec = load_vector_spec(
        ROOT / "configs" / "features" / "v1_state.txt",
        ROOT / "configs" / "features" / "v1_action.txt",
    )
    encoder = decision_encoder_from_manifest(feature_manifest, cards, fallback_spec=v1_spec)

    def build(deck: list[int]) -> tuple[AgentFn, list[TraceV2Writer]]:
        agent_policy = HybridAgentPolicy(
            primary=(scoring, ActionSelector(tie_break=TIE_BREAK_STABLE, seed_key=game_id)),
            fallback=(
                LexicographicScoringPolicy(),
                ActionSelector(tie_break=TIE_BREAK_CABT_INDEX),
            ),
            eligible_contexts=deploy.eligible_contexts,
            intentional_fallback=frozenset(deploy.intentional_fallback),
        )
        writers: list[TraceV2Writer] = []
        hook = None
        if trace_v2_path is not None:
            writer = TraceV2Writer(
                trace_v2_path,
                game_id,
                {
                    "name": scoring.name,
                    "version": scoring.version,
                    "deploy_manifest": str(deploy_path),
                    "model_artifact_sha256": deploy.model_artifact_sha256,
                    "eligible_contexts": sorted(deploy.eligible_contexts),
                    "fallback": deploy.fallback_policy.get("name"),
                },
                feature_set_id=set_id,
            )
            writers.append(writer)
            hook = writer
        return make_agent(agent_policy, encoder, deck, hook, game_id), writers

    return build


def _with_deck(agent: AgentFn, deck: list[int]) -> AgentFn:
    def wrapped(obs: dict[str, Any]) -> list[int]:
        if obs.get("select") is None:
            return list(deck)
        return agent(obs)

    return wrapped


def resolve_agent(
    name: str,
    rng: random.Random,
    cards: dict[int, Any],
    debug_path: Path | None = None,
    trace_v2_path: Path | None = None,
    game_id: str = "",
) -> AgentChoice:
    if name == "random":
        return AgentChoice(name=name, fn=_builtin_random_agent(rng))
    if name == "first":
        return AgentChoice(name=name, fn=_builtin_first_agent())
    if name == "v1-explore":
        factory = _explore_agent_factory(cards, trace_v2_path=trace_v2_path, game_id=game_id)
        return AgentChoice(name=name, fn=None, factory=factory, handles_deck=True)
    if name in POLICY_AGENT_TIE_BREAKS:
        factory = _policy_agent_factory(
            cards,
            POLICY_AGENT_TIE_BREAKS[name],
            debug_path=debug_path,
            trace_v2_path=trace_v2_path,
            game_id=game_id,
        )
        return AgentChoice(name=name, fn=None, factory=factory, handles_deck=True)
    if name.endswith(".deploy.json") or name.endswith(".policy.json"):
        given = Path(name) if Path(name).is_absolute() else ROOT / name
        if name.endswith(".policy.json"):
            # Learned agents run through deployment manifests (routing +
            # fallback provenance); a bare artifact requires its sibling.
            deploy_path = given.with_name(given.name.replace(".policy.json", ".deploy.json"))
            if not deploy_path.exists():
                raise ValueError(
                    f"{given}: learned agents need a deployment manifest; generate one "
                    f"with scripts/generate_deploy_manifest.py (expected {deploy_path})"
                )
        else:
            deploy_path = given
        if not deploy_path.exists():
            raise ValueError(f"deploy manifest not found: {deploy_path}")
        factory = _artifact_agent_factory(
            deploy_path, cards, trace_v2_path=trace_v2_path, game_id=game_id
        )
        return AgentChoice(name=deploy_path.stem, fn=None, factory=factory, handles_deck=True)
    if name in AGENTS:
        spec, fn = load_agent(name)
        return AgentChoice(name=name, fn=fn, deck_path=spec.deck_path, kaggle_spec=spec)
    known = ", ".join(["first", "random", *sorted(POLICY_AGENT_TIE_BREAKS), *sorted(AGENTS)])
    raise ValueError(f"unknown agent {name!r}; known agents: {known}")


def resolve_patterns(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        candidate = Path(pattern)
        if candidate.is_absolute():
            matches = sorted(candidate.parent.glob(candidate.name))
        else:
            matches = sorted(ROOT.glob(pattern))
        paths.extend(path for path in matches if path.is_file())
    return sorted(dict.fromkeys(paths))


def default_deck_pool() -> list[Path]:
    return resolve_patterns(["configs/decks/*.csv", "kaggle_agents/*/deck.csv"])


def checked_deck(path: Path, cards: dict[int, Any] | None = None) -> list[int]:
    deck = load_deck(path)
    if cards is not None:
        errors = validate_deck(deck, cards)
        if errors:
            joined = "; ".join(errors)
            raise ValueError(f"{path} is not a valid deck: {joined}")
    return deck


def add_limited_copies(
    deck: list[int],
    candidates: list[int],
    count: int,
    rng: random.Random,
    max_copies: int = 4,
) -> None:
    counts = Counter(deck)
    while count > 0:
        available = [card_id for card_id in candidates if counts[card_id] < max_copies]
        if not available:
            raise ValueError("not enough candidates to generate a valid deck")
        card_id = rng.choice(available)
        deck.append(card_id)
        counts[card_id] += 1
        count -= 1


def generated_deck(cards: dict[int, Any], rng: random.Random) -> list[int]:
    basic_pokemon = [card.card_id for card in cards.values() if card.is_basic_pokemon]
    trainers = [card.card_id for card in cards.values() if card.is_trainer]
    energies = sorted(BASIC_ENERGY_IDS)
    deck: list[int] = []

    add_limited_copies(deck, basic_pokemon, 14, rng)
    add_limited_copies(deck, trainers, 28, rng)
    for _ in range(18):
        deck.append(rng.choice(energies))
    rng.shuffle(deck)
    return deck


def choose_deck(
    explicit: Path | None,
    agent: AgentChoice,
    deck_mode: str,
    deck_pool: list[Path],
    cards: dict[int, Any],
    rng: random.Random,
) -> tuple[list[int], str]:
    if explicit is not None:
        return checked_deck(explicit, cards), str(explicit)
    if agent.deck_path is not None and agent.deck_path.exists():
        return checked_deck(agent.deck_path, cards), str(agent.deck_path)
    if deck_mode == "generated":
        return generated_deck(cards, rng), "generated"
    if not deck_pool:
        raise ValueError("deck pool is empty; pass --deck-pool, explicit decks, or --deck-mode generated")
    path = rng.choice(deck_pool)
    return checked_deck(path, cards), str(path)


def build_battle_inputs(
    args: argparse.Namespace,
    cards: dict[int, Any],
    rng: random.Random,
    battle_dir: Path,
) -> BattleInputs:
    game_id = f"{battle_dir.parent.name}:{battle_dir.name}"
    trace_v2 = bool(getattr(args, "trace_v2", False))

    def _paths(seat: int, agent_name: str) -> tuple[Path | None, Path | None]:
        is_builtin_policy = agent_name in POLICY_AGENT_TIE_BREAKS
        is_artifact = agent_name.endswith(".policy.json") or agent_name.endswith(".deploy.json")
        is_explore = agent_name == "v1-explore"
        debug = battle_dir / f"p{seat}_policy.jsonl" if args.debug_policy and is_builtin_policy else None
        trace = (
            battle_dir / f"p{seat}_trace_v2.jsonl.gz"
            if trace_v2 and (is_builtin_policy or is_artifact or is_explore)
            else None
        )
        return debug, trace

    p0_debug, p0_trace = _paths(0, args.p0_agent)
    p1_debug, p1_trace = _paths(1, args.p1_agent)
    p0_agent = resolve_agent(args.p0_agent, rng, cards, p0_debug, p0_trace, game_id)
    p1_agent = resolve_agent(args.p1_agent, rng, cards, p1_debug, p1_trace, game_id)
    deck_pool = resolve_patterns(args.deck_pool) if args.deck_pool else default_deck_pool()

    p0_deck, p0_deck_source = choose_deck(
        args.p0_deck, p0_agent, args.deck_mode, deck_pool, cards, rng
    )
    p1_deck, p1_deck_source = choose_deck(
        args.p1_deck, p1_agent, args.deck_mode, deck_pool, cards, rng
    )

    trace_writers: list[Any] = []
    if p0_agent.factory is not None:
        fn, writers = p0_agent.factory(p0_deck)
        p0_agent = replace(p0_agent, fn=fn)
        trace_writers.extend(writers)
    if p1_agent.factory is not None:
        fn, writers = p1_agent.factory(p1_deck)
        p1_agent = replace(p1_agent, fn=fn)
        trace_writers.extend(writers)

    return BattleInputs(
        p0_agent=p0_agent,
        p1_agent=p1_agent,
        p0_deck=p0_deck,
        p1_deck=p1_deck,
        p0_deck_source=p0_deck_source,
        p1_deck_source=p1_deck_source,
        trace_writers=tuple(trace_writers),
    )


def run_one_battle(
    args: argparse.Namespace,
    battle_index: int,
    battle_dir: Path,
    cards: dict[int, Any],
    rng: random.Random,
) -> dict[str, Any]:
    battle_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "battle": battle_index,
        "agents": {"p0": args.p0_agent, "p1": args.p1_agent},
        "deck_sources": {"p0": None, "p1": None},
        "deck_files": {"p0": None, "p1": None},
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "error": None,
    }

    start = time.perf_counter()
    try:
        inputs = build_battle_inputs(args, cards, rng, battle_dir)
        decks_dir = battle_dir / "decks"
        decks_dir.mkdir(exist_ok=True)
        write_deck(decks_dir / "p0.csv", inputs.p0_deck)
        write_deck(decks_dir / "p1.csv", inputs.p1_deck)
        meta.update(
            {
                "agents": {"p0": inputs.p0_agent.name, "p1": inputs.p1_agent.name},
                "deck_sources": {"p0": inputs.p0_deck_source, "p1": inputs.p1_deck_source},
                "deck_files": {"p0": decks_dir / "p0.csv", "p1": decks_dir / "p1.csv"},
            }
        )

        from kaggle_environments import make

        env = make("cabt", debug=args.verbose)
        agents = [
            inputs.p0_agent.fn
            if inputs.p0_agent.handles_deck
            else _with_deck(inputs.p0_agent.fn, inputs.p0_deck),
            inputs.p1_agent.fn
            if inputs.p1_agent.handles_deck
            else _with_deck(inputs.p1_agent.fn, inputs.p1_deck),
        ]
        try:
            env.run(agents)
        finally:
            for writer in inputs.trace_writers:
                writer.close()
        replay = env.toJSON()
        visualize = env.steps[0][0].get("visualize")

        # Persist per-step agent stdout/stderr (kaggle core captures agent
        # tracebacks here); without this, historical error attribution needs
        # replay-based reproduction. Never allowed to break the battle loop.
        try:
            agent_logs = getattr(env, "logs", None)
            if agent_logs:
                (battle_dir / "agent_logs.json").write_text(
                    json.dumps(agent_logs, default=str) + "\n", encoding="utf-8"
                )
        except Exception:
            logging.exception("failed to persist agent logs for battle %s", battle_index)

        _write_json(battle_dir / "replay.json", replay)
        if visualize is not None:
            _write_json(battle_dir / "visualize.json", visualize)
            if args.html:
                write_viewer(
                    battle_dir / "visualize.json",
                    battle_dir / "viewer.html",
                    f"CABT battle {battle_index:04d}",
                )

        rewards = list(replay.get("rewards") or [])
        statuses = list(replay.get("statuses") or [])
        result = classify_result(rewards, statuses, replay)
        if getattr(args, "trace_v2", False):
            _append_game_record(battle_dir, inputs, rewards, result, replay, args)
        meta.update(
            {
                "duration_seconds": round(time.perf_counter() - start, 3),
                "steps": len(replay.get("steps") or []),
                "rewards": rewards,
                "statuses": statuses,
                "winner": result.winner,
                "winner_reason": result.reason,
                "adjudication_step": result.adjudication_step,
                "adjudication_score": result.adjudication_score,
                "replay": battle_dir / "replay.json",
                "visualize": battle_dir / "visualize.json" if visualize is not None else None,
                "viewer": battle_dir / "viewer.html" if args.html and visualize is not None else None,
            }
        )
    except Exception as exc:
        meta.update(
            {
                "duration_seconds": round(time.perf_counter() - start, 3),
                "steps": 0,
                "rewards": [],
                "statuses": ["ERROR", "ERROR"],
                "winner": "error",
                "winner_reason": "runner_error",
                "adjudication_step": None,
                "adjudication_score": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        logging.exception("battle %s failed", battle_index)

    _write_json(battle_dir / "meta.json", meta)
    return meta


_CARD_DB_SHA: str | None = None


def _card_db_sha(args: argparse.Namespace) -> str:
    global _CARD_DB_SHA
    if _CARD_DB_SHA is None:
        _CARD_DB_SHA = file_sha256(args.cards)
    return _CARD_DB_SHA


def _append_game_record(
    battle_dir: Path,
    inputs: BattleInputs,
    rewards: list[Any],
    result: ClassifiedResult,
    replay: Mapping[str, Any],
    args: argparse.Namespace,
) -> None:
    run_dir = battle_dir.parent
    game_id = f"{run_dir.name}:{battle_dir.name}"
    replay_path = battle_dir / "replay.json"
    decks_dir = battle_dir / "decks"
    record = GameRecordV2(
        game_id=game_id,
        run_id=run_dir.name,
        seats={
            "0": {
                "policy": inputs.p0_agent.name,
                "deck_source": inputs.p0_deck_source,
                "deck_sha256": file_sha256(decks_dir / "p0.csv") if (decks_dir / "p0.csv").exists() else None,
            },
            "1": {
                "policy": inputs.p1_agent.name,
                "deck_source": inputs.p1_deck_source,
                "deck_sha256": file_sha256(decks_dir / "p1.csv") if (decks_dir / "p1.csv").exists() else None,
            },
        },
        rewards=tuple(rewards),
        winner=result.winner,
        winner_reason=result.reason,
        adjudication_step=result.adjudication_step,
        replay_path=str(replay_path),
        replay_sha256=file_sha256(replay_path) if replay_path.exists() else None,
        environment={
            "module_version": replay.get("module_version"),
            "name": replay.get("name"),
            "version": replay.get("version"),
            "card_db_sha256": _card_db_sha(args),
            # Immutable image identity, supplied by the invoking wrapper via
            # env (run_battles runs INSIDE the container and cannot inspect
            # its own image). Mutable tags are not identity.
            "docker_image_id": os.environ.get("POKEMON_CABT_IMAGE_ID"),
        },
    )
    append_game(run_dir / "games.jsonl", record)


def winner_from_rewards(rewards: list[Any]) -> str:
    return classify_result(rewards, [], {}).winner


def classify_result(
    rewards: list[Any],
    statuses: list[Any],
    replay: Mapping[str, Any],
) -> ClassifiedResult:
    if len(rewards) != 2:
        return ClassifiedResult("unknown", "unknown_unclear")

    p0_reward, p1_reward = rewards
    if p0_reward is not None and p1_reward is not None:
        if p0_reward > p1_reward:
            return ClassifiedResult("p0", "reward")
        if p1_reward > p0_reward:
            return ClassifiedResult("p1", "reward")
        return ClassifiedResult("draw", "reward")

    adjudicated = _classify_from_pre_error_board(replay)
    if adjudicated is not None:
        return adjudicated
    return ClassifiedResult("unknown", "unknown_unclear")


def _classify_from_pre_error_board(replay: Mapping[str, Any]) -> ClassifiedResult | None:
    frame = _find_adjudication_frame(replay)
    if frame is None:
        return None

    step_index, current = frame
    players = current.get("players") or ()
    if len(players) < 2:
        return None

    p0 = _board_stats(players[0])
    p1 = _board_stats(players[1])

    if p0["pokemon_count"] <= 0 < p1["pokemon_count"]:
        return _adjudicated_result("p1", "pre_error_no_pokemon", step_index, p0, p1)
    if p1["pokemon_count"] <= 0 < p0["pokemon_count"]:
        return _adjudicated_result("p0", "pre_error_no_pokemon", step_index, p0, p1)

    if p0["prizes_left"] != p1["prizes_left"]:
        winner = "p0" if p0["prizes_left"] < p1["prizes_left"] else "p1"
        return _adjudicated_result(winner, "pre_error_prizes", step_index, p0, p1)

    margin = p0["board_score"] - p1["board_score"]
    if abs(margin) >= 120.0:
        winner = "p0" if margin > 0 else "p1"
        return _adjudicated_result(winner, "pre_error_board_margin", step_index, p0, p1)

    return ClassifiedResult(
        winner="unknown",
        reason="unknown_unclear",
        adjudication_step=step_index,
        adjudication_score=_adjudication_score(p0, p1),
    )


def _adjudicated_result(
    winner: str,
    reason: str,
    step_index: int,
    p0: Mapping[str, Any],
    p1: Mapping[str, Any],
) -> ClassifiedResult:
    return ClassifiedResult(
        winner=f"{winner}_error_win",
        reason=reason,
        adjudication_step=step_index,
        adjudication_score=_adjudication_score(p0, p1),
    )


def _adjudication_score(p0: Mapping[str, Any], p1: Mapping[str, Any]) -> dict[str, Any]:
    p0_score = float(p0["board_score"])
    p1_score = float(p1["board_score"])
    return {
        "p0": round(p0_score, 3),
        "p1": round(p1_score, 3),
        "margin": round(p0_score - p1_score, 3),
        "p0_prizes_left": p0["prizes_left"],
        "p1_prizes_left": p1["prizes_left"],
        "p0_pokemon_count": p0["pokemon_count"],
        "p1_pokemon_count": p1["pokemon_count"],
    }


def _find_adjudication_frame(replay: Mapping[str, Any]) -> tuple[int, Mapping[str, Any]] | None:
    steps = replay.get("steps") or ()
    for allow_pending in (False, True):
        for step_index in range(len(steps) - 1, -1, -1):
            cells = steps[step_index] or ()
            if any(cell.get("status") == "ERROR" for cell in cells if isinstance(cell, Mapping)):
                continue
            if not allow_pending and _step_has_pending_resolution(cells):
                continue
            current = _current_from_step(cells)
            if current is not None:
                return step_index, current
    return None


def _step_has_pending_resolution(cells: Any) -> bool:
    pending_contexts = {3, 4, 7}
    for cell in cells or ():
        if not isinstance(cell, Mapping) or cell.get("status") != "ACTIVE":
            continue
        obs = cell.get("observation") or {}
        select = obs.get("select") or {}
        if select.get("context") in pending_contexts:
            return True
    return False


def _current_from_step(cells: Any) -> Mapping[str, Any] | None:
    for cell in cells or ():
        if not isinstance(cell, Mapping):
            continue
        obs = cell.get("observation") or {}
        current = obs.get("current")
        if _has_valid_players(current):
            return current
    return None


def _has_valid_players(current: Any) -> bool:
    if not isinstance(current, Mapping):
        return False
    players = current.get("players") or ()
    return len(players) >= 2 and all(isinstance(player, Mapping) for player in players[:2])


def _board_stats(player: Mapping[str, Any]) -> dict[str, float | int]:
    active = _pokemon_list(player.get("active"))
    bench = _pokemon_list(player.get("bench"))
    pokemon = active + bench
    active_pokemon = active[0] if active else {}
    prizes_left = len(player.get("prize") or ())
    pokemon_count = len(pokemon)
    total_hp = sum(_int(pokemon.get("hp")) for pokemon in pokemon)
    total_energy = sum(len(pokemon.get("energies") or ()) for pokemon in pokemon)
    active_hp = _int(active_pokemon.get("hp"))
    active_energy = len(active_pokemon.get("energies") or ()) if active_pokemon else 0
    board_score = (
        (6 - prizes_left) * 1000.0
        + (150.0 if active else 0.0)
        + pokemon_count * 40.0
        + total_hp
        + total_energy * 35.0
        + active_hp * 0.5
        + active_energy * 25.0
    )
    return {
        "prizes_left": prizes_left,
        "pokemon_count": pokemon_count,
        "total_hp": total_hp,
        "total_energy": total_energy,
        "active_hp": active_hp,
        "active_energy": active_energy,
        "board_score": board_score,
    }


def _pokemon_list(raw: Any) -> list[Mapping[str, Any]]:
    return [pokemon for pokemon in (raw or ()) if isinstance(pokemon, Mapping) and pokemon.get("id") is not None]


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def write_summary(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    counts = Counter(row.get("winner", "unknown") for row in rows)
    reason_counts = Counter(row.get("winner_reason", "unknown_unclear") for row in rows)
    summary = {
        "battle_count": len(rows),
        "wins": dict(sorted(counts.items())),
        "winner_reasons": dict(sorted(reason_counts.items())),
        "average_steps": round(sum(int(row.get("steps") or 0) for row in rows) / max(1, len(rows)), 3),
        "average_duration_seconds": round(
            sum(float(row.get("duration_seconds") or 0) for row in rows) / max(1, len(rows)),
            3,
        ),
        "battles": rows,
    }
    _write_json(out_dir / "summary.json", summary)

    fieldnames = [
        "battle",
        "winner",
        "winner_reason",
        "adjudication_step",
        "adjudication_score",
        "steps",
        "duration_seconds",
        "p0_agent",
        "p1_agent",
        "p0_deck_source",
        "p1_deck_source",
        "rewards",
        "statuses",
        "error",
        "viewer",
    ]
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "battle": row.get("battle"),
                    "winner": row.get("winner"),
                    "winner_reason": row.get("winner_reason"),
                    "adjudication_step": row.get("adjudication_step"),
                    "adjudication_score": json.dumps(row.get("adjudication_score")),
                    "steps": row.get("steps"),
                    "duration_seconds": row.get("duration_seconds"),
                    "p0_agent": row.get("agents", {}).get("p0"),
                    "p1_agent": row.get("agents", {}).get("p1"),
                    "p0_deck_source": row.get("deck_sources", {}).get("p0"),
                    "p1_deck_source": row.get("deck_sources", {}).get("p1"),
                    "rewards": json.dumps(row.get("rewards")),
                    "statuses": json.dumps(row.get("statuses")),
                    "error": row.get("error"),
                    "viewer": row.get("viewer"),
                }
            )


def configure_logging(out_dir: Path, verbose: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        logging.FileHandler(out_dir / "run.log", encoding="utf-8"),
        logging.StreamHandler(),
    ]
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=handlers,
        force=True,
    )


def list_agents() -> None:
    print("Built-in agents:")
    print("- first")
    print("- random")
    print("- v1 (frozen lexicographic, legacy CABT-index ties)")
    print("- v1-stable-ties (frozen lexicographic, stable identity-digest ties)")
    print("\nKaggle reference agents:")
    for spec in list_agent_specs():
        print(f"- {spec.name}: {spec.display_name} ({spec.deck_path})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local CABT battle evals.")
    parser.add_argument("--count", type=int, default=1, help="Number of battles to run.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--cards", type=Path, default=ROOT / "data" / "EN_Card_Data.csv")
    parser.add_argument("--p0-agent", default="random")
    parser.add_argument("--p1-agent", default="random")
    parser.add_argument("--p0-deck", type=Path, default=None)
    parser.add_argument("--p1-deck", type=Path, default=None)
    parser.add_argument("--deck-mode", choices=("pool", "generated"), default="pool")
    parser.add_argument(
        "--deck-pool",
        action="append",
        default=[],
        help="Deck glob to sample from. Can be repeated. Defaults to configs and kaggle_agents decks.",
    )
    parser.add_argument("--html", dest="html", action="store_true", default=True)
    parser.add_argument("--no-html", dest="html", action="store_false")
    parser.add_argument("--debug-policy", action="store_true")
    parser.add_argument(
        "--trace-v2",
        action="store_true",
        help="Write v2 decision traces (features + sampler metadata) and a games.jsonl outcome table.",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--list-agents", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_agents:
        list_agents()
        return
    if args.count < 1:
        raise SystemExit("--count must be >= 1")

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = args.out or (ROOT / "outputs" / "evals" / run_id)
    configure_logging(out_dir, args.verbose)

    rng = random.Random(args.seed)
    logging.info("loading card database from %s", args.cards)
    cards = load_card_db(args.cards)

    rows: list[dict[str, Any]] = []
    for index in range(1, args.count + 1):
        battle_dir = out_dir / f"battle_{index:04d}"
        logging.info("running battle %s/%s", index, args.count)
        row = run_one_battle(args, index, battle_dir, cards, rng)
        rows.append(row)
        if row.get("error"):
            logging.error("battle %s failed: %s", index, row["error"])
        else:
            logging.info(
                "battle %s finished: winner=%s steps=%s rewards=%s",
                index,
                row.get("winner"),
                row.get("steps"),
                row.get("rewards"),
            )

    write_summary(out_dir, rows)
    counts = Counter(row.get("winner", "unknown") for row in rows)
    print(f"wrote eval run: {out_dir}")
    print(f"results: {dict(sorted(counts.items()))}")
    print(f"summary: {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
