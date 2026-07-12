"""Kaggle entrypoint: hybrid learned/frozen-v1 agent (experimental bundle).

Routing-eligible contexts run the linear model; every other context runs the
complete frozen-v1 behavior surface. Pure Python + JSON weights — no third-
party imports at inference time.

Startup validation checks that the bundled model artifact, deployment
manifest, and feature manifest agree (hash and feature_set_id). On ANY
validation or construction failure the agent enters an explicit SAFE V1-ONLY
MODE: the frozen lexicographic v1 agent plays the whole game, one telemetry
line explains why, and per-decision fallbacks are counted — never a
partially-initialized hybrid, never a silent zero-score.

NOTE: bundle readiness is independent of model status. The bundled model's
lifecycle status is printed at startup; an 'experimental' model may be
packaged and self-tested without being the recommended competition policy.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping


def _agent_root() -> Path:
    root = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    if (root / "deck.csv").exists():
        return root
    kaggle_root = Path("/kaggle_simulations/agent")
    if (kaggle_root / "deck.csv").exists():
        return kaggle_root
    return root


ROOT = _agent_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.feature_schema import load_manifest
from pokemon_tcg_ai.features_registry import load_vector_spec
from pokemon_tcg_ai.policies import (
    ActionSelector,
    GameMetadata,
    HybridAgentPolicy,
    LexicographicScoringPolicy,
    ScoredAgentPolicy,
    TIE_BREAK_CABT_INDEX,
    TIE_BREAK_STABLE,
    decision_encoder_from_manifest,
    load_deploy_manifest,
    load_policy,
)


_TELEMETRY = {"fallback_decisions": 0, "errors": 0}


def _telemetry(message: str) -> None:
    print(f"linear_lucario: {message}", file=sys.stderr, flush=True)


@lru_cache(maxsize=1)
def _deck() -> tuple[int, ...]:
    deck = tuple(
        int(line.strip())
        for line in (ROOT / "deck.csv").read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if len(deck) != 60:
        raise RuntimeError(f"deck.csv contains {len(deck)} cards, expected 60")
    return deck


@lru_cache(maxsize=1)
def _build() -> tuple[Any, Any, str]:
    """Returns (agent_policy, encoder, mode). mode: 'hybrid' | 'v1_only'."""
    cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
    v1_spec = load_vector_spec(
        ROOT / "configs" / "features" / "v1_state.txt",
        ROOT / "configs" / "features" / "v1_action.txt",
    )
    fallback = (LexicographicScoringPolicy(), ActionSelector(TIE_BREAK_CABT_INDEX))

    try:
        deploy, artifact_path = load_deploy_manifest(ROOT / "model" / "model.deploy.json")
        artifact_data = json.loads(artifact_path.read_text(encoding="utf-8"))
        feature_manifest, set_id = load_manifest(
            ROOT / "configs" / "features" / "manifests", artifact_data["feature_set_id"]
        )
        if artifact_data["feature_set_id"] != set_id:
            raise ValueError("artifact feature_set_id does not match bundled manifest")
        scoring = load_policy(artifact_path)
        encoder = decision_encoder_from_manifest(feature_manifest, cards, fallback_spec=v1_spec)
        agent_policy = HybridAgentPolicy(
            primary=(scoring, ActionSelector(TIE_BREAK_STABLE, seed_key="kaggle")),
            fallback=fallback,
            eligible_contexts=deploy.eligible_contexts,
            intentional_fallback=frozenset(deploy.intentional_fallback),
        )
        status = _model_status()
        _telemetry(
            f"hybrid ready: model={artifact_data.get('name')} status={status} "
            f"eligible={sorted(deploy.eligible_contexts) or '(none)'}"
        )
        return agent_policy, encoder, "hybrid"
    except Exception as exc:  # explicit safe mode — never a partial hybrid
        _telemetry(f"learned model disabled: {type(exc).__name__}: {exc}; SAFE V1-ONLY MODE")
        from pokemon_tcg_ai.policies import DecisionEncoder

        encoder = DecisionEncoder(v1_spec, cards)
        return ScoredAgentPolicy(*fallback), encoder, "v1_only"


def _model_status() -> str:
    experiment = ROOT / "model" / "model.experiment.json"
    if experiment.exists():
        try:
            return str(json.loads(experiment.read_text(encoding="utf-8")).get("status"))
        except Exception:
            return "unknown"
    return "unknown"


def _fallback_choice(select: Mapping[str, Any]) -> list[int]:
    options = select.get("option") or ()
    max_count = int(select.get("maxCount") or 0)
    return list(range(min(max_count, len(options))))


def agent(obs_dict: dict[str, Any], configuration: Any = None) -> list[int]:
    select = obs_dict.get("select")
    if select is None:
        agent_policy, _, mode = _build()
        agent_policy.reset(GameMetadata(game_id="kaggle", deck=_deck()))
        return list(_deck())
    if not isinstance(select, Mapping):
        return []
    max_count = int(select.get("maxCount") or 0)
    if max_count <= 0:
        return []

    fallback = _fallback_choice(select)
    try:
        agent_policy, encoder, _ = _build()
        enc = encoder.encode(obs_dict)
        if enc is None:
            _TELEMETRY["fallback_decisions"] += 1
            _telemetry(f"fallback #{_TELEMETRY['fallback_decisions']}: unparseable_observation")
            return fallback
        selection = agent_policy.act(enc)
        chosen = list(selection.indices)
        if len(chosen) < max_count:
            seen = set(chosen)
            chosen.extend(index for index in fallback if index not in seen)
        return chosen[:max_count]
    except Exception as exc:
        _TELEMETRY["errors"] += 1
        _telemetry(f"error #{_TELEMETRY['errors']}: {type(exc).__name__}: {exc}")
        return fallback
