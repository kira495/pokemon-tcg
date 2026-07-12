"""Learned-feature schema manifests (ADR-0007, addendum §11).

A manifest is the canonical description of one learned feature schema:
feature names + ordering + defaults + classification + missing-value policy +
normalization + interaction definitions. ``feature_set_id`` is the SHA-256 of
the canonical manifest JSON — git SHA is provenance and is stored separately,
never hashed (a comment-only commit must not invalidate datasets).

Classification is per addendum §4/roadmap C.1:

* RAW — copied from the observation.
* DERIVED_EXACT — computed precisely from obs + card DB.
* DERIVED_ESTIMATED — convention-based approximation (has known error modes).
* HEURISTIC — inherited v1 policy judgment; kept for distillation, ablated in
  teacher-trained models.

Rules below classify by name pattern with explicit overrides; building a
manifest hard-fails on any unclassified name so every learned feature gets a
conscious classification.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from .features_joint import (
    CLASSIFICATIONS,
    CLASS_DERIVED_ESTIMATED,
    CLASS_DERIVED_EXACT,
    CLASS_HEURISTIC,
    CLASS_RAW,
    InteractionSpec,
    JointFeatureEncoder,
)
from .features_registry import (
    ACTION_FEATURE_SPECS,
    STATE_FEATURE_SPECS,
    VectorSpec,
    specs_by_name,
)


MANIFEST_SCHEMA_VERSION = 1


_EXPLICIT_CLASSIFICATION: dict[str, str] = {
    # Heuristic composite gates (v1 predictor internals).
    "us_hand_is_bad": CLASS_HEURISTIC,
    "us_board_wipe_risk": CLASS_HEURISTIC,
    "us_backup_needed": CLASS_HEURISTIC,
    "us_setup_needed": CLASS_HEURISTIC,
    # v1 conclusion-shaped action features (inherited judgments).
    "action_would_improve_hand": CLASS_HEURISTIC,
    "action_would_develop_board": CLASS_HEURISTIC,
    "action_would_reduce_threat": CLASS_HEURISTIC,
    # KO/prize conclusions from the legacy damage model.
    "action_would_take_prize": CLASS_DERIVED_ESTIMATED,
    "action_would_ko_opp_active": CLASS_DERIVED_ESTIMATED,
    # Payability claims are exact statements of the interval model.
    "us_modeled_active_attack_ready_exact": CLASS_DERIVED_EXACT,
    "us_modeled_active_attack_ready_optimistic": CLASS_DERIVED_EXACT,
    "us_modeled_active_payability_uncertain": CLASS_DERIVED_EXACT,
    "opp_modeled_active_attack_ready_exact": CLASS_DERIVED_EXACT,
    "opp_modeled_active_attack_ready_optimistic": CLASS_DERIVED_EXACT,
    "opp_modeled_active_payability_uncertain": CLASS_DERIVED_EXACT,
    "action_modeled_target_ready_exact": CLASS_DERIVED_EXACT,
    "action_modeled_target_ready_optimistic": CLASS_DERIVED_EXACT,
    "action_modeled_target_uncertain": CLASS_DERIVED_EXACT,
    # Prize values from rule classes are exact facts.
    "us_active_prize_value": CLASS_DERIVED_EXACT,
    "opp_active_prize_value": CLASS_DERIVED_EXACT,
    "action_modeled_prize_yield": CLASS_DERIVED_ESTIMATED,  # gated on ko estimate
    "action_modeled_prize_modifier_present": CLASS_DERIVED_EXACT,
    # Retreat facts.
    "us_active_retreat_cost": CLASS_DERIVED_EXACT,
    "opp_active_retreat_cost": CLASS_DERIVED_EXACT,
    "us_active_can_pay_retreat": CLASS_DERIVED_EXACT,
    "opp_active_can_pay_retreat": CLASS_DERIVED_EXACT,
    # Board facts.
    "us_total_energy_in_play": CLASS_DERIVED_EXACT,
    "opp_total_energy_in_play": CLASS_DERIVED_EXACT,
    "us_active_has_tool": CLASS_DERIVED_EXACT,
    "opp_active_has_tool": CLASS_DERIVED_EXACT,
    # Legacy damage-model derivative (damage needed to KO opposing active).
    "us_active_attack_damage_shortfall_to_ko": CLASS_DERIVED_ESTIMATED,
    "opp_active_attack_damage_shortfall_to_ko": CLASS_DERIVED_ESTIMATED,
}

# Pattern rules, first match wins (checked after explicit overrides).
_PATTERN_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # Modeled estimates and interval shortfalls.
    (re.compile(r".*modeled.*(_est|_is_variable|shortfall|wins_by_prizes|would_ko_est|damage_vs)"), CLASS_DERIVED_ESTIMATED),
    # Legacy v1 damage-model conclusions (known-wrong model, H6/C4).
    (re.compile(r".*(best_attack|attack_ready|can_attack_next_turn|_lethal|energy_shortfall)"), CLASS_DERIVED_ESTIMATED),
    # Effect tags come from keyword matching (H7).
    (re.compile(r".*_effect(_count)?$"), CLASS_DERIVED_ESTIMATED),
    # Status conditions are raw observation flags.
    (re.compile(r".*_active_is_(asleep|burned|confused|paralyzed|poisoned)$"), CLASS_RAW),
    (re.compile(r".*_active_(has_any_status|status_count)$"), CLASS_DERIVED_EXACT),
    # Action identity/kind/type facts.
    (re.compile(r"^action_kind_"), CLASS_RAW),
    (re.compile(r"^action_(is_known|is_unknown|has_card_id|has_target_slot|target_exists|targets_|would_end_turn|would_attack$|would_consume_|would_attach_tool|would_increase_energy_in_play)"), CLASS_DERIVED_EXACT),
    (re.compile(r"^action_card_is_"), CLASS_DERIVED_EXACT),
    (re.compile(r"^action_target_(hp|max_hp|hp_ratio|energy_count|has_tool)$"), CLASS_RAW),
    (re.compile(r"^action_(index|select_type|context|raw_type|card_id|target_slot_id)$"), CLASS_RAW),
    # Raw-ish counts and flags from the observation.
    (re.compile(r".*(count|_left|_slots|turn_number|_hp|hp_ratio|damage)$"), CLASS_DERIVED_EXACT),
    (re.compile(r"^(is_us_turn|us_can_|opp_can_|us_.*_this_turn|opp_.*_this_turn)"), CLASS_DERIVED_EXACT),
    (re.compile(r"^delta_"), CLASS_DERIVED_EXACT),
)


def classification_for(name: str) -> str:
    override = _EXPLICIT_CLASSIFICATION.get(name)
    if override is not None:
        return override
    for pattern, classification in _PATTERN_RULES:
        if pattern.match(name):
            return classification
    raise ValueError(
        f"feature {name!r} has no classification — add an explicit entry or "
        f"pattern rule in feature_schema.py"
    )


def build_manifest(
    name: str,
    state_names: Sequence[str],
    action_names: Sequence[str],
    interaction_specs: Sequence[InteractionSpec],
    normalization: str = "none",
    missing_value_policy: str = "registry_default",
) -> dict:
    """Canonical manifest dict. Hard-fails on unknown or unclassified names."""
    state_specs = specs_by_name(STATE_FEATURE_SPECS)
    action_specs = specs_by_name(ACTION_FEATURE_SPECS)

    def entries(names: Sequence[str], specs: Mapping) -> list[dict]:
        rows = []
        for feature_name in names:
            spec = specs.get(feature_name)
            if spec is None:
                raise ValueError(f"{feature_name!r} is not in the feature registry")
            rows.append(
                {
                    "name": feature_name,
                    "default": spec.default,
                    "classification": classification_for(feature_name),
                }
            )
        return rows

    manifest = {
        "manifest_schema": MANIFEST_SCHEMA_VERSION,
        "name": name,
        "normalization": normalization,
        "missing_value_policy": missing_value_policy,
        "state": entries(state_names, state_specs),
        "action": entries(action_names, action_specs),
        "interactions": [spec.to_manifest_entry() for spec in interaction_specs],
    }
    for entry in manifest["interactions"]:
        if entry["classification"] not in CLASSIFICATIONS:
            raise ValueError(f"interaction {entry['name']} unclassified")
    return manifest


def feature_set_id(manifest: Mapping) -> str:
    """SHA-256 of the canonical manifest JSON. List order is identity (it is
    the vector layout); dict key order is not. Git SHA is never included."""
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def heuristic_features(manifest: Mapping) -> tuple[str, ...]:
    """The HEURISTIC-class columns (the D.2 ablation set)."""
    names = []
    for section in ("state", "action", "interactions"):
        for entry in manifest[section]:
            if entry["classification"] == CLASS_HEURISTIC:
                names.append(entry["name"])
    return tuple(names)


def save_manifest(directory: str | Path, manifest: Mapping) -> Path:
    """Write ``<feature_set_id>.json`` and update ``index.json`` (name -> id)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    set_id = feature_set_id(manifest)
    path = directory / f"{set_id}.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    index_path = directory / "index.json"
    index = {}
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
    index[str(manifest["name"])] = set_id
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load_manifest(directory: str | Path, name_or_id: str) -> tuple[dict, str]:
    """Load by alias or id; verify the stored content still hashes to its id."""
    directory = Path(directory)
    index_path = directory / "index.json"
    set_id = name_or_id
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        set_id = index.get(name_or_id, name_or_id)
    path = directory / f"{set_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"no manifest {name_or_id!r} in {directory}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    actual = feature_set_id(manifest)
    if actual != set_id:
        raise ValueError(
            f"manifest {path} content hashes to {actual}, expected {set_id} — "
            f"manifests are immutable; build a new one instead of editing"
        )
    return manifest, set_id


def vector_spec_from_manifest(manifest: Mapping) -> VectorSpec:
    """The manifest's state/action name lists as a registry-validated spec."""
    return VectorSpec(
        tuple(entry["name"] for entry in manifest["state"]),
        tuple(entry["name"] for entry in manifest["action"]),
    )


def joint_encoder_from_manifest(manifest: Mapping) -> JointFeatureEncoder:
    """Rebuild the joint encoder from the manifest's serialized expression
    trees — the manifest is authoritative, not the current code's
    INTERACTION_SPECS. This is the single construction path shared by live
    inference, dataset export, and Kaggle packaging."""
    specs = tuple(
        InteractionSpec(
            name=entry["name"],
            expr=entry["expr"],
            classification=entry["classification"],
            limitations=entry.get("limitations", ""),
        )
        for entry in manifest["interactions"]
    )
    action_names = tuple(entry["name"] for entry in manifest["action"])
    return JointFeatureEncoder(action_names, specs)


__all__ = [
    "MANIFEST_SCHEMA_VERSION",
    "build_manifest",
    "classification_for",
    "feature_set_id",
    "heuristic_features",
    "joint_encoder_from_manifest",
    "load_manifest",
    "save_manifest",
    "vector_spec_from_manifest",
]
