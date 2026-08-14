"""Data-driven archetype policy resolved from generated per-deck artifacts.

``ProfiledArchetypePolicy`` reuses the canonical ``ReviewedArchetypePolicy``
scoring engine but loads its :class:`ArchetypeProfile` from a policy artifact
on disk instead of a hardcoded class attribute.  Artifacts are resolved by
deck content fingerprint, never by archetype name, so any validated deck with
a generated policy file runs without named-deck code paths.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..models import CardDefinition
from .archetype_notebooks import ArchetypeProfile, ReviewedArchetypePolicy
from .base import PolicyError
from .profile_synthesis import (
    POLICY_SCHEMA_VERSION,
    deck_content_fingerprint,
    profile_from_payload,
)


_DEFAULT_POLICY_LIBRARY = (
    Path(__file__).resolve().parents[3]
    / "configs"
    / "policies"
    / "tournaments"
)
POLICY_LIBRARY_ENV = "POKEMON_TCG_POLICY_LIBRARY"

_GENERATOR_COMMAND = "python scripts/development/generate_deck_policies.py"


class PolicyProfileNotFoundError(PolicyError):
    """No generated policy artifact matches the controlled deck."""


def load_policy_payload(path: str | Path) -> Mapping[str, object]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PolicyError(
            f"policy artifact is unreadable: {path}: {exc}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise PolicyError(f"policy artifact is not an object: {path}")
    if payload.get("schema_version") != POLICY_SCHEMA_VERSION:
        raise PolicyError(
            f"policy artifact {path} has unsupported schema version "
            f"{payload.get('schema_version')!r}; expected "
            f"{POLICY_SCHEMA_VERSION!r}"
        )
    return payload


def load_archetype_profile(path: str | Path) -> ArchetypeProfile:
    payload = load_policy_payload(path)
    profile_payload = payload.get("profile")
    if not isinstance(profile_payload, Mapping):
        raise PolicyError(f"policy artifact has no profile section: {path}")
    try:
        return profile_from_payload(profile_payload)
    except (TypeError, ValueError) as exc:
        raise PolicyError(
            f"policy artifact profile is malformed: {path}: {exc}"
        ) from exc


def resolve_policy_file(
    deck: Sequence[int],
    policy_dir: str | Path,
) -> Path:
    """Find the artifact whose provenance fingerprint matches this deck."""

    root = Path(policy_dir)
    fingerprint = deck_content_fingerprint(deck)

    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = {}
        entry = manifest.get("policies", {}).get(fingerprint)
        if isinstance(entry, Mapping):
            candidate = root / str(entry.get("policy_file", ""))
            if candidate.is_file():
                return candidate

    for candidate in sorted(root.glob("*.policy.json")):
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        provenance = payload.get("provenance")
        if (
            isinstance(provenance, Mapping)
            and provenance.get("deck_fingerprint") == fingerprint
        ):
            return candidate

    raise PolicyProfileNotFoundError(
        f"no policy artifact for deck fingerprint {fingerprint} in "
        f"{root}; generate one with `{_GENERATOR_COMMAND}`"
    )


def _validate_profile_for_deck(
    profile: ArchetypeProfile,
    *,
    deck: Sequence[int],
    cards: Mapping[int, CardDefinition],
    path: Path,
) -> None:
    deck_ids = frozenset(deck)
    for field_name in (
        "preferred_active",
        "preferred_bench",
        "card_priority",
        "play_priority",
        "attach_priority",
        "keep_priority",
    ):
        mapping: Mapping[int, float] = getattr(profile, field_name)
        foreign = sorted(set(mapping) - deck_ids)
        if foreign:
            raise PolicyError(
                f"policy artifact {path} field {field_name} references "
                f"card ids outside the deck: {foreign}"
            )
    for field_name in ("attacker_ids", "setup_ids", "energy_card_ids"):
        foreign = sorted(frozenset(getattr(profile, field_name)) - deck_ids)
        if foreign:
            raise PolicyError(
                f"policy artifact {path} field {field_name} references "
                f"card ids outside the deck: {foreign}"
            )
    if not profile.attacker_ids:
        raise PolicyError(f"policy artifact {path} has no attacker_ids")
    known_attack_ids = {
        attack.attack_id
        for card_id in deck_ids
        for attack in (
            cards[card_id].attacks if card_id in cards else ()
        )
        if attack.attack_id is not None
    }
    foreign_attacks = sorted(set(profile.attack_priority) - known_attack_ids)
    if foreign_attacks:
        raise PolicyError(
            f"policy artifact {path} attack_priority references attack ids "
            f"outside the deck: {foreign_attacks}"
        )


class ProfiledArchetypePolicy(ReviewedArchetypePolicy):
    """Per-deck archetype policy loaded from a generated artifact."""

    name = "profiled"
    provenance = "configs/policies (synthesized per-deck policy artifacts)"

    def __init__(
        self,
        *,
        deck: Sequence[int],
        cards: Mapping[int, CardDefinition],
        seed: int,
        seat: int,
        policy_dir: str | Path | None = None,
    ) -> None:
        super().__init__(deck=deck, cards=cards, seed=seed, seat=seat)
        if policy_dir is None:
            policy_dir = (
                os.environ.get(POLICY_LIBRARY_ENV)
                or _DEFAULT_POLICY_LIBRARY
            )
        self.policy_dir = Path(policy_dir)
        self.policy_path = resolve_policy_file(self.deck, self.policy_dir)

        payload = load_policy_payload(self.policy_path)
        provenance = payload.get("provenance")
        recorded = (
            provenance.get("deck_fingerprint")
            if isinstance(provenance, Mapping)
            else None
        )
        computed = deck_content_fingerprint(self.deck)
        if recorded != computed:
            raise PolicyError(
                f"policy artifact {self.policy_path} records deck "
                f"fingerprint {recorded!r} but the controlled deck hashes "
                f"to {computed!r}"
            )
        profile = load_archetype_profile(self.policy_path)
        _validate_profile_for_deck(
            profile,
            deck=self.deck,
            cards=cards,
            path=self.policy_path,
        )
        self.profile = profile


__all__ = [
    "POLICY_LIBRARY_ENV",
    "PolicyProfileNotFoundError",
    "ProfiledArchetypePolicy",
    "load_archetype_profile",
    "load_policy_payload",
    "resolve_policy_file",
]
