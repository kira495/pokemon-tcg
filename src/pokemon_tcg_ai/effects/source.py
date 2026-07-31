"""Source-only lexical evidence for printed card effects.

This module has no dependency on the legacy ``EffectKind`` classifier.  Its
multi-label families are evidence for the compositional parser and audit; they
never make an effect exact by themselves.
"""

from __future__ import annotations

import re
import unicodedata


def normalize_source_text(raw_text: str) -> str:
    text = unicodedata.normalize("NFKC", raw_text)
    return text.lower().replace("’", "'").replace("pokémon", "pokemon")


def source_semantic_families(raw_text: str) -> tuple[str, ...]:
    text = normalize_source_text(raw_text)
    families: set[str] = set()

    def has(pattern: str) -> bool:
        return re.search(pattern, text) is not None

    if has(r"\bdraw(?:s|n)?\b"):
        families.add("draw")
    if has(r"\breveals? (?:their|your) hand\b|\breveals? that card\b"):
        families.add("reveal_hand")
    if has(
        r"\bsearch your deck\b|\blook at the (?:top|bottom)\b|"
        r"\breveal the (?:top|bottom) \d+ cards?\b"
    ):
        families.add("search")
    if has(r"\battach\b.*\benergy\b|\benergy\b.*\battach|\battach the other\b"):
        families.add("energy_attachment")
    if has(r"\bprovides?\b.*\benergy\b"):
        families.add("energy_provision")
    if has(
        r"\bswitch (?:your|their) active\b|\bswitch this pokemon\b|"
        r"\bswitch it with your active pokemon\b|"
        r"\bswitch .*benched.*with your active pokemon\b"
    ):
        families.add("self_switch")
    if has(
        r"\bswitch in .*opponent|\bopponent's benched pokemon\b.*\bswitch|"
        r"\bswitch out your opponent's active pokemon\b"
    ):
        families.add("opponent_switch")
    if has(r"\bheal\b|\bremove .*damage counters?\b"):
        families.add("heal")
    if has(r"\bdiscard\b|\bdiscards?\b"):
        families.add("discard")
    if has(r"\bput\b.*\b(?:into|on(?:to)?)\b|\bshuffle\b.*\binto\b|\bturn\b.*\bface up\b"):
        families.add("move_cards")
    if has(r"\bdiscard pile\b.*\b(?:into|to) your hand\b"):
        families.add("recover")
    if has(r"\bput\b.*\band all attached cards into .* hand\b"):
        families.add("recover")
    if has(r"\bonto your bench\b|\bput .* on(?:to)? your bench\b"):
        families.add("bench")
    if has(r"\bevolve\b|\bdevolve\b"):
        families.add("evolution")
    if has(r"\b(?:more|less) damage\b|\bdamage for each\b"):
        families.add("damage_modifier")
    if has(r"\b(?:this attack )?(?:also )?does \d+ damage\b|\bdo \d+ damage\b"):
        families.add("damage")
    if has(r"\bdamage counters?\b"):
        families.add("damage_counters")
    if has(r"\bdamage isn't affected\b|\bdon't apply weakness and resistance\b"):
        families.add("damage_override")
    if has(
        r"\bpoisoned\b|\bburned\b|\basleep\b|\bparalyzed\b|\bconfused\b|"
        r"\baffected by that special condition\b"
    ):
        families.add("status")
    if has(r"\bprevent all damage\b|\btakes? \d+ less damage\b"):
        families.add("damage_prevention")
    if has(r"\bretreat cost\b|\bcan't retreat\b|\bno retreat cost\b"):
        families.add("retreat_modifier")
    if has(r"\bprize cards?\b"):
        families.add("prize")
    if has(r"\bshuffl(?:e|es|ed|ing)\b|\btop of .* deck\b|\bbottom of .* deck\b"):
        families.add("deck_manipulation")
    if has(r"\bmove\b.*\benergy\b"):
        families.add("energy_movement")
    if has(r"\battacks? and use it as this attack\b"):
        families.add("copy_reference")
    if has(r"\bcan use .*attack\b|\buse an attack .*twice\b|\battack again\b"):
        families.add("grant_attack")
    if has(r"\brecovers? from all special conditions\b"):
        families.add("status_recovery")
    if has(
        r"\bgets? [+-]\d+ hp\b|\bhas no abilities\b|\bhave no abilities\b|"
        r"\bweakness .* is now\b|\bhas no weakness\b|\battacks?.*costs?.*more\b|"
        r"\battacks?.*costs?.*less\b|\bbase damage is \d+\b|"
        r"\bignore all .*energy.*costs?\b|\bremaining hp becomes \d+\b|"
        r"\bdoesn't stack\b|\bonly works once per game\b|"
        r"\bremain on the new pokemon\b|\bcan use attacks during\b|"
        r"\bplay this card as if it were\b|\bmay have up to \d+ pokemon tool\b|"
        r"\bcan have up to \d+ pokemon on their bench\b"
    ):
        families.add("property_modifier")
    if has(r"\bhave no effect\b"):
        families.add("disable_effect")
    if has(r"\bput this pokemon into play\b"):
        families.add("put_into_play")
    if has(r"\bput it face down in the active spot\b"):
        families.add("put_into_play")
    if has(r"\bdoes nothing\b|\bdoesn't happen\b"):
        families.add("no_op")
    if has(r"\bflips? (?:a|\d+) coins?\b|\brandom\b"):
        families.add("random")
    if has(r"\bonce during .*you may use this ability\b"):
        families.add("activation_declaration")
    if has(r"\bas often as .*you may use this ability\b"):
        families.add("activation_declaration")
    if has(r"\bswitch a card from .* with .* card\b"):
        families.add("exchange_cards")
    if has(r"\bchoose\b"):
        families.add("choose")
    if has(r"\byour turn ends\b|\btheir turn ends\b"):
        families.add("end_turn")
    if has(
        r"\byou can use this card only\b|"
        r"\bif you go first, you may use this card during your first turn\b"
    ):
        families.add("activation_prerequisite")
    if has(r"\byou may\b|\bup to \d+\b"):
        families.add("optional")
    if has(r"(?:^|[.!?]\s*)if\b|\bif you do\b|\bas long as\b"):
        families.add("conditional")
    if has(r"\bknock(?:ed)? out\b"):
        families.add("knock_out")
    if has(r"\bcan't\b|\bcan only\b|\bprevent\b|\bas long as\b"):
        families.add("persistent_rule")
    return tuple(sorted(families))


__all__ = ["normalize_source_text", "source_semantic_families"]
