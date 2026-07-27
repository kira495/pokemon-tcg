from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path

from pokemon_tcg_ai.actions import (
    AbilityOption,
    AttachOption,
    AttackOption,
    CardOption,
    EndOption,
    EnergyCardOption,
    EnergyOption,
    EvolveOption,
    PlayOption,
    SelectionPrompt,
    SkillOption,
)
from pokemon_tcg_ai.cabt_protocol import (
    AreaType,
    OptionType,
    SelectContext,
    SelectType,
)
from pokemon_tcg_ai.card_db import (
    build_card_definition_index,
    load_card_db,
)
from pokemon_tcg_ai.events import (
    AttachEvent,
    AttackEvent,
    DevolveEvent,
    EvidenceKind,
    EventVisibility,
    EvolveEvent,
    LogType,
    MoveAttachedEvent,
    PlayEvent,
)
from pokemon_tcg_ai.effect_ir import EffectSource, NoOpNode
from pokemon_tcg_ai.effect_audit import load_raw_effect_records
from pokemon_tcg_ai.links import (
    DefinitionLinkIndexError,
    LinkEvidence,
    LinkStatus,
    build_definition_link_index,
    resolve_observation_links,
)
from pokemon_tcg_ai.models import (
    CardInstance,
    CardReference,
    ComponentKind,
    EnergyType,
    GameSnapshot,
    PlayerIndex,
    PlayerSnapshot,
    PokemonInPlay,
    TurnPlayerSource,
)
from pokemon_tcg_ai.observation import parse_observation


ROOT = Path(__file__).resolve().parents[1]
CARD_DATA = ROOT / "data" / "EN_Card_Data.csv"
LINUX_PROMPTS = (
    ROOT / "tests" / "fixtures" / "cabt_protocol" / "linux_v1_prompts.json"
)


def _pokemon(
    card_id: int,
    serial: int,
    *,
    zone: AreaType,
    energies=(),
    energy_cards=(),
) -> PokemonInPlay:
    from pokemon_tcg_ai.models import Zone

    return PokemonInPlay(
        card_id=card_id,
        name=f"card {card_id}",
        hp=100,
        max_hp=100,
        zone=Zone.ACTIVE if zone == AreaType.ACTIVE else Zone.BENCH,
        serial=serial,
        player_index=PlayerIndex.PLAYER_0,
        energies=tuple(energies),
        energy_cards=tuple(energy_cards),
    )


def _player(
    index: PlayerIndex,
    *,
    active: PokemonInPlay | None = None,
    bench: tuple[PokemonInPlay | None, ...] = (),
    hand: tuple[CardInstance | None, ...] | None = (),
) -> PlayerSnapshot:
    return PlayerSnapshot(
        index=index,
        active_slots=(active,) if active is not None else (),
        bench=bench,
        bench_max=5,
        hand=hand,
        hand_count=len(hand or ()),
        deck_count=40,
        prizes_left=6,
        discard=(),
    )


def _snapshot() -> GameSnapshot:
    return GameSnapshot(
        turn=2,
        players=(
            _player(
                PlayerIndex.PLAYER_0,
                # Deliberately not the owner of attack 6: copied attacks must
                # link to the definition they execute, not the runtime actor.
                active=_pokemon(
                    979,
                    100,
                    zone=AreaType.ACTIVE,
                    energies=(EnergyType.FIRE, EnergyType.COLORLESS),
                    energy_cards=(
                        CardInstance(
                            2,
                            serial=110,
                            player_index=PlayerIndex.PLAYER_0,
                        ),
                        CardInstance(
                            1,
                            serial=111,
                            player_index=PlayerIndex.PLAYER_0,
                        ),
                    ),
                ),
                bench=(_pokemon(652, 101, zone=AreaType.BENCH),),
                hand=(
                    CardInstance(
                        1099,
                        serial=102,
                        player_index=PlayerIndex.PLAYER_0,
                    ),
                    CardInstance(
                        15,
                        serial=103,
                        player_index=PlayerIndex.PLAYER_0,
                    ),
                ),
            ),
            _player(PlayerIndex.PLAYER_1, hand=None),
        ),
        decision_player_index=PlayerIndex.PLAYER_0,
        view_player_index=PlayerIndex.PLAYER_0,
        first_player_index=PlayerIndex.PLAYER_0,
        turn_player_index=PlayerIndex.PLAYER_0,
        raw={},
        turn_player_source=TurnPlayerSource.TURN_FORMULA,
    )


def _prompt(*options, context=SelectContext.MAIN, context_card=None, effect=None):
    return SelectionPrompt(
        select_type=SelectType.MAIN,
        context=context,
        min_count=1,
        max_count=1,
        remain_damage_counter=0,
        remain_energy_cost=0,
        context_card=context_card,
        effect=effect,
        deck=None,
        options=tuple(options),
        raw={},
    )


class DefinitionLinkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cards = load_card_db(CARD_DATA)
        cls.card_index = build_card_definition_index(cls.cards)
        cls.index = build_definition_link_index(cls.card_index)

    def test_static_index_proves_every_component_and_effect_source(self) -> None:
        self.assertIs(self.index.definition_index, self.card_index)
        self.assertIs(self.index.cards, self.card_index.cards)
        self.assertFalse(hasattr(self.card_index, "attacks_by_id"))
        candidates = tuple(
            candidate
            for values in self.index.components_by_card.values()
            for candidate in values
        )
        self.assertEqual(len(candidates), 2014)
        self.assertEqual(len(self.index.attacks_by_id), 1556)
        self.assertEqual(self.index.effect_count, 1481)
        self.assertEqual(
            sum(len(candidate.effect_ids) for candidate in candidates),
            1481,
        )
        self.assertEqual(
            len({candidate.reference for candidate in candidates}),
            len(candidates),
        )
        self.assertEqual(
            self.index.link_fingerprint,
            "ab62d668b7fb6729c400687293df4802390dea1d5d75208a319057171f9e318e",
        )
        self.assertEqual(
            self.index.link_fingerprint,
            build_definition_link_index(self.cards).link_fingerprint,
        )
        self.assertEqual(len(self.index.definition_fingerprint), 64)
        self.assertEqual(
            self.index.definition_fingerprint,
            build_definition_link_index(self.cards).definition_fingerprint,
        )

    def test_definition_fingerprint_changes_with_effect_semantics(self) -> None:
        card = self.cards[21]
        attack = card.attacks[0]
        effect = attack.semantic_effects[0]
        changed_effect = replace(
            effect,
            body=NoOpNode("deliberately changed semantics"),
        )
        changed_attack = replace(
            attack,
            semantic_effects=(changed_effect,),
        )
        changed_cards = dict(self.cards)
        changed_cards[card.card_id] = replace(
            card,
            attacks=(changed_attack, *card.attacks[1:]),
        )

        changed_index = build_definition_link_index(changed_cards)
        self.assertEqual(
            changed_index.link_fingerprint,
            self.index.link_fingerprint,
        )
        self.assertNotEqual(
            changed_index.definition_fingerprint,
            self.index.definition_fingerprint,
        )

    def test_component_identity_does_not_depend_on_display_name(self) -> None:
        old = EffectSource(652, "Mega Venusaur ex", "ability", "Old", 0)
        renamed = EffectSource(
            652,
            "Localized Card Name",
            "ability",
            "Renamed Ability",
            0,
        )
        self.assertEqual(old.stable_id, renamed.stable_id)

        attack_before = EffectSource(
            24,
            "Card",
            "attack",
            "Old Attack Name",
            0,
            attack_id=6,
        )
        attack_after = EffectSource(
            24,
            "Card",
            "attack",
            "New Attack Name",
            99,
            attack_id=6,
        )
        self.assertEqual(attack_before.stable_id, attack_after.stable_id)

    def test_audit_loader_and_production_definitions_share_exact_ids(
        self,
    ) -> None:
        records, _ = load_raw_effect_records(CARD_DATA)
        records_by_id = {
            record.source.stable_id: record for record in records
        }
        definition_effect_ids = {
            effect_id
            for candidates in self.index.components_by_card.values()
            for candidate in candidates
            for effect_id in candidate.effect_ids
        }
        self.assertEqual(set(records_by_id), definition_effect_ids)

        # The printed fossil rows are Play then Ability, while CABT skills[]
        # orders Ability then Play. Reporting preserves the printed label;
        # link identity uses exact engine component order.
        fossil = [
            record for record in records if record.card_id == 1099
        ]
        play = next(
            record
            for record in fossil
            if record.source.component_kind == "play_effect"
        )
        self.assertEqual(play.source_kind, "Item")
        self.assertEqual(play.component_index, 0)
        self.assertEqual(play.source.component_index, 1)

    def test_index_rejects_owner_or_component_order_drift(self) -> None:
        card = self.cards[24]
        broken_attack = replace(card.attacks[0], card_id=999)
        broken_cards = dict(self.cards)
        broken_cards[24] = replace(
            card,
            attacks=(broken_attack, *card.attacks[1:]),
        )
        with self.assertRaises(DefinitionLinkIndexError):
            build_definition_link_index(broken_cards)

    def test_option_links_are_position_stable_and_never_guess(self) -> None:
        prompt = _prompt(
            AttackOption(
                choice_index=0,
                option_type=OptionType.ATTACK,
                raw={},
                attack_id=6,
            ),
            AbilityOption(
                choice_index=1,
                option_type=OptionType.ABILITY,
                raw={},
                area=AreaType.BENCH,
                area_index=0,
            ),
            SkillOption(
                choice_index=2,
                option_type=OptionType.SKILL,
                raw={},
                card_id=1099,
                serial=102,
            ),
            PlayOption(
                choice_index=3,
                option_type=OptionType.PLAY,
                raw={},
                hand_index=0,
            ),
            AttachOption(
                choice_index=4,
                option_type=OptionType.ATTACH,
                raw={},
                card_area=AreaType.HAND,
                card_index=1,
                in_play_area=AreaType.ACTIVE,
                in_play_index=0,
            ),
            EvolveOption(
                choice_index=5,
                option_type=OptionType.EVOLVE,
                raw={},
                evolution_area=AreaType.HAND,
                evolution_index=0,
                in_play_area=AreaType.ACTIVE,
                in_play_index=0,
            ),
            EnergyOption(
                choice_index=6,
                option_type=OptionType.ENERGY,
                raw={},
                area=AreaType.ACTIVE,
                area_index=0,
                player_index=PlayerIndex.PLAYER_0,
                energy_index=1,
                count=1,
            ),
            EndOption(
                choice_index=7,
                option_type=OptionType.END,
                raw={},
            ),
        )
        links = resolve_observation_links(
            snapshot=_snapshot(),
            prompt=prompt,
            events=(),
            definition_index=self.index,
        )

        attack = links.option(0)
        self.assertEqual(attack.status, LinkStatus.EXACT)
        self.assertEqual(attack.runtime_card.card_id, 979)
        self.assertEqual(attack.definition_card_id, 24)
        self.assertEqual(attack.exact_component.reference.attack_id, 6)

        ability = links.option(1)
        self.assertEqual(ability.status, LinkStatus.EXACT)
        self.assertEqual(
            ability.exact_component.reference.kind,
            ComponentKind.ABILITY,
        )
        self.assertEqual(ability.definition_card_id, 652)

        skill = links.option(2)
        self.assertEqual(skill.status, LinkStatus.AMBIGUOUS)
        self.assertEqual(
            {candidate.reference.card_id for candidate in skill.candidates},
            {1099},
        )
        self.assertEqual(
            {candidate.reference.kind for candidate in skill.candidates},
            {ComponentKind.ABILITY, ComponentKind.PLAY_EFFECT},
        )

        play = links.option(3)
        self.assertEqual(play.status, LinkStatus.EXACT)
        self.assertEqual(
            play.exact_component.reference.kind,
            ComponentKind.PLAY_EFFECT,
        )

        attach = links.option(4)
        self.assertEqual(attach.status, LinkStatus.EXACT)
        self.assertEqual(
            attach.exact_component.reference.kind,
            ComponentKind.ATTACH_EFFECT,
        )
        self.assertEqual(
            links.options[4].target.definition_card_id,
            979,
        )
        self.assertEqual(
            links.options[4].target.status,
            LinkStatus.CARD_ONLY,
        )

        evolve_item = links.options[5]
        self.assertEqual(evolve_item.subject.definition_card_id, 1099)
        self.assertEqual(evolve_item.target.definition_card_id, 979)
        self.assertEqual(evolve_item.target.status, LinkStatus.CARD_ONLY)

        energy_item = links.options[6]
        self.assertIsNone(energy_item.subject)
        self.assertEqual(energy_item.target.definition_card_id, 1)
        self.assertEqual(energy_item.target.runtime_card.serial, 111)
        self.assertIsNotNone(energy_item.energy_selection)
        self.assertEqual(
            energy_item.energy_selection.host.card_id,
            979,
        )
        self.assertEqual(energy_item.energy_selection.energy_index, 1)
        self.assertEqual(energy_item.energy_selection.count, 1)
        self.assertEqual(
            energy_item.energy_selection.effective_type,
            EnergyType.COLORLESS,
        )
        self.assertEqual(
            links.option(7).status,
            LinkStatus.NOT_APPLICABLE,
        )

    def test_energy_card_option_targets_the_physical_attachment_only(
        self,
    ) -> None:
        links = resolve_observation_links(
            snapshot=_snapshot(),
            prompt=_prompt(
                EnergyCardOption(
                    choice_index=0,
                    option_type=OptionType.ENERGY_CARD,
                    raw={},
                    area=AreaType.ACTIVE,
                    area_index=0,
                    player_index=PlayerIndex.PLAYER_0,
                    energy_index=0,
                )
            ),
            events=(),
            definition_index=self.index,
        )
        item = links.options[0]
        self.assertIsNone(item.subject)
        self.assertEqual(item.target.definition_card_id, 2)
        self.assertEqual(item.target.runtime_card.serial, 110)
        self.assertIsNone(item.energy_selection)

    def test_multi_energy_card_does_not_shift_effective_type_lookup(
        self,
    ) -> None:
        snapshot = _snapshot()
        active = _pokemon(
            979,
            100,
            zone=AreaType.ACTIVE,
            energies=(
                EnergyType.COLORLESS,
                EnergyType.COLORLESS,
                EnergyType.FIRE,
            ),
            energy_cards=(
                CardInstance(
                    10,
                    serial=110,
                    player_index=PlayerIndex.PLAYER_0,
                ),
                CardInstance(
                    2,
                    serial=111,
                    player_index=PlayerIndex.PLAYER_0,
                ),
            ),
        )
        snapshot = replace(
            snapshot,
            players=(
                replace(snapshot.players[0], active_slots=(active,)),
                snapshot.players[1],
            ),
        )
        links = resolve_observation_links(
            snapshot=snapshot,
            prompt=_prompt(
                EnergyOption(
                    choice_index=0,
                    option_type=OptionType.ENERGY,
                    raw={},
                    area=AreaType.ACTIVE,
                    area_index=0,
                    player_index=PlayerIndex.PLAYER_0,
                    energy_index=1,
                    count=1,
                )
            ),
            events=(),
            definition_index=self.index,
        )
        item = links.options[0]
        self.assertEqual(item.target.definition_card_id, 2)
        self.assertIsNone(item.energy_selection.effective_type)

    def test_required_option_player_never_defaults_to_decision_player(
        self,
    ) -> None:
        links = resolve_observation_links(
            snapshot=_snapshot(),
            prompt=_prompt(
                CardOption(
                    choice_index=0,
                    option_type=OptionType.CARD,
                    raw={"area": 4, "index": 0},
                    area=AreaType.ACTIVE,
                    area_index=0,
                    player_index=None,
                )
            ),
            events=(),
            definition_index=self.index,
        )
        target = links.options[0].target
        self.assertIsNotNone(target)
        self.assertEqual(target.status, LinkStatus.UNRESOLVED)
        self.assertIsNone(target.runtime_card)
        self.assertIn(
            "missing_required_option_player_index",
            {issue.code for issue in target.issues},
        )

    def test_invalid_required_option_player_is_link_local_issue(
        self,
    ) -> None:
        links = resolve_observation_links(
            snapshot=_snapshot(),
            prompt=_prompt(
                CardOption(
                    choice_index=0,
                    option_type=OptionType.CARD,
                    raw={},
                    area=AreaType.ACTIVE,
                    area_index=0,
                    player_index=9,
                ),
                EnergyOption(
                    choice_index=1,
                    option_type=OptionType.ENERGY,
                    raw={},
                    area=AreaType.ACTIVE,
                    area_index=0,
                    player_index=9,
                    energy_index=0,
                    count=1,
                ),
            ),
            events=(),
            definition_index=self.index,
        )
        for item in links.options:
            with self.subTest(choice_index=item.choice_index):
                self.assertEqual(item.target.status, LinkStatus.UNRESOLVED)
                self.assertIn(
                    "invalid_option_player_index",
                    {issue.code for issue in item.target.issues},
                )
        self.assertIn(
            "invalid_option_player_index",
            {
                issue.code
                for issue in links.options[1].energy_selection.issues
            },
        )

    def test_missing_in_play_index_never_defaults_to_active_slot_zero(
        self,
    ) -> None:
        links = resolve_observation_links(
            snapshot=_snapshot(),
            prompt=_prompt(
                AttachOption(
                    choice_index=0,
                    option_type=OptionType.ATTACH,
                    raw={},
                    card_area=AreaType.HAND,
                    card_index=1,
                    in_play_area=AreaType.ACTIVE,
                    in_play_index=None,
                )
            ),
            events=(),
            definition_index=self.index,
        )
        target = links.options[0].target
        self.assertEqual(target.status, LinkStatus.UNRESOLVED)
        self.assertIsNone(target.runtime_card)
        self.assertNotEqual(target.definition_card_id, 979)

    def test_missing_energy_count_is_not_claimed_as_evidence(self) -> None:
        links = resolve_observation_links(
            snapshot=None,
            prompt=_prompt(
                EnergyOption(
                    choice_index=0,
                    option_type=OptionType.ENERGY,
                    raw={},
                    area=AreaType.ACTIVE,
                    area_index=0,
                    player_index=PlayerIndex.PLAYER_0,
                    energy_index=0,
                    count=None,
                )
            ),
            events=(),
            definition_index=self.index,
        )
        selection = links.options[0].energy_selection
        self.assertIn(LinkEvidence.ENERGY_UNIT_INDEX, selection.evidence)
        self.assertNotIn(LinkEvidence.ENERGY_UNIT_COUNT, selection.evidence)

    def test_unknown_attack_id_is_unresolved_instead_of_name_matched(
        self,
    ) -> None:
        prompt = _prompt(
            AttackOption(
                choice_index=0,
                option_type=OptionType.ATTACK,
                raw={"attackId": 999999},
                attack_id=999999,
            )
        )
        links = resolve_observation_links(
            snapshot=_snapshot(),
            prompt=prompt,
            events=(),
            definition_index=self.index,
        )
        link = links.option(0)
        self.assertEqual(link.status, LinkStatus.UNRESOLVED)
        self.assertEqual(link.candidates, ())
        self.assertIn("unknown_attack_id", {i.code for i in link.issues})

    def test_activate_context_is_card_exact_and_component_honest(self) -> None:
        raw_card = {"id": 652, "serial": 101, "playerIndex": 0}
        links = resolve_observation_links(
            snapshot=_snapshot(),
            prompt=_prompt(
                context=SelectContext.ACTIVATE,
                context_card=raw_card,
                effect=raw_card,
            ),
            events=(),
            definition_index=self.index,
        )
        self.assertEqual(links.prompt_context.status, LinkStatus.EXACT)
        self.assertEqual(links.prompt_effect.status, LinkStatus.EXACT)
        self.assertEqual(
            links.prompt_effect.exact_component.reference.kind,
            ComponentKind.ABILITY,
        )
        self.assertIn(
            LinkEvidence.CONTEXT_CARD,
            links.prompt_effect.evidence,
        )

        fossil = {"id": 1099, "serial": 102, "playerIndex": 0}
        ambiguous = resolve_observation_links(
            snapshot=_snapshot(),
            prompt=_prompt(
                context=SelectContext.ACTIVATE,
                context_card=fossil,
                effect=fossil,
            ),
            events=(),
            definition_index=self.index,
        )
        self.assertEqual(
            ambiguous.prompt_context.status,
            LinkStatus.AMBIGUOUS,
        )
        self.assertEqual(
            {c.reference.card_id for c in ambiguous.prompt_context.candidates},
            {1099},
        )

        attacks_only = {"id": 24, "serial": 200, "playerIndex": 0}
        inconsistent = resolve_observation_links(
            snapshot=_snapshot(),
            prompt=_prompt(
                context=SelectContext.ACTIVATE,
                context_card=attacks_only,
                effect=attacks_only,
            ),
            events=(),
            definition_index=self.index,
        )
        self.assertEqual(
            inconsistent.prompt_context.status,
            LinkStatus.UNRESOLVED,
        )
        self.assertEqual(
            inconsistent.prompt_effect.status,
            LinkStatus.UNRESOLVED,
        )
        self.assertIn(
            "unresolved_component_link",
            {issue.code for issue in inconsistent.issues},
        )

    def test_attack_event_disambiguates_prompt_effect_component(self) -> None:
        card = CardReference(24, serial=200, player_index=0)
        event = AttackEvent(
            sequence_index=0,
            log_type=LogType.ATTACK,
            raw={},
            evidence=EvidenceKind.OBSERVED,
            visibility=EventVisibility.VISIBLE,
            player_index=PlayerIndex.PLAYER_0,
            card=card,
            attack_id=6,
        )
        links = resolve_observation_links(
            snapshot=_snapshot(),
            prompt=_prompt(
                effect={"id": 24, "serial": 200, "playerIndex": 0},
            ),
            events=(event,),
            definition_index=self.index,
        )
        self.assertEqual(links.prompt_effect.status, LinkStatus.EXACT)
        self.assertEqual(
            links.prompt_effect.exact_component.reference.attack_id,
            6,
        )
        self.assertIn(
            LinkEvidence.EVENT_ATTACK_ID,
            links.prompt_effect.evidence,
        )
        self.assertEqual(links.events[0].link.status, LinkStatus.EXACT)

    def test_event_links_preserve_every_source_and_target_identity(
        self,
    ) -> None:
        events = (
            PlayEvent(
                sequence_index=0,
                log_type=LogType.PLAY,
                raw={},
                player_index=PlayerIndex.PLAYER_0,
                card=CardReference(1099, 102, PlayerIndex.PLAYER_0),
            ),
            AttachEvent(
                sequence_index=1,
                log_type=LogType.ATTACH,
                raw={},
                player_index=PlayerIndex.PLAYER_0,
                card=CardReference(15, 103, PlayerIndex.PLAYER_0),
                target=CardReference(979, 100, PlayerIndex.PLAYER_0),
            ),
            EvolveEvent(
                sequence_index=2,
                log_type=LogType.EVOLVE,
                raw={},
                player_index=PlayerIndex.PLAYER_0,
                card=CardReference(1099, 104, PlayerIndex.PLAYER_0),
                target=CardReference(979, 100, PlayerIndex.PLAYER_0),
            ),
            DevolveEvent(
                sequence_index=3,
                log_type=LogType.DEVOLVE,
                raw={},
                player_index=PlayerIndex.PLAYER_0,
                card=CardReference(1099, 104, PlayerIndex.PLAYER_0),
                target=CardReference(979, 100, PlayerIndex.PLAYER_0),
            ),
            MoveAttachedEvent(
                sequence_index=4,
                log_type=LogType.MOVE_ATTACHED,
                raw={},
                player_index=PlayerIndex.PLAYER_0,
                card=CardReference(15, 103, PlayerIndex.PLAYER_0),
                before=CardReference(979, 100, PlayerIndex.PLAYER_0),
                after=CardReference(652, 101, PlayerIndex.PLAYER_0),
            ),
        )
        links = resolve_observation_links(
            snapshot=_snapshot(),
            prompt=None,
            events=events,
            definition_index=self.index,
        )
        self.assertEqual(links.events[0].link.status, LinkStatus.EXACT)
        self.assertEqual(
            links.events[0].link.exact_component.reference.kind,
            ComponentKind.PLAY_EFFECT,
        )
        self.assertEqual(links.events[1].link.status, LinkStatus.EXACT)
        self.assertEqual(
            links.events[1].link.exact_component.reference.kind,
            ComponentKind.ATTACH_EFFECT,
        )
        self.assertEqual(
            links.events[1].target.definition_card_id,
            979,
        )
        self.assertEqual(
            links.events[2].source.definition_card_id,
            1099,
        )
        self.assertEqual(
            links.events[2].target.definition_card_id,
            979,
        )
        self.assertEqual(
            links.events[3].target.definition_card_id,
            979,
        )
        self.assertEqual(
            links.events[4].source.definition_card_id,
            15,
        )
        self.assertEqual(
            links.events[4].before.definition_card_id,
            979,
        )
        self.assertEqual(
            links.events[4].after.definition_card_id,
            652,
        )

    def test_parsed_observation_exposes_the_validated_links(self) -> None:
        parsed = parse_observation(
            {
                "logs": [
                    {
                        "type": int(LogType.ATTACK),
                        "playerIndex": 0,
                        "cardId": 24,
                        "serial": 200,
                        "attackId": 6,
                    }
                ]
            },
            definition_index=self.index,
        )
        self.assertEqual(parsed.issues, ())
        self.assertEqual(
            parsed.definition_links.events[0].link.status,
            LinkStatus.EXACT,
        )
        self.assertEqual(
            parsed.definition_links.events[0]
            .link.exact_component.reference.stable_id,
            "card:24:attack-id:6",
        )

    def test_catalog_absence_is_explicit_but_runtime_identity_survives(
        self,
    ) -> None:
        prompt = _prompt(
            SkillOption(
                choice_index=0,
                option_type=OptionType.SKILL,
                raw={},
                card_id=1099,
                serial=102,
            )
        )
        links = resolve_observation_links(
            snapshot=_snapshot(),
            prompt=prompt,
            events=(),
            definition_index=None,
        )
        link = links.option(0)
        self.assertEqual(link.status, LinkStatus.UNRESOLVED)
        self.assertEqual(link.runtime_card, CardReference(1099, 102))
        self.assertEqual(link.definition_card_id, 1099)

    def test_observation_rejects_a_definition_catalog_mismatch(self) -> None:
        cards = dict(self.cards)
        cards[24] = replace(cards[24], name="drifted definition")
        with self.assertRaisesRegex(ValueError, "different definitions"):
            parse_observation(
                {},
                cards,
                definition_index=self.index,
            )

    def test_recorded_linux_trace_links_are_stable_without_hidden_state(
        self,
    ) -> None:
        fixture = json.loads(LINUX_PROMPTS.read_text(encoding="utf-8"))
        case = next(
            case
            for case in fixture["cases"]
            if case["name"] == "deck_search_to_hand"
        )
        parsed = parse_observation(
            {"select": case["select"]},
            definition_index=self.index,
        )
        self.assertEqual(parsed.issues, ())
        self.assertEqual(
            [
                (item.link.status, item.link.definition_card_id)
                for item in parsed.definition_links.options
            ],
            [
                (LinkStatus.CARD_ONLY, 269),
                (LinkStatus.CARD_ONLY, 269),
            ],
        )
        self.assertEqual(
            parsed.definition_links.prompt_effect.status,
            LinkStatus.EXACT,
        )
        self.assertEqual(
            parsed.definition_links.prompt_effect
            .exact_component.reference.stable_id,
            "card:1121:play_effect:0",
        )
        self.assertEqual(
            parsed.definition_links.link_fingerprint,
            "ab62d668b7fb6729c400687293df4802390dea1d5d75208a319057171f9e318e",
        )
        self.assertEqual(
            parsed.definition_links.definition_fingerprint,
            self.index.definition_fingerprint,
        )


if __name__ == "__main__":
    unittest.main()
