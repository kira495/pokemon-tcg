from __future__ import annotations

from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any, Mapping

from pokemon_tcg_ai.card_db import load_card_db


class AreaType(IntEnum):
    DECK = 1
    HAND = 2
    ACTIVE = 4
    BENCH = 5
    DISCARD = 6
    PRIZE = 7
    STADIUM = 8
    LOOKING = 9


class SelectContext(IntEnum):
    MAIN = 0
    SETUP_ACTIVE_POKEMON = 1
    SETUP_BENCH_POKEMON = 2
    TO_ACTIVE = 3
    SWITCH = 4
    TO_BENCH = 5
    TO_HAND = 6
    CHOOSE_PRIZE = 7
    CARD_DISCARD_COST = 8
    RECOVER_FROM_DISCARD = 9
    BOTTOM_DECK_COST = 10
    RESET_PRIZES = 11
    MOVE_DAMAGE_SOURCE = 13
    ATTACK_TARGET = 15
    MOVE_DAMAGE_TARGET = 16
    EVOLUTION_EFFECT_SOURCE = 18
    EVOLUTION_EFFECT_CARD = 19
    ATTACH_EFFECT_TARGET = 21
    ATTACH_EFFECT_SOURCE = 22
    INSPECT_PRIZE = 24
    DISCARD = 30
    ATTACH_FROM = 31
    DAMAGE_COUNTER = 32
    DAMAGE_COUNTER_ANY = 33
    DISABLE_ATTACK = 36
    RARE_CANDY_EVOLVE = 37
    MULLIGAN_DRAW_COUNT = 38
    IS_FIRST = 41
    MULLIGAN_CHOICE = 42
    OPTIONAL_ABILITY = 43
    TOP_DECK_ORDER_CHOICE = 44


class OptionType(IntEnum):
    RAW_NUMBER = 0
    YES = 1
    NO = 2
    CARD = 3
    NUMBER = 4
    ENERGY = 5
    ENERGY_CARD = 5
    DISCARD_ENERGY = 6
    PLAY = 7
    ATTACH = 8
    EVOLVE = 9
    ABILITY = 10
    PLAY_FOSSIL = 11
    RETREAT = 12
    ATTACK = 13
    END = 14


class CardType(StrEnum):
    POKEMON = "pokemon"
    BASIC_ENERGY = "basic_energy"
    SPECIAL_ENERGY = "special_energy"
    ITEM = "item"
    SUPPORTER = "supporter"
    STADIUM = "stadium"
    TOOL = "tool"
    TRAINER = "trainer"
    UNKNOWN = "unknown"


class EnergyType(StrEnum):
    GRASS = "G"
    FIRE = "R"
    WATER = "W"
    LIGHTNING = "L"
    PSYCHIC = "P"
    FIGHTING = "F"
    DARKNESS = "D"
    METAL = "M"
    DRAGON = "N"
    COLORLESS = "C"
    NONE = ""


class AttrDict:
    def __init__(self, raw: Mapping[str, Any] | None = None, **values: Any) -> None:
        object.__setattr__(self, "raw", dict(raw or {}))
        object.__setattr__(self, "_values", values)

    def __getattr__(self, name: str) -> Any:
        values = object.__getattribute__(self, "_values")
        if name in values:
            return values[name]
        raw = object.__getattribute__(self, "raw")
        if name in raw:
            return raw[name]
        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        self._values[name] = value


class Card(AttrDict):
    @property
    def id(self) -> int:
        return int(self._values.get("id", self.raw.get("id", 0)))

    @property
    def cardId(self) -> int:
        return self.id


class Pokemon(Card):
    pass


class Observation(AttrDict):
    pass


class State(AttrDict):
    pass


class Log(AttrDict):
    pass


class LogType(IntEnum):
    UNKNOWN = 0
    SETUP_BASIC_CHECK = 1
    TURN_START = 2
    TURN_END = 3
    DRAW = 4
    FIRST_PLAYER = 5
    MOVE_CARD = 6
    SET_ACTIVE = 7
    SWITCH_ACTIVE = 8
    PLAY_CARD = 10
    ATTACH = 11
    EVOLVE = 12
    ATTACK = 15
    DAMAGE = 16


_CARD_DB: dict[int, Any] | None = None


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _cards() -> dict[int, Any]:
    global _CARD_DB
    if _CARD_DB is None:
        _CARD_DB = load_card_db(_repo_root() / "data" / "EN_Card_Data.csv")
    return _CARD_DB


def _energy_symbol(value: str | None) -> EnergyType:
    clean = (value or "").strip("{} ")
    for energy in EnergyType:
        if energy.value == clean:
            return energy
    return EnergyType.NONE


def _card_type(card_def: Any) -> CardType:
    if card_def.is_pokemon:
        return CardType.POKEMON
    if card_def.is_basic_energy:
        return CardType.BASIC_ENERGY
    if card_def.is_special_energy:
        return CardType.SPECIAL_ENERGY
    if card_def.trainer_kind.value == "item":
        return CardType.ITEM
    if card_def.trainer_kind.value == "supporter":
        return CardType.SUPPORTER
    if card_def.trainer_kind.value == "stadium":
        return CardType.STADIUM
    if card_def.trainer_kind.value == "tool":
        return CardType.TOOL
    if card_def.is_trainer:
        return CardType.TRAINER
    return CardType.UNKNOWN


def all_card_data() -> list[Card]:
    data: list[Card] = []
    for card_def in _cards().values():
        data.append(
            Card(
                {
                    "id": card_def.card_id,
                    "cardId": card_def.card_id,
                    "name": card_def.name,
                },
                id=card_def.card_id,
                cardId=card_def.card_id,
                name=card_def.name,
                cardType=_card_type(card_def),
                weakness=_energy_symbol(card_def.weakness),
                resistance=_energy_symbol(card_def.resistance),
                ex=card_def.is_ex,
                megaEx="Mega" in card_def.rule and card_def.is_ex,
                stage1=card_def.is_stage1,
                stage2=card_def.is_stage2,
            )
        )
    return data


def _enum_or_raw(enum_cls: type[IntEnum], value: Any) -> Any:
    if value is None:
        return None
    try:
        return enum_cls(int(value))
    except ValueError:
        return int(value)


def _wrap_card(raw: Any, force_pokemon: bool = False) -> Card | Pokemon | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        return raw
    card_id = int(raw.get("id", 0) or 0)
    card_def = _cards().get(card_id)
    is_pokemon = force_pokemon or bool(card_def and card_def.is_pokemon and "hp" in raw)
    cls = Pokemon if is_pokemon else Card
    values = {key: _wrap_value(value) for key, value in raw.items()}
    values.setdefault("id", card_id)
    values.setdefault("cardId", card_id)
    values.setdefault("serial", raw.get("serial"))
    values.setdefault("playerIndex", raw.get("playerIndex"))
    values.setdefault("energies", tuple(raw.get("energies") or ()))
    values.setdefault("energyCards", tuple(_wrap_card(card) for card in raw.get("energyCards") or ()))
    values.setdefault("tools", tuple(_wrap_card(card) for card in raw.get("tools") or ()))
    values.setdefault("preEvolution", tuple(_wrap_card(card) for card in raw.get("preEvolution") or ()))
    values.setdefault("hp", int(raw.get("hp") or 0))
    values.setdefault("maxHp", int(raw.get("maxHp") or raw.get("hp") or 0))
    return cls(raw, **values)


def _wrap_option(raw: Mapping[str, Any]) -> AttrDict:
    values = {key: _wrap_value(value) for key, value in raw.items()}
    values["type"] = _enum_or_raw(OptionType, raw.get("type"))
    for key in ("area", "inPlayArea"):
        if key in raw:
            values[key] = _enum_or_raw(AreaType, raw.get(key))
    values.setdefault("index", int(raw.get("index") or 0))
    values.setdefault("playerIndex", int(raw.get("playerIndex") or 0))
    values.setdefault("inPlayIndex", int(raw.get("inPlayIndex") or 0))
    values.setdefault("inPlayArea", AreaType.ACTIVE)
    values.setdefault("area", AreaType.HAND)
    values.setdefault("number", int(raw.get("number", raw.get("count", 0)) or 0))
    values.setdefault("attackId", int(raw.get("attackId") or 0))
    return AttrDict(raw, **values)


def _wrap_log(raw: Mapping[str, Any]) -> Log:
    values = {key: _wrap_value(value) for key, value in raw.items()}
    values["type"] = _enum_or_raw(LogType, raw.get("type"))
    for key in ("fromArea", "toArea"):
        if key in raw:
            values[key] = _enum_or_raw(AreaType, raw.get(key))
    return Log(raw, **values)


def _wrap_player(raw: Mapping[str, Any]) -> AttrDict:
    values = {key: _wrap_value(value) for key, value in raw.items()}
    values["active"] = tuple(_wrap_card(card, True) for card in raw.get("active") or ())
    values["bench"] = tuple(_wrap_card(card, True) for card in raw.get("bench") or ())
    values["hand"] = tuple(_wrap_card(card) for card in raw.get("hand") or ())
    values["discard"] = tuple(_wrap_card(card) for card in raw.get("discard") or ())
    values["prize"] = tuple(_wrap_card(card) for card in raw.get("prize") or ())
    return AttrDict(raw, **values)


def _wrap_select(raw: Mapping[str, Any]) -> AttrDict:
    values = {key: _wrap_value(value) for key, value in raw.items()}
    values["context"] = _enum_or_raw(SelectContext, raw.get("context"))
    values["contextCard"] = _wrap_card(raw.get("contextCard"))
    values["effect"] = _wrap_card(raw.get("effect"))
    values["option"] = tuple(_wrap_option(option) for option in raw.get("option") or ())
    values["deck"] = tuple(_wrap_card(card) for card in raw.get("deck") or ())
    values["maxCount"] = int(raw.get("maxCount") or 0)
    values["minCount"] = int(raw.get("minCount") or 0)
    return AttrDict(raw, **values)


def _wrap_current(raw: Mapping[str, Any]) -> State:
    values = {key: _wrap_value(value) for key, value in raw.items()}
    values["players"] = tuple(_wrap_player(player) for player in raw.get("players") or ())
    values["stadium"] = tuple(_wrap_card(card) for card in raw.get("stadium") or ())
    values["looking"] = tuple(_wrap_card(card) for card in raw.get("looking") or ())
    return State(raw, **values)


def _wrap_value(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_wrap_value(item) for item in value)
    if isinstance(value, Mapping):
        return AttrDict(value, **{key: _wrap_value(child) for key, child in value.items()})
    return value


def to_observation_class(obs_dict: dict[str, Any]) -> Observation:
    select_raw = obs_dict.get("select")
    current_raw = obs_dict.get("current")
    values = {
        "select": _wrap_select(select_raw) if isinstance(select_raw, Mapping) else None,
        "current": _wrap_current(current_raw) if isinstance(current_raw, Mapping) else None,
        "logs": tuple(_wrap_log(log) for log in obs_dict.get("logs") or () if isinstance(log, Mapping)),
        "search_begin_input": obs_dict.get("search_begin_input"),
    }
    return Observation(obs_dict, **values)
