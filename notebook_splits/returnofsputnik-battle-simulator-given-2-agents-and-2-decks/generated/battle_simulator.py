"""
CABT head-to-head battle simulator for local/debug evaluation.

Use case:
  python battle_simulator.py \
      --agent-a deck1.py \
      --agent-b deck2.py \
      --deck-a deck1.csv \
      --deck-b deck2.csv \
      --matches 100

Debug IDs / action metadata:
  DEBUG_AGENT=1 python battle_simulator.py \
      --agent-a deck1.py \
      --agent-b deck2.py \
      --deck-a deck1.csv \
      --deck-b deck2.csv \
      --matches 1 \
      --debug \
      --trace-dir traces \
      --dump-card-ids 1,2,3

This script is intended to run inside an environment where CABT's `cg` package is
available. It uses the low-level CABT game API:
  - battle_start(deck0, deck1)
  - battle_select(select_list)
  - battle_finish()
  - visualize_data()

The script is deliberately defensive because CABT dataclass/dict fields can vary
slightly across versions. It tries both object attributes and dictionary keys.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import inspect
import json
import os
import random
import re
import sys
import time
import traceback
from contextlib import contextmanager
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Iterable

import glob

sys.path.append(glob.glob('/kaggle/input/**/cg-lib', recursive=True)[0])

try:
    from cg.game import battle_start, battle_select, battle_finish, visualize_data
except Exception as e:  # pragma: no cover - only available in CABT runtime
    raise RuntimeError(
        "Could not import CABT game API. Run this inside the CABT/Kaggle environment "
        "where `cg.game` is available."
    ) from e

try:
    from cg.api import all_card_data, all_attack
except Exception:  # pragma: no cover - depends on CABT runtime
    all_card_data = None
    all_attack = None


# ---------------------------------------------------------------------------
# Generic helpers for CABT dict/dataclass access
# ---------------------------------------------------------------------------

_MISSING = object()


def get_any(obj: Any, *keys: str, default: Any = None) -> Any:
    """Return the first matching attr/key from an object or dict."""
    if obj is None:
        return default
    for key in keys:
        if isinstance(obj, dict) and key in obj:
            return obj[key]
        if hasattr(obj, key):
            return getattr(obj, key)
    return default


def get_path(obj: Any, path: str, default: Any = None) -> Any:
    cur = obj
    for part in path.split("."):
        if cur is None:
            return default
        if part.isdigit():
            idx = int(part)
            try:
                cur = cur[idx]
            except Exception:
                return default
        else:
            cur = get_any(cur, part, default=_MISSING)
            if cur is _MISSING:
                return default
    return cur


def to_plain(obj: Any, max_depth: int = 6) -> Any:
    """Best-effort JSON-ish conversion for debug traces."""
    if max_depth <= 0:
        return repr(obj)
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): to_plain(v, max_depth - 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(x, max_depth - 1) for x in obj]
    if hasattr(obj, "__dict__"):
        out = {}
        for k, v in vars(obj).items():
            if k.startswith("_"):
                continue
            out[k] = to_plain(v, max_depth - 1)
        return out
    return repr(obj)


def enum_name(x: Any) -> str:
    """Readable name for enum-ish values."""
    if x is None:
        return "None"
    if hasattr(x, "name"):
        return str(x.name)
    return str(x)


def card_id(card_or_pokemon: Any) -> int | None:
    val = get_any(card_or_pokemon, "id", "cardId", "card_id", default=None)
    try:
        return None if val is None else int(val)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Metadata dump helpers
# ---------------------------------------------------------------------------


def object_public_attrs(obj: Any) -> dict[str, Any]:
    """Return simple public attrs for debugging card/attack dataclasses."""
    attrs: dict[str, Any] = {}
    if isinstance(obj, dict):
        iterator = obj.items()
    else:
        if hasattr(obj, "__dict__"):
            iterator = vars(obj).items()
        else:
            names = [n for n in dir(obj) if not n.startswith("_")]
            tmp = []
            for n in names:
                try:
                    v = getattr(obj, n)
                except Exception:
                    continue
                if not callable(v):
                    tmp.append((n, v))
            iterator = tmp
    for k, v in iterator:
        if str(k).startswith("_"):
            continue
        if isinstance(v, (str, int, float, bool)) or v is None:
            attrs[str(k)] = v
        elif isinstance(v, (list, tuple)):
            attrs[str(k)] = [to_plain(x, 2) for x in v[:8]]
        else:
            attrs[str(k)] = repr(v)
    return attrs


def build_card_name_table() -> dict[int, str]:
    out: dict[int, str] = {}
    if all_card_data is None:
        return out
    try:
        for c in all_card_data():
            cid = get_any(c, "cardId", "id", default=None)
            name = get_any(c, "name", "cardName", default="")
            if cid is not None:
                out[int(cid)] = str(name)
    except Exception:
        pass
    return out


def card_name(cid: int | None, name_table: dict[int, str]) -> str:
    if cid is None:
        return ""
    return name_table.get(cid, f"card:{cid}")


def dump_card_metadata(card_ids: list[int], out_dir: Path, stdout: bool = True) -> None:
    if all_card_data is None:
        print("[meta] all_card_data() unavailable", file=sys.stderr)
        return
    try:
        cards = list(all_card_data())
    except Exception as e:
        print(f"[meta] all_card_data() failed: {e!r}", file=sys.stderr)
        return

    wanted = set(card_ids)
    rows = []
    for c in cards:
        cid = get_any(c, "cardId", "id", default=None)
        try:
            cid_int = int(cid)
        except Exception:
            continue
        if cid_int in wanted:
            row = object_public_attrs(c)
            row["_cardId"] = cid_int
            rows.append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "card_metadata_debug.json"
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    if stdout:
        print(f"[meta] wrote {path}")
        for row in rows:
            print("[card]", json.dumps(row, ensure_ascii=False)[:1200])


def dump_attack_metadata(
    out_dir: Path,
    interesting_names: list[str] | None = None,
    stdout: bool = True,
) -> None:
    if all_attack is None:
        print("[meta] all_attack() unavailable", file=sys.stderr)
        return
    try:
        attacks = list(all_attack())
    except Exception as e:
        print(f"[meta] all_attack() failed: {e!r}", file=sys.stderr)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [object_public_attrs(a) for a in attacks]
    path = out_dir / "all_attack_metadata_debug.json"
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    if stdout:
        print(f"[meta] wrote {path} with {len(rows)} attacks/abilities")

    names = interesting_names
    needles = [n.lower().replace("-", " ") for n in names]

    filtered = []
    for row in rows:
        joined = " ".join(str(v) for v in row.values()).lower().replace("-", " ")
        if any(n in joined for n in needles):
            filtered.append(row)

    fpath = out_dir / "interesting_attack_metadata_debug.json"
    fpath.write_text(json.dumps(filtered, indent=2, ensure_ascii=False), encoding="utf-8")
    if stdout:
        print(f"[meta] wrote {fpath} with {len(filtered)} filtered rows")
        for row in filtered[:80]:
            print("[attack]", json.dumps(row, ensure_ascii=False)[:1600])


# ---------------------------------------------------------------------------
# Agent import and deck loading
# ---------------------------------------------------------------------------


@dataclass
class LoadedAgent:
    label: str
    path: Path
    module: ModuleType
    fn: Callable[[dict], list[int]]
    deck: list[int]


@contextmanager
def staged_deck_csv(agent_path: Path, deck: list[int] | None):
    """Temporarily materialize deck.csv next to an agent during import.

    Many scaffolded CABT agents execute this at module import time:

        file_path = "deck.csv"
        if not os.path.exists(file_path):
            file_path = "/kaggle_simulations/agent/deck.csv"
        with open(file_path) as f: ...

    That means the simulator cannot simply import the module and inject the deck
    later. If we know the intended deck, we write it as `deck.csv` only for the
    duration of the import, then restore whatever was there before.
    """
    target = agent_path.parent / "deck.csv"
    if deck is None:
        yield
        return

    existed = target.exists()
    old_bytes = target.read_bytes() if existed else None
    target.write_text("\n".join(str(x) for x in deck) + "\n", encoding="utf-8")
    try:
        yield
    finally:
        if existed and old_bytes is not None:
            target.write_bytes(old_bytes)
        else:
            try:
                target.unlink()
            except FileNotFoundError:
                pass


def import_agent_module(path: Path, label: str, staged_deck: list[int] | None = None) -> ModuleType:
    """Import an agent file using its own directory as cwd during import.

    This matters because many CABT agents load `deck.csv` at import time from cwd.
    If `staged_deck` is provided, the simulator temporarily writes that deck as
    `deck.csv` next to the agent before executing the module.
    """
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(path)

    mod_name = f"cabt_agent_{label}_{abs(hash(str(path))) & 0xFFFFFFFF:x}_{int(time.time() * 1e6) % 1000000:x}"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {path}")

    old_cwd = os.getcwd()
    old_sys_path = list(sys.path)
    try:
        with staged_deck_csv(path, staged_deck):
            os.chdir(str(path.parent))
            sys.path.insert(0, str(path.parent))
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            spec.loader.exec_module(module)
            return module
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_sys_path


def load_deck_file(deck_path: Path) -> list[int]:
    raw = deck_path.read_text(encoding="utf-8").splitlines()
    ids: list[int] = []
    for line in raw:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        # Accept one ID per line, or CSV-like first column.
        first = re.split(r"[,\s]+", s)[0]
        if first:
            ids.append(int(first))
    if len(ids) != 60:
        raise ValueError(f"{deck_path} contained {len(ids)} IDs; CABT requires exactly 60")
    return ids


def parse_decklist_from_agent_source(agent_path: Path) -> list[int] | None:
    """Best-effort parser for scaffold comments like `Riolu = 677  # ×3`.

    Public CABT scaffold agents often include a complete decklist as Python
    constants plus inline copy-count comments, but still try to read deck.csv at
    import time. This parser extracts those constants before import so we can
    stage a valid deck.csv and avoid FileNotFoundError.
    """
    try:
        text = agent_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = agent_path.read_text(encoding="utf-8-sig")

    # Only parse the explicit Decklist block if present; otherwise fall back to
    # scanning all constant assignments with copy-count comments.
    if "# Decklist" in text:
        text_to_scan = text.split("# Decklist", 1)[1]
        # Stop at first class/function definition after the decklist block.
        text_to_scan = re.split(r"\n(?:class|def)\s+", text_to_scan, maxsplit=1)[0]
    else:
        text_to_scan = text

    deck: list[int] = []
    # Matches examples:
    #   Mega_Lucario_ex = 678  # ×4
    pat = re.compile(
        r"^\s*[A-Za-z_]\w*\s*=\s*(\d+)\s*#.*?(?:×|x|X)\s*(\d+)\b",
        re.MULTILINE,
    )
    for m in pat.finditer(text_to_scan):
        card_id_i = int(m.group(1))
        count_i = int(m.group(2))
        deck.extend([card_id_i] * count_i)

    if len(deck) == 60:
        return deck
    return None


def resolve_deck_before_import(agent_path: Path, explicit_deck: str | None) -> tuple[list[int] | None, str]:
    """Return a deck we can stage before import, plus a human-readable source."""
    if explicit_deck:
        return load_deck_file(Path(explicit_deck)), f"explicit deck file {explicit_deck}"

    sidecar = agent_path.parent / "deck.csv"
    if sidecar.exists():
        return load_deck_file(sidecar), f"sidecar {sidecar}"

    parsed = parse_decklist_from_agent_source(agent_path)
    if parsed is not None:
        return parsed, "parsed # Decklist comments from agent source"

    return None, "unresolved before import"


def infer_deck(module: ModuleType, agent_path: Path, explicit_deck: str | None, preimport_deck: list[int] | None = None) -> list[int]:
    if preimport_deck is not None:
        return [int(x) for x in preimport_deck]

    if explicit_deck:
        return load_deck_file(Path(explicit_deck))

    sidecar = agent_path.parent / "deck.csv"
    if sidecar.exists():
        return load_deck_file(sidecar)

    for attr in ("my_deck", "FALLBACK_DECK", "deck"):
        if hasattr(module, attr):
            value = list(getattr(module, attr))
            deck = [int(x) for x in value]
            if len(deck) == 60:
                return deck

    # Last resort: some agents return deck when select/current are None.
    # This may fail if the agent assumes exact CABT observation schema.
    probe_obs = {"logs": [], "current": None, "select": None}
    try:
        deck = module.agent(probe_obs)
        if isinstance(deck, list) and len(deck) == 60 and all(isinstance(x, int) for x in deck):
            return deck
    except Exception:
        pass

    raise ValueError(
        f"Could not infer deck for {agent_path}. Pass --deck-a/--deck-b explicitly, "
        "put deck.csv next to the agent, or expose module.my_deck/FALLBACK_DECK."
    )


def load_agent(path_str: str, label: str, explicit_deck: str | None) -> LoadedAgent:
    path = Path(path_str).resolve()
    preimport_deck, deck_source = resolve_deck_before_import(path, explicit_deck)
    if preimport_deck is not None:
        print(f"[deck] {label}: staging deck.csv from {deck_source}")
    else:
        print(
            f"[deck] {label}: no deck resolved before import; import may fail if the agent reads deck.csv at module import time"
        )

    module = import_agent_module(path, label, staged_deck=preimport_deck)
    if not hasattr(module, "agent"):
        raise AttributeError(f"{path} does not define an agent(obs_dict) function")
    fn = getattr(module, "agent")
    deck = infer_deck(module, path, explicit_deck, preimport_deck=preimport_deck)
    return LoadedAgent(label=label, path=path, module=module, fn=fn, deck=deck)


# ---------------------------------------------------------------------------
# Observation / selection debug tracing
# ---------------------------------------------------------------------------


def get_select(obs: Any) -> Any:
    return get_path(obs, "select", default=None)


def get_current(obs: Any) -> Any:
    return get_path(obs, "current", default=None)


def get_players(obs: Any) -> list[Any]:
    players = get_path(obs, "current.players", default=[])
    return list(players or [])


def get_your_index(obs: Any) -> int:
    for path in (
        "current.yourIndex",
        "current.your_index",
        "yourIndex",
        "your_index",
        "playerIndex",
        "player_index",
    ):
        val = get_path(obs, path, default=None)
        if val is not None:
            try:
                return int(val)
            except Exception:
                pass
    # If CABT ever returns no perspective, assume current player 0.
    return 0


def get_select_bounds(obs: Any) -> tuple[int, int, int]:
    select = get_select(obs)
    options = get_any(select, "option", "options", default=[])
    min_count = get_any(select, "minCount", "min_count", default=1)
    max_count = get_any(select, "maxCount", "max_count", default=min_count)
    try:
        min_count = int(min_count)
        max_count = int(max_count)
    except Exception:
        min_count = 1
        max_count = 1
    return len(options or []), min_count, max_count


def summarize_card_reference(option: Any, obs: Any, name_table: dict[int, str]) -> dict[str, Any]:
    """Best-effort: identify the card/Pokemon object referenced by an option."""
    out: dict[str, Any] = {}
    area = get_any(option, "area", default=None)
    index = get_any(option, "index", default=None)
    player_index = get_any(option, "playerIndex", "player_index", default=get_your_index(obs))
    out["area"] = enum_name(area)
    out["index"] = index
    out["playerIndex"] = player_index

    # Option may already contain card-like fields in some CABT versions.
    direct_card = get_any(option, "card", "pokemon", default=None)
    cid = card_id(direct_card)
    if cid is not None:
        out["cardId"] = cid
        out["cardName"] = card_name(cid, name_table)
        return out

    # Try to follow area/index/playerIndex in the observation.
    try:
        pi = int(player_index) if player_index is not None else get_your_index(obs)
        idx = int(index) if index is not None else None
    except Exception:
        pi, idx = get_your_index(obs), None

    if idx is None:
        return out

    area_s = enum_name(area).upper()
    players = get_players(obs)
    ps = players[pi] if 0 <= pi < len(players) else None

    candidate = None
    if "HAND" in area_s:
        candidate = get_any(ps, "hand", default=[])[idx]
    elif "DISCARD" in area_s:
        candidate = get_any(ps, "discard", default=[])[idx]
    elif "ACTIVE" in area_s:
        candidate = get_any(ps, "active", default=[])[idx]
    elif "BENCH" in area_s:
        candidate = get_any(ps, "bench", default=[])[idx]
    elif "PRIZE" in area_s:
        candidate = get_any(ps, "prize", default=[])[idx]
    elif "STADIUM" in area_s:
        candidate = get_path(obs, "current.stadium", default=[])[idx]
    elif "LOOKING" in area_s:
        candidate = get_path(obs, "current.looking", default=[])[idx]
    elif "DECK" in area_s:
        select_deck = get_path(obs, "select.deck", default=[])
        candidate = select_deck[idx] if idx < len(select_deck) else None

    cid = card_id(candidate)
    if cid is not None:
        out["cardId"] = cid
        out["cardName"] = card_name(cid, name_table)
    return out


def summarize_option(i: int, option: Any, obs: Any, name_table: dict[int, str]) -> dict[str, Any]:
    row = {
        "i": i,
        "type": enum_name(get_any(option, "type", default=None)),
        "attackId": get_any(option, "attackId", "attack_id", default=None),
        "abilityId": get_any(option, "abilityId", "ability_id", default=None),
        "number": get_any(option, "number", default=None),
        "inPlayArea": enum_name(get_any(option, "inPlayArea", "in_play_area", default=None)),
        "inPlayIndex": get_any(option, "inPlayIndex", "in_play_index", default=None),
    }
    row.update(summarize_card_reference(option, obs, name_table))
    return row


def summarize_select(obs: Any, name_table: dict[int, str]) -> dict[str, Any]:
    select = get_select(obs)
    if select is None:
        return {"select": None}
    options = list(get_any(select, "option", "options", default=[]) or [])
    effect = get_any(select, "effect", default=None)
    context_card = get_any(select, "contextCard", "context_card", default=None)
    return {
        "context": enum_name(get_any(select, "context", default=None)),
        "minCount": get_any(select, "minCount", "min_count", default=None),
        "maxCount": get_any(select, "maxCount", "max_count", default=None),
        "remainDamageCounter": get_any(select, "remainDamageCounter", "remain_damage_counter", default=None),
        "effectId": card_id(effect),
        "effectName": card_name(card_id(effect), name_table),
        "contextCardId": card_id(context_card),
        "contextCardName": card_name(card_id(context_card), name_table),
        "options": [summarize_option(i, o, obs, name_table) for i, o in enumerate(options)],
    }


def summarize_logs(obs: Any, name_table: dict[int, str]) -> list[dict[str, Any]]:
    logs = get_path(obs, "logs", default=[]) or []
    out = []
    for log in logs:
        row = object_public_attrs(log)
        for k in ("card", "pokemon", "effect", "contextCard"):
            obj = get_any(log, k, default=None)
            cid = card_id(obj)
            if cid is not None:
                row[f"{k}Id"] = cid
                row[f"{k}Name"] = card_name(cid, name_table)
        if "type" in row:
            row["type"] = enum_name(row["type"])
        out.append(row)
    return out


def summarize_state(obs: Any, name_table: dict[int, str]) -> dict[str, Any]:
    cur = get_current(obs)
    if cur is None:
        return {}
    players = get_any(cur, "players", default=[]) or []
    p_rows = []
    for pi, p in enumerate(players):
        active = get_any(p, "active", default=[]) or []
        bench = get_any(p, "bench", default=[]) or []
        p_rows.append(
            {
                "player": pi,
                "prizes": len(get_any(p, "prize", default=[]) or []),
                "handCount": get_any(p, "handCount", "hand_count", default=None),
                "deckCount": get_any(p, "deckCount", "deck_count", default=None),
                "active": [
                    {
                        "id": card_id(x),
                        "name": card_name(card_id(x), name_table),
                        "hp": get_any(x, "hp", default=None),
                    }
                    for x in active
                    if x is not None
                ],
                "bench": [
                    {
                        "id": card_id(x),
                        "name": card_name(card_id(x), name_table),
                        "hp": get_any(x, "hp", default=None),
                    }
                    for x in bench
                    if x is not None
                ],
            }
        )
    return {
        "turn": get_any(cur, "turn", default=None),
        "yourIndex": get_any(cur, "yourIndex", "your_index", default=None),
        "firstPlayer": get_any(cur, "firstPlayer", "first_player", default=None),
        "stadium": [card_name(card_id(x), name_table) for x in (get_any(cur, "stadium", default=[]) or [])],
        "players": p_rows,
    }


# ---------------------------------------------------------------------------
# Selection validation and winner detection
# ---------------------------------------------------------------------------


def legal_fallback_selection(obs: Any, rng: random.Random) -> list[int]:
    n_options, min_count, max_count = get_select_bounds(obs)
    if n_options <= 0:
        return []
    # CABT multi-select prompts can reject semantically invalid combinations even
    # when every raw index is in range.  The safest generic fallback is therefore
    # the *minimum* required number of choices, not maxCount.  If minCount == 0,
    # selecting nothing is usually safer than arbitrarily selecting option 0.
    k = max(0, min(min_count, n_options))
    return list(range(k))


def validate_selection(selection: Any, obs: Any) -> tuple[bool, str]:
    n_options, min_count, max_count = get_select_bounds(obs)
    if not isinstance(selection, list):
        return False, f"selection is {type(selection).__name__}, expected list[int]"
    if not all(isinstance(x, int) for x in selection):
        return False, f"selection contains non-int values: {selection!r}"
    if len(selection) < min_count or len(selection) > max_count:
        return False, f"selection length {len(selection)} outside [{min_count}, {max_count}]"
    if len(set(selection)) != len(selection):
        return False, f"selection contains duplicates: {selection!r}"
    bad = [x for x in selection if x < 0 or x >= n_options]
    if bad:
        return False, f"selection indices out of range 0..{n_options - 1}: {bad}"
    return True, "ok"


def prize_lengths(obs: Any) -> list[int | None]:
    """Return visible prize-list lengths for both players when available.

    CABT can expose [0, 0] before setup/prize initialization. That is not
    a terminal state; it only means prizes have not been populated in the
    observation yet.
    """
    players = get_players(obs)
    out: list[int | None] = []
    for p in players[:2]:
        prizes = get_any(p, "prize", default=None)
        out.append(None if prizes is None else len(prizes))
    while len(out) < 2:
        out.append(None)
    return out


def prizes_are_initialized(obs: Any) -> bool:
    """True once CABT appears to have populated real prize cards.

    At battle_start/setup CABT may show both prize arrays as empty. We only
    allow prize-count win detection after seeing both players with nonzero
    prizes at least once, or after the state has advanced into an actual turn.
    """
    lengths = prize_lengths(obs)
    if all(x is not None and x > 0 for x in lengths):
        return True
    turn = get_path(obs, "current.turn", default=None)
    try:
        # A real game turn means setup has completed in the versions of CABT
        # used for the competition. Keep this as a secondary signal only.
        return int(turn) > 0
    except Exception:
        return False




def _zone_cards(player: Any, *zone_names: str) -> list[Any]:
    """Return non-None cards/Pokémon from one or more player zones."""
    cards: list[Any] = []
    for zone_name in zone_names:
        zone = get_any(player, zone_name, default=[])
        if zone is None:
            continue
        if not isinstance(zone, (list, tuple)):
            zone = [zone]
        for card in zone:
            if card is not None:
                cards.append(card)
    return cards


def player_has_any_pokemon_in_play(player: Any) -> bool:
    """True if active or bench visibly contains at least one Pokémon object/card.

    During setup CABT can temporarily show empty/hidden zones, so callers should
    only use this for terminal inference after prize initialization / real turns.
    """
    return len(_zone_cards(player, "active", "bench")) > 0


def no_pokemon_terminal(obs: Any, allow_terminal_fallback: bool = True) -> tuple[bool, int | None, str]:
    """Detect the standard Pokémon loss condition: no Pokémon in play.

    CABT sometimes leaves a forced select prompt with minCount > 0 but no
    options after a player's final Pokémon is discarded.  In that state the
    match is over, but there may be no explicit winner field yet.
    """
    if not allow_terminal_fallback:
        return False, None, "not finished"
    players = get_players(obs)
    if len(players) < 2:
        return False, None, "not finished"
    try:
        turn = int(get_path(obs, "current.turn", default=0) or 0)
    except Exception:
        turn = 0
    # Guard against setup-only empty zones.  Use only once a real turn has
    # happened and prize initialization has been observed by the caller.
    if turn <= 0:
        return False, None, "not finished"

    p0_has = player_has_any_pokemon_in_play(players[0])
    p1_has = player_has_any_pokemon_in_play(players[1])
    if not p0_has and p1_has:
        return True, 1, "player 0 has no Pokémon in play"
    if not p1_has and p0_has:
        return True, 0, "player 1 has no Pokémon in play"
    if not p0_has and not p1_has:
        return True, None, "both players have no Pokémon in play"
    return False, None, "not finished"

def infer_winner(obs: Any, allow_prize_fallback: bool = True) -> tuple[bool, int | None, str]:
    """Return (finished, winner_index_or_None, reason).

    CABT versions differ in field names, so this checks many likely paths.
    `allow_prize_fallback` must be False during setup, because some CABT
    observations show both players with zero prize cards before prizes have
    actually been initialized.
    """
    # Direct winner-like fields.
    for path in (
        "current.winner",
        "current.winnerIndex",
        "current.winner_index",
        "current.winPlayer",
        "current.win_player",
        "current.result.winner",
        "current.result.winnerIndex",
        "winner",
        "winnerIndex",
    ):
        val = get_path(obs, path, default=None)
        if val is not None:
            try:
                winner = int(val)
                if winner in (0, 1):
                    return True, winner, f"winner field {path}={winner}"
            except Exception:
                # Some APIs store string names.
                s = str(val).lower()
                if "player0" in s or "player 0" in s or s == "0":
                    return True, 0, f"winner field {path}={val!r}"
                if "player1" in s or "player 1" in s or s == "1":
                    return True, 1, f"winner field {path}={val!r}"

    # Finished/terminal flag plus loser fields.
    terminal = False
    for path in (
        "current.isFinished",
        "current.finished",
        "current.gameEnd",
        "current.game_end",
        "current.isGameEnd",
        "current.is_game_end",
        "done",
        "terminal",
    ):
        val = get_path(obs, path, default=None)
        if val is not None and bool(val):
            terminal = True
            break
    if terminal:
        for path in ("current.loser", "current.loserIndex", "current.loser_index"):
            val = get_path(obs, path, default=None)
            if val is not None:
                try:
                    loser = int(val)
                    if loser in (0, 1):
                        return True, 1 - loser, f"terminal + loser field {path}={loser}"
                except Exception:
                    pass
        return True, None, "terminal flag but no winner field found"

    # Pokémon-in-play terminal fallback: if a player has no Active/Bench
    # Pokémon after setup has initialized, they lose. This handles CABT states
    # where a forced prompt has minCount > 0 but no selectable options after the
    # last Pokémon was Knocked Out.
    no_pkm_finished, no_pkm_winner, no_pkm_reason = no_pokemon_terminal(
        obs, allow_terminal_fallback=allow_prize_fallback
    )
    if no_pkm_finished:
        return True, no_pkm_winner, no_pkm_reason

    # Prize-based terminal fallback: a player with zero prizes has won.
    # Guard this carefully: right after battle_start / during setup, CABT may
    # expose both prize arrays as empty even though the battle has not begun.
    if allow_prize_fallback:
        lengths = prize_lengths(obs)
        if lengths[0] == 0 and (lengths[1] is None or lengths[1] > 0):
            return True, 0, "player 0 has zero prize cards"
        if lengths[1] == 0 and (lengths[0] is None or lengths[0] > 0):
            return True, 1, "player 1 has zero prize cards"
        if lengths[0] == 0 and lengths[1] == 0:
            # Ambiguous all-zero prize state. This is usually setup/init, not a
            # double terminal. Require an explicit winner field instead.
            return False, None, "not finished: both prize arrays are zero/ambiguous"

    # Avoid inferring losses from hidden face-down setup Pokémon. CABT may
    # represent an unrevealed active as [None], which is not the same as
    # having no Pokémon in play. Rely on explicit winner/game-result fields
    # or guarded zero-prize fallback instead.

    return False, None, "not finished"


# ---------------------------------------------------------------------------
# Match runner
# ---------------------------------------------------------------------------


@dataclass
class MatchResult:
    match_index: int
    seat_a: int
    seat_b: int
    winner_seat: int | None
    winner_label: str | None
    steps: int
    turns: int | None
    reason: str
    invalid_a: int
    invalid_b: int
    agent_exceptions_a: int = 0
    agent_exceptions_b: int = 0
    exception_source: str | None = None
    exception_message: str | None = None
    exception: str | None = None


class JsonlTraceWriter:
    def __init__(self, path: Path | None):
        self.path = path
        self.fp = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.fp = path.open("w", encoding="utf-8")

    def write(self, row: dict[str, Any]) -> None:
        if self.fp is not None:
            self.fp.write(json.dumps(row, ensure_ascii=False) + "\n")

    def close(self) -> None:
        if self.fp is not None:
            self.fp.close()


def call_agent(agent: LoadedAgent, obs: Any) -> list[int]:
    return agent.fn(obs)


def run_match(
    match_index: int,
    agent_a: LoadedAgent,
    agent_b: LoadedAgent,
    seat_a: int,
    debug: bool,
    trace_dir: Path | None,
    max_steps: int,
    rng: random.Random,
    name_table: dict[int, str],
    save_visualize: bool,
    on_invalid_selection: str = "loss",
) -> MatchResult:
    """Run one battle. seat_a is 0 or 1; agent_b gets the other seat."""
    agents_by_seat = [None, None]
    agents_by_seat[seat_a] = agent_a
    agents_by_seat[1 - seat_a] = agent_b

    def opponent_label(label: str) -> str | None:
        if label == agent_a.label:
            return agent_b.label
        if label == agent_b.label:
            return agent_a.label
        return None

    def opponent_seat(seat: int) -> int:
        return 1 - seat

    decks_by_seat = [None, None]
    decks_by_seat[seat_a] = agent_a.deck
    decks_by_seat[1 - seat_a] = agent_b.deck

    trace = JsonlTraceWriter(
        (trace_dir / f"match_{match_index:04d}.jsonl") if (debug and trace_dir is not None) else None
    )
    invalid_counts = Counter()
    agent_exception_counts = Counter()
    phase = "not_started"
    last_acting_label: str | None = None
    obs = None
    steps = 0
    reason = "unknown"
    prizes_initialized_seen = False

    try:
        phase = "battle_start"
        obs, start_data = battle_start(decks_by_seat[0], decks_by_seat[1])
        if obs is None:
            reason = f"battle_start failed: {to_plain(start_data, 3)!r}"
            return MatchResult(
                match_index=match_index,
                seat_a=seat_a,
                seat_b=1 - seat_a,
                winner_seat=None,
                winner_label=None,
                steps=0,
                turns=None,
                reason=reason,
                invalid_a=0,
                invalid_b=0,
                agent_exceptions_a=0,
                agent_exceptions_b=0,
            )

        if debug:
            trace.write({
                "event": "battle_start",
                "match": match_index,
                "seat_a": seat_a,
                "seat_b": 1 - seat_a,
                "start_data": to_plain(start_data, 4),
                "state": summarize_state(obs, name_table),
                "prizeLengths": prize_lengths(obs),
                "prizesInitializedSeen": prizes_initialized_seen,
                "select": summarize_select(obs, name_table),
            })

        for steps in range(1, max_steps + 1):
            if prizes_are_initialized(obs):
                prizes_initialized_seen = True

            finished, winner, finish_reason = infer_winner(
                obs, allow_prize_fallback=prizes_initialized_seen
            )
            if finished:
                reason = finish_reason
                label = agents_by_seat[winner].label if winner in (0, 1) else None
                return MatchResult(
                    match_index=match_index,
                    seat_a=seat_a,
                    seat_b=1 - seat_a,
                    winner_seat=winner,
                    winner_label=label,
                    steps=steps - 1,
                    turns=get_path(obs, "current.turn", default=None),
                    reason=reason,
                    invalid_a=invalid_counts[agent_a.label],
                    invalid_b=invalid_counts[agent_b.label],
                    agent_exceptions_a=agent_exception_counts[agent_a.label],
                    agent_exceptions_b=agent_exception_counts[agent_b.label],
                )

            select = get_select(obs)
            if select is None:
                # This should not happen after battle_start(deck0, deck1), but support it.
                player_index = get_your_index(obs)
            else:
                player_index = get_your_index(obs)

            # If CABT reports a forced-choice prompt with no options, do not call
            # the agent.  This usually means CABT is in a just-terminal state
            # that did not expose a winner/prize signal. Try no-Pokémon inference
            # one more time, then return unknown instead of counting an agent
            # invalid selection.
            n_options, min_count, _max_count = get_select_bounds(obs)
            if n_options == 0 and min_count > 0:
                forced_finished, forced_winner, forced_reason = no_pokemon_terminal(
                    obs, allow_terminal_fallback=prizes_initialized_seen
                )
                if forced_finished:
                    label = agents_by_seat[forced_winner].label if forced_winner in (0, 1) else None
                    return MatchResult(
                        match_index=match_index,
                        seat_a=seat_a,
                        seat_b=1 - seat_a,
                        winner_seat=forced_winner,
                        winner_label=label,
                        steps=steps - 1,
                        turns=get_path(obs, "current.turn", default=None),
                        reason=forced_reason,
                        invalid_a=invalid_counts[agent_a.label],
                        invalid_b=invalid_counts[agent_b.label],
                        agent_exceptions_a=agent_exception_counts[agent_a.label],
                        agent_exceptions_b=agent_exception_counts[agent_b.label],
                    )
                return MatchResult(
                    match_index=match_index,
                    seat_a=seat_a,
                    seat_b=1 - seat_a,
                    winner_seat=None,
                    winner_label=None,
                    steps=steps - 1,
                    turns=get_path(obs, "current.turn", default=None),
                    reason=f"forced_prompt_has_no_options:minCount={min_count}",
                    invalid_a=invalid_counts[agent_a.label],
                    invalid_b=invalid_counts[agent_b.label],
                    agent_exceptions_a=agent_exception_counts[agent_a.label],
                    agent_exceptions_b=agent_exception_counts[agent_b.label],
                    exception_source="empty_forced_select",
                    exception_message=f"select has minCount={min_count} but zero options",
                    exception=None,
                )

            acting_agent = agents_by_seat[player_index]
            if acting_agent is None:
                raise RuntimeError(f"No agent loaded for player seat {player_index}")

            if debug:
                trace.write({
                    "event": "pre_action",
                    "match": match_index,
                    "step": steps,
                    "actingSeat": player_index,
                    "actingAgent": acting_agent.label,
                    "state": summarize_state(obs, name_table),
                    "prizeLengths": prize_lengths(obs),
                    "prizesInitializedSeen": prizes_initialized_seen,
                    "select": summarize_select(obs, name_table),
                    "logs": summarize_logs(obs, name_table),
                })

            try:
                phase = "agent_call"
                last_acting_label = acting_agent.label
                selection = call_agent(acting_agent, obs)
            except Exception as e:
                invalid_counts[acting_agent.label] += 1
                agent_exception_counts[acting_agent.label] += 1
                tb = traceback.format_exc()
                selection = legal_fallback_selection(obs, rng)
                if debug:
                    trace.write({
                        "event": "agent_exception",
                        "match": match_index,
                        "step": steps,
                        "actingSeat": player_index,
                        "actingAgent": acting_agent.label,
                        "exception": repr(e),
                        "traceback": tb,
                        "fallbackSelection": selection,
                        "onInvalidSelection": on_invalid_selection,
                    })
                if on_invalid_selection == "loss":
                    winner = opponent_seat(player_index)
                    return MatchResult(
                        match_index=match_index,
                        seat_a=seat_a,
                        seat_b=1 - seat_a,
                        winner_seat=winner,
                        winner_label=agents_by_seat[winner].label,
                        steps=steps,
                        turns=get_path(obs, "current.turn", default=None),
                        reason=f"agent_exception_loss:{acting_agent.label}",
                        invalid_a=invalid_counts[agent_a.label],
                        invalid_b=invalid_counts[agent_b.label],
                        agent_exceptions_a=agent_exception_counts[agent_a.label],
                        agent_exceptions_b=agent_exception_counts[agent_b.label],
                        exception_source=f"agent_call:{acting_agent.label}",
                        exception_message=repr(e),
                        exception=tb,
                    )
                if on_invalid_selection == "exception":
                    return MatchResult(
                        match_index=match_index,
                        seat_a=seat_a,
                        seat_b=1 - seat_a,
                        winner_seat=None,
                        winner_label=None,
                        steps=steps,
                        turns=get_path(obs, "current.turn", default=None),
                        reason=f"agent_exception:{acting_agent.label}",
                        invalid_a=invalid_counts[agent_a.label],
                        invalid_b=invalid_counts[agent_b.label],
                        agent_exceptions_a=agent_exception_counts[agent_a.label],
                        agent_exceptions_b=agent_exception_counts[agent_b.label],
                        exception_source=f"agent_call:{acting_agent.label}",
                        exception_message=repr(e),
                        exception=tb,
                    )

            phase = "validate_selection"
            ok, why = validate_selection(selection, obs)
            if not ok:
                invalid_counts[acting_agent.label] += 1
                fallback = legal_fallback_selection(obs, rng)
                if debug:
                    trace.write({
                        "event": "invalid_selection",
                        "match": match_index,
                        "step": steps,
                        "actingSeat": player_index,
                        "actingAgent": acting_agent.label,
                        "selection": selection,
                        "reason": why,
                        "fallbackSelection": fallback,
                        "onInvalidSelection": on_invalid_selection,
                        "select": summarize_select(obs, name_table),
                        "logs": summarize_logs(obs, name_table),
                    })
                if on_invalid_selection == "loss":
                    winner = opponent_seat(player_index)
                    return MatchResult(
                        match_index=match_index,
                        seat_a=seat_a,
                        seat_b=1 - seat_a,
                        winner_seat=winner,
                        winner_label=agents_by_seat[winner].label,
                        steps=steps,
                        turns=get_path(obs, "current.turn", default=None),
                        reason=f"invalid_selection_loss:{acting_agent.label}:{why}",
                        invalid_a=invalid_counts[agent_a.label],
                        invalid_b=invalid_counts[agent_b.label],
                        agent_exceptions_a=agent_exception_counts[agent_a.label],
                        agent_exceptions_b=agent_exception_counts[agent_b.label],
                        exception_source="validate_selection",
                        exception_message=why,
                        exception=None,
                    )
                if on_invalid_selection == "exception":
                    return MatchResult(
                        match_index=match_index,
                        seat_a=seat_a,
                        seat_b=1 - seat_a,
                        winner_seat=None,
                        winner_label=None,
                        steps=steps,
                        turns=get_path(obs, "current.turn", default=None),
                        reason=f"invalid_selection:{acting_agent.label}:{why}",
                        invalid_a=invalid_counts[agent_a.label],
                        invalid_b=invalid_counts[agent_b.label],
                        agent_exceptions_a=agent_exception_counts[agent_a.label],
                        agent_exceptions_b=agent_exception_counts[agent_b.label],
                        exception_source="validate_selection",
                        exception_message=why,
                        exception=None,
                    )
                selection = fallback

            if debug:
                trace.write({
                    "event": "action",
                    "match": match_index,
                    "step": steps,
                    "actingSeat": player_index,
                    "actingAgent": acting_agent.label,
                    "selection": selection,
                })

            phase = "battle_select"
            try:
                obs = battle_select(selection)
            except IndexError as e:
                # CABT can reject a selection that passes simple index checks when
                # the option combination is semantically invalid. Attribute this to
                # the acting agent/fallback selection rather than to match logic.
                invalid_counts[acting_agent.label] += 1
                tb = traceback.format_exc()
                if debug:
                    trace.write({
                        "event": "battle_select_index_error",
                        "match": match_index,
                        "step": steps,
                        "actingSeat": player_index,
                        "actingAgent": acting_agent.label,
                        "selection": selection,
                        "select": summarize_select(obs, name_table),
                        "state": summarize_state(obs, name_table),
                        "exception": repr(e),
                        "traceback": tb,
                        "onInvalidSelection": on_invalid_selection,
                    })
                if on_invalid_selection == "loss":
                    winner = opponent_seat(player_index)
                    return MatchResult(
                        match_index=match_index,
                        seat_a=seat_a,
                        seat_b=1 - seat_a,
                        winner_seat=winner,
                        winner_label=agents_by_seat[winner].label,
                        steps=steps,
                        turns=get_path(obs, "current.turn", default=None),
                        reason=f"battle_select_index_error_loss:{acting_agent.label}",
                        invalid_a=invalid_counts[agent_a.label],
                        invalid_b=invalid_counts[agent_b.label],
                        agent_exceptions_a=agent_exception_counts[agent_a.label],
                        agent_exceptions_b=agent_exception_counts[agent_b.label],
                        exception_source="battle_select_index_error",
                        exception_message=repr(e),
                        exception=tb,
                    )
                raise

        # Max-step cutoff.
        reason = f"max_steps={max_steps} reached"
        return MatchResult(
            match_index=match_index,
            seat_a=seat_a,
            seat_b=1 - seat_a,
            winner_seat=None,
            winner_label=None,
            steps=max_steps,
            turns=get_path(obs, "current.turn", default=None),
            reason=reason,
            invalid_a=invalid_counts[agent_a.label],
            invalid_b=invalid_counts[agent_b.label],
            agent_exceptions_a=agent_exception_counts[agent_a.label],
            agent_exceptions_b=agent_exception_counts[agent_b.label],
        )

    except Exception as e:
        tb = traceback.format_exc()
        if debug:
            trace.write({"event": "match_exception", "match": match_index, "exception": repr(e), "traceback": tb})
        return MatchResult(
            match_index=match_index,
            seat_a=seat_a,
            seat_b=1 - seat_a,
            winner_seat=None,
            winner_label=None,
            steps=steps,
            turns=get_path(obs, "current.turn", default=None) if obs is not None else None,
            reason="exception",
            invalid_a=invalid_counts[agent_a.label],
            invalid_b=invalid_counts[agent_b.label],
            agent_exceptions_a=agent_exception_counts[agent_a.label],
            agent_exceptions_b=agent_exception_counts[agent_b.label],
            exception_source=phase if phase != "agent_call" else f"agent_call:{last_acting_label}",
            exception_message=repr(e),
            exception=tb,
        )
    finally:
        if save_visualize and trace_dir is not None:
            try:
                trace_dir.mkdir(parents=True, exist_ok=True)
                (trace_dir / f"match_{match_index:04d}_final_visualize.txt").write_text(
                    visualize_data(), encoding="utf-8"
                )
            except Exception:
                pass
        try:
            battle_finish()
        except Exception:
            pass
        trace.close()


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def summarize_results(results: list[MatchResult], label_a: str, label_b: str) -> dict[str, Any]:
    wins = Counter(r.winner_label for r in results)
    total = len(results)
    completed = sum(1 for r in results if r.winner_label is not None)
    draws = total - completed
    a_wins = wins[label_a]
    b_wins = wins[label_b]
    exceptions = sum(1 for r in results if r.exception is not None)
    exception_sources = Counter(r.exception_source for r in results if r.exception_source)
    return {
        "matches": total,
        "completed": completed,
        "draws_or_unknown": draws,
        "exceptions": exceptions,
        "exception_sources": dict(exception_sources),
        "wins": {label_a: a_wins, label_b: b_wins},
        "win_rate_all": {
            label_a: a_wins / total if total else 0.0,
            label_b: b_wins / total if total else 0.0,
        },
        "win_rate_completed_only": {
            label_a: a_wins / completed if completed else 0.0,
            label_b: b_wins / completed if completed else 0.0,
        },
        "avg_steps": sum(r.steps for r in results) / total if total else 0.0,
        "invalid_selections": {
            label_a: sum(r.invalid_a for r in results),
            label_b: sum(r.invalid_b for r in results),
        },
        "agent_exceptions": {
            label_a: sum(r.agent_exceptions_a for r in results),
            label_b: sum(r.agent_exceptions_b for r in results),
        },
        "finish_reasons": dict(Counter(r.reason for r in results)),
    }


def write_results_csv(results: list[MatchResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()) if results else [])
        if results:
            writer.writeheader()
            for r in results:
                writer.writerow(asdict(r))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_card_ids(s: str | None) -> list[int]:
    if not s:
        return []
    out = []
    for part in re.split(r"[,\s]+", s.strip()):
        if part:
            out.append(int(part))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Run CABT battles between two Python agent files.")
    p.add_argument("--agent-a", required=True, help="Path to first agent .py file")
    p.add_argument("--agent-b", required=True, help="Path to second agent .py file")
    p.add_argument("--deck-a", default=None, help="Optional path to agent A deck.csv")
    p.add_argument("--deck-b", default=None, help="Optional path to agent B deck.csv")
    p.add_argument("--label-a", default="A", help="Display label for agent A")
    p.add_argument("--label-b", default="B", help="Display label for agent B")
    p.add_argument("--matches", type=int, default=100, help="Number of matches to run")
    p.add_argument("--max-steps", type=int, default=20000, help="Safety cap per match")
    p.add_argument("--seed", type=int, default=12345, help="Python RNG seed for fallbacks/seating")
    p.add_argument(
        "--alternate-seats",
        action="store_true",
        help="Alternate which agent is player 0 each match. Strongly recommended.",
    )
    p.add_argument(
        "--seat-a",
        type=int,
        choices=[0, 1],
        default=0,
        help="Seat for agent A when not alternating seats.",
    )
    p.add_argument("--debug", action="store_true", help="Write detailed per-step JSONL traces")
    p.add_argument("--trace-dir", default="cabt_traces", help="Directory for debug traces/results")
    p.add_argument(
        "--save-visualize",
        action="store_true",
        help="Save visualize_data() text after each match; useful but can be slow/noisy.",
    )
    p.add_argument(
        "--dump-card-ids",
        default="1,2,3",
        help="Comma/space-separated card IDs to dump from all_card_data() when --debug is set.",
    )
    p.add_argument(
        "--no-metadata-dump",
        action="store_true",
        help="Disable all_attack/all_card_data metadata dumps even in debug mode.",
    )
    p.add_argument(
        "--abort-on-exception",
        action="store_true",
        help="Stop after the first match-level exception and print its source/message.",
    )
    p.add_argument(
        "--abort-on-invalid-selection",
        action="store_true",
        help="Stop after the first invalid agent selection, even when --on-invalid-selection=loss.",
    )
    p.add_argument(
        "--on-invalid-selection",
        choices=["loss", "fallback", "exception"],
        default="loss",
        help=(
            "How to handle invalid agent choices. 'loss' treats the acting agent as losing "
            "the match; 'fallback' uses a minimal legal-looking fallback and continues; "
            "'exception' records the match as failed. Default: loss."
        ),
    )
    p.add_argument(
        "--results-csv",
        default=None,
        help="Optional CSV path for per-match results. Defaults to trace-dir/results.csv.",
    )
    args = p.parse_args()

    rng = random.Random(args.seed)
    trace_dir = Path(args.trace_dir)
    if args.debug:
        trace_dir.mkdir(parents=True, exist_ok=True)

    # Set DEBUG_AGENT for imported agents too if user used --debug but did not export it.
    if args.debug:
        os.environ.setdefault("DEBUG_AGENT", "1")

    print(f"[load] importing agent A: {args.agent_a}")
    agent_a = load_agent(args.agent_a, args.label_a, args.deck_a)
    print(f"[load] importing agent B: {args.agent_b}")
    agent_b = load_agent(args.agent_b, args.label_b, args.deck_b)
    print(f"[deck] {agent_a.label}: {len(agent_a.deck)} cards from {agent_a.path}")
    print(f"[deck] {agent_b.label}: {len(agent_b.deck)} cards from {agent_b.path}")

    name_table = build_card_name_table()

    if args.debug and not args.no_metadata_dump:
        dump_card_metadata(parse_card_ids(args.dump_card_ids), trace_dir, stdout=True)
        dump_attack_metadata(trace_dir, stdout=True)

    results: list[MatchResult] = []
    start = time.time()
    for m in range(args.matches):
        if args.alternate_seats:
            seat_a = m % 2
        else:
            seat_a = args.seat_a
        r = run_match(
            match_index=m,
            agent_a=agent_a,
            agent_b=agent_b,
            seat_a=seat_a,
            debug=args.debug,
            trace_dir=trace_dir,
            max_steps=args.max_steps,
            rng=rng,
            name_table=name_table,
            save_visualize=args.save_visualize,
            on_invalid_selection=args.on_invalid_selection,
        )
        results.append(r)
        if args.abort_on_exception and r.exception is not None:
            print(f"[abort] match={m} exception_source={r.exception_source} message={r.exception_message}")
            print(r.exception or "")
            break
        if args.abort_on_invalid_selection and r.exception_source == "validate_selection":
            print(f"[abort-invalid] match={m} reason={r.reason} message={r.exception_message}")
            print("Inspect the match JSONL trace for event='invalid_selection'.")
            break
        if args.matches <= 20 or (m + 1) % max(1, args.matches // 10) == 0:
            print(
                f"[match {m+1}/{args.matches}] winner={r.winner_label} "
                f"steps={r.steps} reason={r.reason} invalid=({r.invalid_a},{r.invalid_b})"
            )

    elapsed = time.time() - start
    summary = summarize_results(results, agent_a.label, agent_b.label)
    summary["elapsed_sec"] = elapsed
    summary["matches_per_sec"] = len(results) / elapsed if elapsed > 0 else None

    results_csv = Path(args.results_csv) if args.results_csv else trace_dir / "results.csv"
    if results:
        write_results_csv(results, results_csv)
    summary_path = trace_dir / "summary.json"
    trace_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== CABT battle summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[write] per-match results: {results_csv}")
    print(f"[write] summary: {summary_path}")
    if args.debug:
        print(f"[write] debug traces: {trace_dir}")


if __name__ == "__main__":
    main()