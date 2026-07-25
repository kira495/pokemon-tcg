# Extracted from stpeteishii__pok-mon-battle-visualizer.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 1]


# %% [notebook cell 5]
# [IPython command] !pip install pillow
"""
Pokemon TCG (Limited Card Battle / "cabt") Replay Visualizer
==============================================================

This notebook is adapted from the Poker Heads-Up gameplay visualizer that
ships with the Kaggle Game Arena starter notebooks. The replay JSON here
comes from a different Game Arena environment ("cabt" = Card Battle, a
Pokemon Trading Card Game engine), so the low-level schema is completely
different from poker, but the overall pipeline is the same:

    load replay -> normalize per-turn state -> render board -> export
    GIF/PNGs -> chart the match's momentum -> highlight the final state

Key structural differences from the poker replay that this script handles:
  - Each Kaggle "step" is one agent decision, not one full turn. Two log
    entries exist per step (one per agent), but only one of them is
    'ACTIVE' (the one making the actual choice) at any given step.
  - The full board state lives in `observation.current`, which is *not*
    included for the very first step and can occasionally be missing for
    one side, so state must be carried forward across steps.
  - `observation.current` is written from one agent's point of view
    (`yourIndex`), and the opponent's hand is deliberately hidden (None)
    to preserve imperfect information. All *public* information (active /
    bench Pokemon, HP, prizes remaining, discard, card counts) is visible
    from either side, so either side's `current` can be used for board
    rendering.
  - `observation.logs` carries the granular event stream (draw, play,
    attach energy, evolve, attack, retreat, coin flip, etc.) that
    happened since the previous step, keyed by an integer `type` code.
"""

import io
import os
import re
import json
import base64
import zipfile
from collections import Counter

from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
from IPython.display import HTML, display

# ======================================================
# CONFIG
# ======================================================
class CONFIG:
    JSON_PATH = "/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-07-11/85301529.json"
    GIF_PATH = "cabt_replay.gif"
    FRAME_EXPORT_DIR = "cabt_step_frames"
    GIF_INTERVAL_MS = 400
    # A full match can span 100+ agent steps. STATE_STRIDE lets the user
    # thin the GIF/PNG export without touching the underlying analysis.
    STATE_STRIDE = 1

    # Board geometry
    BOARD_W_PX = 900
    BOARD_H_PX = 560
    CAPTION_HEIGHT_PX = 90
    ACTIVE_SLOT_W = 130
    ACTIVE_SLOT_H = 150
    BENCH_SLOT_W = 90
    BENCH_SLOT_H = 105
    SLOT_GAP = 14

    # Pokemon sprite artwork. List every sprite source you have added as a
    # Kaggle input; they're merged into one lookup table. A source can be
    # either a plain folder of images, OR a .zip archive of images (read
    # directly, no need to extract it first) -- e.g. a Gen 1-9 dataset
    # packaged as a single zip. This covers newer Pokemon like
    # Dudunsparce, Bramblin/Brambleghast, and Fezandipiti that an older,
    # smaller dataset may be missing. Later entries in the list win on a
    # name collision. Filenames are expected to be "speciesname.png" for
    # the base form, with alternate forms suffixed after a hyphen, e.g.
    # "banette.png" (base) vs. "banette-mega.png" (Mega Banette) -- since
    # a TCG card's plain species name normalizes to no hyphen, it only
    # ever matches the base-form file, never an alternate form, unless the
    # base form simply doesn't exist in the dataset.
    POKEMON_IMAGE_DIRS = [
        "/kaggle/input/notebooks/stpeteishii/gen-1-9-pokemon-image-pngs/pokemon_type55_only.zip",
    ]
    IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")
    # Fraction of the slot's height given to the sprite artwork; the rest
    # is reserved for the name label and HP bar underneath it.
    SPRITE_HEIGHT_FRACTION = 0.55

    # Colors
    BG_COLOR = "#20232a"
    OPPONENT_ZONE_COLOR = "#2c2f38"
    SELF_ZONE_COLOR = "#232830"
    SLOT_BG_COLOR = "#f5f5f0"
    SLOT_BORDER_COLOR = "#1c1c1c"
    EMPTY_SLOT_COLOR = "#444a55"
    HP_BAR_BG_COLOR = "#555555"
    HP_HIGH_COLOR = "#39d353"
    HP_MID_COLOR = "#e3b341"
    HP_LOW_COLOR = "#e5534b"
    ENERGY_PSYCHIC_COLOR = "#8e5fd6"
    ENERGY_COLORLESS_COLOR = "#b7b7ad"
    ATTACK_FLASH_COLOR = "#ff5c33"
    KO_HIGHLIGHT_COLOR = "#39ff14"
    PRIZE_FILLED_COLOR = "#f4d03f"
    PRIZE_EMPTY_COLOR = "#5a5f68"
    TEXT_COLOR = "#f0f0f0"
    CAPTION_BG_COLOR = "#14161a"

    # Final-state headline image
    FINAL_STATE_SCALE = 1.25
    FINAL_STATE_PATH = "cabt_final_state.png"

    # Chart outputs
    PRIZE_RACE_CHART_PATH = "prize_race.png"
    HP_SWING_CHART_PATH = "hp_swings.png"


# ======================================================
# 0. Font helper (with graceful fallback)
# ======================================================
def load_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except (OSError, IOError):
            continue
    print("Warning: no TTF font found, falling back to PIL default bitmap font.")
    return ImageFont.load_default()


# ======================================================
# 1. Load the raw replay JSON
# ======================================================
def load_json_game(json_path: str) -> dict:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    info = data.get("info", {})
    team_names = info.get("TeamNames") or [a.get("Name") for a in info.get("Agents", [])]
    team_names = team_names or ["Player 0", "Player 1"]

    print(f"Game ID: {data.get('id')}")
    print(f"Description: {data.get('description')}")
    print(f"Team names: {team_names}")
    print(f"Rewards: {data.get('rewards')}")
    print(f"Statuses: {data.get('statuses')}")
    print(f"Number of steps: {len(data.get('steps', []))}")

    return {
        "game_id": data.get("id"),
        "episode_id": info.get("EpisodeId"),
        "team_names": team_names,
        "rewards": data.get("rewards", []),
        "statuses": data.get("statuses", []),
        "steps": data.get("steps", []),
    }


# ======================================================
# 2. Card database: id -> name, and id -> kind (pokemon / energy / trainer)
#    The only place the replay reveals card names is the one-off full
#    decklist embedded in the very first step's debug 'visualize' payload
#    (both players' complete 60-card decks, hidden info and all). We scan
#    the whole JSON for any {id, name} pair rather than depend on that one
#    location, so this keeps working even if a differently-shaped replay
#    omits it.
# ======================================================
def build_card_database(steps: list) -> dict:
    id_name = {}
    pokemon_ids = set()
    energy_ids = set()

    def walk_names(obj):
        if isinstance(obj, dict):
            if isinstance(obj.get("id"), int) and isinstance(obj.get("name"), str):
                id_name[obj["id"]] = obj["name"]
            for v in obj.values():
                walk_names(v)
        elif isinstance(obj, list):
            for v in obj:
                walk_names(v)

    walk_names(steps)

    # Pokemon are any card id that shows up as the top-level id of an
    # active/bench slot (those slots carry hp/maxHp, trainers and energy
    # cards never do). Attached energy ids come from each Pokemon's
    # 'energyCards' list.
    for step_pair in steps:
        for entry in step_pair:
            cur = entry.get("observation", {}).get("current")
            if not cur or not cur.get("players"):
                continue
            for player in cur["players"]:
                if not player:
                    continue
                for mon in (player.get("active") or []) + (player.get("bench") or []):
                    if not mon:
                        continue
                    pokemon_ids.add(mon["id"])
                    for ec in mon.get("energyCards") or []:
                        energy_ids.add(ec["id"])

    def card_kind(card_id):
        if card_id in pokemon_ids:
            return "pokemon"
        if card_id in energy_ids:
            return "energy"
        return "trainer"

    print(f"Discovered {len(id_name)} named cards "
          f"({len(pokemon_ids)} Pokemon, {len(energy_ids)} energy types).")

    return {"id_name": id_name, "pokemon_ids": pokemon_ids,
            "energy_ids": energy_ids, "card_kind": card_kind}


def card_name(card_db: dict, card_id) -> str:
    if card_id is None:
        return "?"
    return card_db["id_name"].get(card_id, f"Card#{card_id}")


def energy_color(card_db: dict, energy_id) -> str:
    name = card_db["id_name"].get(energy_id, "")
    return CONFIG.ENERGY_PSYCHIC_COLOR if "Psychic" in name else CONFIG.ENERGY_COLORLESS_COLOR


# ------------------------------------------------------
# Pokemon sprite artwork lookup
#   TCG card names don't line up 1:1 with a species-image dataset's
#   filenames (e.g. "Fezandipiti ex" vs a file named "fezandipiti.png",
#   or "Dudunsparce" possibly not existing at all in an older dataset), so
#   this normalizes both sides and only ever falls back to plain text --
#   it never raises on a missing sprite.
# ------------------------------------------------------
_CARD_SUFFIXES_TO_STRIP = (" ex", " EX", " gx", " GX", " v", " V",
                            " vmax", " VMAX", " vstar", " VSTAR", " prime")


def _normalize_species_name(name: str) -> str:
    for suffix in _CARD_SUFFIXES_TO_STRIP:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    cleaned = "".join(ch for ch in name.lower() if ch.isalnum())
    return cleaned


# A TCG card sometimes puts a form word *before* the species name (e.g.
# "Mega Kangaskhan ex", "Primal Groudon", "Alolan Ninetales"), while this
# kind of image dataset puts the equivalent form word *after* the species
# name in the filename (e.g. "kangaskhan-mega.png", "groudon-primal.png",
# "ninetales-alola.png"). This maps a recognized leading word (lowercased)
# to the suffix token the dataset uses, so it can be moved to the end.
_PREFIX_TO_SUFFIX_TOKEN = {
    "mega": "mega",
    "m": "mega",       # older TCG shorthand, e.g. "M Kangaskhan-EX"
    "primal": "primal",
    "origin": "origin",
    "alolan": "alola",
    "galarian": "galar",
    "hisuian": "hisui",
    "paldean": "paldea",
}

# Species with no plain "species.png" in this kind of dataset at all --
# every file for them carries a form suffix -- mapped to the (already
# normalized, no separators) suffix of their default/most common form.
# This lets a TCG card that names the species plainly (e.g. just
# "Shaymin") still resolve to a sensible sprite (Shaymin-Land) instead of
# falling back to text.
_DEFAULT_FORM_SUFFIX = {
    "deoxys": "normal",
    "wormadam": "plant",
    "giratina": "altered",
    "shaymin": "land",
    "basculin": "redstriped",
    "basculegion": "male",
    "darmanitan": "standard",
    "tornadus": "incarnate",
    "thundurus": "incarnate",
    "landorus": "incarnate",
    "enamorus": "incarnate",
    "keldeo": "ordinary",
    "meloetta": "aria",
    "pumpkaboo": "average",
    "gourgeist": "average",
    "zygarde": "50",
    "oricorio": "baile",
    "lycanroc": "midday",
    "wishiwashi": "solo",
    "minior": "redmeteor",
    "mimikyu": "disguised",
    "toxtricity": "amped",
    "urshifu": "singlestrike",
    "eiscue": "ice",
    "indeedee": "male",
    "morpeko": "fullbelly",
    "meowstic": "male",
    "aegislash": "shield",
}

# Many modern TCG sets theme cards around a specific trainer character
# ("Cynthia's Garchomp ex", "Team Rocket's Mewtwo"), which prefixes the
# card name with a possessive that has nothing to do with the species. It
# always ends right after the first apostrophe-s, straight or curly, so
# cutting there recovers the underlying species name regardless of how
# many words the trainer's name has.
_TRAINER_POSSESSIVE_RE = re.compile(r"^.+?['\u2019]s\s+")


def _strip_trainer_possessive(name: str) -> str:
    match = _TRAINER_POSSESSIVE_RE.match(name)
    return name[match.end():] if match else name


def _species_lookup_candidates(raw_name: str):
    """Generate normalized sprite-lookup keys to try, in priority order,
    for a TCG card's Pokemon name. Index 0 is the plain normalized name
    (handles the common case). Additional candidates handle: a leading
    trainer-possessive prefix ("Cynthia's Garchomp ex" -> "Garchomp ex");
    and a leading Mega/Primal/regional-form word moved to the end as this
    dataset's filenames expect, including a trailing Mega X/Y letter
    (e.g. "Mega Charizard X ex" -> "charizard-mega-x")."""
    name = raw_name
    for suffix in _CARD_SUFFIXES_TO_STRIP:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    name = name.strip()

    candidates = [_normalize_species_name(raw_name)]

    stripped = _strip_trainer_possessive(name)
    if stripped != name:
        candidates.append(_normalize_species_name(stripped))
        name = stripped  # keep going with the trainer prefix removed

    words = name.split()
    if len(words) > 1:
        suffix_token = _PREFIX_TO_SUFFIX_TOKEN.get(words[0].lower())
        if suffix_token:
            rest = words[1:]
            letter_suffix = ""
            if rest and len(rest[-1]) == 1 and rest[-1].lower() in ("x", "y"):
                letter_suffix = rest[-1].lower()
                rest = rest[:-1]
            base = " ".join(rest)
            candidates.append(_normalize_species_name(base) + suffix_token + letter_suffix)

    return candidates


def build_image_index(image_dirs) -> dict:
    """Scan one or more sprite sources and map normalized species name ->
    a location the sprite can be loaded from later. Accepts a single
    source or a list; a source can be a plain folder (walked recursively)
    or a path to a .zip archive of images (read directly, never
    extracted). Multiple sources are merged, with later ones winning on a
    name collision -- this lets an older, smaller dataset be combined
    with a separate one that covers newer Pokemon. Never raises: a
    missing/misspelled source is skipped with a printed note, so sprites
    are always optional."""
    if isinstance(image_dirs, str):
        image_dirs = [image_dirs]

    index = {}
    for src in image_dirs or []:
        if not src:
            continue
        if src.lower().endswith(".zip"):
            if not os.path.isfile(src):
                print(f"Note: sprite zip '{src}' not found -- skipping.")
                continue
            found_here = 0
            try:
                with zipfile.ZipFile(src) as zf:
                    for name in zf.namelist():
                        if name.endswith("/"):
                            continue
                        stem, ext = os.path.splitext(os.path.basename(name))
                        if ext.lower() not in CONFIG.IMAGE_EXTENSIONS:
                            continue
                        index[_normalize_species_name(stem)] = f"zip::{src}::{name}"
                        found_here += 1
            except zipfile.BadZipFile:
                print(f"Note: '{src}' is not a valid zip file -- skipping.")
                continue
            print(f"Indexed {found_here} sprite images from zip '{src}'.")
        elif os.path.isdir(src):
            found_here = 0
            for root, _dirs, files in os.walk(src):
                for fname in files:
                    stem, ext = os.path.splitext(fname)
                    if ext.lower() not in CONFIG.IMAGE_EXTENSIONS:
                        continue
                    index[_normalize_species_name(stem)] = os.path.join(root, fname)
                    found_here += 1
            print(f"Indexed {found_here} sprite images from '{src}'.")
        else:
            print(f"Note: sprite source '{src}' not found -- skipping.")

    print(f"Total unique Pokemon sprites available: {len(index)}.")
    return index


def _load_image_from_ref(ref: str) -> Image.Image:
    """Open a sprite from either a plain filesystem path or a
    'zip::<archive>::<internal name>' reference produced by
    build_image_index, without ever extracting the archive to disk."""
    if ref.startswith("zip::"):
        _, archive_path, internal_name = ref.split("::", 2)
        with zipfile.ZipFile(archive_path) as zf:
            with zf.open(internal_name) as f:
                return Image.open(io.BytesIO(f.read())).convert("RGBA")
    return Image.open(ref).convert("RGBA")


def resolve_sprite_ref(image_index: dict, card_name_str: str):
    for key in _species_lookup_candidates(card_name_str):
        if key in image_index:
            return image_index[key]

    # Some species have no plain "species.png" at all in this kind of
    # dataset -- every file for them carries a form suffix (e.g. only
    # "shaymin-land.png"/"shaymin-sky.png" exist, never "shaymin.png").
    # For a TCG card that doesn't mention a form, fall back to that
    # species' default/most common form rather than giving up.
    base_key = _normalize_species_name(card_name_str)
    default_suffix = _DEFAULT_FORM_SUFFIX.get(base_key)
    if default_suffix:
        combo_key = base_key + default_suffix
        if combo_key in image_index:
            return image_index[combo_key]
    return None


# ======================================================
# 3. Event narration
#    The engine's log 'type' codes aren't documented, so labels below are a
#    best-effort human-readable gloss inferred from the accompanying
#    fields (card ids, from/to areas, attack ids). Unrecognized types fall
#    back to a generic "(type N)" label rather than guessing.
# ======================================================
def label_log(log: dict, card_db: dict, team_names) -> str:
    t = log.get("type")
    pi = log.get("playerIndex")
    who = team_names[pi] if pi in (0, 1) else "Game"

    if t == 0:
        return f"{who}: turn ends"
    if t == 1:
        ok = "has a Basic Pokemon" if log.get("hasBasicPokemon") else "no Basic Pokemon"
        return f"{who}: setup check ({ok})"
    if t == 2:
        return f"{who}: shuffles deck"
    if t == 3:
        return f"{who}: draws a card"
    if t == 4:
        return f"{who}: puts {card_name(card_db, log.get('cardId'))} into play"
    if t in (6, 7):
        return f"{who}: moves a card (zone {log.get('fromArea')} \u2192 {log.get('toArea')})"
    if t == 10:
        return f"{who}: plays {card_name(card_db, log.get('cardId'))}"
    if t == 11:
        return (f"{who}: attaches {card_name(card_db, log.get('cardId'))} to "
                f"{card_name(card_db, log.get('cardIdTarget'))}")
    if t == 12:
        return (f"{who}: evolves {card_name(card_db, log.get('cardIdTarget'))} into "
                f"{card_name(card_db, log.get('cardId'))}")
    if t == 15:
        return f"{who}: {card_name(card_db, log.get('cardId'))} attacks!"
    if t == 16:
        return f"{card_name(card_db, log.get('cardId'))} takes damage"
    if t in (18, 21):
        return f"{who}: {card_name(card_db, log.get('cardId'))} retreats"
    if t == 22:
        return f"{who}: coin flip \u2192 {'Heads' if log.get('head') else 'Tails'}"
    if t == 5:
        return f"{who}: passes"
    return f"{who}: event (type {t})"


# ======================================================
# 4. Normalize the raw step list into one merged board snapshot per step
# ======================================================
def simplify_mon(mon: dict, card_db: dict) -> dict:
    return {
        "id": mon["id"],
        "name": card_name(card_db, mon["id"]),
        "hp": mon.get("hp"),
        "max_hp": mon.get("maxHp"),
        "energies": list(mon.get("energies") or []),
        "is_evolved": bool(mon.get("preEvolution")),
    }


def build_states(game_data: dict, card_db: dict) -> list:
    steps = game_data["steps"]
    team_names = game_data["team_names"]
    states = []
    last_players_snapshot = None

    for i, step_pair in enumerate(steps):
        acting_player = None
        for pidx, entry in enumerate(step_pair):
            if entry.get("status") == "ACTIVE":
                acting_player = pidx

        # Prefer whichever side's `current` is populated this step; either
        # side's board-public fields (active/bench/prize/discard/counts)
        # agree, only the hidden hand differs.
        cur = None
        for entry in step_pair:
            c = entry.get("observation", {}).get("current")
            if c and c.get("players"):
                cur = c
                break

        if cur is not None:
            turn = cur.get("turn")
            players_snapshot = []
            for p in range(2):
                pl = cur["players"][p]
                active = [simplify_mon(m, card_db) for m in (pl.get("active") or []) if m]
                bench = [simplify_mon(m, card_db) for m in (pl.get("bench") or []) if m]
                prizes_remaining = sum(1 for x in (pl.get("prize") or []) if x is None)
                players_snapshot.append({
                    "active": active,
                    "bench": bench,
                    "prizes_remaining": prizes_remaining,
                    "hand_count": pl.get("handCount"),
                    "deck_count": pl.get("deckCount"),
                    "discard_count": len(pl.get("discard") or []),
                })
            last_players_snapshot = players_snapshot
        else:
            # No board data this step (only ever happens at the very
            # start); carry forward the previous snapshot so the GIF
            # doesn't blank out.
            turn = states[-1]["turn"] if states else None
            players_snapshot = last_players_snapshot or [
                {"active": [], "bench": [], "prizes_remaining": None,
                 "hand_count": None, "deck_count": None, "discard_count": 0}
                for _ in range(2)
            ]

        # Merge + de-duplicate logs from both step entries (both sides
        # often log the same public event independently).
        seen = set()
        narration = []
        for entry in step_pair:
            for log in entry.get("observation", {}).get("logs") or []:
                key = json.dumps(log, sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                narration.append(label_log(log, card_db, team_names))

        states.append({
            "step_index": i,
            "turn": turn,
            "acting_player": acting_player,
            "players": players_snapshot,
            "narration": narration,
        })

    return states


# ======================================================
# 5. Knockout / prize summary (this replay's analogue of the poker
#    per-hand bankroll table: each time a player's prize count drops, they
#    knocked out an opposing Pokemon and claimed a prize card).
# ======================================================
def build_prize_events(states: list, team_names) -> list:
    events = []
    prev = [None, None]
    for s in states:
        for p in range(2):
            remaining = s["players"][p]["prizes_remaining"]
            if remaining is None:
                continue
            if prev[p] is not None and remaining < prev[p]:
                events.append({
                    "step_index": s["step_index"],
                    "turn": s["turn"],
                    "scoring_player": p,
                    "scoring_player_name": team_names[p],
                    "prizes_remaining": remaining,
                })
            prev[p] = remaining
    return events


def print_prize_events(events: list, team_names, states: list):
    print(f"{'Step':>4}  {'Turn':>4}  {'Scored by':<28} {'Prizes remaining'}")
    for e in events:
        print(f"{e['step_index']:>4}  {str(e['turn']):>4}  "
              f"{e['scoring_player_name']:<28} {e['prizes_remaining']}")
    final = states[-1]["players"]
    print(f"\nFinal prize count remaining: "
          f"{team_names[0]}={final[0]['prizes_remaining']}, "
          f"{team_names[1]}={final[1]['prizes_remaining']}")
    print(f"Total knockouts recorded: {len(events)}")


# ======================================================
# 6. Board renderer
# ======================================================
def hp_color(hp, max_hp):
    if not max_hp:
        return CONFIG.HP_BAR_BG_COLOR
    ratio = max(0.0, min(1.0, (hp or 0) / max_hp))
    if ratio > 0.5:
        return CONFIG.HP_HIGH_COLOR
    if ratio > 0.2:
        return CONFIG.HP_MID_COLOR
    return CONFIG.HP_LOW_COLOR


class PokemonBoardRenderer:
    def __init__(self, card_db, active_w=CONFIG.ACTIVE_SLOT_W, active_h=CONFIG.ACTIVE_SLOT_H,
                 bench_w=CONFIG.BENCH_SLOT_W, bench_h=CONFIG.BENCH_SLOT_H,
                 board_w=CONFIG.BOARD_W_PX, board_h=CONFIG.BOARD_H_PX,
                 caption_h=CONFIG.CAPTION_HEIGHT_PX, image_index=None):
        self.card_db = card_db
        self.active_w, self.active_h = active_w, active_h
        self.bench_w, self.bench_h = bench_w, bench_h
        self.board_w = board_w
        self.caption_h = caption_h
        # Per-side content height: header (name + counts, ~50px) + gap
        # down to the bench row + bench row height + gap + active slot
        # height. Computed from the actual slot sizes rather than trusted
        # blindly from CONFIG, so the HP bar/text at the bottom of the
        # active slot is never clipped by a board height that's too
        # small for the configured slot sizes (auto-grows if needed).
        self.zone_h = 60 + self.bench_h + self.active_h
        self.board_h = max(board_h, 2 * self.zone_h + 4)
        self.name_font = load_font(int(active_h * 0.13))
        self.hp_font = load_font(int(active_h * 0.13))
        self.label_font = load_font(15)
        self.caption_font = load_font(15)
        # Measure the HP font's actual rendered height (rather than
        # assuming it equals the nominal font size) so the HP bar/text
        # can be placed with a precise bottom margin instead of a guessed
        # fixed offset.
        try:
            bbox = self.hp_font.getbbox("0123456789/")
            self.hp_text_h = bbox[3] - bbox[1]
        except AttributeError:
            self.hp_text_h = int(active_h * 0.13)
        # image_index is built once by the caller (scanning the sprite
        # folder is relatively slow) and shared across renderer instances;
        # resized sprite bitmaps are cached per (path, size) here since the
        # same Pokemon is redrawn on almost every frame of a GIF export.
        self.image_index = image_index if image_index is not None else {}
        self._sprite_cache = {}
        self._missing_sprite_warned = set()

    def _get_sprite(self, mon: dict, max_w: int, max_h: int):
        ref = resolve_sprite_ref(self.image_index, mon["name"])
        if ref is None:
            if mon["name"] not in self._missing_sprite_warned:
                self._missing_sprite_warned.add(mon["name"])
                print(f"Note: no sprite found for '{mon['name']}', using text fallback.")
            return None
        cache_key = (ref, max_w, max_h)
        if cache_key in self._sprite_cache:
            return self._sprite_cache[cache_key]
        try:
            sprite = _load_image_from_ref(ref)
        except (OSError, IOError, KeyError, zipfile.BadZipFile):
            self._sprite_cache[cache_key] = None
            return None
        sprite.thumbnail((max_w, max_h), Image.LANCZOS)
        self._sprite_cache[cache_key] = sprite
        return sprite

    def _draw_slot(self, img, draw, x, y, w, h, mon, flash: bool = False):
        outline = CONFIG.ATTACK_FLASH_COLOR if flash else CONFIG.SLOT_BORDER_COLOR
        width = 4 if flash else 2
        if mon is None:
            draw.rounded_rectangle([x, y, x + w, y + h], radius=8,
                                    outline=CONFIG.EMPTY_SLOT_COLOR, width=2)
            return
        draw.rounded_rectangle([x, y, x + w, y + h], radius=8,
                                fill=CONFIG.SLOT_BG_COLOR, outline=outline, width=width)

        # Sprite artwork, if this species has a matching image on disk;
        # otherwise fall back to the plain name label used before.
        sprite_max_h = int(h * CONFIG.SPRITE_HEIGHT_FRACTION)
        sprite = self._get_sprite(mon, w - 8, sprite_max_h)
        text_top = y + 4
        if sprite is not None:
            paste_x = x + (w - sprite.width) // 2
            paste_y = y + 4
            img.paste(sprite, (paste_x, paste_y), sprite)
            text_top = paste_y + sprite.height + 2
        else:
            name = mon["name"]
            if len(name) > 14:
                name = name[:13] + "\u2026"
            draw.text((x + 6, text_top), name, font=self.name_font, fill="#1c1c1c")
            text_top += int(self.name_font.size * 1.3)

        # HP bar + text, placed a measured distance above the slot's
        # bottom edge (rather than a fixed pixel offset) so the text
        # never gets clipped regardless of slot size or font metrics.
        bottom_margin = 4
        text_gap = 2
        bar_h = 10
        bar_x = x + 6
        bar_w = w - 12
        bar_y = y + h - bottom_margin - self.hp_text_h - text_gap - bar_h
        draw.rounded_rectangle([bar_x, bar_y, bar_x + bar_w, bar_y + bar_h], radius=4,
                                fill=CONFIG.HP_BAR_BG_COLOR)
        max_hp = mon["max_hp"] or 1
        hp = max(0, mon["hp"] or 0)
        fill_w = int(bar_w * max(0.0, min(1.0, hp / max_hp)))
        if fill_w > 0:
            draw.rounded_rectangle([bar_x, bar_y, bar_x + fill_w, bar_y + bar_h], radius=4,
                                    fill=hp_color(mon["hp"], mon["max_hp"]))
        draw.text((bar_x, bar_y + bar_h + text_gap), f"{hp}/{max_hp}", font=self.hp_font,
                  fill="#1c1c1c")

        # Attached energy pips, sitting just above the HP bar.
        pip_y = bar_y - 14
        for i, eid in enumerate(mon["energies"][:6]):
            cx = x + 10 + i * 12
            draw.ellipse([cx, pip_y, cx + 8, pip_y + 8], fill=energy_color(self.card_db, eid),
                         outline="#1c1c1c")

    def _draw_prize_track(self, draw, x, y, remaining, total=6):
        for i in range(total):
            cx = x + i * 16
            filled = i < (remaining or 0)
            color = CONFIG.PRIZE_FILLED_COLOR if filled else CONFIG.PRIZE_EMPTY_COLOR
            draw.ellipse([cx, y, cx + 10, y + 10], fill=color, outline="#1c1c1c")

    def _draw_side(self, img, draw, snapshot, y_top, zone_color, label, flash_ids=()):
        draw.rectangle([0, y_top, self.board_w, y_top + (self.bench_h + self.active_h + 70)],
                        fill=zone_color)

        # Header: name, hand/deck/discard counts, prize track.
        header_y = y_top + 8
        draw.text((16, header_y), label, font=self.label_font, fill=CONFIG.TEXT_COLOR)
        counts = (f"Hand: {snapshot['hand_count']}   Deck: {snapshot['deck_count']}   "
                  f"Discard: {snapshot['discard_count']}")
        draw.text((16, header_y + 20), counts, font=self.label_font, fill=CONFIG.TEXT_COLOR)
        draw.text((self.board_w - 130, header_y), "Prizes:", font=self.label_font,
                   fill=CONFIG.TEXT_COLOR)
        self._draw_prize_track(draw, self.board_w - 110, header_y + 18,
                                snapshot["prizes_remaining"])

        # Bench row.
        bench = snapshot["bench"]
        bench_y = header_y + 42
        bx = 16
        for i in range(5):
            mon = bench[i] if i < len(bench) else None
            self._draw_slot(img, draw, bx, bench_y, self.bench_w, self.bench_h, mon,
                             flash=(mon and mon["id"] in flash_ids))
            bx += self.bench_w + CONFIG.SLOT_GAP

        # Active slot, centered below the bench row.
        active = snapshot["active"][0] if snapshot["active"] else None
        active_x = (self.board_w - self.active_w) // 2
        active_y = bench_y + self.bench_h + 10
        self._draw_slot(img, draw, active_x, active_y, self.active_w, self.active_h, active,
                         flash=(active and active["id"] in flash_ids))

    def render(self, state: dict, team_names) -> Image.Image:
        total_h = self.board_h + self.caption_h
        img = Image.new("RGB", (self.board_w, total_h), CONFIG.BG_COLOR)
        draw = ImageDraw.Draw(img)

        # Figure out which Pokemon (if any) attacked or took damage this
        # step, purely for a visual flash ring -- narration text carries
        # the same information for anyone skimming a still frame.
        flash_ids = set()
        for line in state["narration"]:
            pass  # narration is text-only; flashing uses raw logs instead

        zone_h = self.zone_h
        # Opponent (team 1) drawn on top, upside-down conceptually but
        # simplest to just draw bench-then-active downward like team 0.
        self._draw_side(img, draw, state["players"][1], 2, CONFIG.OPPONENT_ZONE_COLOR,
                         team_names[1])
        self._draw_side(img, draw, state["players"][0], 2 + zone_h, CONFIG.SELF_ZONE_COLOR,
                         team_names[0])

        # Caption bar.
        draw.rectangle([0, self.board_h, self.board_w, total_h], fill=CONFIG.CAPTION_BG_COLOR)
        turn_label = state.get("turn")
        header = f"Step {state['step_index']}  |  Turn {turn_label}"
        if state.get("acting_player") in (0, 1):
            header += f"  |  Acting: {team_names[state['acting_player']]}"
        draw.text((10, self.board_h + 6), header, font=self.caption_font, fill=CONFIG.TEXT_COLOR)
        caption_body = " / ".join(state["narration"][:3]) if state["narration"] else ""
        draw.text((10, self.board_h + 28), caption_body, font=self.caption_font,
                   fill=CONFIG.TEXT_COLOR)

        return img


# ======================================================
# 7. Exporter (GIF + per-step PNGs)
# ======================================================
class ReplayExporter:
    def __init__(self, states: list, team_names, card_db, image_index=None):
        self.states = states
        self.team_names = team_names
        self.renderer = PokemonBoardRenderer(card_db, image_index=image_index)

    def save_gif(self, path: str, interval_ms: int = CONFIG.GIF_INTERVAL_MS,
                 stride: int = CONFIG.STATE_STRIDE):
        frames = [self.renderer.render(s, self.team_names)
                  for i, s in enumerate(self.states) if i % stride == 0]
        if not frames:
            print("Warning: no frames generated, skipping GIF save.")
            return
        frames[0].save(path, save_all=True, append_images=frames[1:],
                        duration=interval_ms, loop=0, optimize=True)
        print(f"Success: Animated GIF saved to '{path}' ({len(frames)} frames)")

    def export_to_directory(self, output_dir: str = CONFIG.FRAME_EXPORT_DIR,
                             stride: int = CONFIG.STATE_STRIDE):
        os.makedirs(output_dir, exist_ok=True)
        count = 0
        for i, state in enumerate(self.states):
            if i % stride != 0:
                continue
            img = self.renderer.render(state, self.team_names)
            img.save(os.path.join(output_dir, f"step_{i:04d}.png"), "PNG")
            count += 1
        print(f"Success: {count} PNGs saved to '{output_dir}/'")


class InlineGifDisplayer:
    @staticmethod
    def show(path: str, width: int = 700):
        if not os.path.exists(path):
            print(f"File not found: {path}")
            return
        with open(path, "rb") as f:
            data = base64.b64encode(f.read()).decode("utf-8")
        display(HTML(f'<img src="data:image/gif;base64,{data}" width="{width}">'))


# ======================================================
# 8. Charts: prize race (bankroll-style) and total active HP (equity-style)
# ======================================================
def plot_prize_race(states: list, team_names, game_id):
    steps_x, p0_taken, p1_taken = [], [], []
    for s in states:
        p0 = s["players"][0]["prizes_remaining"]
        p1 = s["players"][1]["prizes_remaining"]
        if p0 is None or p1 is None:
            continue
        steps_x.append(s["step_index"])
        p0_taken.append(6 - p0)
        p1_taken.append(6 - p1)

    fig, ax = plt.subplots(figsize=(11, 5), dpi=100)
    ax.plot(steps_x, p0_taken, linewidth=2, label=f"{team_names[0]} prizes taken")
    ax.plot(steps_x, p1_taken, linewidth=2, label=f"{team_names[1]} prizes taken")
    ax.axhline(6, color="#999999", linewidth=1, linestyle="--", label="Win threshold (6)")
    ax.set_title(f"Prize Race Over the Match (Game ID: {game_id})",
                  fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Step Index", fontsize=11, labelpad=10)
    ax.set_ylabel("Prizes Taken", fontsize=11, labelpad=10)
    ax.grid(True, linestyle="--", alpha=0.5, color="#cccccc")
    ax.legend(frameon=True, facecolor="white", edgecolor="#e0e0e0", fontsize=10, loc="best")
    plt.savefig(CONFIG.PRIZE_RACE_CHART_PATH, bbox_inches="tight")
    plt.show()


def plot_hp_swings(states: list, team_names, game_id):
    """Total remaining HP across each side's active + bench Pokemon,
    tracked step by step. This is this replay's closest analogue to the
    poker win-equity curve: it shows momentum shifts (big attacks, double
    knockouts, comeback evolutions) across the whole match at a glance."""
    steps_x, p0_hp, p1_hp = [], [], []
    for s in states:
        totals = []
        ok = True
        for p in range(2):
            mons = s["players"][p]["active"] + s["players"][p]["bench"]
            if not mons:
                totals.append(0)
                continue
            totals.append(sum((m["hp"] or 0) for m in mons))
        steps_x.append(s["step_index"])
        p0_hp.append(totals[0])
        p1_hp.append(totals[1])

    fig, ax = plt.subplots(figsize=(11, 5), dpi=100)
    ax.plot(steps_x, p0_hp, linewidth=1.5, color="#c0392b", label=f"{team_names[0]} total HP")
    ax.plot(steps_x, p1_hp, linewidth=1.5, color="#2e5fa3", label=f"{team_names[1]} total HP")
    ax.set_title(f"Total Remaining HP Across the Match (Game ID: {game_id})",
                  fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Step Index", fontsize=11, labelpad=10)
    ax.set_ylabel("Sum of HP (active + bench)", fontsize=11, labelpad=10)
    ax.grid(True, linestyle="--", alpha=0.5, color="#cccccc")
    ax.legend(frameon=True, facecolor="white", edgecolor="#e0e0e0", fontsize=10, loc="best")
    plt.savefig(CONFIG.HP_SWING_CHART_PATH, bbox_inches="tight")
    plt.show()


# ======================================================
# 9. Final state display
# ======================================================
def show_final_state(states, team_names, rewards, card_db, image_index=None, save_path: str = None):
    final_state = states[-1]
    if rewards and len(rewards) == 2:
        if rewards[0] > rewards[1]:
            winner_label = team_names[0]
        elif rewards[1] > rewards[0]:
            winner_label = team_names[1]
        else:
            winner_label = "Draw"
    else:
        winner_label = "Unknown"

    scale = CONFIG.FINAL_STATE_SCALE
    renderer = PokemonBoardRenderer(
        card_db,
        active_w=int(CONFIG.ACTIVE_SLOT_W * scale), active_h=int(CONFIG.ACTIVE_SLOT_H * scale),
        bench_w=int(CONFIG.BENCH_SLOT_W * scale), bench_h=int(CONFIG.BENCH_SLOT_H * scale),
        board_w=int(CONFIG.BOARD_W_PX * scale), board_h=int(CONFIG.BOARD_H_PX * scale),
        image_index=image_index,
    )
    img = renderer.render(final_state, team_names)
    path = save_path or CONFIG.FINAL_STATE_PATH
    img.save(path)

    print(f"Final state (Step {final_state['step_index']}, Turn {final_state['turn']}) "
          f"-- winner: {winner_label}")
    print(f"Success: Final state saved to '{path}'")
    display(img)
    return img

# %% [notebook cell 6]
# ======================================================
# 10. Main
# ======================================================
if __name__ == "__main__":
    game_data = load_json_game(CONFIG.JSON_PATH)
    card_db = build_card_database(game_data["steps"])
    team_names = game_data["team_names"]
    image_index = build_image_index(CONFIG.POKEMON_IMAGE_DIRS)

    states = build_states(game_data, card_db)
    print(f"\nBuilt {len(states)} board snapshots (one per agent step).\n")

    prize_events = build_prize_events(states, team_names)
    print_prize_events(prize_events, team_names, states)

    exporter = ReplayExporter(states, team_names, card_db, image_index=image_index)
    exporter.save_gif(CONFIG.GIF_PATH, interval_ms=CONFIG.GIF_INTERVAL_MS)
    exporter.export_to_directory(output_dir=CONFIG.FRAME_EXPORT_DIR)

    plot_prize_race(states, team_names, game_data["game_id"])
    plot_hp_swings(states, team_names, game_data["game_id"])

    InlineGifDisplayer.show(CONFIG.GIF_PATH, width=700)
    show_final_state(states, team_names, game_data["rewards"], card_db, image_index=image_index)

# %% [notebook cell 7]


# %% [notebook cell 8]


# %% [notebook cell 10]
