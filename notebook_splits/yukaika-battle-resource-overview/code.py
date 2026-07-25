# Extracted from yukaika__battle-resource-overview.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 6]
# ========== Settings ==========
# Kaggle input paths
LOG_DIR = "/kaggle/input/datasets/yukaika/self-loss"  # folder or .zip containing battle JSON logs
CARD_DATA_PATH = "/kaggle/input/competitions/pokemon-tcg-ai-battle/JP_Card_Data.csv"
MY_NAME = "Yuka,Ota"  # exact player name used in your logs

# Display control. Heavy graphs/deck panels are shown for only the first N battles.
SHOW_GRAPHS = True
SHOW_DECK = True
MAX_DISPLAY_BATTLES = 1
SHOW_SUMMARY_TABLE = True

# LightGBM settings
SEED = 42
VALID_SIZE = 0.20
TRAIN_ORACLE_MODEL = True
TRAIN_LEGAL_MODEL = True

# Strict legal mode excludes exact hidden-zone contents.
# If you intentionally want to allow exact own-deck contents because your agent observation really has them,
# set this True. For conservative real-game analysis, keep it False.
LEGAL_INCLUDE_MY_DECK_CONTENT = False
# ==============================

# %% [notebook cell 7]
# ===================================================================
# This single cell contains definitions, loading, and display to avoid cell-order NameError issues.
# ===================================================================

import json
import glob
import os
import shutil
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional, Any
from html import escape

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from IPython.display import display, HTML

# Fallback settings in case the settings cell has not been executed.
LOG_DIR = globals().get("LOG_DIR", "/kaggle/input/YOUR_DATASET_SLUG/YOUR_LOG_FOLDER")
MY_NAME = globals().get("MY_NAME", "YOUR_PLAYER_NAME")
SHOW_GRAPHS = globals().get("SHOW_GRAPHS", True)
SHOW_DECK = globals().get("SHOW_DECK", True)
MAX_DISPLAY_BATTLES = int(globals().get("MAX_DISPLAY_BATTLES", 1))
SHOW_SUMMARY_TABLE = globals().get("SHOW_SUMMARY_TABLE", True)

if "YOUR_DATASET_SLUG" in str(LOG_DIR) or MY_NAME == "YOUR_PLAYER_NAME":
    print("Please edit LOG_DIR and MY_NAME in the settings cell before running on Kaggle.")
    print("LOG_DIR should point to your own uploaded Kaggle Dataset, and MY_NAME should match your player name in the logs.")

# Robust matplotlib font setup.
# Kaggle often has no Japanese font, so plots below use English labels by default.
# If a Japanese-capable font exists, matplotlib can still render Japanese safely.
from matplotlib import font_manager as fm
_available_fonts = {f.name for f in fm.fontManager.ttflist}
for _font in [
    'Noto Sans CJK JP', 'Noto Sans JP', 'IPAexGothic', 'IPAPGothic',
    'TakaoGothic', 'Yu Gothic', 'Hiragino Sans', 'DejaVu Sans'
]:
    if _font in _available_fonts:
        matplotlib.rcParams['font.family'] = _font
        break
else:
    matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['axes.spines.top'] = False
matplotlib.rcParams['axes.spines.right'] = False

# This notebook performs local file analysis only; it does not make network requests.

# ---- Color palette ----
C_ME  = '#3266ad'   # Me
C_OPP = '#c0392b'   # Opponent
C_KO  = '#e67e22'   # KO line


@dataclass
class VizFrame:
    """Snapshot for one visualize entry"""
    idx: int
    turn: int
    prize_me: int
    prize_opp: int
    hand_me: int
    hand_opp: int
    deck_me: int
    deck_opp: int
    active_me: Optional[str]
    active_opp: Optional[str]
    hp_opp: Optional[int]
    maxhp_opp: Optional[int]
    log_types: list = field(default_factory=list)


@dataclass
class KOEvent:
    viz_idx: int
    turn: int
    target: str          # 'me' or 'opp'
    pokemon_name: str
    prize_before: int
    prize_after: int


@dataclass
class BattleLog:
    file_path: str
    episode_id: str
    me_name: str
    opp_name: str
    me_index: int
    frames: list
    ko_events: list
    me_deck_ids: list      # list of (card_id, card_name) pairs
    opp_deck_ids: list     # list of (card_id, card_name) pairs


def _as_list(x: Any) -> list:
    if x is None:
        return []
    if isinstance(x, list):
        return x
    return [x]


def _safe_len(player: dict, count_key: str, list_key: str) -> int:
    """Use count key if available; otherwise use list length."""
    if count_key in player and player.get(count_key) is not None:
        try:
            return int(player.get(count_key))
        except Exception:
            pass
    return len(_as_list(player.get(list_key)))


def _get_active(player: dict) -> tuple:
    active = player.get('active', [])
    if isinstance(active, dict):
        a = active
    else:
        active = _as_list(active)
        if not active:
            return None, None, None
        a = active[0]
    if not isinstance(a, dict):
        return str(a), None, None
    return a.get('name'), a.get('hp'), a.get('maxHp')


def _extract_deck_ids(players, player_index: int) -> list:
    """Extract deck cards as (card_id, card_name) pairs.

    The JSON often stores both an id and a human-readable name, e.g.
    {"id": 12345, "name": "Mega Lucario ex"}.
    Returning pairs lets the deck summary show both values.
    """
    try:
        deck_cards = players[player_index].get('deck', [])
        cards = []
        for c in _as_list(deck_cards):
            if not isinstance(c, dict):
                continue

            cid = c.get('id') or c.get('cardId') or c.get('card_id')
            name = c.get('name') or c.get('cardName') or c.get('card_name') or ''

            if cid is None and not name:
                continue

            if cid is not None:
                try:
                    cid = int(cid)
                except Exception:
                    cid = str(cid)

            cards.append((cid, str(name) if name is not None else ''))
        return cards
    except Exception:
        return []


def _format_card_label(card) -> str:
    """Return an HTML-safe label like 'ID 12345 | Mega Lucario ex'."""
    if isinstance(card, tuple):
        cid, name = card
    else:
        # Backward-compatible fallback for old notebooks or precomputed values.
        cid, name = card, ''

    cid_text = '-' if cid is None else str(cid)
    name_text = str(name).strip() if name is not None else ''

    if name_text:
        return f"ID {escape(cid_text)} | {escape(name_text)}"
    return f"ID {escape(cid_text)}"


def _find_visualize(obj: Any) -> list:
    """Recursively find the visualize list in the JSON, even if the path varies."""
    if isinstance(obj, dict):
        viz = obj.get('visualize')
        if isinstance(viz, list):
            return viz
        for v in obj.values():
            found = _find_visualize(v)
            if found:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = _find_visualize(v)
            if found:
                return found
    return []


def parse_battle_log(json_path: str, my_name: str) -> Optional[BattleLog]:
    """Load a JSON file and convert it to a BattleLog object."""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"[ERROR] {json_path}: {e}")
        return None

    episode_id = str(data.get('id', os.path.basename(json_path)))
    agents = data.get('info', {}).get('Agents', [])

    # Identify my/opponent player indices.
    me_index = next((i for i, a in enumerate(agents) if isinstance(a, dict) and a.get('Name') == my_name), None)
    if me_index is None:
        me_index = 0  # Default to player 0 if not found.
    opp_index = 1 if me_index == 0 else 0

    me_name  = agents[me_index].get('Name', 'Me')  if len(agents) > me_index and isinstance(agents[me_index], dict) else 'Me'
    opp_name = agents[opp_index].get('Name', 'Opp') if len(agents) > opp_index and isinstance(agents[opp_index], dict) else 'Opp'

    viz_list = _find_visualize(data)
    if not viz_list:
        print(f"[WARN] {os.path.basename(json_path)}: visualize data was not found")
        return None

    # Extract deck IDs from the initial frame.
    try:
        init_players = viz_list[0]['current']['players']
        me_deck_ids  = _extract_deck_ids(init_players, me_index)
        opp_deck_ids = _extract_deck_ids(init_players, opp_index)
    except Exception:
        me_deck_ids = []
        opp_deck_ids = []

    # Convert all frames.
    frames = []
    for i, viz in enumerate(viz_list):
        if not isinstance(viz, dict):
            continue
        current = viz.get('current', {})
        players = current.get('players', [])
        if len(players) <= max(me_index, opp_index):
            continue

        p_me  = players[me_index]
        p_opp = players[opp_index]
        logs  = viz.get('logs', [])

        name_me,  hp_me,  maxhp_me  = _get_active(p_me)
        name_opp, hp_opp, maxhp_opp = _get_active(p_opp)

        frames.append(VizFrame(
            idx        = i,
            turn       = current.get('turn', 0),
            prize_me   = _safe_len(p_me,  'prizeCount', 'prize'),
            prize_opp  = _safe_len(p_opp, 'prizeCount', 'prize'),
            hand_me    = _safe_len(p_me,  'handCount',  'hand'),
            hand_opp   = _safe_len(p_opp, 'handCount',  'hand'),
            deck_me    = _safe_len(p_me,  'deckCount',  'deck'),
            deck_opp   = _safe_len(p_opp, 'deckCount',  'deck'),
            active_me  = name_me,
            active_opp = name_opp,
            hp_opp     = hp_opp,
            maxhp_opp  = maxhp_opp,
            log_types  = list({l.get('type') for l in logs if isinstance(l, dict)}),
        ))

    if not frames:
        print(f"[WARN] {os.path.basename(json_path)}: no valid frames were found")
        return None

    # Detect KO events. The side with fewer prize cards remaining is the side that took a prize.
    # target means the side whose Pokemon was KOed.
    ko_events = []
    for j in range(1, len(frames)):
        prev, curr = frames[j-1], frames[j]
        if curr.prize_me < prev.prize_me:
            ko_events.append(KOEvent(
                viz_idx=curr.idx, turn=curr.turn, target='opp',
                pokemon_name=prev.active_opp or '?',
                prize_before=prev.prize_me, prize_after=curr.prize_me
            ))
        if curr.prize_opp < prev.prize_opp:
            ko_events.append(KOEvent(
                viz_idx=curr.idx, turn=curr.turn, target='me',
                pokemon_name=prev.active_me or '?',
                prize_before=prev.prize_opp, prize_after=curr.prize_opp
            ))

    return BattleLog(
        file_path  = json_path,
        episode_id = episode_id,
        me_name    = me_name,
        opp_name   = opp_name,
        me_index   = me_index,
        frames     = frames,
        ko_events  = ko_events,
        me_deck_ids  = me_deck_ids,
        opp_deck_ids = opp_deck_ids,
    )


def _add_ko_vlines(ax, ko_events, target_filter=None):
    """Add vertical dashed lines at KO timings."""
    for ev in ko_events:
        if target_filter and ev.target != target_filter:
            continue
        ax.axvline(ev.viz_idx, color=C_KO, lw=1.2, ls='--', alpha=0.8)
        ymax = ax.get_ylim()[1]
        ax.text(ev.viz_idx + 0.3, ymax * 0.97,
                'KO',
                fontsize=7, color=C_KO, va='top', ha='left')


def plot_battle(battle: "BattleLog", show_deck=True):
    """Plot one battle."""
    frames = battle.frames
    if not frames:
        print(f"[SKIP] {battle.episode_id}: no frames")
        return

    xs          = [f.idx for f in frames]
    prize_me    = [f.prize_me  for f in frames]
    prize_opp   = [f.prize_opp for f in frames]
    hand_me     = [f.hand_me   for f in frames]
    hand_opp    = [f.hand_opp  for f in frames]
    deck_me     = [f.deck_me   for f in frames]
    deck_opp    = [f.deck_opp  for f in frames]

    n_rows = 3 if show_deck else 2
    fig, axes = plt.subplots(n_rows, 1, figsize=(14, 3.5 * n_rows),
                             facecolor='white', sharex=True)
    if n_rows == 1:
        axes = [axes]
    fig.subplots_adjust(hspace=0.35)

    # 1) Prize cards remaining
    ax = axes[0]
    ax.plot(xs, prize_me,  color=C_ME,  lw=2, label='Me')
    ax.plot(xs, prize_opp, color=C_OPP, lw=2, label='Opponent')
    ax.fill_between(xs, prize_me,  alpha=0.08, color=C_ME)
    ax.fill_between(xs, prize_opp, alpha=0.08, color=C_OPP)
    ax.set_ylabel('Prize Cards Left', fontsize=10)
    ax.set_ylim(-0.3, 7.5)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(1))
    ax.legend(fontsize=9, loc='lower left')
    ax.set_title('Prize Cards Trend', fontsize=11, pad=6)
    _add_ko_vlines(ax, battle.ko_events)

    # 2) Hand size
    ax = axes[1]
    ax.plot(xs, hand_me,  color=C_ME,  lw=2, label='Me')
    ax.plot(xs, hand_opp, color=C_OPP, lw=2, label='Opponent')
    ax.fill_between(xs, hand_me,  alpha=0.08, color=C_ME)
    ax.fill_between(xs, hand_opp, alpha=0.08, color=C_OPP)
    ax.set_ylabel('Hand Size', fontsize=10)
    ax.set_ylim(-0.3, max(max(hand_me), max(hand_opp), 1) + 2)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(2))
    ax.legend(fontsize=9, loc='upper left')
    ax.set_title('Hand Size Trend', fontsize=11, pad=6)
    _add_ko_vlines(ax, battle.ko_events)

    # 3) Deck cards remaining
    if show_deck:
        ax = axes[2]
        ax.plot(xs, deck_me,  color=C_ME,  lw=2, label='Me')
        ax.plot(xs, deck_opp, color=C_OPP, lw=2, label='Opponent')
        ax.set_ylabel('Deck Cards Left', fontsize=10)
        ax.set_ylim(-1, max(max(deck_me), max(deck_opp), 60) + 5)
        ax.yaxis.set_major_locator(ticker.MultipleLocator(10))
        ax.legend(fontsize=9, loc='upper right')
        ax.set_title('Deck Cards Left Trend', fontsize=11, pad=6)
        _add_ko_vlines(ax, battle.ko_events)

    axes[-1].set_xlabel('Viz Step', fontsize=10)
    turn_changes = [f.idx for i, f in enumerate(frames)
                    if i == 0 or f.turn != frames[i-1].turn]
    for ax in axes:
        for tc in turn_changes:
            ax.axvline(tc, color='#cccccc', lw=0.6, ls='-', zorder=0)
        ax.set_facecolor('white')
        ax.grid(axis='y', color='#eeeeee', lw=0.8)

    plt.suptitle(
        f'Battle #{battle.episode_id}',
        fontsize=13, fontweight='bold', y=1.01
    )
    plt.tight_layout()
    plt.show()


def print_summary(battle: "BattleLog"):
    """Display a battle summary as HTML."""
    frames = battle.frames
    if not frames:
        return

    last = frames[-1]
    ko_me  = [e for e in battle.ko_events if e.target == 'me']
    ko_opp = [e for e in battle.ko_events if e.target == 'opp']
    opp_counts = Counter(battle.opp_deck_ids)

    lines = [
        "<div style='font-family:monospace;font-size:13px;line-height:1.8;border:1px solid #ddd;padding:12px 16px;border-radius:8px;background:#fafafa'>",
        f"<b>■ Battle #{battle.episode_id}</b><br>",
        f"<b>{battle.me_name}</b> vs <b style='color:#c0392b'>{battle.opp_name}</b><br>",
        "<hr style='border:none;border-top:1px solid #eee;margin:6px 0'>",
        f"Total Turns: <b>{last.turn}</b> | Viz Steps: <b>{len(frames)}</b><br>",
        f"Final Prizes  {battle.me_name}: <b>{last.prize_me}</b> / {battle.opp_name}: <b style='color:#c0392b'>{last.prize_opp}</b><br>",
        "<hr style='border:none;border-top:1px solid #eee;margin:6px 0'>",
        f"<b>KO Events ({len(battle.ko_events)})</b>　My Pokemon KOed: <b>{len(ko_me)}</b> / Opp Pokemon KOed: <b>{len(ko_opp)}</b><br>",
    ]

    if not battle.ko_events:
        lines.append("&nbsp;&nbsp;None<br>")
    for ev in battle.ko_events:
        who = 'Me' if ev.target == 'me' else f'<span style="color:#c0392b">{battle.opp_name}</span>'
        lines.append(
            f"&nbsp;&nbsp;Turn {ev.turn} / viz#{ev.viz_idx} &nbsp;"
            f"{who}'s <b>{ev.pokemon_name}</b> was KOed "
            f"(prizes left {ev.prize_before}→{ev.prize_after})<br>"
        )

    if battle.opp_deck_ids:
        lines.append("<hr style='border:none;border-top:1px solid #eee;margin:6px 0'>")
        lines.append(f"<b>Opponent Deck Composition ({len(battle.opp_deck_ids)} cards)</b><br>")
        for card, cnt in sorted(opp_counts.items(), key=lambda x: (str(x[0][0]) if isinstance(x[0], tuple) else str(x[0]), str(x[0][1]) if isinstance(x[0], tuple) and len(x[0]) > 1 else '')):
            lines.append(f"&nbsp;&nbsp;{_format_card_label(card)}: {cnt} cards<br>")

    lines.append("</div>")
    display(HTML(''.join(lines)))

def plot_win_rate_graph(battle: "BattleLog"):
    """
    1試合分のターン推移データ(BattleLog)から将棋風の形勢推移グラフを描画する
    """
    frames = battle.frames
    if not frames:
        return
    
    xs = []
    win_rates = []
    
    for f in frames:
        # 互角の状態を基準（0）とするベーススコア
        score = 0.0
        
        # 1. 【サイド差による評価】（最も影響が大きい）
        # f.prize_me は「自分の残りサイド枚数」。少ないほど勝っている状態。
        # 相手の残り枚数から自分の残り枚数を引くことでリードを計算します。
        prize_diff = f.prize_opp - f.prize_me
        score += prize_diff * 1.5  # サイド差の重み
        
        # 2. 【手札リソースによる評価】
        hand_diff = f.hand_me - f.hand_opp
        score += hand_diff * 0.1     # 手札差の重み
        
        # シグモイド関数を用いて、スコアを 0% 〜 100% の勝率に変換
        win_rate = 1 / (1 + np.exp(-score)) * 100
        
        xs.append(f.idx) # 横軸は Viz Step
        win_rates.append(win_rate)

    # グラフのサイズ設定（既存のグラフと合わせる）
    fig, ax = plt.subplots(figsize=(14, 3.5), facecolor='white')
    
    # 勝率の折れ線プロット
    ax.plot(xs, win_rates, color='#2ca02c', lw=2, label='My Win Rate')
    
    # 互角ライン（50%）
    ax.axhline(y=50, color='gray', linestyle='--', alpha=0.6)
    
    # 50%より上（優勢）と下（劣勢）でエリアを色分け
    win_rates_arr = np.array(win_rates)
    ax.fill_between(xs, win_rates_arr, 50, where=(win_rates_arr >= 50), interpolate=True, color='#aec6e8', alpha=0.4, label='Advantage Me')
    ax.fill_between(xs, win_rates_arr, 50, where=(win_rates_arr < 50), interpolate=True, color='#f4b9b9', alpha=0.4, label='Advantage Opp')
    
    # ターンの区切り線を既存グラフと同じように描画
    turn_changes = [f.idx for i, f in enumerate(frames) if i == 0 or f.turn != frames[i-1].turn]
    for tc in turn_changes:
        ax.axvline(tc, color='#cccccc', lw=0.6, ls='-', zorder=0)
        
    # KOイベントの縦線を既存の関数を使って追加
    _add_ko_vlines(ax, battle.ko_events)
    
    # グラフの装飾
    ax.set_ylabel('Estimated Win Rate (%)', fontsize=10)
    ax.set_xlabel('Viz Step', fontsize=10)
    ax.set_ylim(-5, 105)
    ax.set_facecolor('white')
    ax.grid(axis='y', color='#eeeeee', lw=0.8)
    ax.legend(fontsize=9, loc='upper left')
    ax.set_title('Win Rate Trajectory', fontsize=11, pad=6)
    
    plt.tight_layout()
    plt.show()


# ===================================================================
# Process JSON files from a folder or from .zip archives
# ===================================================================
ZIP_EXTRACT_DIR = globals().get("ZIP_EXTRACT_DIR", "/kaggle/working/_battle_json_from_zip")


def _safe_zip_subpath(name: str) -> str:
    """Return a normalized relative path for a zip member, or an empty string if unsafe."""
    normalized = os.path.normpath(str(name)).replace("\\", "/")
    if normalized.startswith("../") or normalized == ".." or os.path.isabs(normalized):
        return ""
    return normalized


def _extract_json_files_from_zip(zip_path: str, extract_base: str) -> list:
    """Extract JSON files from one zip archive and return their local paths."""
    json_paths = []
    zip_stem = os.path.splitext(os.path.basename(zip_path))[0]
    # Keep each zip in its own directory to avoid filename collisions.
    target_root = os.path.join(extract_base, zip_stem)
    os.makedirs(target_root, exist_ok=True)

    try:
        with zipfile.ZipFile(zip_path) as zf:
            infos = [
                info for info in zf.infolist()
                if (not info.is_dir()) and info.filename.lower().endswith(".json")
            ]
            for info in infos:
                rel = _safe_zip_subpath(info.filename)
                if not rel:
                    print(f"[WARN] Skipped unsafe zip member: {info.filename}")
                    continue
                out_path = os.path.join(target_root, rel)
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                with zf.open(info) as src_f, open(out_path, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                json_paths.append(out_path)
    except zipfile.BadZipFile:
        print(f"[WARN] Bad zip file skipped: {zip_path}")
    except Exception as e:
        print(f"[WARN] Could not read zip file {zip_path}: {e}")

    return json_paths


def discover_battle_json_files(log_dir: str) -> list:
    """Find .json files directly and inside .zip archives.

    LOG_DIR may be either:
    - a folder containing .json and/or .zip files
    - a single .json file
    - a single .zip file
    """
    log_dir = str(log_dir)
    json_files = []
    zip_files = []

    if os.path.isfile(log_dir):
        if log_dir.lower().endswith(".json"):
            json_files.append(log_dir)
        elif log_dir.lower().endswith(".zip"):
            zip_files.append(log_dir)
        else:
            print(f"[WARN] LOG_DIR is a file but not .json/.zip: {log_dir}")
    elif os.path.isdir(log_dir):
        json_files.extend(glob.glob(os.path.join(log_dir, "**", "*.json"), recursive=True))
        zip_files.extend(glob.glob(os.path.join(log_dir, "**", "*.zip"), recursive=True))
    else:
        print(f"[WARN] LOG_DIR does not exist: {log_dir}")

    extracted_json_files = []
    for zip_path in sorted(set(zip_files)):
        extracted = _extract_json_files_from_zip(zip_path, ZIP_EXTRACT_DIR)
        print(f"Extracted {len(extracted)} JSON files from zip: {os.path.basename(zip_path)}")
        extracted_json_files.extend(extracted)

    all_json_files = sorted(set(json_files + extracted_json_files))
    return all_json_files


json_files = discover_battle_json_files(LOG_DIR)
print(f"Target files: {len(json_files)}")

battles = []
for path in json_files:
    b = parse_battle_log(path, MY_NAME)
    if b:
        battles.append(b)

print(f"Parsed successfully: {len(battles)} / {len(json_files)} files")
if len(json_files) == 0:
    print(f"[WARN] No JSON files found in LOG_DIR or zip archives: {LOG_DIR}")
elif len(battles) == 0:
    print("[WARN] JSON files were found, but none could be parsed. Check MY_NAME or the visualize structure in the JSON files.")

# ===================================================================
# Display graph and summary for only a few battles
# ===================================================================
if battles and MAX_DISPLAY_BATTLES > 0:
    display_battles = battles[:MAX_DISPLAY_BATTLES]
    print(f"Displaying {len(display_battles)} / {len(battles)} battles. Set MAX_DISPLAY_BATTLES to change this.")
    for battle in display_battles:
        print_summary(battle)
        if SHOW_GRAPHS:
            plot_battle(battle, show_deck=SHOW_DECK)
            plot_win_rate_graph(battle)
        print('\n' + '='*80 + '\n')
elif battles:
    print(f"Parsed {len(battles)} battles. Per-battle graph display is skipped because MAX_DISPLAY_BATTLES <= 0.")

# ===================================================================
# Summary table across all battles
# ===================================================================
summary_columns = [
    'Episode',
    'Opponent',
    'Turns',
    'My Pokemon KOed',       # Number of my Pokemon that were KOed
    'Opp Pokemon KOed',      # Number of opponent Pokemon that were KOed
    'Final Prizes Me',
    'Final Prizes Opp',
]

rows = []
for b in battles:
    my_pokemon_koed  = sum(1 for e in b.ko_events if e.target == 'me')
    opp_pokemon_koed = sum(1 for e in b.ko_events if e.target == 'opp')
    last = b.frames[-1] if b.frames else None
    rows.append({
        'Episode': b.episode_id,
        'Opponent': b.opp_name,
        'Turns': last.turn if last else 0,
        'My Pokemon KOed': my_pokemon_koed,
        'Opp Pokemon KOed': opp_pokemon_koed,
        'Final Prizes Me': last.prize_me if last else None,
        'Final Prizes Opp': last.prize_opp if last else None,
    })

df = pd.DataFrame(rows, columns=summary_columns)


def _add_bar_if_safe(styler, data: pd.DataFrame, column: str, color: str):
    """Apply Styler.bar only when pandas can compute a non-zero range.

    This avoids warnings like:
    RuntimeWarning: invalid value encountered in scalar divide
    when a column is all NaN or has the same value in every row.
    """
    if column not in data.columns:
        return styler
    values = pd.to_numeric(data[column], errors='coerce').dropna()
    if values.empty:
        return styler
    if values.min() == values.max():
        return styler
    return styler.bar(subset=[column], color=color)


if df.empty:
    print("Summary table skipped: no battles were parsed.")
elif SHOW_SUMMARY_TABLE:
    styler = (
        df.style
        .set_caption('Battle Summary')
        .set_table_styles([
            {'selector': 'caption', 'props': [('font-size', '14px'), ('font-weight', 'bold')]}
        ])
        .format({
            'Turns': '{:.0f}',
            'My Pokemon KOed': '{:.0f}',
            'Opp Pokemon KOed': '{:.0f}',
            'Final Prizes Me': '{:.0f}',
            'Final Prizes Opp': '{:.0f}',
        }, na_rep='-')
    )
    styler = _add_bar_if_safe(styler, df, 'My Pokemon KOed', '#aec6e8')
    styler = _add_bar_if_safe(styler, df, 'Opp Pokemon KOed', '#f4b9b9')
    display(styler)
else:
    print("Summary table display skipped because SHOW_SUMMARY_TABLE=False.")

# %% [notebook cell 8]
import json
import glob
import os
import re
from collections import Counter

import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
from IPython.display import display

# Keep plot labels ASCII by default to avoid Kaggle DejaVu Sans CJK glyph warnings.
_available_fonts = {f.name for f in fm.fontManager.ttflist}
for _font in [
    'Noto Sans CJK JP', 'Noto Sans JP', 'IPAexGothic', 'IPAPGothic',
    'TakaoGothic', 'Yu Gothic', 'Hiragino Sans', 'DejaVu Sans'
]:
    if _font in _available_fonts:
        matplotlib.rcParams['font.family'] = _font
        break
else:
    matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False

# =====================================================================
# Oracle model vs legal model
# =====================================================================
# Oracle model:
#   ログJSONの中に存在する相手手札・相手山札などの「本来は見えない情報」も使う分析用モデル。
#   どのリソースが勝敗に関係したかを見るには便利だが、そのまま対戦AIに入れると特権情報学習になる。
#
# Legal model:
#   実戦時に観測できるものに近い特徴量だけを使うモデル。
#   相手手札の中身・相手山札の中身・正確な自分山札の中身はデフォルトでは使わない。

CARD_STAGE_COL = "ポケモンの進化の段階/エネルギー・トレーナーズの種類"
CARD_KIND_COLUMNS = [
    "basic_pokemon",
    "stage1_pokemon",
    "stage2_pokemon",
    "other_pokemon",
    "basic_energy",
    "special_energy",
    "item",
    "supporter",
    "stadium",
    "pokemon_tool",
    "unknown",
]

SEED = int(globals().get("SEED", 42))
VALID_SIZE = float(globals().get("VALID_SIZE", 0.20))
TRAIN_ORACLE_MODEL = bool(globals().get("TRAIN_ORACLE_MODEL", True))
TRAIN_LEGAL_MODEL = bool(globals().get("TRAIN_LEGAL_MODEL", True))
LEGAL_INCLUDE_MY_DECK_CONTENT = bool(globals().get("LEGAL_INCLUDE_MY_DECK_CONTENT", False))


def _find_card_data_path():
    candidates = []
    p = globals().get("CARD_DATA_PATH", None)
    if p:
        candidates.append(str(p))
    candidates += [
        "/kaggle/input/competitions/pokemon-tcg-ai-battle/JP_Card_Data.csv",
        "/kaggle/input/JP_Card_Data.csv",
        "/kaggle/input/JP_Card_Data(2).csv",
        "/mnt/data/JP_Card_Data(2).csv",  # local ChatGPT sandbox fallback
    ]
    candidates += glob.glob("/kaggle/input/**/JP_Card_Data*.csv", recursive=True)
    candidates += glob.glob("/kaggle/working/**/JP_Card_Data*.csv", recursive=True)

    seen = set()
    for path in candidates:
        if not path or path in seen:
            continue
        seen.add(path)
        if os.path.exists(path):
            return path
    return None


def _norm_id(x):
    if x is None:
        return None
    try:
        if pd.isna(x):
            return None
    except Exception:
        pass
    s = str(x).strip()
    if s == "" or s.lower() == "nan":
        return None
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
    except Exception:
        pass
    return s


def _norm_name(x):
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass
    s = str(x).strip()
    s = re.sub(r"^ID\s*[^|]+\|\s*", "", s).strip()
    return s


def _load_card_master():
    path = _find_card_data_path()
    by_id = {}
    by_name = {}

    if path is None:
        print("[WARN] JP_Card_Data*.csv was not found. Falling back to simple name-based card classification.")
        return by_id, by_name

    df_card = pd.read_csv(path, encoding="utf-8")
    required = ["カード ID", "カード名", CARD_STAGE_COL]
    missing = [c for c in required if c not in df_card.columns]
    if missing:
        print(f"[WARN] Card CSV was found, but required columns are missing: {missing}. Falling back to heuristics.")
        return by_id, by_name

    df_card = df_card.drop_duplicates(subset=["カード ID", "カード名"], keep="first")

    for _, r in df_card.iterrows():
        cid = _norm_id(r.get("カード ID"))
        name = _norm_name(r.get("カード名"))
        meta = {
            "card_id": cid,
            "name": name,
            "stage": str(r.get(CARD_STAGE_COL, "") or ""),
            "rule": str(r.get("ルール", "") or ""),
            "category": str(r.get("カテゴリ", "") or ""),
            "type": str(r.get("タイプ", "") or ""),
        }
        if cid and cid not in by_id:
            by_id[cid] = meta
        if name and name not in by_name:
            by_name[name] = meta

    print(f"Loaded card metadata: {len(by_id)} ids / {len(by_name)} names from {path}")
    return by_id, by_name


CARD_META_BY_ID, CARD_META_BY_NAME = _load_card_master()


def _extract_card_id_name(card):
    """Return (card_id, card_name) from dict/tuple/int/str card representations."""
    if card is None:
        return None, ""

    if isinstance(card, tuple) and len(card) >= 2:
        return _norm_id(card[0]), _norm_name(card[1])

    if isinstance(card, dict):
        for nested_key in ["card", "cardData", "data", "master"]:
            nested = card.get(nested_key)
            if isinstance(nested, dict):
                cid, name = _extract_card_id_name(nested)
                if cid or name:
                    return cid, name

        cid = None
        for key in ["id", "cardId", "card_id", "cardID", "masterId", "master_id"]:
            if key in card and card.get(key) is not None:
                cid = _norm_id(card.get(key))
                break

        name = ""
        for key in ["name", "cardName", "card_name", "displayName", "label"]:
            if key in card and card.get(key) is not None:
                name = _norm_name(card.get(key))
                break

        return cid, name

    if isinstance(card, (int, np.integer)):
        return _norm_id(card), ""

    s = _norm_name(card)
    if re.fullmatch(r"\d+(\.0)?", s):
        return _norm_id(s), ""
    return None, s


def _lookup_card_meta(card):
    cid, name = _extract_card_id_name(card)
    if cid and cid in CARD_META_BY_ID:
        return CARD_META_BY_ID[cid], cid, name
    if name and name in CARD_META_BY_NAME:
        return CARD_META_BY_NAME[name], cid, name
    return None, cid, name


def _classify_card(card):
    """Return (kind, is_ex, is_ace_spec) for a card."""
    meta, cid, name = _lookup_card_meta(card)

    if meta is not None:
        stage = meta.get("stage", "")
        rule = meta.get("rule", "")
        meta_name = meta.get("name", "") or name
    else:
        stage = ""
        rule = ""
        meta_name = name

    stage_s = str(stage)
    rule_s = str(rule)
    name_s = str(meta_name)

    is_ex = ("ex" in rule_s.lower()) or ("ex" in name_s.lower())
    is_ace_spec = "ACE SPEC" in rule_s.upper() or "ACE SPEC" in name_s.upper()

    if "ポケモン/たね" in stage_s:
        kind = "basic_pokemon"
    elif "ポケモン/1進化" in stage_s:
        kind = "stage1_pokemon"
    elif "ポケモン/2進化" in stage_s:
        kind = "stage2_pokemon"
    elif "ポケモン" in stage_s:
        kind = "other_pokemon"
    elif "基本エネルギー" in stage_s:
        kind = "basic_energy"
    elif "特殊エネルギー" in stage_s:
        kind = "special_energy"
    elif "ポケモンのどうぐ" in stage_s:
        kind = "pokemon_tool"
    elif "グッズ" in stage_s:
        kind = "item"
    elif "サポート" in stage_s:
        kind = "supporter"
    elif "スタジアム" in stage_s:
        kind = "stadium"
    else:
        if "エネルギー" in name_s or "Energy" in name_s:
            kind = "basic_energy"
        elif any(x in name_s for x in ["博士の研究", "ナンジャモ", "ボスの指令", "ツツジ", "ペパー", "暗号マニア"]):
            kind = "supporter"
        elif any(x in name_s for x in ["ネストボール", "ハイパーボール", "ふしぎなアメ", "すごいつりざお", "ともだちてちょう", "大地の器"]):
            kind = "item"
        elif "スタジアム" in name_s:
            kind = "stadium"
        elif name_s:
            kind = "other_pokemon"
        else:
            kind = "unknown"

    return kind, int(is_ex), int(is_ace_spec)


def _as_list_for_zone(x):
    if x is None:
        return []
    if isinstance(x, list):
        return x
    if isinstance(x, dict):
        return [x]
    return [x]


def _zone_available(player, key):
    return isinstance(player, dict) and key in player and player.get(key) is not None


def _extract_zone_cards(player, key):
    if not isinstance(player, dict):
        return []
    raw = player.get(key, [])
    cards = []
    for c in _as_list_for_zone(raw):
        cid, name = _extract_card_id_name(c)
        if cid or name:
            cards.append((cid, name))
    return cards


def _find_visualize_for_lgb(obj):
    if isinstance(obj, dict):
        viz = obj.get("visualize")
        if isinstance(viz, list):
            return viz
        for v in obj.values():
            found = _find_visualize_for_lgb(v)
            if found:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = _find_visualize_for_lgb(v)
            if found:
                return found
    return []


def augment_battle_with_zone_cards(battle):
    """Attach hand/deck/active/bench card lists to frames by rereading the JSON log."""
    if getattr(battle, "_lgb_zone_augmented", False):
        return battle

    try:
        with open(battle.file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[WARN] Could not reopen {getattr(battle, 'file_path', '?')}: {e}")
        battle._lgb_zone_augmented = True
        return battle

    viz_list = _find_visualize_for_lgb(data)
    me_index = getattr(battle, "me_index", 0)
    opp_index = 1 if me_index == 0 else 0

    frame_i = 0
    for viz in viz_list:
        if frame_i >= len(battle.frames):
            break
        if not isinstance(viz, dict):
            continue
        current = viz.get("current", {})
        players = current.get("players", [])
        if len(players) <= max(me_index, opp_index):
            continue

        p_me = players[me_index]
        p_opp = players[opp_index]
        frame = battle.frames[frame_i]

        for side, player in [("me", p_me), ("opp", p_opp)]:
            for zone in ["hand", "deck", "active", "bench"]:
                setattr(frame, f"{zone}_cards_{side}", _extract_zone_cards(player, zone))
                setattr(frame, f"{zone}_cards_{side}_available", int(_zone_available(player, zone)))

        frame_i += 1

    battle._lgb_zone_augmented = True
    return battle


def _empty_card_count_dict(prefix, available=np.nan):
    d = {f"{prefix}_{kind}": available for kind in CARD_KIND_COLUMNS}
    d.update({
        f"{prefix}_pokemon_total": available,
        f"{prefix}_trainer_total": available,
        f"{prefix}_energy_total": available,
        f"{prefix}_ex_count": available,
        f"{prefix}_ace_spec_count": available,
        f"{prefix}_known_card_count": available,
    })
    return d


def _card_count_features(prefix, cards, available=True):
    if not available:
        d = _empty_card_count_dict(prefix, np.nan)
        d[f"{prefix}_cards_available"] = 0
        return d

    counts = Counter()
    ex_count = 0
    ace_count = 0
    for card in cards:
        kind, is_ex, is_ace = _classify_card(card)
        counts[kind] += 1
        ex_count += is_ex
        ace_count += is_ace

    d = {f"{prefix}_{kind}": counts.get(kind, 0) for kind in CARD_KIND_COLUMNS}
    d[f"{prefix}_pokemon_total"] = sum(counts.get(k, 0) for k in ["basic_pokemon", "stage1_pokemon", "stage2_pokemon", "other_pokemon"])
    d[f"{prefix}_trainer_total"] = sum(counts.get(k, 0) for k in ["item", "supporter", "stadium", "pokemon_tool"])
    d[f"{prefix}_energy_total"] = counts.get("basic_energy", 0) + counts.get("special_energy", 0)
    d[f"{prefix}_ex_count"] = ex_count
    d[f"{prefix}_ace_spec_count"] = ace_count
    d[f"{prefix}_known_card_count"] = len(cards)
    d[f"{prefix}_cards_available"] = 1
    return d


def _count_ex(cards):
    total = 0
    for card in cards:
        _, is_ex, _ = _classify_card(card)
        total += is_ex
    return total


def _public_zone_count_features(prefix, cards, available=True):
    """Count only public active/bench categories. This is OK for legal features."""
    return _card_count_features(prefix, cards, available=available)


def extract_features_from_battle(battle):
    """1試合分のBattleLogから、Oracle/Legal両方で使える特徴量表を作る。"""
    battle = augment_battle_with_zone_cards(battle)
    rows = []

    active_ex_run_turns = {"me": set(), "opp": set()}
    active_ex_total_turns = {"me": set(), "opp": set()}
    prev_active_ex = {"me": False, "opp": False}

    final_winner = getattr(battle, "winner", None)
    if final_winner is None and getattr(battle, "frames", None):
        last_frame = battle.frames[-1]
        final_winner = 1 if getattr(last_frame, "prize_me", 6) < getattr(last_frame, "prize_opp", 6) else 0

    for step, frame in enumerate(battle.frames):
        turn = getattr(frame, "turn", step)
        row_data = {
            "episode_id": getattr(battle, "episode_id", ""),
            "step_idx": step,  # plotting only; excluded from default model features
            "turn": turn,
            "my_prizes": getattr(frame, "prize_me", 6),
            "opp_prizes": getattr(frame, "prize_opp", 6),
            "prize_diff_opp_minus_my": getattr(frame, "prize_opp", 6) - getattr(frame, "prize_me", 6),
            "my_hand": getattr(frame, "hand_me", 0),
            "opp_hand": getattr(frame, "hand_opp", 0),
            "hand_diff_my_minus_opp": getattr(frame, "hand_me", 0) - getattr(frame, "hand_opp", 0),
            "my_deck": getattr(frame, "deck_me", 0),
            "opp_deck": getattr(frame, "deck_opp", 0),
            "deck_diff_my_minus_opp": getattr(frame, "deck_me", 0) - getattr(frame, "deck_opp", 0),
        }

        # Hidden-zone contents. Oracle uses all of these. Legal uses only my_hand by default.
        zone_specs = [
            ("my_hand", "hand_cards_me", "hand_cards_me_available"),
            ("opp_hand", "hand_cards_opp", "hand_cards_opp_available"),
            ("my_deck", "deck_cards_me", "deck_cards_me_available"),
            ("opp_deck", "deck_cards_opp", "deck_cards_opp_available"),
        ]
        for prefix, card_attr, avail_attr in zone_specs:
            cards = getattr(frame, card_attr, [])
            available = bool(getattr(frame, avail_attr, 0))
            row_data.update(_card_count_features(prefix, cards, available=available))

        active_me_cards = getattr(frame, "active_cards_me", []) or [(None, getattr(frame, "active_me", ""))]
        active_opp_cards = getattr(frame, "active_cards_opp", []) or [(None, getattr(frame, "active_opp", ""))]
        bench_me_cards = getattr(frame, "bench_cards_me", [])
        bench_opp_cards = getattr(frame, "bench_cards_opp", [])

        # Public zones. These can be used by legal model.
        row_data.update(_public_zone_count_features("my_active", active_me_cards, available=True))
        row_data.update(_public_zone_count_features("opp_active", active_opp_cards, available=True))
        row_data.update(_public_zone_count_features("my_bench", bench_me_cards, available=True))
        row_data.update(_public_zone_count_features("opp_bench", bench_opp_cards, available=True))

        my_active_ex = int(_count_ex(active_me_cards) > 0)
        opp_active_ex = int(_count_ex(active_opp_cards) > 0)
        my_board_ex_count = _count_ex(active_me_cards + bench_me_cards)
        opp_board_ex_count = _count_ex(active_opp_cards + bench_opp_cards)

        for side, active_ex in [("me", bool(my_active_ex)), ("opp", bool(opp_active_ex))]:
            if active_ex:
                if not prev_active_ex[side]:
                    active_ex_run_turns[side] = set()
                active_ex_run_turns[side].add(turn)
                active_ex_total_turns[side].add(turn)
            else:
                active_ex_run_turns[side] = set()
            prev_active_ex[side] = active_ex

        row_data.update({
            "my_active_is_ex": my_active_ex,
            "opp_active_is_ex": opp_active_ex,
            "my_board_ex_count": my_board_ex_count,
            "opp_board_ex_count": opp_board_ex_count,
            "board_ex_diff_my_minus_opp": my_board_ex_count - opp_board_ex_count,
            "my_active_ex_run_turns": len(active_ex_run_turns["me"]),
            "opp_active_ex_run_turns": len(active_ex_run_turns["opp"]),
            "my_active_ex_total_turns_so_far": len(active_ex_total_turns["me"]),
            "opp_active_ex_total_turns_so_far": len(active_ex_total_turns["opp"]),
        })

        rows.append(row_data)

    df_match = pd.DataFrame(rows)
    if not df_match.empty:
        df_match["is_win"] = int(final_winner) if final_winner is not None else 0
    return df_match


def create_dataset_from_battles(battles_list):
    all_match_dfs = []
    print(f"Extracting features from {len(battles_list)} battles...")

    for battle in battles_list:
        df_match = extract_features_from_battle(battle)
        if not df_match.empty:
            all_match_dfs.append(df_match)

    if len(all_match_dfs) == 0:
        print("エラー: 抽出できるデータがありませんでした。")
        return pd.DataFrame()

    df_all = pd.concat(all_match_dfs, ignore_index=True)
    print(f"Created dataset: {df_all.shape[0]} rows x {df_all.shape[1]} columns")
    return df_all


def _numeric_columns(df_train):
    ignore_cols = {"is_win", "episode_id", "step_idx"}
    return [
        c for c in df_train.columns
        if c not in ignore_cols and pd.api.types.is_numeric_dtype(df_train[c])
    ]


def _prefix_columns(df, prefixes):
    return [c for c in df.columns if any(c.startswith(p) for p in prefixes) and pd.api.types.is_numeric_dtype(df[c])]


def get_oracle_features(df_train):
    """神視点あり: hidden zones included."""
    return _numeric_columns(df_train)


def get_legal_features(df_train):
    """実戦寄り: hidden opponent contents excluded; exact own deck contents excluded by default."""
    public_exact_cols = [
        "turn",
        "my_prizes",
        "opp_prizes",
        "prize_diff_opp_minus_my",
        "my_hand",
        "opp_hand",
        "hand_diff_my_minus_opp",
        "my_deck",
        "opp_deck",
        "deck_diff_my_minus_opp",
        "my_active_is_ex",
        "opp_active_is_ex",
        "my_board_ex_count",
        "opp_board_ex_count",
        "board_ex_diff_my_minus_opp",
        "my_active_ex_run_turns",
        "opp_active_ex_run_turns",
        "my_active_ex_total_turns_so_far",
        "opp_active_ex_total_turns_so_far",
    ]
    cols = [c for c in public_exact_cols if c in df_train.columns]

    # 自分の手札は自分に見えているので合法。
    cols += _prefix_columns(df_train, ["my_hand_"])

    # 場は公開情報なので合法。
    cols += _prefix_columns(df_train, ["my_active_", "opp_active_", "my_bench_", "opp_bench_"])

    # 厳密には「正確な自分山札の中身」も怪しいのでデフォルトでは入れない。
    # Kaggleの観測として本当に使える場合だけ設定セルでTrueにする。
    if LEGAL_INCLUDE_MY_DECK_CONTENT:
        cols += _prefix_columns(df_train, ["my_deck_"])

    # 重複削除しつつ、存在する数値列だけにする。
    seen = set()
    out = []
    for c in cols:
        if c in seen:
            continue
        if c in df_train.columns and pd.api.types.is_numeric_dtype(df_train[c]):
            seen.add(c)
            out.append(c)
    return out


def describe_feature_set(name, features):
    print(f"{name}: {len(features)} features")
    hidden_like = [c for c in features if c.startswith("opp_hand_") or c.startswith("opp_deck_")]
    own_deck_like = [c for c in features if c.startswith("my_deck_") and c != "my_deck"]
    if hidden_like:
        print(f"  includes opponent hidden-zone content columns: {len(hidden_like)}")
    if own_deck_like:
        print(f"  includes exact own-deck content columns: {len(own_deck_like)}")
    print("  first columns:", features[:20])


def _feature_group(name):
    if name.startswith("opp_deck_"):
        return "opp_deck_hidden"
    if name.startswith("opp_hand_"):
        return "opp_hand_hidden"
    if name.startswith("my_deck_"):
        return "my_deck_exact"
    if name.startswith("my_hand_"):
        return "my_hand"
    if name.startswith("my_active_") or name.startswith("opp_active_"):
        return "active_public"
    if name.startswith("my_bench_") or name.startswith("opp_bench_"):
        return "bench_public"
    if "prize" in name:
        return "prize"
    if "deck" in name:
        return "deck_count"
    if "hand" in name:
        return "hand_count"
    if "ex" in name:
        return "ex_public"
    if name == "turn":
        return "turn"
    return "other"


def _make_train_valid_split(df_train):
    y = df_train["is_win"].astype(int)
    if y.nunique() < 2:
        print("[WARN] is_win が1種類しかありません。勝ちログと負けログの両方が必要です。")
        return None

    groups = df_train["episode_id"].astype(str) if "episode_id" in df_train.columns else None
    n_groups = groups.nunique() if groups is not None else 0

    # Same battle should not appear in both train and valid.
    if groups is not None and n_groups >= 3:
        for seed_offset in range(20):
            splitter = GroupShuffleSplit(n_splits=1, test_size=VALID_SIZE, random_state=SEED + seed_offset)
            train_idx, valid_idx = next(splitter.split(df_train, y, groups))
            if y.iloc[train_idx].nunique() == 2 and y.iloc[valid_idx].nunique() == 2:
                return train_idx, valid_idx, "GroupShuffleSplit by episode_id"
        print("[WARN] Group split could not keep both classes in train/valid. Falling back to random split.")

    stratify = y if y.value_counts().min() >= 2 else None
    idx = np.arange(len(df_train))
    train_idx, valid_idx = train_test_split(idx, test_size=VALID_SIZE, random_state=SEED, stratify=stratify)
    return train_idx, valid_idx, "row-wise random split fallback"


def train_lgb_model(df_train, features, model_name="model"):
    if len(features) == 0:
        print(f"[{model_name}] 学習に使える特徴量がありません。")
        return None

    split = _make_train_valid_split(df_train)
    if split is None:
        return None
    train_idx, valid_idx, split_name = split

    X = df_train[features]
    y = df_train["is_win"].astype(int)

    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_valid, y_valid = X.iloc[valid_idx], y.iloc[valid_idx]

    train_data = lgb.Dataset(X_train, label=y_train, free_raw_data=False)
    valid_data = lgb.Dataset(X_valid, label=y_valid, reference=train_data, free_raw_data=False)

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.05,
        "max_depth": 6,
        "num_leaves": 31,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "min_data_in_leaf": 10,
        "lambda_l2": 1.0,
        "verbose": -1,
        "seed": SEED,
    }

    print(f"\n--- Training {model_name} ---")
    print(f"features={len(features)} | split={split_name} | train rows={len(train_idx)} | valid rows={len(valid_idx)}")

    model = lgb.train(
        params,
        train_data,
        valid_sets=[valid_data],
        valid_names=["valid"],
        num_boost_round=800,
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=True)],
    )

    pred = model.predict(X_valid)
    metrics = {
        "model": model_name,
        "n_features": len(features),
        "split": split_name,
        "valid_rows": len(valid_idx),
        "valid_battles": df_train.iloc[valid_idx]["episode_id"].nunique() if "episode_id" in df_train.columns else np.nan,
        "logloss": log_loss(y_valid, pred, labels=[0, 1]),
        "accuracy@0.5": accuracy_score(y_valid, (pred >= 0.5).astype(int)),
    }
    try:
        metrics["auc"] = roc_auc_score(y_valid, pred)
    except ValueError:
        metrics["auc"] = np.nan

    print("metrics:", metrics)

    importance_df = pd.DataFrame({
        "feature": features,
        "gain": model.feature_importance(importance_type="gain"),
        "split": model.feature_importance(importance_type="split"),
    }).sort_values("gain", ascending=False)
    importance_df["group"] = importance_df["feature"].map(_feature_group)

    print(f"\nTop feature importance: {model_name}")
    display(importance_df.head(30))

    group_imp = (
        importance_df.groupby("group", as_index=False)["gain"]
        .sum()
        .sort_values("gain", ascending=False)
    )
    print(f"\nGroup importance: {model_name}")
    display(group_imp)

    max_features = min(30, len(features))
    ax = lgb.plot_importance(
        model,
        figsize=(10, max(5, 0.28 * max_features)),
        importance_type="gain",
        max_num_features=max_features,
    )
    ax.set_title(f"Feature Importance - {model_name}")
    plt.tight_layout()
    plt.show()

    return {
        "name": model_name,
        "model": model,
        "features": features,
        "importance": importance_df,
        "group_importance": group_imp,
        "metrics": metrics,
    }


def plot_model_win_rate_comparison(results, df_match, match_id="Target Match"):
    usable = [r for r in results if r is not None and r.get("model") is not None]
    if not usable:
        print("学習済みモデルがないため、ML勝率推移グラフをスキップします。")
        return

    xs = df_match["step_idx"] if "step_idx" in df_match.columns else df_match["turn"]

    fig, ax = plt.subplots(figsize=(12, 4), facecolor="white")
    for r in usable:
        model = r["model"]
        features = r["features"]
        X_match = df_match[features]
        win_rates = model.predict(X_match) * 100
        ax.plot(xs, win_rates, lw=2.2, marker="o", ms=3, label=r["name"])

    ax.axhline(y=50, color="gray", linestyle="--", alpha=0.6)
    ax.set_title(f"Oracle vs Legal LightGBM Win Rate Trajectory - {match_id}", fontsize=13, pad=10)
    ax.set_xlabel("Viz Step", fontsize=11)
    ax.set_ylabel("Win Probability (%)", fontsize=11)
    ax.set_ylim(-5, 105)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best")
    plt.tight_layout()
    plt.show()


def show_feature_columns(features, max_cols=120):
    print(f"Feature columns: {len(features)}")
    for c in features[:max_cols]:
        print("-", c)
    if len(features) > max_cols:
        print(f"... and {len(features) - max_cols} more")


# =====================================================================
# Main run
# =====================================================================
if "battles" in globals() and len(battles) > 0:
    print("--- Step 1: Data Preparation ---")
    df_all_battles = create_dataset_from_battles(battles)
    display(df_all_battles.head())

    if not df_all_battles.empty:
        print("\nTarget distribution by battle:")
        battle_targets = df_all_battles.groupby("episode_id")["is_win"].first()
        display(battle_targets.value_counts().rename_axis("is_win").reset_index(name="n_battles"))

        oracle_features = get_oracle_features(df_all_battles)
        legal_features = get_legal_features(df_all_battles)

        print("\n--- Feature set summary ---")
        describe_feature_set("ORACLE / privileged analysis", oracle_features)
        describe_feature_set("LEGAL / observable-only", legal_features)

        trained_results = []
        if TRAIN_ORACLE_MODEL:
            trained_results.append(train_lgb_model(df_all_battles, oracle_features, model_name="ORACLE_privileged"))
        if TRAIN_LEGAL_MODEL:
            trained_results.append(train_lgb_model(df_all_battles, legal_features, model_name="LEGAL_observable"))

        print("\n--- Metrics summary ---")
        metrics_rows = [r["metrics"] for r in trained_results if r is not None]
        if metrics_rows:
            display(pd.DataFrame(metrics_rows))

        print("\n--- Single-match ML win-rate trajectory ---")
        df_single_match = extract_features_from_battle(battles[0])
        match_title = getattr(battles[0], "episode_id", "Sample Match")
        plot_model_win_rate_comparison(trained_results, df_single_match, match_id=f"Match ID: {match_title}")
else:
    print("エラー: 'battles' という変数が存在しません。上のログ読み込みセルを先に実行してください。")

# %% [notebook cell 9]
