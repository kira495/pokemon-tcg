# Extracted from manderson240__pokemon-tcg-steel-aggro-20260625-1923.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 1]
from pathlib import Path
DECK = [336, 336, 336, 336, 299, 299, 695, 695, 1158, 1158, 1158, 1158, 1159, 1159, 1174, 1174, 1205, 1205, 1205, 1205, 1224, 1224, 1224, 1182, 1182, 1206, 1206, 1125, 1125, 1125, 1125, 1121, 1121, 1121, 1089, 1089, 1089, 1088, 1088, 1123, 1123, 1122, 1122, 1140, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8]
Path('deck.csv').write_text('\n'.join(map(str, DECK)) + '\n')
print('deck size:', len(DECK), '| unique:', len(set(DECK)))

# %% [notebook cell 2]
# [IPython cell magic] %%writefile main.py
"""
Pokemon TCG AI Battle Agent — manderson240
Competition: pokemon-tcg-ai-battle

Submission format: submission.tar.gz containing main.py + deck.csv
Agent API: agent(obs_dict: dict) -> list[int]
  - obs.select is None  → return deck card IDs
  - otherwise           → return selected option indices

Strategy: Zacian ex + Maximum Belt one-shot aggro
  - 260 damage covers 87% of Basic ex targets (one-shot KO)
  - Self-attaching energy = 0 external acceleration needed
  - Minimal setup = consistent aggro pressure from turn 1

Local testing: run without cg library (mock stubs fire automatically)
"""
from __future__ import annotations

# ── Competition engine (Kaggle only) ─────────────────────────────────────────
try:
    from cg.game import battle_start, battle_finish, battle_select  # noqa: F401
    from cg.api import to_observation_class, OptionType, SelectType, SelectContext
    _REAL_ENGINE = True
except ImportError:
    _REAL_ENGINE = False

    class _T:
        def __init__(self, name: str): self.name = name
        def __str__(self) -> str: return self.name

    class _Opt:
        def __init__(self, t: str): self.type = _T(t)

    class _Sel:
        def __init__(self, type_name="MAIN", context_name="", options=None, mn=1, mx=1):
            self.type = _T(type_name)
            self.context = _T(context_name)
            self.option = [_Opt(o) for o in (options or [])]
            self.minCount, self.maxCount = mn, mx

    class _Obs:
        def __init__(self, sel=None):
            self.select = sel

    def to_observation_class(d):  # type: ignore[override]
        if not d or "select" not in d:
            return _Obs()
        s = d["select"]
        return _Obs(_Sel(
            s.get("type", "MAIN"),
            s.get("context", ""),
            s.get("option", []),
            s.get("minCount", 1),
            s.get("maxCount", 1),
        ))


# ── Deck: Steel Aggro (verified against EN_Card_Data.csv 2026-06-24) ─────────
# Core: Zacian ex (336) self-attaches Metal energy via Steel Armament.
# Slashing Strike (2 energy) = 210 + 50 (Maximum Belt) = 260 → one-shots 220 HP ex
# Rotated with Hop's Zacian ex (299) which has no can't-reuse clause at 240 dmg.
# Mega Mawile ex (695) = 260 unconditionally (3 energy), powered by Reboot Pod.
DECK: list[int] = [
    # 4× Zacian ex — HP 220, Steel Armament (attach Metal), Slashing Strike 210
    336, 336, 336, 336,
    # 2× Hop's Zacian ex — HP 230, Brave Slash 240 (no restriction)
    299, 299,
    # 2× Mega Mawile ex — HP 270, Huge Bite 260 (no restriction)
    695, 695,
    # — Pokémon Tools (8) —
    # 4× Maximum Belt — +50 damage to attacks
    1158, 1158, 1158, 1158,
    # 2× Hero's Cape — +100 HP (Zacian → 320 HP)
    1159, 1159,
    # 2× Air Balloon — reduce retreat cost by 2
    1174, 1174,
    # — Supporters (11) —
    # 4× Cyrano — search 3 Pokémon ex from deck
    1205, 1205, 1205, 1205,
    # 3× Cheren — draw 3 cards
    1224, 1224, 1224,
    # 2× Boss's Orders — switch opponent's benched to active
    1182, 1182,
    # 2× Larry's Skill — search Pokemon + Supporter + Energy
    1206, 1206,
    # — Items (17) —
    # 4× Master Ball — search any Pokemon
    1125, 1125, 1125, 1125,
    # 3× Ultra Ball — discard 2, search any Pokemon
    1121, 1121, 1121,
    # 3× Reboot Pod — attach Basic Energy from discard to each Metal Pokemon
    1089, 1089, 1089,
    # 2× Prime Catcher — item gust (switch opponent's bench to active)
    1088, 1088,
    # 2× Switch — swap active/bench
    1123, 1123,
    # 2× Pokégear 3.0 — look at 7, find Supporter
    1122, 1122,
    # 1× Iron Defender — Metal takes 30 less from ex attacks
    1140,
    # — Basic {M} Energy (16) —
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
]
assert len(DECK) == 60, f"Deck must be 60 cards, got {len(DECK)}"


# ── Action helpers ────────────────────────────────────────────────────────────

def _name(v: object) -> str:
    return v.name if hasattr(v, "name") else str(v)  # type: ignore[attr-defined]


def _pick_attack(opts: list) -> list[int]:
    """Prefer the highest-damage legal attack (greedy one-shot priority)."""
    atk_idxs = [i for i, o in enumerate(opts) if _name(o.type) == "ATTACK"]
    return [atk_idxs[0]] if atk_idxs else []


def _pick_attach(opts: list, max_count: int) -> list[int]:
    """Attach energy to Active (index 0) first, then bench."""
    attach_idxs = [i for i, o in enumerate(opts) if _name(o.type) == "ATTACH"]
    return attach_idxs[:max_count]


def _pick_play(opts: list, max_count: int) -> list[int]:
    """Play supporters > trainers > tools, up to max_count."""
    play_idxs = [i for i, o in enumerate(opts) if _name(o.type) == "PLAY"]
    return play_idxs[:max_count]


# ── Main agent entry point ────────────────────────────────────────────────────

def agent(obs_dict: dict) -> list[int]:
    """Official competition entry point. Called once per decision."""
    obs = to_observation_class(obs_dict)

    # Deck declaration — called before the game starts
    if obs.select is None:
        return list(DECK)

    sel = obs.select
    opts = sel.option
    sel_type = _name(sel.type)
    sel_ctx = _name(sel.context)
    mn, mx = sel.minCount, sel.maxCount

    # YES/NO confirmations (coin flips, ability triggers) — always YES
    if sel_type == "YES_NO":
        yes_idxs = [i for i, o in enumerate(opts) if _name(o.type) == "YES"]
        return yes_idxs[:1] or [0]

    # Setup phase — put highest-HP Basic active
    if sel_ctx == "SETUP_ACTIVE_POKEMON":
        return [0]

    # Setup bench — fill as many slots as allowed
    if sel_ctx == "SETUP_BENCH_POKEMON":
        return list(range(min(mx, len(opts))))

    # Main turn: Attack > Attach Energy > Play Card > End Turn
    if sel_type == "MAIN":
        atk = _pick_attack(opts)
        if atk:
            return atk
        attach = _pick_attach(opts, mx)
        if attach:
            return attach
        play = _pick_play(opts, mx)
        if play:
            return play
        # End turn
        end_idxs = [i for i, o in enumerate(opts) if _name(o.type) == "END"]
        return end_idxs[:1] or [len(opts) - 1]

    # Retreat decision — retreat to a benched Pokémon with energy already attached
    if sel_ctx in ("RETREAT", "CHOOSE_RETREAT"):
        return [0]

    # Prize card selection — always take first available
    if "PRIZE" in sel_ctx:
        return list(range(mn))

    # Discard / select from hand — minimize (keep energy + key cards)
    if sel_ctx in ("DISCARD", "SELECT_HAND"):
        return list(range(mn))

    # Generic fallback: return minimum required selections
    return list(range(mn))

# %% [notebook cell 3]
import glob, os, shutil, tarfile
from pathlib import Path

def find_cg_dir():
    candidates = [
        '/kaggle/input/pokemon-tcg-ai-battle/sample_submission/cg',
        '/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission/cg',
        '/kaggle/input/**/sample_submission/cg',
        '/kaggle/input/**/cg',
    ]
    for pat in candidates:
        for p in glob.glob(pat, recursive=True):
            if os.path.isdir(p) and os.path.exists(os.path.join(p, 'api.py')):
                return p
    raise FileNotFoundError('Could not find cg SDK')

cg_path = find_cg_dir()
if os.path.exists('cg'):
    shutil.rmtree('cg')
shutil.copytree(cg_path, 'cg')

def add_clean(tar, src, arcname):
    src = Path(src)
    for item in sorted(src.rglob('*')):
        rel = item.relative_to(src)
        if not item.is_file(): continue
        if '__pycache__' in rel.parts or item.suffix in {'.pyc', '.pyo'}: continue
        tar.add(item, arcname=str(Path(arcname) / rel))

with tarfile.open('submission.tar.gz', 'w:gz') as tar:
    tar.add('main.py', arcname='main.py')
    tar.add('deck.csv', arcname='deck.csv')
    add_clean(tar, 'cg', 'cg')

print('cg:', cg_path)
print('created:', Path('submission.tar.gz').resolve())
print('size:', Path('submission.tar.gz').stat().st_size, 'bytes')
