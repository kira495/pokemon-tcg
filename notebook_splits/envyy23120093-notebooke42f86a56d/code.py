# Extracted from envyy23120093__notebooke42f86a56d.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
# 1. Config, imports và reproducibility
from __future__ import annotations

import ast
import copy
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import random
import re
import shutil
import sys
import tarfile
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

CFG = {
    "PIPELINE_VERSION": "champion_bc_ppo_v3_2_ready",
    "PROFILE": "A",
    "SEED": 20260713,
    # Data and expert identity
    "MAX_DAYS": 7,
    "TOP_AGENTS": 10,
    "TOP_AGENT_CANDIDATES": 15,
    "MIN_RATING_EPISODES": 30,
    "RATING_RECENT_RECORDS": 8,
    "RATING_SCAN_EPISODES": 1_800,
    "RATING_LOOKBACK_DAYS": 3,
    "TRACK_MIN_EPISODES": 30,
    "TRACK_MIN_SCORE_GAP": 35.0,
    "TRAIN_SCAN_EPISODES_PER_DAY": 2_500,
    "TARGET_MIN_EPISODES_PER_AGENT": 120,
    "MIN_EPISODES_PER_AGENT": 80,
    "MIN_EPISODES_PER_SPLIT_TRACK": 40,
    "MAX_EPISODES_PER_AGENT": 600,
    "BACKFILL_MAX_EPISODES": 160,
    "MIN_DECISIONS_PER_AGENT": 3_000,
    "TARGET_DECISIONS_PER_AGENT": 8_000,
    "MAX_DECISIONS_PER_AGENT": 45_000,
    "BACKFILL_MAX_DECISIONS": 6_000,
    "MIN_DECISIONS": 120_000,
    "MAX_DECISIONS": 450_000,
    "RECENCY_HALF_LIFE_DAYS": 3.0,
    "MAX_PARSE_FAILURE_RATE": 0.02,
    "SPLIT_HASH_TRIALS": 256,
    "SPLIT_MIN_TRAIN_PER_EXPERT": 1_000,
    "SPLIT_MIN_VALID_PER_EXPERT": 100,
    "SPLIT_MIN_TEST_PER_EXPERT": 100,
    # BC and target-deck transfer
    "HASH_BUCKETS": 2048,
    "CAT_EMBED_DIM": 6,
    "EXPERT_EMBED_DIM": 16,
    "HIDDEN_DIM": 384,
    "SECOND_HIDDEN_DIM": 192,
    "VALUE_HIDDEN_DIM": 192,
    "BC_EPOCHS": 10,
    "TARGET_BC_EPOCHS": 6,
    "BC_EARLY_STOPPING": 2,
    "BATCH_SIZE": 256,
    "LEARNING_RATE": 3e-4,
    "TARGET_LEARNING_RATE": 7.5e-5,
    "WEIGHT_DECAY": 1e-4,
    "GBDT_ESTIMATORS": 400,
    "GBDT_MAX_ROWS": 200_000,
    "TARGET_COMPAT_MIN": 0.80,
    "TARGET_EXACT_SIMILARITY": 0.98,
    "MIN_TARGET_BC_DECISIONS": 30_000,
    "DESIRED_TARGET_BC_DECISIONS": 50_000,
    "TARGET_BOOTSTRAP_GAMES": 3_000,
    "TARGET_BOOTSTRAP_MAX_DECISIONS": 75_000,
    "BC_MIN_TARGET_TOP1": 0.65,
    "BC_MIN_CLONE_TOP1": 0.50,
    "BC_MIN_CLONE_LIFT": -0.01,
    "BC_MIN_LEAGUE_CLONES": 5,
    "BC_MAX_LEAGUE_CLONES": 6,
    "BC_MIN_CONTEXT_SUPPORT": 150,
    "BC_MIN_OVERRIDE_PRECISION": 0.68,
    "BC_MIN_OVERRIDE_LIFT": 0.005,
    "CALIBRATION_FIT_ROWS": 20_000,
    "CALIBRATION_TEST_ROWS": 20_000,
    "STRICT_BC_GATE": False,
    # PPO, PFSP and failure replay
    "PPO_TARGET_VALID_GAMES": 120_000,
    "PPO_UPDATE_GAMES": 64,
    "PPO_MINIBATCH": 512,
    "PPO_EPOCHS": 4,
    "PPO_CLIP": 0.12,
    "GAMMA": 0.997,
    "GAE_LAMBDA": 0.95,
    "VALUE_COEF": 0.50,
    "ENTROPY_COEF": 0.003,
    "TARGET_KL": 0.02,
    "MAX_KL": 0.05,
    "KL_COEF": 0.08,
    "PPO_ANCHOR_COEF_START": 0.25,
    "PPO_ANCHOR_COEF_END": 0.05,
    "MAX_GRAD_NORM": 0.5,
    "FAILURE_REPLAY_PROB": 0.35,
    "MAX_FAILURE_SCENARIOS": 500,
    "MAX_GAME_STEPS": 10_000,
    "PPO_ERROR_GRACE_ATTEMPTS": 100,
    "PPO_MAX_ERROR_RATE": 0.03,
    "CHECKPOINT_EVERY_GAMES": 2_000,
    "CHECKPOINT_EVERY_MINUTES": 30,
    "QUICK_EVAL_EVERY_GAMES": 10_000,
    "MAX_TOTAL_SNAPSHOTS": 8,
    # Kaggle session and exact resume
    "SESSION_SOFT_LIMIT_HOURS": 11.5,
    "FINAL_EVAL_RESERVE_MINUTES": 45,
    "RESUME": True,
    "REQUIRE_RESUME_CHECKPOINT": True,
    # Runtime and evaluation. Q is auxiliary-only until counterfactual targets exist.
    "BASELINE_BONUS": 0.35,
    "Q_COEF": 0.0,
    "QUICK_EVAL_GAMES_PER_OPPONENT": 12,
    "FINAL_EVAL_GAMES_PER_OPPONENT": 50,
    "DECK_AUDIT_GAMES_PER_OPPONENT": 12,
    "EVAL_BOOTSTRAP_SAMPLES": 2_000,
    "MAX_VIS_REPLAYS": 8,
    "MIN_PROMOTION_DELTA": 0.02,
    "MIN_PROMOTION_LCB": 0.00,
    "MIN_FAILURE_DELTA": 0.03,
    "MAX_MATCHUP_REGRESSION": 0.05,
    "RUNTIME_P95_LIMIT_SEC": 0.25,
    "MAX_SUBMISSION_BYTES": 100_000_000,
    "TRAIN_SEED_OFFSET": 2_000_000,
    "EVAL_SEED_OFFSET": 8_000_000,
    "REQUIRE_EXACT_V2": True,
}

IS_KAGGLE = Path("/kaggle/input").exists()
ROOT = Path("/kaggle/working") if IS_KAGGLE else Path.cwd()
INPUT_ROOT = Path("/kaggle/input") if IS_KAGGLE else Path.cwd()
OUT = ROOT / "ptcgabc_champion_outputs"
BUILD = OUT / "agent_build"
REPORTS = OUT / "reports"
MODELS = OUT / "models"
SESSION_STARTED = time.time()

if OUT.exists():
    resolved = OUT.resolve()
    assert resolved == (ROOT / "ptcgabc_champion_outputs").resolve()
    shutil.rmtree(OUT)
for directory in (BUILD, REPORTS, MODELS, OUT / "metrics", OUT / "replays"):
    directory.mkdir(parents=True, exist_ok=True)

random.seed(CFG["SEED"])
np.random.seed(CFG["SEED"])
torch.manual_seed(CFG["SEED"])
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(CFG["SEED"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EVENTS = []

def log_event(event, **payload):
    row = {"ts": datetime.now(timezone.utc).isoformat(), "event": event, **payload}
    EVENTS.append(row)
    compact = {k: v for k, v in row.items() if k not in {"config", "traceback"}}
    print(json.dumps(compact, ensure_ascii=False, default=str))

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def canonical_id(value):
    if value is None:
        return ""
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") and text[:-2].isdigit() else text

def cpu_state_dict(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

if IS_KAGGLE and CFG["RESUME"] and CFG["REQUIRE_RESUME_CHECKPOINT"]:
    resume_preflight = sorted(set(INPUT_ROOT.rglob("latest_checkpoint.pt")) | set(INPUT_ROOT.rglob("checkpoint_latest.pt")))
    if not resume_preflight:
        attached_roots = sorted(str(path) for path in INPUT_ROOT.iterdir()) if INPUT_ROOT.exists() else []
        raise FileNotFoundError(
            "Resume preflight failed: no latest_checkpoint.pt/checkpoint_latest.pt under /kaggle/input. "
            f"Attach the successful 33,007-game output version. Input roots: {attached_roots}"
        )
    print(json.dumps({"event": "resume_preflight", "candidates": [str(path) for path in resume_preflight]}, ensure_ascii=False))

log_event(
    "start", pipeline=CFG["PIPELINE_VERSION"], is_kaggle=IS_KAGGLE,
    device=str(DEVICE), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    config=CFG,
)

# %% [notebook cell 4]
# 2. Input discovery, baseline extraction và exact-v2 package discovery
def all_files(root, pattern):
    try:
        return list(root.rglob(pattern))
    except Exception:
        return []

search_roots = [INPUT_ROOT]
if not IS_KAGGLE:
    search_roots.append(Path.cwd())

# Official cg
cg_candidates = []
for root in search_roots:
    for api_file in all_files(root, "api.py"):
        parent = api_file.parent
        if parent.name == "cg" and (parent / "game.py").exists() and (parent / "sim.py").exists():
            cg_candidates.append(parent)
if not cg_candidates:
    raise FileNotFoundError("Không tìm thấy official sample_submission/cg. Add competition input.")
cg_source = sorted(cg_candidates, key=lambda p: ("sample_submission" not in str(p), len(str(p))))[0]
shutil.copytree(cg_source, BUILD / "cg", dirs_exist_ok=True)
for path in list((BUILD / "cg").rglob("__pycache__")):
    shutil.rmtree(path, ignore_errors=True)
for path in list((BUILD / "cg").rglob("*.pyc")):
    path.unlink(missing_ok=True)

# baseline.ipynb with AGENT_PAYLOADS
baseline_candidates = []
smoke_source_candidates = []
for root in search_roots:
    for path in all_files(root, "*.ipynb"):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
            if "AGENT_PAYLOADS" in text and "Archaludon" in text:
                baseline_candidates.append(path)
            if "Full Pipeline Smoke Run v2" in text and "smoke_full_pipeline" in text:
                smoke_source_candidates.append(path)
        except Exception:
            pass
if not baseline_candidates:
    raise FileNotFoundError("Không tìm thấy baseline.ipynb chứa AGENT_PAYLOADS.")
baseline_nb_path = sorted(baseline_candidates, key=lambda p: (p.name != "baseline.ipynb", len(str(p))))[0]
smoke_source_path = sorted(smoke_source_candidates, key=lambda p: len(str(p)))[0] if smoke_source_candidates else None

def extract_json_assignment(notebook_path, variable_name):
    nb = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if variable_name not in source:
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if not any(isinstance(t, ast.Name) and t.id == variable_name for t in targets):
                continue
            value = node.value
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == "loads":
                return json.loads(ast.literal_eval(value.args[0]))
            return ast.literal_eval(value)
    raise KeyError(f"Không extract được {variable_name} từ {notebook_path}")

PAYLOADS = extract_json_assignment(baseline_nb_path, "AGENT_PAYLOADS")
if not {"A", "B"}.issubset(PAYLOADS):
    raise ValueError(f"Baseline cần profile A/B, nhận được {sorted(PAYLOADS)}")

def parse_deck(text):
    deck = [int(line.strip()) for line in text.splitlines() if line.strip()]
    if len(deck) != 60:
        raise ValueError(f"Deck phải đúng 60 cards, nhận {len(deck)}")
    return deck

DECK_A = parse_deck(PAYLOADS["A"]["deck_csv"])
DECK_B = parse_deck(PAYLOADS["B"]["deck_csv"])
SELECTED_PAYLOAD = PAYLOADS[CFG["PROFILE"]]
SELECTED_DECK = DECK_A if CFG["PROFILE"] == "A" else DECK_B
DECK_HASH = sha256_text("\n".join(map(str, sorted(SELECTED_DECK))))
BASELINE_MAIN_HASH = sha256_text(SELECTED_PAYLOAD["main_py"])

for key in ("A", "B"):
    directory = OUT / "baselines" / f"profile_{key.lower()}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "main.py").write_text(PAYLOADS[key]["main_py"], encoding="utf-8")
    (directory / "deck.csv").write_text(PAYLOADS[key]["deck_csv"], encoding="utf-8")
(BUILD / "base_main.py").write_text(SELECTED_PAYLOAD["main_py"], encoding="utf-8")
(BUILD / "deck.csv").write_text(SELECTED_PAYLOAD["deck_csv"], encoding="utf-8")

# Daily datasets and metadata
card_csvs = []
index_manifests = []
daily_roots = set()
for root in search_roots:
    card_csvs += all_files(root, "*_Card_Data.csv")
    for manifest in all_files(root, "manifest.csv"):
        normalized = str(manifest).lower().replace("_", "-")
        if "episodes-index" in normalized:
            index_manifests.append(manifest)
        elif "pokemon-tcg-ai-battle-episodes-20" in normalized:
            daily_roots.add(manifest.parent)
if not daily_roots:
    raise FileNotFoundError("Chưa Add daily episode datasets; episodes-index một mình không chứa replay.")

# Required exact v2 package: output of the successful smoke notebook.
EXACT_V2_DIR = OUT / "exact_v2"
EXACT_V2_TAR = None
for root in search_roots:
    for tar_path in all_files(root, "*.tar.gz"):
        if "sample_submission" in str(tar_path).lower():
            continue
        try:
            with tarfile.open(tar_path, "r:gz") as tar:
                names = set(tar.getnames())
                model_name = next((n for n in names if n.endswith("policy_deploy_best.json")), None)
                if not model_name or not {"main.py", "deck.csv"}.issubset(names):
                    continue
                model_meta = json.loads(tar.extractfile(model_name).read().decode("utf-8"))
                mode = str(model_meta.get("mode", "")).lower()
                if "smoke" not in mode:
                    continue
                EXACT_V2_TAR = tar_path
                if EXACT_V2_DIR.exists():
                    shutil.rmtree(EXACT_V2_DIR)
                EXACT_V2_DIR.mkdir(parents=True)
                tar.extractall(EXACT_V2_DIR, filter="data")
                break
        except Exception:
            continue
    if EXACT_V2_TAR:
        break
EXACT_V2_AVAILABLE = bool(EXACT_V2_TAR)
EXACT_V2_DECK = None
if EXACT_V2_AVAILABLE:
    exact_deck_path = EXACT_V2_DIR / "deck.csv"
    EXACT_V2_DECK = [int(x) for x in exact_deck_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(EXACT_V2_DECK) != 60:
        raise RuntimeError(f"Exact v2 deck has {len(EXACT_V2_DECK)} cards, expected 60")
    exact_deck_hash = sha256_text("\n".join(map(str, sorted(EXACT_V2_DECK))))
    if exact_deck_hash != DECK_HASH:
        raise RuntimeError("Exact v2 package uses a different deck from selected profile A")
if CFG["REQUIRE_EXACT_V2"] and not EXACT_V2_AVAILABLE:
    raise FileNotFoundError(
        "Missing exact smoke-v2 submission.tar.gz. Add the successful v2 notebook output; "
        "it is required as PPO anchor and promotion control."
    )

input_report = {
    "baseline_notebook": str(baseline_nb_path),
    "baseline_main_hash": BASELINE_MAIN_HASH,
    "smoke_v2_source": str(smoke_source_path) if smoke_source_path else None,
    "smoke_v2_source_hash": sha256_file(smoke_source_path) if smoke_source_path else None,
    "exact_v2_package": str(EXACT_V2_TAR) if EXACT_V2_TAR else None,
    "exact_v2_available": EXACT_V2_AVAILABLE,
    "cg_source": str(cg_source),
    "card_csvs": [str(p) for p in card_csvs],
    "index_manifests": [str(p) for p in index_manifests],
    "daily_roots": [str(p) for p in sorted(daily_roots)],
    "selected_deck_hash": DECK_HASH,
    "selected_deck_cards": len(SELECTED_DECK),
}
(OUT / "input_report.json").write_text(json.dumps(input_report, indent=2, ensure_ascii=False), encoding="utf-8")
log_event("inputs_ready", exact_v2=EXACT_V2_AVAILABLE, daily_datasets=len(daily_roots), deck_hash=DECK_HASH[:12])

# %% [notebook cell 6]
# 3. Feature core dùng chung giữa training, self-play và submission runtime
FEATURE_VERSION = "ptcgabc_champion_option_v4_history"
STATE_NUM_DIM = 120
NUM_DIM = 152
STATE_CAT_DIM = 24
CAT_DIM = 32
HASH_BUCKETS = CFG["HASH_BUCKETS"]

FEATURE_CORE_SOURCE = r"""
import math as _ml_math
import zlib as _ml_zlib

_ML_FEATURE_VERSION = "ptcgabc_champion_option_v4_history"
_ML_STATE_NUM_DIM = 120
_ML_NUM_DIM = 152
_ML_STATE_CAT_DIM = 24
_ML_CAT_DIM = 32
_ML_HASH_BUCKETS = 2048
_ML_BASELINE_FLAG_INDEX = 121

_ML_STATE_NUM_NAMES = [
    "step", "turn", "your_index", "first_player_index", "first_player_is_you",
    "supporter_played", "energy_attached", "retreated", "stadium_played", "turn_action_count",
    "min_count", "max_count", "legal_count", "select_context_num", "select_type_num",
    "own_hand_count", "own_hand_visible", "own_deck_count", "own_discard_count", "own_prize_count",
    "own_bench_count", "opp_hand_count", "opp_hand_visible", "opp_deck_count", "opp_discard_count",
    "opp_prize_count", "opp_bench_count", "prize_diff", "hand_diff", "bench_diff",
    "own_active_hp_ratio", "own_active_damage_ratio", "own_active_energy", "own_active_tool",
    "own_active_appear", "own_status_count", "opp_active_hp_ratio", "opp_active_damage_ratio",
    "opp_active_energy", "opp_active_tool", "opp_active_appear", "opp_status_count",
    "own_board_hp", "opp_board_hp", "own_board_energy", "opp_board_energy",
    "own_board_damage", "opp_board_damage", "own_ready_attackers", "opp_ready_attackers",
    "own_backup_ready", "opp_backup_ready", "stadium_present", "log_count",
    "own_recent_events", "opp_recent_events",
    "history_own_share", "history_opp_share", "history_own_card_events", "history_opp_card_events",
    "history_own_attacks", "history_opp_attacks", "history_own_damage", "history_opp_damage",
    "history_own_energy", "history_opp_energy", "history_own_zone_moves", "history_opp_zone_moves",
    "history_own_plays", "history_opp_plays", "history_own_switch_evolve", "history_opp_switch_evolve",
    "history_own_unique_cards", "history_opp_unique_cards", "history_recent_own_share", "history_recent_opp_share",
    "history_last_event_own", "history_last_attack_own", "history_own_damage_magnitude", "history_opp_damage_magnitude",
]
for _side in ("own", "opp"):
    for _slot in range(5):
        _ML_STATE_NUM_NAMES += [
            "%s_bench_%d_hp_ratio" % (_side, _slot),
            "%s_bench_%d_damage_ratio" % (_side, _slot),
            "%s_bench_%d_energy" % (_side, _slot),
            "%s_bench_%d_tool" % (_side, _slot),
        ]

_ML_OPTION_NUM_NAMES = [
    "baseline_score", "baseline_selected", "option_type_num", "area", "in_play_area",
    "player_index", "targets_opponent", "index", "in_play_index", "number",
    "target_hp_ratio", "target_damage_ratio", "target_energy", "target_tool", "target_remaining_hp",
    "target_is_own_active", "target_is_opp_active", "has_card", "has_attack", "has_target",
    "backup_ready_delta", "prize_race_margin", "legal_inverse", "choose_fraction",
    "source_hp_ratio", "source_energy", "source_tool", "card_in_hand",
    "attack_continuity_proxy", "target_engine_proxy", "hand_disruption_proxy", "constant",
]
_ML_NUM_NAMES = _ML_STATE_NUM_NAMES + _ML_OPTION_NUM_NAMES
_ML_STATE_CAT_NAMES = [
    "own_active", "own_bench_0", "own_bench_1", "own_bench_2", "own_bench_3", "own_bench_4",
    "opp_active", "opp_bench_0", "opp_bench_1", "opp_bench_2", "opp_bench_3", "opp_bench_4",
    "stadium", "select_context", "select_type", "own_hand_fp", "own_discard_fp", "opp_discard_fp",
    "logs_fp", "board_fp", "own_revealed_fp", "opp_revealed_fp", "own_recent_types", "opp_recent_types",
]
_ML_OPTION_CAT_NAMES = [
    "option_type", "option_card", "attack", "target", "source", "area", "effect", "context_card",
]
_ML_CAT_NAMES = _ML_STATE_CAT_NAMES + _ML_OPTION_CAT_NAMES

def _ml_get(obj, name, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)

def _ml_num(value, scale=1.0):
    if value is None:
        return 0.0
    if hasattr(value, "value"):
        value = value.value
    if isinstance(value, bool):
        return float(value)
    try:
        return float(value) / float(scale)
    except Exception:
        code = _ml_zlib.crc32(str(value).encode("utf-8")) & 0xffffffff
        return (code % 100000) / 100000.0

def _ml_seq(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    try:
        return list(value)
    except Exception:
        return []

def _ml_len(value):
    if isinstance(value, (int, float)):
        return float(value)
    return float(len(_ml_seq(value)))

def _ml_first(value):
    for item in _ml_seq(value):
        if item is not None:
            return item
    return value if value is not None and not isinstance(value, (list, tuple)) else None

def _ml_card_id_value(card):
    if card is None:
        return 0
    value = _ml_get(card, "id", _ml_get(card, "cardId", 0))
    if hasattr(value, "value"):
        value = value.value
    return value or 0

def _ml_hash(field, value):
    raw = (str(field) + ":" + str(value)).encode("utf-8")
    return int((_ml_zlib.crc32(raw) & 0xffffffff) % _ML_HASH_BUCKETS)

def _ml_fingerprint(cards):
    values = sorted(str(_ml_card_id_value(card)) for card in _ml_seq(cards) if card is not None)
    return "|".join(values) if values else "empty"

def _ml_log_fingerprint(logs):
    rows = []
    for row in _ml_seq(logs)[-6:]:
        rows.append(":".join(str(_ml_get(row, key, 0)) for key in ("type", "playerIndex", "cardId", "attackId", "number")))
    return "|".join(rows) if rows else "empty"


def _ml_event_history(logs, your_index):
    rows = _ml_seq(logs)[-64:]
    recent = rows[-12:]
    stats = [0.0] * 24
    own_cards, opp_cards = set(), set()
    last_attack_owner = -1
    for row in rows:
        owner = int(_ml_num(_ml_get(row, "playerIndex", -1)))
        own = owner == your_index
        side = 0 if own else 1
        stats[side] += 1.0
        card_id = _ml_get(row, "cardId", 0)
        attack_id = _ml_get(row, "attackId", 0)
        type_value = _ml_get(row, "type", "")
        type_text = str(type_value).lower()
        try:
            type_num = int(float(type_value))
        except Exception:
            type_num = -1
        if card_id not in (None, 0, "0"):
            stats[2 + side] += 1.0
            (own_cards if own else opp_cards).add(str(card_id))
        if attack_id not in (None, 0, "0") or type_num == 15 or "attack" in type_text:
            stats[4 + side] += 1.0
            last_attack_owner = owner
        value = abs(_ml_num(_ml_get(row, "value", 0)))
        if type_num == 16 or "damage" in type_text or value > 0:
            stats[6 + side] += 1.0
            stats[22 + side] += min(1000.0, value)
        if type_num == 11 or "energy" in type_text:
            stats[8 + side] += 1.0
        if _ml_get(row, "fromArea", None) is not None or _ml_get(row, "toArea", None) is not None:
            stats[10 + side] += 1.0
        if type_num in (10, 4) or "play" in type_text:
            stats[12 + side] += 1.0
        if type_num in (12, 13, 14) or any(token in type_text for token in ("switch", "evolve", "retreat")):
            stats[14 + side] += 1.0
    stats[16] = float(len(own_cards)); stats[17] = float(len(opp_cards))
    for row in recent:
        owner = int(_ml_num(_ml_get(row, "playerIndex", -1)))
        stats[18 if owner == your_index else 19] += 1.0
    if rows:
        stats[20] = 1.0 if int(_ml_num(_ml_get(rows[-1], "playerIndex", -1))) == your_index else 0.0
    stats[21] = 1.0 if last_attack_owner == your_index else 0.0
    scales = [64, 64, 32, 32, 8, 8, 16, 16, 16, 16, 32, 32, 24, 24, 12, 12, 24, 24, 12, 12, 1, 1, 1000, 1000]
    return [min(1.0, value / scale) for value, scale in zip(stats, scales)]

def _ml_hp_values(card):
    if card is None:
        return 0.0, 0.0, 0.0
    hp = _ml_num(_ml_get(card, "hp", 0))
    max_hp = max(1.0, _ml_num(_ml_get(card, "maxHp", _ml_get(card, "hp", 0))))
    try:
        damage = float(damage_on(card))
    except Exception:
        damage = max(0.0, max_hp - hp)
    return hp / max_hp, damage / max_hp, max(0.0, hp)

def _ml_energy(card):
    if card is None:
        return 0.0
    try:
        return float(energy_count(card))
    except Exception:
        return _ml_len(_ml_get(card, "energies", []))

def _ml_tool(card):
    return 1.0 if card is not None and _ml_len(_ml_get(card, "tools", [])) > 0 else 0.0

def _ml_status(player):
    return sum(1.0 for key in ("asleep", "burned", "confused", "paralyzed", "poisoned") if bool(_ml_get(player, key, False)))

def _ml_player_summary(player):
    active = _ml_first(_ml_get(player, "active", None))
    bench = [x for x in _ml_seq(_ml_get(player, "bench", [])) if x is not None]
    board = ([active] if active is not None else []) + bench
    hp = sum(_ml_hp_values(card)[2] for card in board)
    energy = sum(_ml_energy(card) for card in board)
    damage = sum(_ml_hp_values(card)[1] for card in board)
    ready = sum(1.0 for card in board if _ml_energy(card) >= 2.0 and _ml_hp_values(card)[2] > 0)
    backup = 1.0 if any(_ml_energy(card) >= 2.0 and _ml_hp_values(card)[2] > 0 for card in bench) else 0.0
    return active, bench, hp, energy, damage, ready, backup

def _ml_features(obs, opt, baseline_selected):
    ps = my_state(obs)
    os_ = opp_state(obs)
    own_active, own_bench, own_hp, own_energy, own_damage, own_ready, own_backup = _ml_player_summary(ps)
    opp_active, opp_bench, opp_hp, opp_energy, opp_damage, opp_ready, opp_backup = _ml_player_summary(os_)
    current = _ml_get(obs, "current", None)
    select = _ml_get(obs, "select", None)
    your_index = int(_ml_num(_ml_get(current, "yourIndex", 0)))
    first_player = int(_ml_num(_ml_get(current, "firstPlayer", 0)))
    stadium = _ml_first(_ml_get(current, "stadium", None))
    logs = _ml_seq(_ml_get(obs, "logs", []))
    own_events = sum(1 for row in logs if int(_ml_num(_ml_get(row, "playerIndex", -1))) == your_index)
    opp_events = sum(1 for row in logs if int(_ml_num(_ml_get(row, "playerIndex", -1))) != your_index)

    own_hand_count = _ml_num(_ml_get(ps, "handCount", _ml_len(_ml_get(ps, "hand", []))))
    opp_hand_count = _ml_num(_ml_get(os_, "handCount", _ml_len(_ml_get(os_, "hand", []))))
    own_deck_count = _ml_num(_ml_get(ps, "deckCount", 0))
    opp_deck_count = _ml_num(_ml_get(os_, "deckCount", 0))
    own_prize_count = _ml_len(_ml_get(ps, "prize", []))
    opp_prize_count = _ml_len(_ml_get(os_, "prize", []))
    own_active_hp, own_active_damage, _ = _ml_hp_values(own_active)
    opp_active_hp, opp_active_damage, _ = _ml_hp_values(opp_active)

    state_values = [
        _ml_num(_ml_get(obs, "step", 0), 1000.0), _ml_num(_ml_get(current, "turn", 0), 100.0),
        float(your_index), float(first_player), 1.0 if first_player == your_index else 0.0,
        _ml_num(_ml_get(current, "supporterPlayed", 0)), _ml_num(_ml_get(current, "energyAttached", 0)),
        _ml_num(_ml_get(current, "retreated", 0)), _ml_num(_ml_get(current, "stadiumPlayed", 0)),
        _ml_num(_ml_get(current, "turnActionCount", 0), 30.0),
        _ml_num(_ml_get(select, "minCount", 0), 10.0), _ml_num(_ml_get(select, "maxCount", 0), 10.0),
        _ml_len(_ml_get(select, "option", [])) / 30.0, _ml_num(_ml_get(select, "context", 0), 100.0),
        _ml_num(_ml_get(select, "type", 0), 100.0),
        own_hand_count / 20.0, _ml_len(_ml_get(ps, "hand", [])) / 20.0, own_deck_count / 60.0,
        _ml_len(_ml_get(ps, "discard", [])) / 60.0, own_prize_count / 6.0, len(own_bench) / 5.0,
        opp_hand_count / 20.0, _ml_len(_ml_get(os_, "hand", [])) / 20.0, opp_deck_count / 60.0,
        _ml_len(_ml_get(os_, "discard", [])) / 60.0, opp_prize_count / 6.0, len(opp_bench) / 5.0,
        (opp_prize_count - own_prize_count) / 6.0, (own_hand_count - opp_hand_count) / 20.0,
        (len(own_bench) - len(opp_bench)) / 5.0,
        own_active_hp, own_active_damage, _ml_energy(own_active) / 10.0, _ml_tool(own_active),
        _ml_num(_ml_get(own_active, "appearThisTurn", 0)), _ml_status(ps),
        opp_active_hp, opp_active_damage, _ml_energy(opp_active) / 10.0, _ml_tool(opp_active),
        _ml_num(_ml_get(opp_active, "appearThisTurn", 0)), _ml_status(os_),
        own_hp / 2000.0, opp_hp / 2000.0, own_energy / 40.0, opp_energy / 40.0,
        own_damage / 10.0, opp_damage / 10.0, own_ready / 6.0, opp_ready / 6.0,
        own_backup, opp_backup, 1.0 if stadium is not None else 0.0, len(logs) / 30.0,
        own_events / 20.0, opp_events / 20.0,
    ]
    state_values += _ml_event_history(logs, your_index)
    for bench in (own_bench, opp_bench):
        for slot in range(5):
            card_at = bench[slot] if slot < len(bench) else None
            hp_ratio, damage_ratio, _ = _ml_hp_values(card_at)
            state_values += [hp_ratio, damage_ratio, _ml_energy(card_at) / 10.0, _ml_tool(card_at)]
    if len(state_values) != _ML_STATE_NUM_DIM:
        raise RuntimeError("state feature mismatch: %s" % len(state_values))

    target = None
    card = None
    try:
        target = option_target(obs, opt)
    except Exception:
        pass
    try:
        card = option_card(obs, opt)
    except Exception:
        pass
    source = card
    try:
        baseline_score = max(-100000.0, min(100000.0, float(score_option(obs, opt)[0]))) / 20000.0
    except Exception:
        baseline_score = 0.0
    target_hp, target_damage, target_hp_abs = _ml_hp_values(target)
    source_hp, _, _ = _ml_hp_values(source)
    option_player = int(_ml_num(_ml_get(opt, "playerIndex", your_index)))
    has_attack = 1.0 if _ml_get(opt, "attackId", None) not in (None, 0, "0") else 0.0
    has_card = 1.0 if card is not None or _ml_get(opt, "cardId", None) not in (None, 0, "0") else 0.0
    has_target = 1.0 if target is not None else 0.0
    target_engine = min(1.0, 0.35 * _ml_energy(target) + 0.35 * _ml_tool(target) + 0.30 * target_hp)
    option_values = [
        baseline_score, 1.0 if baseline_selected else 0.0, _ml_num(_ml_get(opt, "type", 0), 100.0),
        _ml_num(_ml_get(opt, "area", 0), 100.0), _ml_num(_ml_get(opt, "inPlayArea", 0), 100.0),
        float(option_player), 1.0 if option_player != your_index else 0.0,
        _ml_num(_ml_get(opt, "index", 0), 20.0), _ml_num(_ml_get(opt, "inPlayIndex", 0), 10.0),
        _ml_num(_ml_get(opt, "number", 0), 10.0), target_hp, target_damage,
        _ml_energy(target) / 10.0, _ml_tool(target), target_hp_abs / 400.0,
        1.0 if target is own_active and target is not None else 0.0,
        1.0 if target is opp_active and target is not None else 0.0,
        has_card, has_attack, has_target, own_backup - opp_backup,
        (opp_prize_count - own_prize_count) / 6.0,
        1.0 / max(1.0, _ml_len(_ml_get(select, "option", []))),
        _ml_num(_ml_get(select, "maxCount", 0)) / max(1.0, _ml_len(_ml_get(select, "option", []))),
        source_hp, _ml_energy(source) / 10.0, _ml_tool(source),
        1.0 if card is not None and card in _ml_seq(_ml_get(ps, "hand", [])) else 0.0,
        has_attack * (0.5 + 0.5 * own_backup), target_engine,
        min(1.0, opp_hand_count / 8.0) * has_card, 1.0,
    ]
    nums = state_values + option_values
    if len(nums) != _ML_NUM_DIM:
        raise RuntimeError("numeric feature mismatch: %s" % len(nums))

    state_cats = [_ml_hash("own_active", _ml_card_id_value(own_active))]
    state_cats += [_ml_hash("own_bench_%d" % i, _ml_card_id_value(own_bench[i] if i < len(own_bench) else None)) for i in range(5)]
    state_cats += [_ml_hash("opp_active", _ml_card_id_value(opp_active))]
    state_cats += [_ml_hash("opp_bench_%d" % i, _ml_card_id_value(opp_bench[i] if i < len(opp_bench) else None)) for i in range(5)]
    state_cats += [
        _ml_hash("stadium", _ml_card_id_value(stadium)),
        _ml_hash("select_context", _ml_get(select, "context", 0)),
        _ml_hash("select_type", _ml_get(select, "type", 0)),
        _ml_hash("own_hand_fp", _ml_fingerprint(_ml_get(ps, "hand", []))),
        _ml_hash("own_discard_fp", _ml_fingerprint(_ml_get(ps, "discard", []))),
        _ml_hash("opp_discard_fp", _ml_fingerprint(_ml_get(os_, "discard", []))),
        _ml_hash("logs_fp", _ml_log_fingerprint(logs)),
        _ml_hash("board_fp", _ml_fingerprint(([own_active] if own_active else []) + own_bench)),
        _ml_hash("own_revealed_fp", _ml_fingerprint(_ml_get(ps, "discard", []))),
        _ml_hash("opp_revealed_fp", _ml_fingerprint(_ml_get(os_, "discard", []))),
        _ml_hash("own_recent_types", "|".join(str(_ml_get(x, "type", 0)) for x in logs[-4:] if int(_ml_num(_ml_get(x, "playerIndex", -1))) == your_index)),
        _ml_hash("opp_recent_types", "|".join(str(_ml_get(x, "type", 0)) for x in logs[-4:] if int(_ml_num(_ml_get(x, "playerIndex", -1))) != your_index)),
    ]
    option_cats = [
        _ml_hash("option_type", _ml_get(opt, "type", 0)),
        _ml_hash("option_card", _ml_card_id_value(card) or _ml_get(opt, "cardId", 0)),
        _ml_hash("attack", _ml_get(opt, "attackId", 0)),
        _ml_hash("target", _ml_card_id_value(target)),
        _ml_hash("source", _ml_card_id_value(source)),
        _ml_hash("area", _ml_get(opt, "area", 0)),
        _ml_hash("effect", _ml_get(select, "effect", 0)),
        _ml_hash("context_card", _ml_card_id_value(_ml_get(select, "contextCard", None))),
    ]
    cats = state_cats + option_cats
    if len(cats) != _ML_CAT_DIM:
        raise RuntimeError("categorical feature mismatch: %s" % len(cats))
    return nums, cats
"""

sys.path.insert(0, str(BUILD))
os.chdir(BUILD)

def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def reset_feature_module(module):
    for name in ("_opp_last_attack_id", "_last_attack_id", "_last_step", "_last_turn"):
        if hasattr(module, name):
            try:
                setattr(module, name, None)
            except Exception:
                pass
    for name in ("_cur_turn_logs", "_history", "_revealed_cards"):
        if hasattr(module, name):
            try:
                getattr(module, name).clear()
            except Exception:
                pass

def new_profile_module(name, profile="a"):
    module = load_module(OUT / "baselines" / f"profile_{profile}" / "main.py", name)
    exec(FEATURE_CORE_SOURCE, module.__dict__)
    reset_feature_module(module)
    return module

MOD_A = new_profile_module("champion_base_a", "a")
MOD_B = new_profile_module("champion_base_b", "b")
assert MOD_A._ML_NUM_DIM == NUM_DIM and MOD_A._ML_CAT_DIM == CAT_DIM
assert len(MOD_A._ML_NUM_NAMES) == NUM_DIM and len(MOD_A._ML_CAT_NAMES) == CAT_DIM

feature_schema = {
    "version": FEATURE_VERSION,
    "state_numeric": MOD_A._ML_STATE_NUM_NAMES,
    "option_numeric": MOD_A._ML_OPTION_NUM_NAMES,
    "numeric_dim": NUM_DIM,
    "state_categorical": MOD_A._ML_STATE_CAT_NAMES,
    "option_categorical": MOD_A._ML_OPTION_CAT_NAMES,
    "state_categorical_dim": STATE_CAT_DIM,
    "categorical_dim": CAT_DIM,
    "hash_buckets": HASH_BUCKETS,
    "dtypes": {"numeric": "float32", "categorical": "int64", "labels": "multi_hot_float32"},
    "missing_policy": {"numeric": "0.0", "categorical": "field-scoped hash of missing/zero token"},
    "critical_contract": {"deck": "deckCount", "opponent_hand": "handCount", "ids": "categorical_hash_embedding", "history": "last_64_public_events"},
}
(OUT / "feature_schema.json").write_text(json.dumps(feature_schema, indent=2, ensure_ascii=False), encoding="utf-8")
FEATURE_SCHEMA_HASH = sha256_text(json.dumps(feature_schema, sort_keys=True))
log_event("feature_contract_ready", numeric_dim=NUM_DIM, categorical_dim=CAT_DIM, schema_hash=FEATURE_SCHEMA_HASH[:12])

# %% [notebook cell 8]
# 4. Manifest schema, current top-10 selection và deck-conditioned decision groups
def as_float(value, default=None):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except Exception:
        return default

def date_from_path(path):
    match = re.search(r"(20\d{2}-\d{2}-\d{2})", str(path))
    return match.group(1) if match else "0000-00-00"

def clean_team_name(value):
    return " ".join(str(value or "").strip().split())

manifest_files = []
for daily_root in sorted(daily_roots):
    manifest_files += list(daily_root.rglob("manifest.csv"))
if not manifest_files:
    raise FileNotFoundError("Không tìm thấy daily manifest.csv")

episode_meta = []
manifest_columns = {}
for manifest in sorted(manifest_files):
    source_date = date_from_path(manifest)
    with manifest.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        manifest_columns[str(manifest)] = reader.fieldnames or []
        required = {"episode_id", "avg_score", "min_score", "sum_score"}
        if not required.issubset(set(reader.fieldnames or [])):
            continue
        for row_order, row in enumerate(reader):
            episode_id = canonical_id(row.get("episode_id"))
            avg_score = as_float(row.get("avg_score"))
            min_score = as_float(row.get("min_score"))
            sum_score = as_float(row.get("sum_score"))
            if not episode_id or None in (avg_score, min_score, sum_score):
                continue
            episode_meta.append({
                "episode_id": episode_id,
                "create_time": str(row.get("create_time") or ""),
                "date": source_date,
                "avg_score": avg_score,
                "min_score": min_score,
                "max_score": sum_score - min_score,
                "sum_score": sum_score,
                "source": str(manifest),
                "row_order": row_order,
            })
if not episode_meta:
    raise RuntimeError("Không parse được episode score rows từ daily manifests")

all_replay_files = []
for daily_root in sorted(daily_roots):
    all_replay_files += list(daily_root.rglob("*.json"))
    all_replay_files += list(daily_root.rglob("*.jsonl"))
all_replay_files = [p for p in all_replay_files if p.name != "dataset-metadata.json"]
by_stem = defaultdict(list)
for replay_path in all_replay_files:
    by_stem[canonical_id(replay_path.stem)].append(replay_path)

def is_episode(obj):
    return isinstance(obj, dict) and isinstance(obj.get("steps"), list) and len(obj.get("steps", [])) > 1

def walk_episodes(obj, depth=0):
    if depth > 4:
        return
    if is_episode(obj):
        yield obj
        return
    if isinstance(obj, list):
        for item in obj:
            yield from walk_episodes(item, depth + 1)
    elif isinstance(obj, dict):
        for key, value in obj.items():
            if key not in {"observation", "specification"} and isinstance(value, (dict, list)):
                yield from walk_episodes(value, depth + 1)

def read_episode_file(replay_path):
    try:
        if replay_path.suffix.lower() == ".jsonl":
            with replay_path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    try:
                        yield from walk_episodes(json.loads(line))
                    except Exception:
                        continue
        else:
            yield from walk_episodes(json.loads(replay_path.read_text(encoding="utf-8", errors="ignore")))
    except Exception:
        return

def episode_id_of(ep, fallback=""):
    return canonical_id((ep.get("info") or {}).get("EpisodeId") or ep.get("episode_id") or ep.get("id") or fallback)

def episode_is_valid(ep):
    if len(ep.get("steps") or []) <= 1:
        return False
    statuses = [str(x).upper() for x in (ep.get("statuses") or [])]
    if any(x in {"INVALID", "ERROR", "TIMEOUT"} for x in statuses):
        return False
    return True

def team_names_of(ep):
    info = ep.get("info") or {}
    names = info.get("TeamNames") or []
    if len(names) < 2:
        names = [a.get("Name") for a in (info.get("Agents") or []) if isinstance(a, dict)]
    names = [clean_team_name(x) for x in names[:2]]
    return names if len(names) == 2 and all(names) else None

def final_rewards(ep):
    rewards = ep.get("rewards")
    if isinstance(rewards, list) and len(rewards) >= 2 and all(isinstance(x, (int, float)) for x in rewards[:2]):
        return [float(rewards[0]), float(rewards[1])]
    for step in reversed(ep.get("steps", [])):
        if isinstance(step, list) and len(step) >= 2:
            values = [s.get("reward") if isinstance(s, dict) else None for s in step[:2]]
            if all(isinstance(x, (int, float)) for x in values):
                return [float(values[0]), float(values[1])]
    return [0.0, 0.0]

def episode_decks(ep):
    decks = [None, None]
    for step in (ep.get("steps") or [])[:8]:
        if not isinstance(step, list):
            continue
        for i in range(min(2, len(step))):
            action = step[i].get("action") if isinstance(step[i], dict) else None
            if isinstance(action, list) and len(action) == 60:
                try:
                    deck = [int(x) for x in action]
                    decks[i] = deck
                except Exception:
                    pass
        if all(decks):
            break
    return decks

def deck_hash(deck):
    return sha256_text("\n".join(map(str, sorted(deck)))) if deck and len(deck) == 60 else ""

def deck_similarity(deck_a, deck_b):
    if not deck_a or not deck_b:
        return 0.0
    a, b = Counter(deck_a), Counter(deck_b)
    return sum(min(a[k], b[k]) for k in set(a) | set(b)) / 60.0

def load_episode(meta):
    for candidate in by_stem.get(meta["episode_id"], []):
        for ep in read_episode_file(candidate):
            if episode_id_of(ep, candidate.stem) == meta["episode_id"]:
                return ep, candidate
    return None, None

# Card name map for automatic archetype labels.
CARD_NAMES = {}
for card_csv in sorted(card_csvs, key=lambda p: ("EN_" not in p.name.upper(), str(p))):
    try:
        with card_csv.open("r", encoding="utf-8-sig", errors="ignore", newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            id_field = next((x for x in fields if x.lower().replace("_", "") in {"cardid", "id"}), None)
            name_field = next((x for x in fields if "name" in x.lower()), None)
            if not id_field or not name_field:
                continue
            for row in reader:
                try:
                    CARD_NAMES.setdefault(int(float(row[id_field])), str(row[name_field]))
                except Exception:
                    continue
    except Exception:
        continue

def classify_deck(deck):
    names = " ".join(CARD_NAMES.get(int(card), "") for card in (deck or [])).lower()
    for label, tokens in (
        ("alakazam", ("alakazam", "kadabra")),
        ("dragapult_cynthia", ("dragapult", "cynthia")),
        ("archaludon", ("archaludon", "duraludon")),
        ("charizard", ("charizard",)),
        ("gardevoir", ("gardevoir",)),
    ):
        if any(token in names for token in tokens):
            return label
    return "deck_" + deck_hash(deck)[:8] if deck else "unknown"

# Rating inference from unordered score pairs. Prefer the newest day, but use a
# short lookback so a small/incomplete latest dataset cannot erase established experts.
LATEST_MANIFEST_DATE = max(row["date"] for row in episode_meta)
rating_scan_dates = sorted({row["date"] for row in episode_meta}, reverse=True)[: CFG["RATING_LOOKBACK_DAYS"]]
rating_scan_rows = []
for rating_date in rating_scan_dates:
    day_rows = [row for row in episode_meta if row["date"] == rating_date]
    day_rows.sort(key=lambda r: (r["avg_score"], r["create_time"]), reverse=True)
    rating_scan_rows.extend(day_rows[: CFG["RATING_SCAN_EPISODES"]])
rating_observations = []
deck_values = {}
BASE_INFO = {}
rating_missing_files = 0

def base_agent_key(team_name, deck):
    deck_key = deck_hash(deck)
    return f"{clean_team_name(team_name)}::{deck_key[:16] if deck_key else 'deck_unknown'}"

for meta in rating_scan_rows:
    ep, replay_path = load_episode(meta)
    if ep is None:
        rating_missing_files += 1
        continue
    names = team_names_of(ep)
    if not names:
        continue
    decks = episode_decks(ep)
    bases = [base_agent_key(name, deck) for name, deck in zip(names, decks)]
    for name, deck, base in zip(names, decks, bases):
        key = deck_hash(deck)
        if key:
            deck_values[key] = deck
        BASE_INFO.setdefault(base, {"team_name": name, "deck_hash": key})
    rating_observations.append({
        "episode_id": meta["episode_id"], "create_time": f"{meta['date']}|{meta['create_time']}",
        "bases": bases, "low": meta["min_score"], "high": meta["max_score"], "avg": meta["avg_score"],
    })

if len({base for row in rating_observations for base in row["bases"]}) < CFG["TOP_AGENTS"]:
    raise RuntimeError("Không đủ team+deck identities trong rating scan để chọn top 10.")

def assignment_candidates(row, estimates, tracks_by_base):
    base0, base1 = row["bases"]
    ids0 = tracks_by_base.get(base0, [base0])
    ids1 = tracks_by_base.get(base1, [base1])
    candidates = []
    for identity0 in ids0:
        for identity1 in ids1:
            if base0 == base1 and len(ids0) > 1 and identity0 == identity1:
                continue
            for scores in ((row["low"], row["high"]), (row["high"], row["low"])):
                cost = abs(estimates.get(identity0, row["avg"]) - scores[0]) + abs(estimates.get(identity1, row["avg"]) - scores[1])
                candidates.append((float(cost), (identity0, identity1), scores))
    if not candidates:
        candidates.append((0.0, (base0, base1), (row["low"], row["high"])))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return candidates

def infer_rating_assignments(observations, tracks_by_base, initial_estimates=None):
    estimate = dict(initial_estimates or {})
    if not estimate:
        values = defaultdict(list)
        for row in observations:
            for base in row["bases"]:
                for identity in tracks_by_base.get(base, [base]):
                    values[identity].append(row["avg"])
        estimate = {identity: float(np.median(rows)) for identity, rows in values.items()}
    previous = {}
    assignment_changes = 0
    for _ in range(50):
        records = defaultdict(list)
        current = {}
        for row in sorted(observations, key=lambda r: (r["create_time"], r["episode_id"])):
            candidates = assignment_candidates(row, estimate, tracks_by_base)
            best = candidates[0]
            margin = (candidates[1][0] - best[0]) if len(candidates) > 1 else 999.0
            identities, scores = best[1], best[2]
            current[row["episode_id"]] = (identities, scores)
            for identity, score in zip(identities, scores):
                records[identity].append((row["create_time"], float(score), float(margin), row["episode_id"]))
        assignment_changes = sum(previous.get(key) != value for key, value in current.items()) if previous else len(current)
        updated = {}
        for identity, rows in records.items():
            rows.sort(key=lambda item: (item[0], item[3]))
            recent = rows[-max(CFG["RATING_RECENT_RECORDS"], 20):]
            updated[identity] = float(np.median([item[1] for item in recent]))
        if current == previous:
            return updated, records, current, assignment_changes
        estimate = updated
        previous = current
    return estimate, records, previous, assignment_changes

base_tracks = {base: [base] for base in BASE_INFO}
base_estimate, base_records, _, _ = infer_rating_assignments(rating_observations, base_tracks)

def split_score_tracks(values):
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2 * CFG["TRACK_MIN_EPISODES"]:
        return None
    centers = np.asarray([np.quantile(values, 0.25), np.quantile(values, 0.75)], dtype=np.float64)
    for _ in range(30):
        labels = np.argmin(np.abs(values[:, None] - centers[None, :]), axis=1)
        updated = np.asarray([values[labels == index].mean() if np.any(labels == index) else centers[index] for index in range(2)])
        if np.allclose(updated, centers):
            break
        centers = updated
    order = np.argsort(centers); centers = centers[order]
    labels = np.argmin(np.abs(values[:, None] - centers[None, :]), axis=1)
    counts = [int((labels == index).sum()) for index in range(2)]
    gap = float(centers[1] - centers[0])
    if min(counts) < CFG["TRACK_MIN_EPISODES"] or gap < CFG["TRACK_MIN_SCORE_GAP"]:
        return None
    return {"centers": centers.tolist(), "counts": counts, "gap": gap}

TRACK_EVIDENCE = {}
tracks_by_base = {}
track_initial_estimates = {}
for base in BASE_INFO:
    values = [item[1] for item in base_records.get(base, [])]
    split = split_score_tracks(values)
    if split:
        identities = [f"{base}::track_low", f"{base}::track_high"]
        tracks_by_base[base] = identities
        for identity, center in zip(identities, split["centers"]):
            track_initial_estimates[identity] = float(center)
        TRACK_EVIDENCE[base] = {"track_count": 2, **split, "resolved": True}
    else:
        tracks_by_base[base] = [base]
        track_initial_estimates[base] = float(base_estimate.get(base, 0.0))
        TRACK_EVIDENCE[base] = {"track_count": 1, "centers": [float(base_estimate.get(base, 0.0))], "counts": [len(values)], "gap": 0.0, "resolved": False}

estimate, assigned_records, episode_identity_assignments, assignment_changes = infer_rating_assignments(
    rating_observations, tracks_by_base, track_initial_estimates
)

def identity_base(identity):
    return identity.rsplit("::track_", 1)[0] if "::track_" in identity else identity

def resolve_episode_identities(names, decks, meta):
    bases = [base_agent_key(name, deck) for name, deck in zip(names, decks)]
    row = {"episode_id": meta["episode_id"], "create_time": f"{meta['date']}|{meta['create_time']}", "bases": bases,
           "low": meta["min_score"], "high": meta["max_score"], "avg": meta["avg_score"]}
    candidates = assignment_candidates(row, estimate, tracks_by_base)
    margin = (candidates[1][0] - candidates[0][0]) if len(candidates) > 1 else 999.0
    return list(candidates[0][1]), float(margin), bases

rank_rows = []
for identity, records in assigned_records.items():
    records.sort(key=lambda item: (item[0], item[3]))
    if len(records) < CFG["MIN_RATING_EPISODES"]:
        continue
    recent = records[-CFG["RATING_RECENT_RECORDS"]:]
    current_score = float(np.median([item[1] for item in recent]))
    confidence = float(np.median([item[2] for item in recent]))
    base = identity_base(identity)
    info = BASE_INFO.get(base, {"team_name": base.split("::", 1)[0], "deck_hash": ""})
    modal_deck_hash = info.get("deck_hash", "")
    modal_deck = deck_values.get(modal_deck_hash)
    track = "low" if identity.endswith("::track_low") else ("high" if identity.endswith("::track_high") else "single_or_unresolved")
    evidence = TRACK_EVIDENCE.get(base, {})
    rank_rows.append({
        "agent_id": identity, "team_name": info.get("team_name", ""), "base_agent_id": base,
        "rating_track": track, "track_count": evidence.get("track_count", 1),
        "track_center_gap": evidence.get("gap", 0.0), "identity_resolved": evidence.get("resolved", False),
        "current_score": current_score, "assignment_margin": confidence,
        "rating_episodes": len(records), "latest_date": LATEST_MANIFEST_DATE,
        "latest_time": records[-1][0], "modal_deck_hash": modal_deck_hash,
        "deck_similarity_to_v2": deck_similarity(modal_deck, SELECTED_DECK),
        "archetype": classify_deck(modal_deck),
    })
rank_rows.sort(key=lambda row: (row["current_score"], row["assignment_margin"], row["rating_episodes"]), reverse=True)
if len(rank_rows) < CFG["TOP_AGENTS"]:
    raise RuntimeError(f"Chỉ {len(rank_rows)} team+deck/rating-track identities đạt rating gate; cần {CFG['TOP_AGENTS']}.")

# Parse a wider candidate pool, then keep the highest-rated ten that also have
# real BC support. Ranks 11-15 are capped tightly and exist only as backfills.
candidate_rows = rank_rows[: max(CFG["TOP_AGENTS"], CFG["TOP_AGENT_CANDIDATES"])]
for candidate_rank, row in enumerate(candidate_rows, 1):
    row["rating_rank"] = candidate_rank
    row["candidate_index"] = candidate_rank - 1
candidate_agents = {row["agent_id"] for row in candidate_rows}
candidate_by_name = {row["agent_id"]: row for row in candidate_rows}
candidate_decks = {row["agent_id"]: deck_values.get(row["modal_deck_hash"]) for row in candidate_rows}

def candidate_episode_cap(name):
    return CFG["MAX_EPISODES_PER_AGENT"] if candidate_by_name[name]["rating_rank"] <= CFG["TOP_AGENTS"] else CFG["BACKFILL_MAX_EPISODES"]

def candidate_decision_cap(name):
    return CFG["MAX_DECISIONS_PER_AGENT"] if candidate_by_name[name]["rating_rank"] <= CFG["TOP_AGENTS"] else CFG["BACKFILL_MAX_DECISIONS"]

# Stream newest-to-oldest, high-rated episodes first, with per-agent caps.
rows_by_date = defaultdict(list)
for meta in episode_meta:
    rows_by_date[meta["date"]].append(meta)
training_scan_rows = []
scan_dates = sorted(rows_by_date, reverse=True)[: CFG["MAX_DAYS"]]
ranked_rows_by_date = {
    date: sorted(rows_by_date[date], key=lambda r: (r["avg_score"], r["create_time"]), reverse=True)[: CFG["TRAIN_SCAN_EPISODES_PER_DAY"]]
    for date in scan_dates
}
# Interleave days so per-agent caps cannot be filled entirely by the newest day.
for row_index in range(max(len(rows) for rows in ranked_rows_by_date.values())):
    for date in scan_dates:
        if row_index < len(ranked_rows_by_date[date]):
            training_scan_rows.append(ranked_rows_by_date[date][row_index])

groups = []
decisions_per_agent = Counter()
episodes_loaded_per_agent = Counter()
context_counts = Counter()
decision_failures = 0
decision_failures_per_agent = Counter()
training_missing_files = 0
seen_training_episodes = set()
REPLAY_FEATURE_MODULES = [new_profile_module(f"replay_feature_seat_{seat}", "a") for seat in range(2)]

latest_date_obj = datetime.strptime(LATEST_MANIFEST_DATE, "%Y-%m-%d")
for meta in training_scan_rows:
    candidate_decision_budget = CFG["MAX_DECISIONS"] + max(0, len(candidate_rows) - CFG["TOP_AGENTS"]) * CFG["BACKFILL_MAX_DECISIONS"]
    if len(groups) >= candidate_decision_budget:
        break
    ep, replay_path = load_episode(meta)
    if ep is None:
        training_missing_files += 1
        continue
    episode_id = meta["episode_id"]
    if episode_id in seen_training_episodes or not episode_is_valid(ep):
        continue
    names = team_names_of(ep)
    if not names:
        continue
    decks = episode_decks(ep)
    identities, identity_margin, episode_bases = resolve_episode_identities(names, decks, meta)
    candidate_indices = [
        i for i, identity in enumerate(identities)
        if identity in candidate_agents
        and episodes_loaded_per_agent[identity] < candidate_episode_cap(identity)
        and decisions_per_agent[identity] < candidate_decision_cap(identity)
        and (
            not candidate_by_name[identity]["modal_deck_hash"]
            or deck_hash(decks[i]) == candidate_by_name[identity]["modal_deck_hash"]
        )
    ]
    if not candidate_indices:
        continue
    seen_training_episodes.add(episode_id)
    for feature_module in REPLAY_FEATURE_MODULES:
        reset_feature_module(feature_module)
    rewards = final_rewards(ep)
    date_age = max(0, (latest_date_obj - datetime.strptime(meta["date"], "%Y-%m-%d")).days)
    recency_weight = 2.0 ** (-date_age / CFG["RECENCY_HALF_LIFE_DAYS"])
    for i in candidate_indices:
        episodes_loaded_per_agent[identities[i]] += 1

    total_steps = max(1, len(ep.get("steps") or []))
    for step_index, step in enumerate(ep.get("steps") or []):
        if not isinstance(step, list):
            continue
        for agent_index in candidate_indices:
            agent_id = identities[agent_index]
            feature_module = REPLAY_FEATURE_MODULES[agent_index]
            if decisions_per_agent[agent_id] >= candidate_decision_cap(agent_id) or agent_index >= len(step):
                continue
            state = step[agent_index]
            if not isinstance(state, dict) or not isinstance(state.get("observation"), dict):
                continue
            action = state.get("action")
            if action is None:
                continue
            chosen = action if isinstance(action, list) else [action]
            if len(chosen) == 60:
                continue
            try:
                chosen = sorted({int(x) for x in chosen})
                try:
                    baseline_action = feature_module.agent(state["observation"])
                except Exception:
                    baseline_action = []
                obs = feature_module.to_observation_class(state["observation"])
                if obs.select is None or not obs.select.option:
                    continue
                n = len(obs.select.option)
                chosen = [x for x in chosen if 0 <= x < n]
                if not chosen:
                    continue
                num_rows, cat_rows = [], []
                for option_index, option in enumerate(obs.select.option):
                    nums, cats = feature_module._ml_features(obs, option, option_index in baseline_action)
                    num_rows.append(nums)
                    cat_rows.append(cats)
                y = np.zeros(n, dtype=np.float32)
                y[chosen] = 1.0
                reward = float(rewards[agent_index])
                progress = step_index / total_steps
                if reward > 0:
                    trajectory_quality = 1.0
                elif reward == 0:
                    trajectory_quality = 0.85
                else:
                    trajectory_quality = 0.75 if progress < 0.60 else 0.25
                source_deck = decks[agent_index]
                opponent_deck = decks[1 - agent_index]
                compatibility = deck_similarity(source_deck, SELECTED_DECK)
                context = str(getattr(obs.select, "context", "unknown"))
                weight = recency_weight * trajectory_quality
                groups.append({
                    "episode_id": episode_id,
                    "date": meta["date"],
                    "agent_id": agent_id,
                    "expert_idx": candidate_by_name[agent_id]["candidate_index"],
                    "decision_id": f"{episode_id}:{agent_index}:{step_index}",
                    "num": np.asarray(num_rows, dtype=np.float32),
                    "cat": np.asarray(cat_rows, dtype=np.int64),
                    "y": y,
                    "reward": reward,
                    "return_target": reward * (CFG["GAMMA"] ** max(0, total_steps - step_index - 1)),
                    "weight": float(np.clip(weight, 0.10, 4.0)),
                    "deck_compat": compatibility,
                    "context": context,
                    "opponent_archetype": classify_deck(opponent_deck),
                    "source_deck_hash": deck_hash(source_deck),
                    "opponent_deck_hash": deck_hash(opponent_deck),
                    "identity_assignment_margin": identity_margin,
                    "team_name": names[agent_index],
                })
                decisions_per_agent[agent_id] += 1
                context_counts[context] += 1
            except Exception:
                decision_failures += 1
                decision_failures_per_agent[agent_id] += 1
    del ep
    if all(
        episodes_loaded_per_agent[name] >= candidate_episode_cap(name)
        or decisions_per_agent[name] >= candidate_decision_cap(name)
        for name in candidate_agents
    ):
        break

def minimum_episode_requirement_for_row(row):
    is_resolved_split_track = bool(row.get("identity_resolved")) and int(row.get("track_count", 1)) > 1
    return CFG["MIN_EPISODES_PER_SPLIT_TRACK"] if is_resolved_split_track else CFG["MIN_EPISODES_PER_AGENT"]

candidate_coverage = []
for row in candidate_rows:
    name = row["agent_id"]
    required_episodes = minimum_episode_requirement_for_row(row)
    candidate_coverage.append({
        "agent_id": name, "team_name": row["team_name"], "rating_rank": row["rating_rank"],
        "current_score": row["current_score"], "loaded_episodes": episodes_loaded_per_agent[name],
        "required_episodes": required_episodes, "bc_decisions": decisions_per_agent[name],
        "required_decisions": CFG["MIN_DECISIONS_PER_AGENT"],
        "eligible": bool(episodes_loaded_per_agent[name] >= required_episodes and decisions_per_agent[name] >= CFG["MIN_DECISIONS_PER_AGENT"]),
    })
(OUT / "expert_coverage_candidates.json").write_text(json.dumps(candidate_coverage, indent=2, ensure_ascii=False), encoding="utf-8")

eligible_ids = {row["agent_id"] for row in candidate_coverage if row["eligible"]}
selected_rows = [row for row in candidate_rows if row["agent_id"] in eligible_ids][: CFG["TOP_AGENTS"]]
if len(selected_rows) < CFG["TOP_AGENTS"]:
    raise RuntimeError(
        f"Chỉ {len(selected_rows)}/{CFG['TOP_AGENTS']} rating-ranked experts có đủ BC support sau khi thử "
        f"{len(candidate_rows)} candidates. Xem expert_coverage_candidates.json; đây là thiếu dữ liệu thật, không phải rating gate."
    )

rank_prior = np.asarray([0.16, 0.15, 0.13, 0.12, 0.10, 0.09, 0.08, 0.07, 0.055, 0.045], dtype=np.float64)
scores = np.asarray([row["current_score"] for row in selected_rows], dtype=np.float64)
score_logits = np.clip((scores - np.median(scores)) / 120.0, -3.0, 3.0)
score_softmax = np.exp(score_logits - score_logits.max()); score_softmax /= score_softmax.sum()
quality_shares = 0.65 * rank_prior + 0.35 * score_softmax
quality_shares /= quality_shares.sum()
for rank, row in enumerate(selected_rows, 1):
    row["rank"] = rank
    row["target_sample_share"] = float(quality_shares[rank - 1])
    row["expert_quality"] = float(np.clip((row["current_score"] / max(1.0, scores.max())) ** 2, 0.50, 1.25))
    row["expert_index"] = rank - 1
selected_agents = {row["agent_id"] for row in selected_rows}
selected_by_name = {row["agent_id"]: row for row in selected_rows}
agent_decks = {row["agent_id"]: candidate_decks.get(row["agent_id"]) for row in selected_rows}
backfilled_experts = [row["agent_id"] for row in selected_rows if row["rating_rank"] > CFG["TOP_AGENTS"]]

groups = [group for group in groups if group["agent_id"] in selected_agents]
for group in groups:
    row = selected_by_name[group["agent_id"]]
    group["expert_idx"] = row["expert_index"]
    group["weight"] = float(np.clip(
        group["weight"] * (row["target_sample_share"] / 0.10) * row["expert_quality"], 0.10, 4.0
    ))
decisions_per_agent = Counter(group["agent_id"] for group in groups)
context_counts = Counter(group["context"] for group in groups)
seen_training_episodes = {group["episode_id"] for group in groups}
decision_failures = sum(decision_failures_per_agent[name] for name in selected_agents)

episode_requirements = {name: minimum_episode_requirement_for_row(selected_by_name[name]) for name in selected_agents}
insufficient_episodes = {
    name: {"loaded": episodes_loaded_per_agent[name], "required": episode_requirements[name]}
    for name in selected_agents if episodes_loaded_per_agent[name] < episode_requirements[name]
}
below_target_episodes = {name: episodes_loaded_per_agent[name] for name in selected_agents if episodes_loaded_per_agent[name] < CFG["TARGET_MIN_EPISODES_PER_AGENT"]}
insufficient_decisions = {name: decisions_per_agent[name] for name in selected_agents if decisions_per_agent[name] < CFG["MIN_DECISIONS_PER_AGENT"]}
below_target_decisions = {name: decisions_per_agent[name] for name in selected_agents if decisions_per_agent[name] < CFG["TARGET_DECISIONS_PER_AGENT"]}
parse_failure_rate = decision_failures / max(1, decision_failures + len(groups))
if len(groups) < CFG["MIN_DECISIONS"] or insufficient_episodes or insufficient_decisions:
    raise RuntimeError(
        f"BC corpus fail: total={len(groups)}, episodes={insufficient_episodes}, decisions={insufficient_decisions}. "
        "Kiểm tra expert_coverage_candidates.json; chỉ thêm daily datasets khi expert thực sự thiếu cả episode coverage hoặc decision support."
    )
if parse_failure_rate > CFG["MAX_PARSE_FAILURE_RATE"]:
    raise RuntimeError(f"Decision parse failure rate quá cao: {parse_failure_rate:.3%}")

# Context and opponent-archetype balance before exact per-agent normalization.
median_context = float(np.median(list(context_counts.values()))) if context_counts else 1.0
matchup_counts = Counter(group["opponent_archetype"] for group in groups)
median_matchup = float(np.median(list(matchup_counts.values()))) if matchup_counts else 1.0
for group in groups:
    context_factor = float(np.clip(math.sqrt(median_context / max(1, context_counts[group["context"]])), 0.5, 2.0))
    matchup_factor = float(np.clip(math.sqrt(median_matchup / max(1, matchup_counts[group["opponent_archetype"]])), 0.65, 1.60))
    group["weight"] *= context_factor * matchup_factor
# Keep all current top-10 experts, but do not let a low-coverage expert dominate by reweighting a few samples.
coverage_adjusted_share = {}
for row in selected_rows:
    name = row["agent_id"]
    coverage = float(np.clip(decisions_per_agent[name] / CFG["TARGET_DECISIONS_PER_AGENT"], 0.35, 1.0))
    row["decision_coverage"] = coverage
    coverage_adjusted_share[name] = row["target_sample_share"] * coverage
share_total = sum(coverage_adjusted_share.values())
for row in selected_rows:
    row["effective_target_share"] = coverage_adjusted_share[row["agent_id"]] / max(1e-9, share_total)
current_weight_by_agent = Counter()
for group in groups:
    current_weight_by_agent[group["agent_id"]] += group["weight"]
for group in groups:
    desired = selected_by_name[group["agent_id"]]["effective_target_share"]
    group["weight"] *= desired / max(1e-9, current_weight_by_agent[group["agent_id"]])
weight_sum = sum(group["weight"] for group in groups)
for group in groups:
    group["weight"] = float(np.clip(group["weight"] * len(groups) / max(1e-9, weight_sum), 0.10, 4.0))

# Temporal split. The latest date is test, previous date is validation.
available_dates = sorted({group["date"] for group in groups})
if len(available_dates) >= 3:
    test_date, valid_date = available_dates[-1], available_dates[-2]
    train_groups = [g for g in groups if g["date"] not in {test_date, valid_date}]
    valid_groups = [g for g in groups if g["date"] == valid_date]
    test_groups = [g for g in groups if g["date"] == test_date]
    split_strategy = f"temporal:{valid_date}:{test_date}"
else:
    train_groups = []; valid_groups = []; test_groups = []
    split_strategy = "group_hash_pending"

def expert_split_counts(rows):
    return Counter(group["agent_id"] for group in rows)

def source_split_coverage_failures(train_rows, valid_rows, test_rows):
    train_counts = expert_split_counts(train_rows)
    valid_counts = expert_split_counts(valid_rows)
    test_counts = expert_split_counts(test_rows)
    failures = {
        identity: {"train": train_counts[identity], "valid": valid_counts[identity], "test": test_counts[identity]}
        for identity in selected_agents
        if train_counts[identity] < CFG["SPLIT_MIN_TRAIN_PER_EXPERT"]
        or valid_counts[identity] < CFG["SPLIT_MIN_VALID_PER_EXPERT"]
        or test_counts[identity] < CFG["SPLIT_MIN_TEST_PER_EXPERT"]
    }
    return failures, train_counts, valid_counts, test_counts

def best_group_hash_split(source_groups):
    episode_agent_counts = defaultdict(Counter)
    for group in source_groups:
        episode_agent_counts[group["episode_id"]][group["agent_id"]] += 1
    total_counts = expert_split_counts(source_groups)
    best = None
    for salt in range(CFG["SPLIT_HASH_TRIALS"]):
        split_counts = {"train": Counter(), "valid": Counter(), "test": Counter()}
        assignment = {}
        for episode_id, counts in episode_agent_counts.items():
            bucket = int(hashlib.sha1(f"{salt}:{episode_id}".encode()).hexdigest()[:8], 16) % 20
            split = "train" if bucket < 14 else ("valid" if bucket < 17 else "test")
            assignment[episode_id] = split
            split_counts[split].update(counts)
        deficit = 0
        for identity in selected_agents:
            deficit += max(0, CFG["SPLIT_MIN_TRAIN_PER_EXPERT"] - split_counts["train"][identity])
            deficit += max(0, CFG["SPLIT_MIN_VALID_PER_EXPERT"] - split_counts["valid"][identity])
            deficit += max(0, CFG["SPLIT_MIN_TEST_PER_EXPERT"] - split_counts["test"][identity])
        ratio_error = 0.0
        for identity in selected_agents:
            total = max(1, total_counts[identity])
            ratio_error += abs(split_counts["train"][identity] / total - 0.70)
            ratio_error += abs(split_counts["valid"][identity] / total - 0.15)
            ratio_error += abs(split_counts["test"][identity] / total - 0.15)
        key = (deficit, ratio_error, salt)
        if best is None or key < best[0]:
            best = (key, assignment)
            if deficit == 0 and ratio_error < 0.10:
                break
    assignment = best[1]
    return (
        [group for group in source_groups if assignment[group["episode_id"]] == "train"],
        [group for group in source_groups if assignment[group["episode_id"]] == "valid"],
        [group for group in source_groups if assignment[group["episode_id"]] == "test"],
        best[0],
    )

# Every current expert needs train/valid/test coverage. If temporal coverage is
# incomplete, search deterministic grouped-hash salts rather than trusting one draw.
coverage_failures, train_expert_counts, valid_expert_counts, test_expert_counts = source_split_coverage_failures(
    train_groups, valid_groups, test_groups
)
split_search_score = None
if coverage_failures or not train_groups or not valid_groups or not test_groups:
    train_groups, valid_groups, test_groups, split_search_score = best_group_hash_split(groups)
    split_strategy = f"best_of_{CFG['SPLIT_HASH_TRIALS']}_group_hash_70_15_15"

coverage_failures, train_expert_counts, valid_expert_counts, test_expert_counts = source_split_coverage_failures(
    train_groups, valid_groups, test_groups
)
if coverage_failures:
    raise RuntimeError(
        f"Per-expert source split coverage thực sự không khả thi sau {CFG['SPLIT_HASH_TRIALS']} grouped trials: "
        f"{coverage_failures}; search_score={split_search_score}"
    )

for name, rows in (("train", train_groups), ("valid", valid_groups), ("test", test_groups)):
    if not rows:
        raise RuntimeError(f"Split {name} rỗng")
episode_sets = {name: {g["episode_id"] for g in rows} for name, rows in (("train", train_groups), ("valid", valid_groups), ("test", test_groups))}
if (episode_sets["train"] & episode_sets["valid"]) or (episode_sets["train"] & episode_sets["test"]) or (episode_sets["valid"] & episode_sets["test"]):
    raise RuntimeError("Episode leakage giữa train/valid/test")

native_target_train_groups = [g for g in train_groups if g["deck_compat"] >= CFG["TARGET_COMPAT_MIN"]]
native_target_valid_groups = [g for g in valid_groups if g["deck_compat"] >= CFG["TARGET_COMPAT_MIN"]]
native_target_test_groups = [g for g in test_groups if g["deck_compat"] >= CFG["TARGET_COMPAT_MIN"]]
synthetic_target_groups = []
target_bootstrap_stats = {"used": False, "games": 0, "valid_games": 0, "errors": 0, "decisions": 0}

def target_split_bucket(episode_id):
    return int(hashlib.sha1(str(episode_id).encode()).hexdigest()[:8], 16) % 20

def reset_bootstrap_module(module):
    reset_feature_module(module)

def fallback_legal_action(obs_dict):
    obs = MOD_A.to_observation_class(obs_dict)
    if obs.select is None or not obs.select.option:
        return []
    n = len(obs.select.option)
    k = min(n, max(0, int(obs.select.minCount)))
    return random.sample(range(n), k) if k else []

def build_exact_v2_target_groups():
    from cg.game import battle_finish as bootstrap_finish
    from cg.game import battle_select as bootstrap_select
    from cg.game import battle_start as bootstrap_start

    if not EXACT_V2_AVAILABLE:
        raise RuntimeError("Exact v2 package is required to bootstrap target-deck BC states")
    if str(EXACT_V2_DIR) not in sys.path:
        sys.path.insert(0, str(EXACT_V2_DIR))
    teacher_module = load_module(EXACT_V2_DIR / "main.py", "exact_v2_target_bootstrap")
    teacher_agent = getattr(teacher_module, "submission_agent", None) or getattr(teacher_module, "agent")
    target_feature_module = new_profile_module("target_bootstrap_feature", "a")

    opponent_decks = [DECK_A, DECK_B]
    opponent_decks += [agent_decks[row["agent_id"]] for row in selected_rows if agent_decks.get(row["agent_id"])]
    unique_opponent_decks = []
    seen_decks = set()
    for deck in opponent_decks:
        key = deck_hash(deck)
        if deck and len(deck) == 60 and key not in seen_decks:
            seen_decks.add(key); unique_opponent_decks.append(deck)
    opponents = []
    for index, deck in enumerate(unique_opponent_decks):
        module = load_module(OUT / "baselines" / "profile_a" / "main.py", f"target_bootstrap_opponent_{index}")
        opponents.append((module, deck, classify_deck(deck)))

    generated = []
    errors = 0; valid_games = 0; attempted_games = 0; last_error = ""
    for game_id in range(CFG["TARGET_BOOTSTRAP_GAMES"]):
        attempted_games = game_id + 1
        if len(generated) >= CFG["TARGET_BOOTSTRAP_MAX_DECISIONS"]:
            break
        opponent_module, opponent_deck, opponent_archetype = opponents[game_id % len(opponents)]
        teacher_index = game_id % 2
        reset_bootstrap_module(teacher_module); reset_bootstrap_module(opponent_module); reset_feature_module(target_feature_module)
        random.seed(CFG["SEED"] + 700_001 + game_id)
        np.random.seed((CFG["SEED"] + 700_001 + game_id) % (2 ** 32 - 1))
        obs_dict = None; game_rows = []; result = None; game_error = ""
        try:
            deck0, deck1 = (SELECTED_DECK, opponent_deck) if teacher_index == 0 else (opponent_deck, SELECTED_DECK)
            obs_dict, start_data = bootstrap_start(list(deck0), list(deck1))
            if obs_dict is None:
                raise RuntimeError(f"battle_start_failed:{getattr(start_data, 'errorType', 'unknown')}")
            for step_index in range(CFG["MAX_GAME_STEPS"] + 1):
                observation = MOD_A.to_observation_class(obs_dict)
                if observation.current.result >= 0:
                    result = int(observation.current.result); break
                acting_index = int(observation.current.yourIndex)
                if acting_index == teacher_index:
                    action = teacher_agent(obs_dict)
                    chosen = action if isinstance(action, list) else [action]
                    if len(chosen) != 60 and observation.select is not None and observation.select.option:
                        chosen = sorted({int(x) for x in chosen if 0 <= int(x) < len(observation.select.option)})
                        if chosen:
                            try:
                                baseline_action = target_feature_module.agent(obs_dict)
                            except Exception:
                                baseline_action = []
                            feature_observation = target_feature_module.to_observation_class(obs_dict)
                            num_rows, cat_rows = [], []
                            for option_index, option in enumerate(feature_observation.select.option):
                                nums, cats = target_feature_module._ml_features(feature_observation, option, option_index in baseline_action)
                                num_rows.append(nums); cat_rows.append(cats)
                            y = np.zeros(len(num_rows), dtype=np.float32); y[chosen] = 1.0
                            game_rows.append({
                                "episode_id": f"exact_v2_bootstrap_{game_id:06d}", "date": LATEST_MANIFEST_DATE,
                                "agent_id": "exact_v2_bootstrap", "expert_idx": game_id % CFG["TOP_AGENTS"],
                                "decision_id": f"exact_v2_bootstrap_{game_id:06d}:{teacher_index}:{step_index}",
                                "num": np.asarray(num_rows, dtype=np.float32), "cat": np.asarray(cat_rows, dtype=np.int64),
                                "y": y, "reward": 0.0, "return_target": 0.0, "weight": 1.0,
                                "deck_compat": 1.0, "context": str(getattr(observation.select, "context", "unknown")),
                                "opponent_archetype": opponent_archetype, "source_deck_hash": DECK_HASH,
                                "opponent_deck_hash": deck_hash(opponent_deck), "target_source": "exact_v2_on_target_deck",
                            })
                else:
                    try:
                        action = opponent_module.agent(obs_dict)
                    except Exception:
                        action = fallback_legal_action(obs_dict)
                obs_dict = bootstrap_select(action)
            if result is None:
                raise RuntimeError("max_steps_or_missing_result")
            reward = 0.0 if result == 2 else (1.0 if result == teacher_index else -1.0)
            quality = 1.0 if reward > 0 else (0.85 if reward == 0 else 0.50)
            for position, row in enumerate(game_rows):
                row["reward"] = reward
                row["return_target"] = reward * (CFG["GAMMA"] ** max(0, len(game_rows) - position - 1))
                row["weight"] = quality
            generated.extend(game_rows)
            valid_games += 1
        except Exception as exc:
            errors += 1; game_error = f"{type(exc).__name__}:{exc}"; last_error = game_error
        finally:
            if obs_dict is not None:
                try:
                    bootstrap_finish()
                except Exception:
                    pass
        if (game_id + 1) % 250 == 0:
            print(f"Target bootstrap {game_id + 1}/{CFG['TARGET_BOOTSTRAP_GAMES']} games, decisions={len(generated):,}, errors={errors}")
        if attempted_games >= 250 and errors / attempted_games > 0.50:
            log_event("target_bootstrap_stopped_high_error_rate", attempted=attempted_games, errors=errors, last_error=last_error)
            break
        if len(generated) >= CFG["DESIRED_TARGET_BC_DECISIONS"] / 0.70:
            break
    return generated, {
        "used": True, "games": attempted_games, "valid_games": valid_games, "errors": errors,
        "error_rate": errors / max(1, attempted_games), "last_error": last_error,
        "decisions": len(generated), "opponent_decks": len(opponents),
    }

if len(native_target_train_groups) < CFG["MIN_TARGET_BC_DECISIONS"] or not native_target_valid_groups or not native_target_test_groups:
    synthetic_target_groups, target_bootstrap_stats = build_exact_v2_target_groups()

synthetic_target_train = [g for g in synthetic_target_groups if target_split_bucket(g["episode_id"]) < 14]
synthetic_target_valid = [g for g in synthetic_target_groups if 14 <= target_split_bucket(g["episode_id"]) < 17]
synthetic_target_test = [g for g in synthetic_target_groups if target_split_bucket(g["episode_id"]) >= 17]
target_train_groups = native_target_train_groups + synthetic_target_train
target_valid_groups = native_target_valid_groups + synthetic_target_valid
target_test_groups = native_target_test_groups + synthetic_target_test
TARGET_DATA_SOURCE = "native_top10" if not synthetic_target_groups else "exact_v2_target_bootstrap_plus_top10_consensus"
if len(target_train_groups) < CFG["MIN_TARGET_BC_DECISIONS"] or not target_valid_groups or not target_test_groups:
    raise RuntimeError(
        f"Target BC bootstrap insufficient: train={len(target_train_groups)}, valid={len(target_valid_groups)}, test={len(target_test_groups)}, "
        f"bootstrap={target_bootstrap_stats}. Increase TARGET_BOOTSTRAP_GAMES."
    )
(OUT / "target_bootstrap_diagnostics.json").write_text(json.dumps({
    "source": TARGET_DATA_SOURCE, "native_train": len(native_target_train_groups),
    "native_valid": len(native_target_valid_groups), "native_test": len(native_target_test_groups),
    "bootstrap": target_bootstrap_stats, "train": len(target_train_groups),
    "valid": len(target_valid_groups), "test": len(target_test_groups),
}, indent=2, ensure_ascii=False), encoding="utf-8")

for row in selected_rows:
    name = row["agent_id"]
    row["loaded_episodes"] = episodes_loaded_per_agent[name]
    row["minimum_required_episodes"] = episode_requirements[name]
    row["bc_decisions"] = decisions_per_agent[name]
    row["effective_weight"] = sum(g["weight"] for g in groups if g["agent_id"] == name) / len(groups)
with (OUT / "top10_agents.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(selected_rows[0]))
    writer.writeheader()
    writer.writerows(selected_rows)

evidence_lines = [
    "# Top-10 Expert Identity Evidence", "",
    "Identity uses `TeamName + deck hash`; a second rating track is created only when a stable bimodal score split passes the configured evidence gate.", "",
    "| Rank | Team | Identity | Track | Score | Episodes | Assignment margin | Deck hash | Track gap |",
    "|---:|---|---|---|---:|---:|---:|---|---:|",
]
for row in selected_rows:
    evidence_lines.append(
        f"| {row['rank']} | {row['team_name']} | `{row['agent_id']}` | {row['rating_track']} | "
        f"{row['current_score']:.1f} | {row['rating_episodes']} | {row['assignment_margin']:.2f} | "
        f"`{row['modal_deck_hash'][:12]}` | {row['track_center_gap']:.1f} |"
    )
evidence_lines += ["", "Unsplit same-team/same-deck submissions remain explicitly unresolved; the notebook does not claim a stable submission ID that is absent from public replay metadata."]
(REPORTS / "top10_agent_evidence.md").write_text("\n".join(evidence_lines) + "\n", encoding="utf-8")

episode_index_rows = {}
for group in groups:
    key = (group["episode_id"], group["agent_id"])
    row = episode_index_rows.setdefault(key, {
        "episode_id": group["episode_id"], "date": group["date"], "agent_id": group["agent_id"],
        "expert_index": group["expert_idx"], "source_deck_hash": group["source_deck_hash"],
        "opponent_deck_hash": group["opponent_deck_hash"], "opponent_archetype": group["opponent_archetype"],
        "deck_compatibility": group["deck_compat"], "decisions": 0,
    })
    row["decisions"] += 1
with (OUT / "top10_episode_index.csv").open("w", newline="", encoding="utf-8") as f:
    fieldnames = list(next(iter(episode_index_rows.values())))
    writer = csv.DictWriter(f, fieldnames=fieldnames); writer.writeheader(); writer.writerows(episode_index_rows.values())

SOURCE_DATA_FINGERPRINT = sha256_text(json.dumps({
    "agents": [(r["agent_id"], r["current_score"], r["modal_deck_hash"]) for r in selected_rows],
    "episodes": sorted(seen_training_episodes),
    "feature_schema_hash": FEATURE_SCHEMA_HASH,
}, sort_keys=True))
TARGET_BOOTSTRAP_EPISODE_IDS = sorted({g["episode_id"] for g in synthetic_target_groups})
DATA_FINGERPRINT = sha256_text(json.dumps({
    "agents": [(r["agent_id"], r["current_score"], r["modal_deck_hash"]) for r in selected_rows],
    "episodes": sorted(seen_training_episodes),
    "target_bootstrap_episodes": TARGET_BOOTSTRAP_EPISODE_IDS,
    "feature_schema_hash": FEATURE_SCHEMA_HASH,
}, sort_keys=True))

# Critical feature gates from state rows.
name_to_idx = {name: i for i, name in enumerate(MOD_A._ML_NUM_NAMES)}
feature_gate_sample = np.asarray([g["num"][0] for g in random.sample(groups, min(10_000, len(groups)))], dtype=np.float32)
feature_gates = {
    "own_deck_nonzero_rate": float((feature_gate_sample[:, name_to_idx["own_deck_count"]] > 0).mean()),
    "opp_deck_nonzero_rate": float((feature_gate_sample[:, name_to_idx["opp_deck_count"]] > 0).mean()),
    "opp_hand_std": float(feature_gate_sample[:, name_to_idx["opp_hand_count"]].std()),
    "finite_rate": float(np.isfinite(feature_gate_sample).mean()),
    "varying_numeric_features": int((feature_gate_sample.std(axis=0) > 1e-6).sum()),
    "parse_failure_rate": parse_failure_rate,
}
feature_warnings = []
if min(feature_gates["own_deck_nonzero_rate"], feature_gates["opp_deck_nonzero_rate"]) < 0.95:
    feature_warnings.append("deckCount nonzero rate dưới diagnostic target 95%; legitimate deck-out states are allowed")
if feature_gates["opp_hand_std"] < 0.01:
    feature_warnings.append("opponent handCount có độ biến thiên thấp; model sẽ tự giảm trọng số feature này")
if feature_gates["finite_rate"] < 1.0 or feature_gates["varying_numeric_features"] < 8:
    raise RuntimeError(f"Feature matrix thực sự hỏng hoặc gần như hằng số: {feature_gates}")
if feature_warnings:
    log_event("feature_diagnostics_warning", warnings=feature_warnings, feature_gates=feature_gates)

data_summary = {
    "latest_date": LATEST_MANIFEST_DATE,
    "manifest_rows": len(episode_meta),
    "rating_observations": len(rating_observations),
    "rating_missing_files": rating_missing_files,
    "rating_assignment_changes": assignment_changes,
    "identity_track_evidence": TRACK_EVIDENCE,
    "rating_scan_dates": rating_scan_dates,
    "expert_candidate_count": len(candidate_rows),
    "backfilled_experts": backfilled_experts,
    "top_agents": len(selected_rows),
    "training_episodes": len(seen_training_episodes),
    "decisions": len(groups),
    "option_rows": int(sum(len(g["y"]) for g in groups)),
    "train_decisions": len(train_groups), "valid_decisions": len(valid_groups), "test_decisions": len(test_groups),
    "target_train_decisions": len(target_train_groups), "target_valid_decisions": len(target_valid_groups),
    "target_test_decisions": len(target_test_groups), "target_data_source": TARGET_DATA_SOURCE,
    "target_bootstrap": target_bootstrap_stats,
    "target_bc_desired": CFG["DESIRED_TARGET_BC_DECISIONS"],
    "target_bc_desired_reached": len(target_train_groups) >= CFG["DESIRED_TARGET_BC_DECISIONS"],
    "target_exact_decisions": sum(g["deck_compat"] >= CFG["TARGET_EXACT_SIMILARITY"] for g in target_train_groups),
    "split_strategy": split_strategy,
    "split_search_score": split_search_score,
    "episode_overlap": 0,
    "decision_failures": decision_failures,
    "training_missing_files": training_missing_files,
    "decisions_per_agent": dict(decisions_per_agent),
    "episodes_per_agent": dict(episodes_loaded_per_agent),
    "minimum_episode_requirements": episode_requirements,
    "below_target_120_episodes": below_target_episodes,
    "below_target_8000_decisions": below_target_decisions,
    "contexts": dict(context_counts),
    "feature_gates": feature_gates,
    "feature_warnings": feature_warnings,
    "data_fingerprint": DATA_FINGERPRINT,
}
(OUT / "data_diagnostics.json").write_text(json.dumps(data_summary, indent=2, ensure_ascii=False), encoding="utf-8")
log_event(
    "top10_bc_data_ready", top_agents=10, decisions=len(groups), train=len(train_groups),
    valid=len(valid_groups), test=len(test_groups), target_train=len(target_train_groups),
    target_valid=len(target_valid_groups), target_source=TARGET_DATA_SOURCE,
    parse_failure_rate=round(parse_failure_rate, 5), below_target_decisions=below_target_decisions,
    backfilled_experts=backfilled_experts,
)

# %% [notebook cell 10]
# 5. Normalization, grouped dataset, LightGBM audit và agent-conditioned model
# Streaming moments avoid concatenating millions of option rows.
feature_sum = np.zeros(NUM_DIM, dtype=np.float64)
feature_sq_sum = np.zeros(NUM_DIM, dtype=np.float64)
feature_count = 0
normalization_groups = train_groups + target_train_groups
for group in normalization_groups:
    rows = group["num"].astype(np.float64)
    feature_sum += rows.sum(axis=0)
    feature_sq_sum += (rows * rows).sum(axis=0)
    feature_count += len(rows)
FEATURE_MEAN = (feature_sum / max(1, feature_count)).astype(np.float32)
variance = feature_sq_sum / max(1, feature_count) - FEATURE_MEAN.astype(np.float64) ** 2
FEATURE_STD = np.sqrt(np.maximum(variance, 1e-8)).astype(np.float32)
FEATURE_STD[FEATURE_STD < 1e-5] = 1.0

feature_stats = []
for index, name in enumerate(MOD_A._ML_NUM_NAMES):
    feature_stats.append({
        "index": index, "feature": name,
        "mean": float(FEATURE_MEAN[index]), "std": float(FEATURE_STD[index]),
    })
with (OUT / "feature_stats.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(feature_stats[0]))
    writer.writeheader(); writer.writerows(feature_stats)

train_state_sample = np.asarray([g["num"][0] for g in random.sample(train_groups, min(20_000, len(train_groups)))], dtype=np.float32)
test_state_sample = np.asarray([g["num"][0] for g in random.sample(test_groups, min(20_000, len(test_groups)))], dtype=np.float32)
drift_rows = []
for index, name in enumerate(MOD_A._ML_NUM_NAMES):
    train_mean = float(train_state_sample[:, index].mean()); test_mean = float(test_state_sample[:, index].mean())
    pooled_std = max(1e-6, float(np.sqrt(0.5 * (train_state_sample[:, index].var() + test_state_sample[:, index].var()))))
    drift_rows.append({
        "index": index, "feature": name, "train_mean": train_mean, "test_mean": test_mean,
        "standardized_mean_shift": (test_mean - train_mean) / pooled_std,
    })
with (OUT / "feature_drift.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(drift_rows[0])); writer.writeheader(); writer.writerows(drift_rows)

class DecisionDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        return self.rows[index]

def collate_decisions(batch):
    max_n = max(len(group["y"]) for group in batch)
    b = len(batch)
    num = torch.zeros(b, max_n, NUM_DIM, dtype=torch.float32)
    cat = torch.zeros(b, max_n, CAT_DIM, dtype=torch.long)
    y = torch.zeros(b, max_n, dtype=torch.float32)
    mask = torch.zeros(b, max_n, dtype=torch.bool)
    reward = torch.zeros(b, dtype=torch.float32)
    returns = torch.zeros(b, dtype=torch.float32)
    weight = torch.zeros(b, dtype=torch.float32)
    expert = torch.zeros(b, dtype=torch.long)
    compatibility = torch.zeros(b, dtype=torch.float32)
    baseline = torch.zeros(b, max_n, dtype=torch.float32)
    for i, group in enumerate(batch):
        n = len(group["y"])
        normalized = (group["num"] - FEATURE_MEAN) / FEATURE_STD
        num[i, :n] = torch.from_numpy(normalized.astype(np.float32))
        cat[i, :n] = torch.from_numpy(group["cat"].astype(np.int64))
        y[i, :n] = torch.from_numpy(group["y"])
        mask[i, :n] = True
        reward[i] = group["reward"]
        returns[i] = group["return_target"]
        weight[i] = group["weight"]
        expert[i] = group["expert_idx"]
        compatibility[i] = group["deck_compat"]
        baseline[i, :n] = torch.from_numpy(group["num"][:, MOD_A._ML_BASELINE_FLAG_INDEX])
    return {
        "num": num, "cat": cat, "y": y, "mask": mask, "reward": reward,
        "returns": returns, "weight": weight, "expert": expert,
        "compatibility": compatibility, "baseline": baseline,
    }

def make_loader(rows, shuffle, batch_size=None):
    return DataLoader(
        DecisionDataset(rows), batch_size=batch_size or CFG["BATCH_SIZE"], shuffle=shuffle,
        collate_fn=collate_decisions, num_workers=0, pin_memory=torch.cuda.is_available(),
    )

train_loader = make_loader(train_groups, True)
valid_loader = make_loader(valid_groups, False)
test_loader = make_loader(test_groups, False)
target_train_loader = make_loader(target_train_groups, True)
target_valid_loader = make_loader(target_valid_groups, False)

class AgentConditionedOptionPolicy(nn.Module):
    def __init__(self, num_experts):
        super().__init__()
        self.num_experts = num_experts
        self.card_embedding = nn.Embedding(CFG["HASH_BUCKETS"], CFG["CAT_EMBED_DIM"])
        self.expert_embedding = nn.Embedding(num_experts, CFG["EXPERT_EMBED_DIM"])
        option_in = NUM_DIM + CAT_DIM * CFG["CAT_EMBED_DIM"] + CFG["EXPERT_EMBED_DIM"]
        state_in = STATE_NUM_DIM + STATE_CAT_DIM * CFG["CAT_EMBED_DIM"] + CFG["EXPERT_EMBED_DIM"]
        self.fc1 = nn.Linear(option_in, CFG["HIDDEN_DIM"])
        self.fc2 = nn.Linear(CFG["HIDDEN_DIM"], CFG["SECOND_HIDDEN_DIM"])
        self.policy = nn.Linear(CFG["SECOND_HIDDEN_DIM"], 1)
        self.q = nn.Linear(CFG["SECOND_HIDDEN_DIM"], 1)
        self.v1 = nn.Linear(state_in, CFG["VALUE_HIDDEN_DIM"])
        self.v2 = nn.Linear(CFG["VALUE_HIDDEN_DIM"], 96)
        self.value = nn.Linear(96, 1)

    def option_forward(self, num, cat, expert):
        if num.ndim == 2:
            expert_vector = self.expert_embedding(expert).reshape(1, -1).expand(num.shape[0], -1)
            categorical = self.card_embedding(cat).flatten(1)
        else:
            expert_vector = self.expert_embedding(expert)[:, None, :].expand(-1, num.shape[1], -1)
            categorical = self.card_embedding(cat).flatten(2)
        x = torch.cat([num, categorical, expert_vector], dim=-1)
        hidden = F.relu(self.fc1(x))
        hidden = F.relu(self.fc2(hidden))
        return self.policy(hidden).squeeze(-1), self.q(hidden).squeeze(-1)

    def value_forward(self, state_num, state_cat, expert):
        categorical = self.card_embedding(state_cat).flatten(1)
        expert_vector = self.expert_embedding(expert)
        x = torch.cat([state_num, categorical, expert_vector], dim=-1)
        hidden = F.relu(self.v1(x))
        hidden = F.relu(self.v2(hidden))
        return self.value(hidden).squeeze(-1)

TARGET_EXPERT_IDX = CFG["TOP_AGENTS"]
MODEL = AgentConditionedOptionPolicy(CFG["TOP_AGENTS"] + 1).to(DEVICE)
OPTIMIZER = torch.optim.AdamW(MODEL.parameters(), lr=CFG["LEARNING_RATE"], weight_decay=CFG["WEIGHT_DECAY"])

def source_batch_losses(batch, model=MODEL):
    b = {key: value.to(DEVICE, non_blocking=True) for key, value in batch.items()}
    logits, q = model.option_forward(b["num"], b["cat"], b["expert"])
    logits = logits.masked_fill(~b["mask"], -1e9)
    y_norm = b["y"] / b["y"].sum(dim=1, keepdim=True).clamp_min(1.0)
    listwise = -(y_norm * torch.log_softmax(logits, dim=1)).sum(dim=1)
    chosen_score = (logits * y_norm).sum(dim=1)
    nonchosen = logits.masked_fill((b["y"] > 0) | ~b["mask"], -1e9).max(dim=1).values
    has_negative = ((b["y"] <= 0) & b["mask"]).any(dim=1)
    pairwise = torch.where(has_negative, F.relu(0.25 - chosen_score + nonchosen), torch.zeros_like(chosen_score))
    value = model.value_forward(b["num"][:, 0, :STATE_NUM_DIM], b["cat"][:, 0, :STATE_CAT_DIM], b["expert"])
    q_chosen = (q * y_norm).sum(dim=1)
    policy_loss = ((listwise + 0.25 * pairwise) * b["weight"]).mean()
    value_loss = (((value - b["returns"]) ** 2) * b["weight"]).mean()
    q_loss = (((q_chosen - b["returns"]) ** 2) * b["weight"]).mean()
    total = policy_loss + 0.20 * value_loss + 0.35 * q_loss
    top = logits.argmax(dim=1)
    accuracy = (b["y"].gather(1, top[:, None]).squeeze(1) > 0).float().mean()
    return {"total": total, "policy": policy_loss, "value": value_loss, "q": q_loss, "accuracy": accuracy}

@torch.no_grad()
def evaluate_loader(loader, target_expert=False, model=MODEL):
    model.eval()
    totals = Counter(); count = 0
    by_agent = defaultdict(lambda: Counter())
    calibration_bins = [Counter() for _ in range(15)]
    for batch in loader:
        b = {key: value.to(DEVICE, non_blocking=True) for key, value in batch.items()}
        expert = torch.full_like(b["expert"], TARGET_EXPERT_IDX) if target_expert else b["expert"]
        logits, q = model.option_forward(b["num"], b["cat"], expert)
        logits = logits.masked_fill(~b["mask"], -1e9)
        y_norm = b["y"] / b["y"].sum(dim=1, keepdim=True).clamp_min(1.0)
        probabilities = torch.softmax(logits, dim=1)
        nll = -(y_norm * torch.log_softmax(logits, dim=1)).sum(dim=1)
        confidence, top = probabilities.max(dim=1)
        correct = (b["y"].gather(1, top[:, None]).squeeze(1) > 0).float()
        baseline_correct = (((b["baseline"] > 0.5) & (b["y"] > 0) & b["mask"]).any(dim=1)).float()
        value = model.value_forward(b["num"][:, 0, :STATE_NUM_DIM], b["cat"][:, 0, :STATE_CAT_DIM], expert)
        q_chosen = (q * y_norm).sum(dim=1)
        totals["nll"] += float(nll.sum().item())
        totals["accuracy"] += float(correct.sum().item())
        totals["baseline_accuracy"] += float(baseline_correct.sum().item())
        totals["value_mae"] += float((value - b["returns"]).abs().sum().item())
        totals["q_chosen_mae"] += float((q_chosen - b["returns"]).abs().sum().item())
        count += len(correct)
        for conf, hit in zip(confidence.detach().cpu().tolist(), correct.detach().cpu().tolist()):
            bin_index = min(14, int(float(conf) * 15))
            calibration_bins[bin_index]["n"] += 1
            calibration_bins[bin_index]["confidence"] += float(conf)
            calibration_bins[bin_index]["correct"] += float(hit)
        for idx, expert_id in enumerate(b["expert"].detach().cpu().tolist()):
            by_agent[int(expert_id)]["n"] += 1
            by_agent[int(expert_id)]["correct"] += float(correct[idx].item())
            by_agent[int(expert_id)]["baseline_correct"] += float(baseline_correct[idx].item())
    result = {key: value / max(1, count) for key, value in totals.items()}
    result["rows"] = count
    result["ece"] = float(sum(
        (row["n"] / max(1, count)) * abs(row["correct"] / max(1, row["n"]) - row["confidence"] / max(1, row["n"]))
        for row in calibration_bins if row["n"]
    ))
    result["by_expert_accuracy"] = {str(key): value["correct"] / max(1, value["n"]) for key, value in by_agent.items()}
    result["by_expert_baseline_accuracy"] = {str(key): value["baseline_correct"] / max(1, value["n"]) for key, value in by_agent.items()}
    result["by_expert_rows"] = {str(key): int(value["n"]) for key, value in by_agent.items()}
    return result

# Pointwise LightGBM is an audit/feature-importance model, never deployed.
gbdt_summary = {"trained": False}
try:
    from lightgbm import LGBMClassifier
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    def pointwise_rows(source_groups, max_rows, seed):
        rng = random.Random(seed)
        sampled = rng.sample(source_groups, min(len(source_groups), max(1, max_rows // 3)))
        features, labels = [], []
        for group in sampled:
            for row, label in zip(group["num"], group["y"]):
                features.append(row); labels.append(int(label > 0))
                if len(labels) >= max_rows:
                    return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.int8)
        return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.int8)

    X_gbdt, y_gbdt = pointwise_rows(train_groups, CFG["GBDT_MAX_ROWS"], CFG["SEED"])
    X_gbdt_valid, y_gbdt_valid = pointwise_rows(valid_groups, min(75_000, CFG["GBDT_MAX_ROWS"] // 2), CFG["SEED"] + 1)
    teacher = LGBMClassifier(
        n_estimators=CFG["GBDT_ESTIMATORS"], learning_rate=0.04, num_leaves=63,
        max_depth=-1, subsample=0.9, colsample_bytree=0.85, class_weight="balanced",
        force_row_wise=True, verbosity=-1, random_state=CFG["SEED"], n_jobs=-1,
    )
    teacher.fit(X_gbdt, y_gbdt)
    valid_probability = teacher.predict_proba(X_gbdt_valid)[:, 1]
    valid_prediction = (valid_probability >= 0.5).astype(np.int8)
    gbdt_summary = {
        "trained": True, "train_rows": len(y_gbdt), "valid_rows": len(y_gbdt_valid),
        "valid_auc": float(roc_auc_score(y_gbdt_valid, valid_probability)) if len(np.unique(y_gbdt_valid)) == 2 else None,
        "valid_balanced_accuracy": float(balanced_accuracy_score(y_gbdt_valid, valid_prediction)),
        "positive_rate_train": float(y_gbdt.mean()), "positive_rate_valid": float(y_gbdt_valid.mean()),
    }
    with (OUT / "feature_importance.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(["feature", "importance"])
        writer.writerows(zip(MOD_A._ML_NUM_NAMES, teacher.feature_importances_.tolist()))
except Exception as exc:
    gbdt_summary = {"trained": False, "reason": f"{type(exc).__name__}: {exc}"}
(OUT / "gbdt_audit.json").write_text(json.dumps(gbdt_summary, indent=2), encoding="utf-8")

# Locate a prior full-depth checkpoint for exact resume.
CONFIG_FINGERPRINT = sha256_text(json.dumps({
    key: value for key, value in CFG.items()
    if key not in {"SESSION_SOFT_LIMIT_HOURS", "FINAL_EVAL_RESERVE_MINUTES", "RESUME", "REQUIRE_RESUME_CHECKPOINT"}
}, sort_keys=True))

def legacy_bootstrap_prefix_match(checkpoint_fingerprint):
    """Prove that a v3.2 legacy mismatch is only the stochastic bootstrap prefix."""
    if not checkpoint_fingerprint:
        return None
    base = {
        "agents": [(r["agent_id"], r["current_score"], r["modal_deck_hash"]) for r in selected_rows],
        "episodes": sorted(seen_training_episodes),
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
    }
    episode_ids = []
    for count in range(CFG["TARGET_BOOTSTRAP_GAMES"] + 1):
        probe = dict(base)
        probe["target_bootstrap_episodes"] = list(episode_ids)
        if sha256_text(json.dumps(probe, sort_keys=True)) == checkpoint_fingerprint:
            return count
        episode_ids.append(f"exact_v2_bootstrap_{count:06d}")
    return None

RESUME_CHECKPOINT_PATH = None
RESUME_PAYLOAD = None
RESUME_MATCH_MODE = None
RESUME_DIAGNOSTICS = []
if CFG["RESUME"]:
    candidates = []
    for root in search_roots:
        candidates += all_files(root, "latest_checkpoint.pt")
        candidates += all_files(root, "checkpoint_latest.pt")
    candidates = sorted(set(candidates), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    for path in candidates:
        diagnostic = {"path": str(path), "bytes": path.stat().st_size if path.exists() else None}
        try:
            try:
                payload = torch.load(path, map_location="cpu", weights_only=False)
            except TypeError:
                payload = torch.load(path, map_location="cpu")

            strict_expected = {
                "pipeline_version": CFG["PIPELINE_VERSION"],
                "deck_hash": DECK_HASH,
                "feature_schema_hash": FEATURE_SCHEMA_HASH,
                "config_fingerprint": CONFIG_FINGERPRINT,
            }
            strict_mismatches = {
                key: {"checkpoint": payload.get(key), "current": value}
                for key, value in strict_expected.items()
                if payload.get(key) != value
            }
            if strict_mismatches:
                diagnostic.update(status="rejected", reason="strict_fingerprint_mismatch", mismatches=strict_mismatches)
                RESUME_DIAGNOSTICS.append(diagnostic)
                continue

            checkpoint_mean = np.asarray(payload.get("feature_mean", []), dtype=np.float32)
            checkpoint_std = np.asarray(payload.get("feature_std", []), dtype=np.float32)
            normalization_ok = bool(
                checkpoint_mean.shape == FEATURE_MEAN.shape
                and checkpoint_std.shape == FEATURE_STD.shape
                and np.isfinite(checkpoint_mean).all()
                and np.isfinite(checkpoint_std).all()
                and (checkpoint_std > 0).all()
            )
            if not normalization_ok:
                diagnostic.update(status="rejected", reason="invalid_checkpoint_normalization")
                RESUME_DIAGNOSTICS.append(diagnostic)
                continue

            if payload.get("data_fingerprint") == DATA_FINGERPRINT:
                match_mode = "exact_data_fingerprint"
            elif payload.get("source_data_fingerprint") == SOURCE_DATA_FINGERPRINT:
                match_mode = "source_fingerprint_match_bootstrap_refreshed"
            else:
                legacy_games = legacy_bootstrap_prefix_match(payload.get("data_fingerprint"))
                if legacy_games is None:
                    diagnostic.update(
                        status="rejected",
                        reason="data_fingerprint_mismatch",
                        checkpoint_data_fingerprint=payload.get("data_fingerprint"),
                        current_data_fingerprint=DATA_FINGERPRINT,
                        current_source_fingerprint=SOURCE_DATA_FINGERPRINT,
                    )
                    RESUME_DIAGNOSTICS.append(diagnostic)
                    continue
                match_mode = f"legacy_v3_2_source_match_bootstrap_prefix_{legacy_games}"

            RESUME_CHECKPOINT_PATH = path
            RESUME_PAYLOAD = payload
            RESUME_MATCH_MODE = match_mode
            diagnostic.update(
                status="selected", match_mode=match_mode,
                valid_games=int(payload.get("valid_games", 0)),
                attempted_games=int(payload.get("attempted_games", 0)),
            )
            RESUME_DIAGNOSTICS.append(diagnostic)
            break
        except Exception as exc:
            diagnostic.update(status="rejected", reason=f"{type(exc).__name__}: {exc}")
            RESUME_DIAGNOSTICS.append(diagnostic)

    (REPORTS / "resume_diagnostics.json").write_text(
        json.dumps({
            "candidate_count": len(candidates),
            "selected": str(RESUME_CHECKPOINT_PATH) if RESUME_CHECKPOINT_PATH else None,
            "match_mode": RESUME_MATCH_MODE,
            "diagnostics": RESUME_DIAGNOSTICS,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if not candidates:
        input_roots = sorted(str(path) for path in INPUT_ROOT.iterdir()) if INPUT_ROOT.exists() else []
        raise FileNotFoundError(
            "RESUME=True but no latest_checkpoint.pt/checkpoint_latest.pt exists under /kaggle/input. "
            f"Attached input roots: {input_roots}"
        )
    if RESUME_CHECKPOINT_PATH is None:
        summary = [f"{row.get('path')}: {row.get('reason')}" for row in RESUME_DIAGNOSTICS]
        raise RuntimeError(
            "Checkpoint files were found, but none is compatible. "
            f"See {REPORTS / 'resume_diagnostics.json'}. Rejections: {summary}"
        )

    # The resumed model was trained with these exact normalization statistics.
    # Restore them before any DataLoader iteration or simulator rollout.
    FEATURE_MEAN = np.asarray(RESUME_PAYLOAD["feature_mean"], dtype=np.float32)
    FEATURE_STD = np.asarray(RESUME_PAYLOAD["feature_std"], dtype=np.float32)
    with (OUT / "feature_stats.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "feature", "mean", "std"])
        writer.writeheader()
        writer.writerows([
            {"index": index, "feature": name, "mean": float(FEATURE_MEAN[index]), "std": float(FEATURE_STD[index])}
            for index, name in enumerate(MOD_A._ML_NUM_NAMES)
        ])

log_event(
    "model_and_audit_ready", parameters=sum(p.numel() for p in MODEL.parameters()),
    gbdt_trained=gbdt_summary.get("trained", False),
    resume_checkpoint=str(RESUME_CHECKPOINT_PATH) if RESUME_CHECKPOINT_PATH else None,
    resume_match_mode=RESUME_MATCH_MODE,
    resume_candidates=len(RESUME_DIAGNOSTICS),
)

# %% [notebook cell 12]
# 6. Universal BC, preserved source clones, target transfer and held-out calibration
bc_history = []
target_history = []

if RESUME_PAYLOAD is None:
    best_state = cpu_state_dict(MODEL)
    best_valid_nll = float("inf")
    stale = 0
    for epoch in range(1, CFG["BC_EPOCHS"] + 1):
        MODEL.train(); running = Counter(); seen = 0
        for batch in train_loader:
            losses = source_batch_losses(batch)
            OPTIMIZER.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(MODEL.parameters(), CFG["MAX_GRAD_NORM"])
            OPTIMIZER.step()
            batch_size = len(batch["expert"]); seen += batch_size
            for key, value in losses.items():
                running[key] += float(value.item()) * batch_size
        train_metrics = {key: value / max(1, seen) for key, value in running.items()}
        valid_metrics = evaluate_loader(valid_loader, target_expert=False)
        bc_history.append({"epoch": epoch, "train": train_metrics, "valid": valid_metrics})
        print(f"BC {epoch}/{CFG['BC_EPOCHS']} train={train_metrics['total']:.4f} valid_nll={valid_metrics['nll']:.4f} valid_acc={valid_metrics['accuracy']:.4f}")
        if valid_metrics["nll"] < best_valid_nll - 1e-4:
            best_valid_nll = valid_metrics["nll"]
            best_state = cpu_state_dict(MODEL)
            stale = 0
        else:
            stale += 1
            if stale >= CFG["BC_EARLY_STOPPING"]:
                break
    MODEL.load_state_dict(best_state)
    SOURCE_CLONE_STATE = cpu_state_dict(MODEL)
    SOURCE_CLONE_MODEL = copy.deepcopy(MODEL).to(DEVICE).eval()

    # The target expert starts from a rank/deck-weighted expert embedding consensus.
    expert_weights = np.asarray([
        row["effective_target_share"] * row["expert_quality"] * max(0.05, row["deck_similarity_to_v2"] ** 2)
        for row in selected_rows
    ], dtype=np.float32)
    expert_weights /= expert_weights.sum()
    with torch.no_grad():
        source_embeddings = MODEL.expert_embedding.weight[: CFG["TOP_AGENTS"]]
        MODEL.expert_embedding.weight[TARGET_EXPERT_IDX].copy_(
            (source_embeddings * torch.tensor(expert_weights, device=DEVICE)[:, None]).sum(dim=0)
        )

    target_optimizer = torch.optim.AdamW(MODEL.parameters(), lr=CFG["TARGET_LEARNING_RATE"], weight_decay=CFG["WEIGHT_DECAY"])
    best_target_state = cpu_state_dict(MODEL)
    best_target_nll = float("inf")
    stale = 0
    consensus_weights = torch.tensor([
        row["effective_target_share"] * row["expert_quality"] for row in selected_rows
    ], dtype=torch.float32, device=DEVICE)
    consensus_weights /= consensus_weights.sum().clamp_min(1e-8)
    for epoch in range(1, CFG["TARGET_BC_EPOCHS"] + 1):
        MODEL.train(); running = Counter(); seen = 0
        for batch in target_train_loader:
            b = {key: value.to(DEVICE, non_blocking=True) for key, value in batch.items()}
            target_expert = torch.full_like(b["expert"], TARGET_EXPERT_IDX)
            with torch.no_grad():
                batch_size, option_count = b["num"].shape[:2]
                source_count = CFG["TOP_AGENTS"]
                expanded_num = b["num"][:, None].expand(-1, source_count, -1, -1).reshape(batch_size * source_count, option_count, NUM_DIM)
                expanded_cat = b["cat"][:, None].expand(-1, source_count, -1, -1).reshape(batch_size * source_count, option_count, CAT_DIM)
                expanded_experts = torch.arange(source_count, device=DEVICE)[None].expand(batch_size, -1).reshape(-1)
                teacher_logits, _ = SOURCE_CLONE_MODEL.option_forward(expanded_num, expanded_cat, expanded_experts)
                teacher_logits = teacher_logits.reshape(batch_size, source_count, option_count)
                teacher_logits = (teacher_logits * consensus_weights[None, :, None]).sum(dim=1).masked_fill(~b["mask"], -1e9)
                teacher_probs = torch.softmax(teacher_logits / 2.0, dim=1)
            logits, q = MODEL.option_forward(b["num"], b["cat"], target_expert)
            logits = logits.masked_fill(~b["mask"], -1e9)
            y_norm = b["y"] / b["y"].sum(dim=1, keepdim=True).clamp_min(1.0)
            hard_ce = -(y_norm * torch.log_softmax(logits, dim=1)).sum(dim=1)
            distill = -(teacher_probs * torch.log_softmax(logits / 2.0, dim=1)).sum(dim=1) * 4.0
            value = MODEL.value_forward(b["num"][:, 0, :STATE_NUM_DIM], b["cat"][:, 0, :STATE_CAT_DIM], target_expert)
            q_chosen = (q * y_norm).sum(dim=1)
            exact = (b["compatibility"] >= CFG["TARGET_EXACT_SIMILARITY"]).float()
            transfer_multiplier = 1.0 + 2.0 * exact + 0.75 * (b["compatibility"] >= 0.90).float()
            compatibility_weight = b["weight"] * b["compatibility"].pow(2) * transfer_multiplier
            baseline_target = b["baseline"] / b["baseline"].sum(dim=1, keepdim=True).clamp_min(1.0)
            baseline_ce = -(baseline_target * torch.log_softmax(logits, dim=1)).sum(dim=1)
            policy_loss = ((0.70 * hard_ce + 0.20 * distill + 0.10 * baseline_ce) * compatibility_weight).mean()
            value_loss = (((value - b["returns"]) ** 2) * compatibility_weight).mean()
            q_aux_loss = (((q_chosen - b["returns"]) ** 2) * compatibility_weight).mean()
            loss = policy_loss + 0.20 * value_loss + 0.35 * q_aux_loss
            target_optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(MODEL.parameters(), CFG["MAX_GRAD_NORM"])
            target_optimizer.step()
            seen += batch_size
            running["loss"] += float(loss.item()) * batch_size
            running["policy"] += float(policy_loss.item()) * batch_size
        train_metrics = {key: value / max(1, seen) for key, value in running.items()}
        valid_metrics = evaluate_loader(target_valid_loader, target_expert=True)
        target_history.append({"epoch": epoch, "train": train_metrics, "valid": valid_metrics})
        print(f"Target BC {epoch}/{CFG['TARGET_BC_EPOCHS']} valid_nll={valid_metrics['nll']:.4f} valid_acc={valid_metrics['accuracy']:.4f}")
        if valid_metrics["nll"] < best_target_nll - 1e-4:
            best_target_nll = valid_metrics["nll"]
            best_target_state = cpu_state_dict(MODEL); stale = 0
        else:
            stale += 1
            if stale >= CFG["BC_EARLY_STOPPING"]:
                break
    MODEL.load_state_dict(best_target_state)
    FROZEN_BC = copy.deepcopy(MODEL).to(DEVICE).eval()
    BC_STATE = cpu_state_dict(FROZEN_BC)
    OPTIMIZER = torch.optim.AdamW(MODEL.parameters(), lr=3e-5, weight_decay=CFG["WEIGHT_DECAY"])
else:
    MODEL.load_state_dict(RESUME_PAYLOAD["model_state"])
    FROZEN_BC = AgentConditionedOptionPolicy(CFG["TOP_AGENTS"] + 1).to(DEVICE)
    FROZEN_BC.load_state_dict(RESUME_PAYLOAD["frozen_bc_state"]); FROZEN_BC.eval()
    BC_STATE = cpu_state_dict(FROZEN_BC)
    SOURCE_CLONE_STATE = RESUME_PAYLOAD["source_clone_state"]
    SOURCE_CLONE_MODEL = AgentConditionedOptionPolicy(CFG["TOP_AGENTS"] + 1).to(DEVICE)
    SOURCE_CLONE_MODEL.load_state_dict(SOURCE_CLONE_STATE); SOURCE_CLONE_MODEL.eval()
    OPTIMIZER = torch.optim.AdamW(MODEL.parameters(), lr=3e-5, weight_decay=CFG["WEIGHT_DECAY"])
    try:
        OPTIMIZER.load_state_dict(RESUME_PAYLOAD["optimizer_state"])
    except Exception:
        pass
    bc_history = [{"resume": True, "checkpoint": str(RESUME_CHECKPOINT_PATH)}]

source_valid_metrics = evaluate_loader(valid_loader, target_expert=False, model=SOURCE_CLONE_MODEL)
source_test_metrics = evaluate_loader(test_loader, target_expert=False, model=SOURCE_CLONE_MODEL)
target_valid_metrics = evaluate_loader(target_valid_loader, target_expert=True, model=FROZEN_BC)
target_test_metrics = evaluate_loader(make_loader(target_test_groups, False), target_expert=True, model=FROZEN_BC)

clone_qualified = []
clone_candidates = []
for row in selected_rows:
    key = str(row["expert_index"])
    valid_accuracy = source_valid_metrics.get("by_expert_accuracy", {}).get(key, 0.0)
    test_accuracy = source_test_metrics.get("by_expert_accuracy", {}).get(key, 0.0)
    valid_baseline = source_valid_metrics.get("by_expert_baseline_accuracy", {}).get(key, 0.0)
    test_baseline = source_test_metrics.get("by_expert_baseline_accuracy", {}).get(key, 0.0)
    accuracy = min(valid_accuracy, test_accuracy)
    baseline_accuracy = max(valid_baseline, test_baseline)
    lift = accuracy - baseline_accuracy
    row.update({
        "clone_valid_accuracy": valid_accuracy, "clone_test_accuracy": test_accuracy,
        "clone_baseline_accuracy": baseline_accuracy, "clone_accuracy_lift": lift,
        "clone_holdout_rows": source_test_metrics.get("by_expert_rows", {}).get(key, 0),
        "clone_quality_score": accuracy + 0.25 * max(-0.05, lift) + 0.02 * row.get("decision_coverage", 1.0),
        "clone_strict_qualified": bool(accuracy >= CFG["BC_MIN_CLONE_TOP1"] and lift >= CFG["BC_MIN_CLONE_LIFT"]),
    })
    if agent_decks.get(row["agent_id"]):
        clone_candidates.append(row)
        if row["clone_strict_qualified"]:
            clone_qualified.append(row["agent_id"])

clone_candidates.sort(key=lambda row: (row["clone_strict_qualified"], row["clone_quality_score"], -row["rank"]), reverse=True)
league_rows = clone_candidates[: CFG["BC_MAX_LEAGUE_CLONES"]]
CLONE_LEAGUE_DEGRADED = len(league_rows) < CFG["BC_MIN_LEAGUE_CLONES"]
if CLONE_LEAGUE_DEGRADED:
    log_event(
        "clone_league_degraded", available=len(league_rows), target=CFG["BC_MIN_LEAGUE_CLONES"],
        action="continue_with_available_clones_plus_exact_v2_and_baselines",
    )
clone_league = [row["agent_id"] for row in league_rows]
for row in selected_rows:
    row["clone_league_selected"] = row["agent_id"] in clone_league
with (OUT / "top10_agents.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(selected_rows[0])); writer.writeheader(); writer.writerows(selected_rows)

context_rows = []
target_valid_by_context = defaultdict(list)
for group in target_valid_groups:
    target_valid_by_context[group["context"]].append(group)
for context, rows in sorted(target_valid_by_context.items(), key=lambda item: len(item[1]), reverse=True)[:20]:
    metrics = evaluate_loader(make_loader(rows, False), target_expert=True, model=FROZEN_BC)
    context_rows.append({"context": context, "decisions": len(rows), "accuracy": metrics["accuracy"], "nll": metrics["nll"], "ece": metrics["ece"]})
if context_rows:
    with (OUT / "bc_context_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(context_rows[0])); writer.writeheader(); writer.writerows(context_rows)

@torch.no_grad()
def runtime_validation_row(group, model_obj, temperature):
    raw_num = group["num"]
    num = torch.from_numpy(((raw_num - FEATURE_MEAN) / FEATURE_STD).astype(np.float32)).to(DEVICE)
    cat = torch.from_numpy(group["cat"].astype(np.int64)).to(DEVICE)
    expert = torch.tensor(TARGET_EXPERT_IDX, device=DEVICE, dtype=torch.long)
    policy, q = model_obj.option_forward(num, cat, expert)
    baseline = torch.from_numpy(raw_num[:, MOD_A._ML_BASELINE_FLAG_INDEX]).to(DEVICE)
    scores = policy + CFG["Q_COEF"] * q + CFG["BASELINE_BONUS"] * baseline
    calibrated = scores / temperature
    probs = torch.softmax(calibrated, dim=0).detach().cpu().numpy()
    values = calibrated.detach().cpu().numpy()
    baseline_set = set(np.flatnonzero(raw_num[:, MOD_A._ML_BASELINE_FLAG_INDEX] > 0.5).tolist())
    truth_set = set(np.flatnonzero(group["y"] > 0).tolist())
    k = len(baseline_set)
    if k < 1 or k > len(values) or len(truth_set) != k:
        return None
    order = np.argsort(-values)
    candidate_set = set(order[:k].tolist())
    return {
        "context": group["context"], "confidence": float(probs[list(candidate_set)].sum()),
        "margin": float(values[order[k - 1]] - values[order[k]]) if k < len(order) else 1.0,
        "override": candidate_set != baseline_set, "candidate_correct": candidate_set == truth_set,
        "baseline_correct": baseline_set == truth_set,
    }

@torch.no_grad()
def calibration_nll(model_obj, groups_for_fit, temperature):
    total = 0.0; count = 0
    for group in groups_for_fit:
        raw_num = group["num"]
        num = torch.from_numpy(((raw_num - FEATURE_MEAN) / FEATURE_STD).astype(np.float32)).to(DEVICE)
        cat = torch.from_numpy(group["cat"].astype(np.int64)).to(DEVICE)
        expert = torch.tensor(TARGET_EXPERT_IDX, device=DEVICE, dtype=torch.long)
        policy, q = model_obj.option_forward(num, cat, expert)
        baseline = torch.from_numpy(raw_num[:, MOD_A._ML_BASELINE_FLAG_INDEX]).to(DEVICE)
        logits = (policy + CFG["Q_COEF"] * q + CFG["BASELINE_BONUS"] * baseline) / temperature
        target = torch.from_numpy(group["y"]).to(DEVICE); target = target / target.sum().clamp_min(1.0)
        total += float((-(target * torch.log_softmax(logits, dim=0)).sum()).item()); count += 1
    return total / max(1, count)

def choose_runtime_gate(rows):
    if not rows:
        return {"enabled": False, "confidence": 1.01, "margin": 999.0, "support": 0, "override_precision": 0.0, "lift": 0.0}
    baseline_accuracy = float(np.mean([row["baseline_correct"] for row in rows]))
    best = None
    min_support = min(CFG["BC_MIN_CONTEXT_SUPPORT"], max(30, len(rows) // 20))
    for confidence in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        for margin in (0.00, 0.02, 0.04, 0.07, 0.10, 0.15, 0.25):
            overrides = [r for r in rows if r["override"] and r["confidence"] >= confidence and r["margin"] >= margin]
            if len(overrides) < min_support:
                continue
            precision = float(np.mean([r["candidate_correct"] for r in overrides]))
            deployed = float(np.mean([
                r["candidate_correct"] if r["override"] and r["confidence"] >= confidence and r["margin"] >= margin else r["baseline_correct"]
                for r in rows
            ]))
            lift = deployed - baseline_accuracy
            if precision < CFG["BC_MIN_OVERRIDE_PRECISION"] or lift < CFG["BC_MIN_OVERRIDE_LIFT"]:
                continue
            key = (deployed, precision, len(overrides), -confidence, -margin)
            gate = {"enabled": True, "confidence": confidence, "margin": margin, "support": len(overrides),
                    "override_precision": precision, "lift": lift, "baseline_accuracy": baseline_accuracy, "deployed_accuracy": deployed}
            if best is None or key > best[0]:
                best = (key, gate)
    return best[1] if best else {"enabled": False, "confidence": 1.01, "margin": 999.0, "support": 0,
                                 "override_precision": 0.0, "lift": 0.0, "baseline_accuracy": baseline_accuracy}

def evaluate_runtime_calibration(model_obj, groups_for_test, calibration):
    rows = [row for row in (runtime_validation_row(group, model_obj, calibration["temperature"]) for group in groups_for_test) if row]
    applied = []
    deployed_correct = []
    for row in rows:
        gate = calibration["contexts"].get(row["context"], calibration["global"])
        use_candidate = bool(gate.get("enabled", False) and row["confidence"] >= gate["confidence"] and row["margin"] >= gate["margin"])
        deployed_correct.append(row["candidate_correct"] if use_candidate else row["baseline_correct"])
        if use_candidate and row["override"]:
            applied.append(row)
    baseline_accuracy = float(np.mean([row["baseline_correct"] for row in rows])) if rows else 0.0
    deployed_accuracy = float(np.mean(deployed_correct)) if rows else 0.0
    precision = float(np.mean([row["candidate_correct"] for row in applied])) if applied else 0.0
    min_support = min(CFG["BC_MIN_CONTEXT_SUPPORT"], max(30, len(rows) // 50))
    passed = bool(
        len(applied) >= min_support and precision >= CFG["BC_MIN_OVERRIDE_PRECISION"]
        and deployed_accuracy - baseline_accuracy >= CFG["BC_MIN_OVERRIDE_LIFT"]
    )
    return {"rows": len(rows), "override_support": len(applied), "override_precision": precision,
            "baseline_accuracy": baseline_accuracy, "deployed_accuracy": deployed_accuracy,
            "lift": deployed_accuracy - baseline_accuracy, "minimum_support": min_support, "passed": passed}

def fit_runtime_calibration(model_obj, fit_groups, heldout_groups):
    fit_sample = sorted(fit_groups, key=lambda g: hashlib.sha1(g["decision_id"].encode()).hexdigest())[: CFG["CALIBRATION_FIT_ROWS"]]
    heldout_sample = sorted(heldout_groups, key=lambda g: hashlib.sha1(g["decision_id"].encode()).hexdigest())[: CFG["CALIBRATION_TEST_ROWS"]]
    temperatures = (0.70, 0.85, 1.00, 1.20, 1.50, 2.00)
    temperature_scores = [(calibration_nll(model_obj, fit_sample[:5_000], temperature), temperature) for temperature in temperatures]
    temperature = min(temperature_scores)[1]
    fit_rows = [row for row in (runtime_validation_row(group, model_obj, temperature) for group in fit_sample) if row]
    global_gate = choose_runtime_gate(fit_rows)
    rows_by_context = defaultdict(list)
    for row in fit_rows:
        rows_by_context[row["context"]].append(row)
    context_gates = {}
    for context, rows in rows_by_context.items():
        if len(rows) >= CFG["BC_MIN_CONTEXT_SUPPORT"]:
            gate = choose_runtime_gate(rows)
            if gate["enabled"]:
                context_gates[context] = gate
    calibration = {"temperature": temperature, "global": global_gate, "contexts": context_gates,
                   "fit_rows": len(fit_rows), "temperature_scores": temperature_scores,
                   "fit_split": "target_valid", "heldout_split": "target_test"}
    calibration["heldout"] = evaluate_runtime_calibration(model_obj, heldout_sample, calibration)
    calibration["passed"] = calibration["heldout"]["passed"]
    return calibration

RUNTIME_CALIBRATION = fit_runtime_calibration(FROZEN_BC, target_valid_groups, target_test_groups)
GLOBAL_RUNTIME_GATE = RUNTIME_CALIBRATION["global"]
CONTEXT_RUNTIME_GATES = RUNTIME_CALIBRATION["contexts"]
CALIBRATION_GATE_PASSED = RUNTIME_CALIBRATION["passed"]
target_accuracy_gate = min(target_valid_metrics.get("accuracy", 0.0), target_test_metrics.get("accuracy", 0.0))
BC_GATE_PASSED = target_accuracy_gate >= CFG["BC_MIN_TARGET_TOP1"] and CALIBRATION_GATE_PASSED
bc_report = {
    "resumed": RESUME_PAYLOAD is not None, "universal_history": bc_history, "target_history": target_history,
    "source_valid": source_valid_metrics, "source_test": source_test_metrics,
    "target_valid": target_valid_metrics, "target_test": target_test_metrics,
    "strict_qualified_opponent_clones": clone_qualified, "pfsp_proxy_league": clone_league,
    "pfsp_proxy_league_degraded": CLONE_LEAGUE_DEGRADED,
    "target_accuracy_gate_value": target_accuracy_gate, "gate_threshold": CFG["BC_MIN_TARGET_TOP1"],
    "runtime_calibration": RUNTIME_CALIBRATION, "calibration_gate_passed": CALIBRATION_GATE_PASSED,
    "gate_passed": BC_GATE_PASSED,
}
(OUT / "bc_metrics.json").write_text(json.dumps(bc_report, indent=2), encoding="utf-8")
(OUT / "runtime_calibration.json").write_text(json.dumps(RUNTIME_CALIBRATION, indent=2, ensure_ascii=False), encoding="utf-8")
torch.save({"model_state": BC_STATE, "source_clone_state": SOURCE_CLONE_STATE,
            "feature_mean": FEATURE_MEAN, "feature_std": FEATURE_STD}, MODELS / "bc_student.pt")
if CFG["STRICT_BC_GATE"] and not BC_GATE_PASSED:
    raise RuntimeError(
        f"BC gate fail: target_valid={target_valid_metrics.get('accuracy', 0):.4f}, "
        f"target_test={target_test_metrics.get('accuracy', 0):.4f}, heldout_calibration={CALIBRATION_GATE_PASSED}. PPO stopped."
    )
log_event(
    "bc_gate", passed=BC_GATE_PASSED, target_valid_accuracy=round(target_valid_metrics.get("accuracy", 0.0), 4),
    target_test_accuracy=round(target_test_metrics.get("accuracy", 0.0), 4), heldout_calibration=CALIBRATION_GATE_PASSED,
    strict_clones=len(clone_qualified), league_clones=len(clone_league),
    source_test_accuracy=round(source_test_metrics.get("accuracy", 0.0), 4), resumed=RESUME_PAYLOAD is not None,
)

# %% [notebook cell 14]
# 7. Failure taxonomy and descriptive frozen-policy disagreement audit
NUM_INDEX = {name: index for index, name in enumerate(MOD_A._ML_NUM_NAMES)}
FAILURE_LIMIT = 5_000

def failure_tags_from_group(group):
    nums = group["num"]
    chosen = np.flatnonzero(group["y"] > 0)
    chosen_rows = nums[chosen] if len(chosen) else nums[:1]
    row = chosen_rows.mean(axis=0)
    tags = []
    attack_available = bool((nums[:, NUM_INDEX["has_attack"]] > 0.5).any())
    chosen_attack = bool((chosen_rows[:, NUM_INDEX["has_attack"]] > 0.5).any())
    if attack_available and not chosen_attack:
        tags.append("F02_attackless_turn_after_attack_available")
    if row[NUM_INDEX["own_backup_ready"]] < 0.5:
        tags.append("F03_no_backup_attacker")
    if row[NUM_INDEX["bench_diff"]] < -0.20:
        tags.append("F04_bench_collapse")
    if row[NUM_INDEX["hand_diff"]] < -0.15:
        tags.append("F05_hand_or_resource_deficit")
    best_engine = float(nums[:, NUM_INDEX["target_engine_proxy"]].max())
    if best_engine - float(row[NUM_INDEX["target_engine_proxy"]]) > 0.30:
        tags.append("F07_engine_target_not_removed")
    if group.get("opponent_archetype") == "alakazam":
        tags.append("F13_matchup_alakazam")
    if group.get("opponent_archetype") == "dragapult_cynthia":
        tags.append("F14_matchup_dragapult_cynthia")
    if row[NUM_INDEX["own_deck_count"]] < 0.12:
        tags.append("F12_deck_out_risk")
    return tags or ["F00_unclassified_loss"]

@torch.no_grad()
def frozen_policy_disagreement(group, target_expert=False):
    num = torch.from_numpy(((group["num"] - FEATURE_MEAN) / FEATURE_STD).astype(np.float32)).to(DEVICE)
    cat = torch.from_numpy(group["cat"].astype(np.int64)).to(DEVICE)
    expert_id = TARGET_EXPERT_IDX if target_expert else int(group["expert_idx"])
    expert = torch.tensor(expert_id, device=DEVICE, dtype=torch.long)
    model_obj = FROZEN_BC if target_expert else SOURCE_CLONE_MODEL
    policy, _ = model_obj.option_forward(num, cat, expert)
    baseline = torch.from_numpy(group["num"][:, MOD_A._ML_BASELINE_FLAG_INDEX]).to(DEVICE)
    scores = policy + CFG["BASELINE_BONUS"] * baseline
    chosen = np.flatnonzero(group["y"] > 0)
    k = max(1, len(chosen))
    best = torch.argsort(scores, descending=True)[:k].detach().cpu().tolist()
    chosen_tensor = torch.tensor(chosen.tolist() or [0], dtype=torch.long, device=DEVICE)
    best_tensor = torch.tensor(best, dtype=torch.long, device=DEVICE)
    margin = float(scores[best_tensor].mean().sub(scores[chosen_tensor].mean()).item())
    return best, margin

failure_rows = []
loss_groups = [group for group in groups if group["reward"] < 0]
rng = random.Random(CFG["SEED"] + 17)
for group in rng.sample(loss_groups, min(len(loss_groups), FAILURE_LIMIT)):
    best, margin = frozen_policy_disagreement(group, target_expert=group["deck_compat"] >= CFG["TARGET_COMPAT_MIN"])
    chosen = np.flatnonzero(group["y"] > 0).tolist()
    failure_rows.append({
        "source": "official_top10_loss", "episode_id": group["episode_id"], "decision_id": group["decision_id"],
        "agent_id": group["agent_id"], "opponent_archetype": group["opponent_archetype"],
        "chosen_indices": "|".join(map(str, chosen)), "policy_best_indices": "|".join(map(str, best)),
        "policy_disagreement_margin": margin, "tags": "|".join(failure_tags_from_group(group)),
        "diagnostic_method": "frozen_bc_policy_disagreement_descriptive_only",
    })

# Optional own v2/v4 logs refine archetype priorities. They are not treated as reproducible simulator seeds.
own_replay_files = []
for root in search_roots:
    for replay_path in all_files(root, "*.json"):
        normalized = str(replay_path).lower().replace("\\", "/")
        if any(token in normalized for token in ("/logs/v2/", "/logs/v4/", "logs-v2", "logs-v4", "own-replay")):
            own_replay_files.append(replay_path)
own_feature_modules = [new_profile_module(f"own_log_feature_seat_{seat}", "a") for seat in range(2)]
own_seen = set()
own_loss_count = Counter()
for replay_path in own_replay_files:
    for ep in read_episode_file(replay_path):
        episode_id = episode_id_of(ep, replay_path.stem)
        if (str(replay_path), episode_id) in own_seen or not episode_is_valid(ep):
            continue
        own_seen.add((str(replay_path), episode_id))
        for module in own_feature_modules:
            reset_feature_module(module)
        decks = episode_decks(ep); rewards = final_rewards(ep)
        version = "v4" if "v4" in str(replay_path).lower() else "v2"
        for agent_index in range(2):
            if deck_similarity(decks[agent_index], SELECTED_DECK) < 0.98 or rewards[agent_index] >= 0:
                continue
            own_loss_count[version] += 1
            feature_module = own_feature_modules[agent_index]
            decision_candidates = []
            for step_index, step in enumerate(ep.get("steps") or []):
                if not isinstance(step, list) or agent_index >= len(step):
                    continue
                state = step[agent_index]
                if not isinstance(state, dict) or not isinstance(state.get("observation"), dict):
                    continue
                action = state.get("action")
                if action is None or (isinstance(action, list) and len(action) == 60):
                    continue
                chosen = action if isinstance(action, list) else [action]
                try:
                    baseline_action = feature_module.agent(state["observation"])
                    obs = feature_module.to_observation_class(state["observation"])
                    if obs.select is None or not obs.select.option:
                        continue
                    num_rows, cat_rows = [], []
                    for option_index, option in enumerate(obs.select.option):
                        nums, cats = feature_module._ml_features(obs, option, option_index in baseline_action)
                        num_rows.append(nums); cat_rows.append(cats)
                    chosen = sorted({int(x) for x in chosen if 0 <= int(x) < len(num_rows)})
                    if not chosen:
                        continue
                    y = np.zeros(len(num_rows), dtype=np.float32); y[chosen] = 1.0
                    proxy_group = {
                        "num": np.asarray(num_rows, dtype=np.float32), "cat": np.asarray(cat_rows, dtype=np.int64),
                        "y": y, "expert_idx": TARGET_EXPERT_IDX, "deck_compat": 1.0,
                        "opponent_archetype": classify_deck(decks[1 - agent_index]),
                    }
                    tags = failure_tags_from_group(proxy_group)
                    if tags != ["F00_unclassified_loss"]:
                        decision_candidates.append((step_index, proxy_group, tags))
                except Exception:
                    continue
            for step_index, proxy_group, tags in decision_candidates[-25:]:
                best, margin = frozen_policy_disagreement(proxy_group, target_expert=True)
                chosen = np.flatnonzero(proxy_group["y"] > 0).tolist()
                failure_rows.append({
                    "source": f"own_{version}_loss", "episode_id": episode_id,
                    "decision_id": f"{episode_id}:{agent_index}:{step_index}", "agent_id": "Haramball forever!",
                    "opponent_archetype": proxy_group["opponent_archetype"],
                    "chosen_indices": "|".join(map(str, chosen)), "policy_best_indices": "|".join(map(str, best)),
                    "policy_disagreement_margin": margin, "tags": "|".join(tags),
                    "diagnostic_method": "frozen_bc_policy_disagreement_descriptive_only",
                })

failure_counts = Counter()
failure_archetype_counts = Counter()
for row in failure_rows:
    for tag in row["tags"].split("|"):
        failure_counts[tag] += 1
        if tag != "F00_unclassified_loss":
            failure_archetype_counts[row.get("opponent_archetype", "unknown")] += 1
max_archetype_failures = max(failure_archetype_counts.values(), default=1)
FAILURE_ARCHETYPE_PRIORITY = {
    archetype: 1.0 + 1.5 * count / max_archetype_failures for archetype, count in failure_archetype_counts.items()
}
with (OUT / "failure_cases.csv").open("w", newline="", encoding="utf-8") as f:
    fieldnames = list(failure_rows[0]) if failure_rows else ["source", "episode_id", "tags"]
    writer = csv.DictWriter(f, fieldnames=fieldnames); writer.writeheader(); writer.writerows(failure_rows)
failure_summary = {
    "cases": len(failure_rows), "official_top10_loss_groups": len(loss_groups),
    "own_replay_files": len(own_replay_files), "own_loss_episodes": dict(own_loss_count),
    "tag_counts": dict(failure_counts), "archetype_priority": FAILURE_ARCHETYPE_PRIORITY,
    "priority": ["F13_matchup_alakazam", "F02_attackless_turn_after_attack_available", "F03_no_backup_attacker", "F04_bench_collapse", "F05_hand_or_resource_deficit"],
    "limitation": "Frozen-policy disagreement is descriptive, not a counterfactual Q estimate. Exact replay scenarios are created only from seeded on-policy PPO losses.",
}
(OUT / "failure_summary.json").write_text(json.dumps(failure_summary, indent=2, ensure_ascii=False), encoding="utf-8")
log_event("failure_bank_ready", cases=len(failure_rows), own_v2_losses=own_loss_count["v2"], own_v4_losses=own_loss_count["v4"], top_tags=failure_counts.most_common(5))

# %% [notebook cell 16]
# 8. Local simulator, calibrated policies and source-clone PFSP league
from cg.game import battle_finish, battle_select, battle_start

def reset_module_state(module):
    reset_feature_module(module)

def potential_from_raw(raw_num):
    value = (
        0.35 * raw_num[NUM_INDEX["prize_diff"]]
        + 0.12 * raw_num[NUM_INDEX["hand_diff"]]
        + 0.15 * raw_num[NUM_INDEX["bench_diff"]]
        + 0.18 * (raw_num[NUM_INDEX["own_backup_ready"]] - raw_num[NUM_INDEX["opp_backup_ready"]])
        + 0.10 * (raw_num[NUM_INDEX["own_board_energy"]] - raw_num[NUM_INDEX["opp_board_energy"]])
        + 0.10 * (raw_num[NUM_INDEX["own_ready_attackers"]] - raw_num[NUM_INDEX["opp_ready_attackers"]])
    )
    return float(np.clip(value, -1.0, 1.0))

def gate_for_observation(obs, calibration):
    context = str(getattr(obs.select, "context", "unknown"))
    return calibration["contexts"].get(context, calibration["global"])

def sample_plackett_luce(logits, k):
    available = torch.ones_like(logits, dtype=torch.bool)
    order = []
    logp = torch.zeros((), dtype=logits.dtype, device=logits.device)
    entropy = torch.zeros((), dtype=logits.dtype, device=logits.device)
    for _ in range(k):
        step_logits = logits.masked_fill(~available, -1e9)
        distribution = torch.distributions.Categorical(logits=step_logits)
        selected = distribution.sample()
        order.append(int(selected.item()))
        logp = logp + distribution.log_prob(selected)
        entropy = entropy + distribution.entropy()
        available[selected] = False
    return order, logp, entropy

def model_action(module, model_obj, obs_dict, deck, expert_idx, recorder=None, stochastic=False,
                 gated=False, anchor_agent=None, calibration=None):
    calibration = calibration or RUNTIME_CALIBRATION
    obs = module.to_observation_class(obs_dict)
    if obs.select is None:
        reset_module_state(module)
        return list(deck)
    base = module.agent(obs_dict)
    n = len(obs.select.option or [])
    k = len(base) if isinstance(base, list) else 0
    if n == 0 or k < int(obs.select.minCount) or k > int(obs.select.maxCount) or k < 1 or k > n:
        return base
    try:
        num_rows, cat_rows = [], []
        for option_index, option in enumerate(obs.select.option):
            nums, cats = module._ml_features(obs, option, option_index in base)
            num_rows.append(nums); cat_rows.append(cats)
        raw_num = np.asarray(num_rows, dtype=np.float32)
        raw_cat = np.asarray(cat_rows, dtype=np.int64)
        normalized = (raw_num - FEATURE_MEAN) / FEATURE_STD
        num = torch.from_numpy(normalized.astype(np.float32)).to(DEVICE)
        cat = torch.from_numpy(raw_cat).to(DEVICE)
        expert = torch.tensor(int(expert_idx), device=DEVICE, dtype=torch.long)
        with torch.no_grad():
            policy, q = model_obj.option_forward(num, cat, expert)
            value = model_obj.value_forward(num[0, :STATE_NUM_DIM][None], cat[0, :STATE_CAT_DIM][None], expert[None]).squeeze(0)
            baseline_indicator = torch.from_numpy(raw_num[:, MOD_A._ML_BASELINE_FLAG_INDEX]).to(DEVICE)
            combined = policy + CFG["Q_COEF"] * q + CFG["BASELINE_BONUS"] * baseline_indicator
            calibrated = combined / calibration["temperature"]
            probabilities = torch.softmax(calibrated, dim=0)
            deterministic_order = torch.argsort(calibrated, descending=True)
            if stochastic:
                chosen_order, logp, _ = sample_plackett_luce(calibrated, k)
                chosen_indices = list(chosen_order)
            else:
                chosen_order = [int(x) for x in deterministic_order[:k].tolist()]
                chosen_indices = sorted(chosen_order)
                logp = torch.zeros((), dtype=calibrated.dtype, device=calibrated.device)
            selected_probability = float(probabilities[chosen_order].sum().item())
            margin = float((calibrated[deterministic_order[k - 1]] - calibrated[deterministic_order[k]]).item()) if k < n else 1.0
            gate = gate_for_observation(obs, calibration)
            if gated and (not gate.get("enabled", False) or selected_probability < gate["confidence"] or margin < gate["margin"]):
                chosen_indices = sorted(int(x) for x in base)
        if recorder is not None:
            anchor = np.zeros(n, dtype=np.float32)
            if anchor_agent is not None:
                try:
                    anchor_action = anchor_agent(obs_dict)
                    for index in anchor_action if isinstance(anchor_action, list) else []:
                        if 0 <= int(index) < n:
                            anchor[int(index)] = 1.0
                except Exception:
                    pass
            recorder.append({
                "num": normalized.astype(np.float32), "cat": raw_cat,
                "raw_state": raw_num[0, :STATE_NUM_DIM].copy(), "chosen_order": list(chosen_order),
                "selection_count": k, "old_logp": float(logp.item()), "old_value": float(value.item()),
                "baseline": raw_num[:, MOD_A._ML_BASELINE_FLAG_INDEX].astype(np.float32),
                "anchor": anchor, "phi": potential_from_raw(raw_num[0]),
                "env_step": int(obs_dict.get("step", 0)) if isinstance(obs_dict, dict) else 0,
                "attack_available": bool((raw_num[:, NUM_INDEX["has_attack"]] > 0.5).any()),
                "chosen_attack": bool((raw_num[chosen_order, NUM_INDEX["has_attack"]] > 0.5).any()),
            })
        return chosen_indices
    except Exception:
        return base

def random_agent_factory(module, deck):
    def agent(obs_dict):
        obs = module.to_observation_class(obs_dict)
        if obs.select is None:
            reset_module_state(module); return list(deck)
        n = len(obs.select.option)
        if n == 0:
            return []
        k = min(max(int(obs.select.minCount), int(obs.select.maxCount)), n)
        return random.sample(range(n), k)
    agent._reset = lambda: reset_module_state(module)
    return agent

def baseline_agent_factory(module, deck):
    def agent(obs_dict):
        obs = module.to_observation_class(obs_dict)
        if obs.select is None:
            reset_module_state(module); return list(deck)
        return module.agent(obs_dict)
    agent._reset = lambda: reset_module_state(module)
    return agent

def learned_agent_factory(module, model_obj, deck, expert_idx, gated=True, calibration=None):
    def learned(obs):
        return model_action(module, model_obj, obs, deck, expert_idx, stochastic=False, gated=gated, calibration=calibration)
    learned._reset = lambda: reset_module_state(module)
    return learned

def external_agent_factory(module, callable_agent):
    def wrapped(obs):
        return callable_agent(obs)
    wrapped._reset = lambda: reset_module_state(module)
    return wrapped

def play_direct(agent0, deck0, agent1, deck1, trace=False, seed=None):
    obs = None; trace_rows = []
    for participant in (agent0, agent1):
        try:
            reset = getattr(participant, "_reset", None)
            if callable(reset):
                reset()
        except Exception:
            pass
    if seed is not None:
        random.seed(seed); np.random.seed(seed % (2 ** 32 - 1)); torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    try:
        obs, start_data = battle_start(list(deck0), list(deck1))
        if obs is None:
            return None, 0, f"battle_start_failed:{getattr(start_data, 'errorType', 'unknown')}", trace_rows
        for step in range(CFG["MAX_GAME_STEPS"] + 1):
            observation = MOD_A.to_observation_class(obs)
            if observation.current.result >= 0:
                return int(observation.current.result), step, "", trace_rows
            player_index = int(observation.current.yourIndex)
            action = (agent0 if player_index == 0 else agent1)(obs)
            if trace:
                trace_rows.append({"step": step, "player": player_index, "action": list(action)})
            obs = battle_select(action)
        return None, CFG["MAX_GAME_STEPS"], "max_steps", trace_rows
    except Exception as exc:
        return None, 0, f"{type(exc).__name__}:{exc}", trace_rows
    finally:
        if obs is not None:
            try:
                battle_finish()
            except Exception:
                pass

MOD_BASE_A = new_profile_module("league_base_a", "a")
MOD_BASE_B = new_profile_module("league_base_b", "b")
opponent_specs = {
    "baseline_a": {"category": "specialist", "agent": baseline_agent_factory(MOD_BASE_A, DECK_A), "deck": DECK_A,
                   "archetype": classify_deck(DECK_A), "base_share": 0.05, "failure_priority": 1.0},
    "baseline_b": {"category": "specialist", "agent": baseline_agent_factory(MOD_BASE_B, DECK_B), "deck": DECK_B,
                   "archetype": classify_deck(DECK_B), "base_share": 0.05, "failure_priority": 1.2},
}
MOD_RANDOM = new_profile_module("league_random", "a")
opponent_specs["official_random"] = {
    "category": "random", "agent": random_agent_factory(MOD_RANDOM, DECK_A), "deck": DECK_A,
    "archetype": "random", "base_share": 0.05, "failure_priority": 0.5,
}
MOD_FROZEN_TARGET = new_profile_module("league_frozen_target", "a")
opponent_specs["frozen_bc_target"] = {
    "category": "champion", "agent": learned_agent_factory(MOD_FROZEN_TARGET, FROZEN_BC, SELECTED_DECK, TARGET_EXPERT_IDX,
                                                              gated=True, calibration=RUNTIME_CALIBRATION),
    "deck": SELECTED_DECK, "archetype": classify_deck(SELECTED_DECK), "base_share": 0.20, "failure_priority": 1.0,
}

# Source experts are immutable universal-BC proxies, never target-fine-tuned weights.
qualified_rows = [row for row in selected_rows if row["agent_id"] in clone_league]
clone_quality_total = sum(max(0.05, row["clone_quality_score"]) for row in qualified_rows)
for row in qualified_rows:
    clone_share = 0.35 * max(0.05, row["clone_quality_score"]) / max(1e-9, clone_quality_total)
    deck = agent_decks[row["agent_id"]]
    safe_name = re.sub(r"[^a-zA-Z0-9]+", "_", row["agent_id"]).strip("_")[:30]
    name = f"top_clone_{row['rank']:02d}_{safe_name}"
    module = new_profile_module(f"clone_module_{row['rank']}", "a")
    static_priority = 2.0 if row["archetype"] == "alakazam" else (1.4 if row["archetype"] == "dragapult_cynthia" else 1.0)
    priority = static_priority * FAILURE_ARCHETYPE_PRIORITY.get(row["archetype"], 1.0)
    opponent_specs[name] = {
        "category": "top_clone", "agent": learned_agent_factory(module, SOURCE_CLONE_MODEL, deck, row["expert_index"], gated=False),
        "deck": deck, "archetype": row["archetype"], "base_share": clone_share,
        "failure_priority": priority, "source_agent": row["agent_id"],
        "clone_accuracy": row["clone_test_accuracy"], "clone_lift": row["clone_accuracy_lift"],
    }

EXACT_V2_MODULE = None
ANCHOR_AGENT = None
if EXACT_V2_AVAILABLE:
    sys.path.insert(0, str(EXACT_V2_DIR))
    EXACT_V2_MODULE = load_module(EXACT_V2_DIR / "main.py", "exact_smoke_v2")
    exact_v2_deck = list(EXACT_V2_DECK)
    exact_callable = getattr(EXACT_V2_MODULE, "submission_agent", None) or getattr(EXACT_V2_MODULE, "agent")
    exact_agent = external_agent_factory(EXACT_V2_MODULE, exact_callable)
    opponent_specs["exact_v2"] = {
        "category": "champion", "agent": exact_agent, "deck": exact_v2_deck,
        "archetype": classify_deck(exact_v2_deck), "base_share": 0.30, "failure_priority": 1.5,
    }
    EXACT_V2_ANCHOR_MODULE = load_module(EXACT_V2_DIR / "main.py", "exact_smoke_v2_anchor")
    anchor_callable = getattr(EXACT_V2_ANCHOR_MODULE, "submission_agent", None) or getattr(EXACT_V2_ANCHOR_MODULE, "agent")
    ANCHOR_AGENT = external_agent_factory(EXACT_V2_ANCHOR_MODULE, anchor_callable)
    opponent_specs["frozen_bc_target"]["base_share"] = 0.03

MOD_LEARNER = new_profile_module("ppo_learner_feature", "a")
PFSP_STATS = {name: {"games": 0, "wins": 0, "draws": 0, "losses": 0, "errors": 0} for name in opponent_specs}
log_event("league_ready", opponents=len(opponent_specs), proxy_clones=len(qualified_rows), strict_clones=len(clone_qualified),
          archetypes=sorted({spec["archetype"] for spec in opponent_specs.values()}), exact_v2=EXACT_V2_AVAILABLE)

# %% [notebook cell 18]
# 9. Multi-select PPO/GAE, seeded failure replay, PFSP and exact resume
def curriculum_stage(valid_games):
    if valid_games < 10_000:
        return "P0_bc_warmup"
    if valid_games < 40_000:
        return "P1_targeted_failures"
    if valid_games < 90_000:
        return "P2_top_agent_pfsp"
    return "P3_hall_of_fame"

def pfsp_weights(stage):
    names, weights = [], []
    for name, spec in opponent_specs.items():
        stats = PFSP_STATS.setdefault(name, {"games": 0, "wins": 0, "draws": 0, "losses": 0, "errors": 0})
        win_rate = (stats["wins"] + 0.5 * stats["draws"] + 1.0) / (stats["games"] + 2.0)
        learnable = (win_rate * (1.0 - win_rate) + 0.02) ** 0.5
        hard = (1.0 - win_rate) ** 2 + 0.02
        mixture = 0.60 * learnable + 0.25 * hard + 0.15
        stage_multiplier = 1.0
        if stage == "P0_bc_warmup":
            stage_multiplier = 2.0 if spec["category"] in {"champion", "specialist"} else 0.20
        elif stage == "P1_targeted_failures":
            stage_multiplier = spec.get("failure_priority", 1.0)
            if spec.get("archetype") == "alakazam":
                stage_multiplier *= 2.0
            if spec["category"] == "random":
                stage_multiplier *= 0.25
        elif stage == "P2_top_agent_pfsp":
            stage_multiplier = 2.0 if spec["category"] == "top_clone" else 0.75
        elif stage == "P3_hall_of_fame":
            stage_multiplier = 2.0 if spec["category"] == "hall_of_fame" else 1.0
        if name == "exact_v2":
            stage_multiplier *= 2.5
        names.append(name)
        weights.append(max(0.002, spec.get("base_share", 0.01) * mixture * stage_multiplier))
    return names, weights

def choose_pfsp(valid_games):
    names, weights = pfsp_weights(curriculum_stage(valid_games))
    return random.choices(names, weights=weights, k=1)[0]

def finish_gae(records, terminal_reward, terminal_step=None):
    if not records:
        return
    gae = 0.0
    for i in reversed(range(len(records))):
        if i + 1 < len(records):
            step_delta = max(1, int(records[i + 1]["env_step"]) - int(records[i]["env_step"]))
            next_phi = records[i + 1]["phi"]
            next_value = records[i + 1]["old_value"]
        else:
            step_delta = max(1, int(terminal_step) - int(records[i]["env_step"])) if terminal_step is not None else 1
            next_phi = 0.0
            next_value = 0.0
        discount = CFG["GAMMA"] ** step_delta
        trace_discount = (CFG["GAMMA"] * CFG["GAE_LAMBDA"]) ** step_delta
        shaped_reward = discount * next_phi - records[i]["phi"]
        if i == len(records) - 1:
            shaped_reward += terminal_reward
        shaped_reward = float(np.clip(shaped_reward, -1.5, 1.5))
        delta = shaped_reward + discount * next_value - records[i]["old_value"]
        gae = delta + trace_discount * gae
        records[i]["advantage"] = float(gae)
        records[i]["return"] = float(gae + records[i]["old_value"])
        records[i]["shaped_reward"] = shaped_reward
        records[i]["step_delta"] = step_delta

def transition_batch(transitions, indices):
    selected = [transitions[i] for i in indices]
    max_options = max(len(row["num"]) for row in selected)
    max_selections = max(row["selection_count"] for row in selected)
    batch_size = len(selected)
    num = torch.zeros(batch_size, max_options, NUM_DIM, dtype=torch.float32, device=DEVICE)
    cat = torch.zeros(batch_size, max_options, CAT_DIM, dtype=torch.long, device=DEVICE)
    mask = torch.zeros(batch_size, max_options, dtype=torch.bool, device=DEVICE)
    baseline = torch.zeros(batch_size, max_options, dtype=torch.float32, device=DEVICE)
    chosen_order = torch.full((batch_size, max_selections), -1, dtype=torch.long, device=DEVICE)
    selection_count = torch.zeros(batch_size, dtype=torch.long, device=DEVICE)
    old_logp = torch.zeros(batch_size, dtype=torch.float32, device=DEVICE)
    advantages = torch.zeros(batch_size, dtype=torch.float32, device=DEVICE)
    returns = torch.zeros(batch_size, dtype=torch.float32, device=DEVICE)
    anchor = torch.zeros(batch_size, max_options, dtype=torch.float32, device=DEVICE)
    for i, row in enumerate(selected):
        n = len(row["num"]); k = row["selection_count"]
        num[i, :n] = torch.from_numpy(row["num"]).to(DEVICE)
        cat[i, :n] = torch.from_numpy(row["cat"]).to(DEVICE)
        mask[i, :n] = True
        baseline[i, :n] = torch.from_numpy(row["baseline"]).to(DEVICE)
        chosen_order[i, :k] = torch.tensor(row["chosen_order"], dtype=torch.long, device=DEVICE)
        selection_count[i] = k
        old_logp[i] = row["old_logp"]
        advantages[i] = row["advantage"]
        returns[i] = row["return"]
        if row.get("anchor") is not None:
            anchor[i, :n] = torch.from_numpy(row["anchor"]).to(DEVICE)
    return num, cat, mask, baseline, anchor, chosen_order, selection_count, old_logp, advantages, returns

def ordered_logp_entropy(logits, mask, chosen_order, selection_count):
    available = mask.clone()
    batch_size = logits.shape[0]
    total_logp = torch.zeros(batch_size, dtype=logits.dtype, device=logits.device)
    total_entropy = torch.zeros_like(total_logp)
    batch_indices = torch.arange(batch_size, device=logits.device)
    for selection_index in range(chosen_order.shape[1]):
        active = selection_count > selection_index
        step_logits = logits.masked_fill(~available, -1e9)
        log_probs = torch.log_softmax(step_logits, dim=1)
        probs = torch.softmax(step_logits, dim=1)
        selected = chosen_order[:, selection_index].clamp_min(0)
        selected_logp = log_probs.gather(1, selected[:, None]).squeeze(1)
        entropy = -(probs * log_probs).masked_fill(~available, 0.0).sum(dim=1)
        total_logp = total_logp + torch.where(active, selected_logp, torch.zeros_like(selected_logp))
        total_entropy = total_entropy + torch.where(active, entropy, torch.zeros_like(entropy))
        active_rows = batch_indices[active]
        if len(active_rows):
            available[active_rows, selected[active]] = False
    return total_logp, total_entropy

@torch.no_grad()
def estimate_final_bc_kl(transitions, sample_size=1_024):
    if not transitions:
        return 0.0
    indices = list(range(len(transitions)))
    if len(indices) > sample_size:
        indices = random.Random(CFG["SEED"] + len(transitions)).sample(indices, sample_size)
    num, cat, mask, baseline, _, _, _, _, _, _ = transition_batch(transitions, indices)
    expert = torch.full((len(indices),), TARGET_EXPERT_IDX, dtype=torch.long, device=DEVICE)
    policy, q = MODEL.option_forward(num, cat, expert)
    current_logits = ((policy + CFG["Q_COEF"] * q + CFG["BASELINE_BONUS"] * baseline) / RUNTIME_CALIBRATION["temperature"]).masked_fill(~mask, -1e9)
    bc_policy, bc_q = FROZEN_BC.option_forward(num, cat, expert)
    bc_logits = ((bc_policy + CFG["Q_COEF"] * bc_q + CFG["BASELINE_BONUS"] * baseline) / RUNTIME_CALIBRATION["temperature"]).masked_fill(~mask, -1e9)
    bc_probs = torch.softmax(bc_logits, dim=1)
    return float((bc_probs * (torch.log_softmax(bc_logits, dim=1) - torch.log_softmax(current_logits, dim=1))).sum(dim=1).mean().item())

KL_COEF = float(CFG["KL_COEF"])

def ppo_update(transitions):
    global KL_COEF
    if not transitions:
        return {"updated": False, "transitions": 0}
    raw_advantages = np.asarray([row["advantage"] for row in transitions], dtype=np.float32)
    mean_adv, std_adv = float(raw_advantages.mean()), float(raw_advantages.std())
    for row in transitions:
        row["advantage"] = (row["advantage"] - mean_adv) / max(1e-6, std_adv)
    state_before = cpu_state_dict(MODEL)
    optimizer_before = copy.deepcopy(OPTIMIZER.state_dict())
    metrics = Counter(); updates = 0
    all_indices = list(range(len(transitions)))
    for _ in range(CFG["PPO_EPOCHS"]):
        random.shuffle(all_indices)
        for start in range(0, len(all_indices), CFG["PPO_MINIBATCH"]):
            indices = all_indices[start:start + CFG["PPO_MINIBATCH"]]
            num, cat, mask, baseline, anchor, chosen_order, selection_count, old_logp, advantages, returns = transition_batch(transitions, indices)
            expert = torch.full((len(indices),), TARGET_EXPERT_IDX, dtype=torch.long, device=DEVICE)
            policy, q = MODEL.option_forward(num, cat, expert)
            logits = ((policy + CFG["Q_COEF"] * q + CFG["BASELINE_BONUS"] * baseline) / RUNTIME_CALIBRATION["temperature"]).masked_fill(~mask, -1e9)
            new_logp, entropy_rows = ordered_logp_entropy(logits, mask, chosen_order, selection_count)
            ratio = torch.exp(new_logp - old_logp)
            clipped_ratio = torch.clamp(ratio, 1.0 - CFG["PPO_CLIP"], 1.0 + CFG["PPO_CLIP"])
            policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()
            value = MODEL.value_forward(num[:, 0, :STATE_NUM_DIM], cat[:, 0, :STATE_CAT_DIM], expert)
            value_loss = ((value - returns) ** 2).mean()
            entropy = (entropy_rows / selection_count.float().clamp_min(1.0)).mean()
            with torch.no_grad():
                bc_policy, bc_q = FROZEN_BC.option_forward(num, cat, expert)
                bc_logits = ((bc_policy + CFG["Q_COEF"] * bc_q + CFG["BASELINE_BONUS"] * baseline) / RUNTIME_CALIBRATION["temperature"]).masked_fill(~mask, -1e9)
                bc_probs = torch.softmax(bc_logits, dim=1)
                bc_log_probs = torch.log_softmax(bc_logits, dim=1)
            current_log_probs = torch.log_softmax(logits, dim=1)
            minibatch_bc_kl = (bc_probs * (bc_log_probs - current_log_probs)).sum(dim=1).mean()
            anchor_mass = anchor.sum(dim=1)
            anchor_target = anchor / anchor_mass[:, None].clamp_min(1.0)
            anchor_ce_rows = -(anchor_target * current_log_probs).sum(dim=1)
            anchor_ce = (anchor_ce_rows * (anchor_mass > 0).float()).sum() / (anchor_mass > 0).float().sum().clamp_min(1.0)
            progress = min(1.0, valid_games / max(1, CFG["PPO_TARGET_VALID_GAMES"]))
            anchor_coef = CFG["PPO_ANCHOR_COEF_START"] + progress * (CFG["PPO_ANCHOR_COEF_END"] - CFG["PPO_ANCHOR_COEF_START"])
            loss = policy_loss + CFG["VALUE_COEF"] * value_loss - CFG["ENTROPY_COEF"] * entropy + KL_COEF * minibatch_bc_kl + anchor_coef * anchor_ce
            OPTIMIZER.zero_grad(set_to_none=True); loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(MODEL.parameters(), CFG["MAX_GRAD_NORM"])
            OPTIMIZER.step()
            metrics["loss"] += float(loss.item()); metrics["policy_loss"] += float(policy_loss.item())
            metrics["value_loss"] += float(value_loss.item()); metrics["entropy"] += float(entropy.item())
            metrics["minibatch_bc_kl"] += float(minibatch_bc_kl.item()); metrics["anchor_ce"] += float(anchor_ce.item())
            metrics["anchor_coef"] += float(anchor_coef); metrics["clip_fraction"] += float(((ratio - 1.0).abs() > CFG["PPO_CLIP"]).float().mean().item())
            metrics["grad_norm"] += float(grad_norm); updates += 1
    result = {key: value / max(1, updates) for key, value in metrics.items()}
    final_bc_kl = estimate_final_bc_kl(transitions)
    result["final_bc_kl"] = final_bc_kl
    if final_bc_kl > CFG["MAX_KL"]:
        MODEL.load_state_dict(state_before); OPTIMIZER.load_state_dict(optimizer_before)
        KL_COEF = min(2.0, KL_COEF * 2.0)
        return {"updated": False, "rolled_back": True, "transitions": len(transitions), **result, "kl_coef": KL_COEF}
    if final_bc_kl > CFG["TARGET_KL"] * 1.5:
        KL_COEF = min(2.0, KL_COEF * 1.5)
    elif final_bc_kl < CFG["TARGET_KL"] / 1.5:
        KL_COEF = max(0.005, KL_COEF / 1.5)
    return {"updated": True, "rolled_back": False, "transitions": len(transitions), **result, "kl_coef": KL_COEF}

def evaluation_panel_names(include_hof=False):
    names = [name for name in ("baseline_a", "baseline_b", "exact_v2", "frozen_bc_target") if name in opponent_specs]
    clone_names = [name for name, spec in opponent_specs.items() if spec["category"] == "top_clone"]
    clone_names.sort(key=lambda name: (-opponent_specs[name].get("failure_priority", 1.0), name))
    names += clone_names[:6]
    if include_hof:
        names += [name for name, spec in opponent_specs.items() if spec["category"] == "hall_of_fame"][-2:]
    return list(dict.fromkeys(names))

def evaluate_model_state(state, games_per_opponent, include_hof=False, trace_limit=0, panel_names=None,
                         gated=False, calibration=None, seed_offset=None):
    candidate_model = AgentConditionedOptionPolicy(CFG["TOP_AGENTS"] + 1).to(DEVICE)
    candidate_model.load_state_dict(state); candidate_model.eval()
    candidate_module = new_profile_module(f"eval_candidate_{random.randint(1, 10**9)}", "a")
    candidate_agent = learned_agent_factory(candidate_module, candidate_model, SELECTED_DECK, TARGET_EXPERT_IDX,
                                              gated=gated, calibration=calibration)
    summary = {"games": 0, "wins": 0, "draws": 0, "losses": 0, "errors": 0, "by_opponent": {}}
    traces = []
    base_seed = CFG["SEED"] + (CFG["EVAL_SEED_OFFSET"] if seed_offset is None else seed_offset)
    for opponent_position, opponent_name in enumerate(panel_names or evaluation_panel_names(include_hof=include_hof)):
        spec = opponent_specs[opponent_name]
        row = {"games": 0, "wins": 0, "draws": 0, "losses": 0, "errors": 0}
        seed_id = 0
        while row["games"] < games_per_opponent:
            seed = base_seed + 10_007 * opponent_position + seed_id
            for learner_index in (0, 1):
                if row["games"] >= games_per_opponent:
                    break
                trace = len(traces) < trace_limit
                if learner_index == 0:
                    result, steps, error, actions = play_direct(candidate_agent, SELECTED_DECK, spec["agent"], spec["deck"], trace=trace, seed=seed)
                else:
                    result, steps, error, actions = play_direct(spec["agent"], spec["deck"], candidate_agent, SELECTED_DECK, trace=trace, seed=seed)
                summary["games"] += 1; row["games"] += 1
                if error or result is None:
                    summary["errors"] += 1; row["errors"] += 1
                elif result == 2:
                    summary["draws"] += 1; row["draws"] += 1
                elif result == learner_index:
                    summary["wins"] += 1; row["wins"] += 1
                else:
                    summary["losses"] += 1; row["losses"] += 1
                if trace:
                    traces.append({"opponent": opponent_name, "seed": seed, "learner_index": learner_index,
                                   "result": result, "steps": steps, "error": error, "actions": actions})
            seed_id += 1
        summary["by_opponent"][opponent_name] = row
    valid = summary["wins"] + summary["draws"] + summary["losses"]
    summary["score"] = (summary["wins"] + 0.5 * summary["draws"]) / max(1, valid)
    summary["gated"] = gated
    return summary, traces

HOF_STATES = []
BEST_STATE = cpu_state_dict(MODEL)
BEST_SCORE = -1.0
BC_CONTROL_STATE = cpu_state_dict(FROZEN_BC)
valid_games = 0; attempted_games = 0; cumulative_seconds = 0.0
ppo_metrics = []
FAILURE_SCENARIOS = []
FAILURE_TRANSITIONS = []
FAILURE_TRANSITION_TOTALS = defaultdict(Counter)

def add_hof_snapshot(snapshot_id, state, score):
    global HOF_STATES
    if any(item["id"] == snapshot_id for item in HOF_STATES):
        return
    max_hof = CFG["MAX_TOTAL_SNAPSHOTS"] - 2
    HOF_STATES.append({"id": snapshot_id, "state": state, "score": float(score)})
    HOF_STATES = sorted(HOF_STATES, key=lambda item: (item["score"], item["id"]), reverse=True)[:max_hof]
    valid_ids = {item["id"] for item in HOF_STATES}
    for name in list(opponent_specs):
        if name.startswith("hof_") and name not in valid_ids:
            opponent_specs.pop(name, None); PFSP_STATS.pop(name, None)
    for item in HOF_STATES:
        if item["id"] in opponent_specs:
            continue
        snapshot_model = AgentConditionedOptionPolicy(CFG["TOP_AGENTS"] + 1).to(DEVICE)
        snapshot_model.load_state_dict(item["state"]); snapshot_model.eval()
        snapshot_module = new_profile_module(f"module_{item['id']}", "a")
        opponent_specs[item["id"]] = {
            "category": "hall_of_fame", "agent": learned_agent_factory(snapshot_module, snapshot_model, SELECTED_DECK, TARGET_EXPERT_IDX, gated=False),
            "deck": SELECTED_DECK, "archetype": classify_deck(SELECTED_DECK),
            "base_share": 0.20 / max(1, max_hof), "failure_priority": 1.0,
        }
        PFSP_STATS.setdefault(item["id"], {"games": 0, "wins": 0, "draws": 0, "losses": 0, "errors": 0})

def tags_from_rollout(records, spec):
    tags = set()
    if spec.get("archetype") == "alakazam": tags.add("F13_matchup_alakazam")
    if spec.get("archetype") == "dragapult_cynthia": tags.add("F14_matchup_dragapult_cynthia")
    if any(row["attack_available"] and not row["chosen_attack"] for row in records): tags.add("F02_attackless_turn_after_attack_available")
    if any(row["raw_state"][NUM_INDEX["own_backup_ready"]] < 0.5 for row in records): tags.add("F03_no_backup_attacker")
    if any(row["raw_state"][NUM_INDEX["hand_diff"]] < -0.15 for row in records): tags.add("F05_hand_or_resource_deficit")
    return sorted(tags or {"F00_unclassified_loss"})

def add_failure_scenario(opponent_name, seed, learner_index, records):
    key = (opponent_name, int(seed), int(learner_index))
    if any((row["opponent"], row["seed"], row["learner_index"]) == key for row in FAILURE_SCENARIOS):
        return
    spec = opponent_specs[opponent_name]
    FAILURE_SCENARIOS.append({
        "scenario_id": sha256_text(f"{opponent_name}:{seed}:{learner_index}")[:16],
        "opponent": opponent_name, "seed": int(seed), "learner_index": int(learner_index),
        "archetype": spec.get("archetype", "unknown"), "tags": tags_from_rollout(records, spec),
        "created_at_valid_game": int(valid_games), "attempts": 0, "fixes": 0, "last_outcome": "loss",
    })
    if len(FAILURE_SCENARIOS) > CFG["MAX_FAILURE_SCENARIOS"]:
        FAILURE_SCENARIOS.sort(key=lambda row: (row["fixes"] - row["attempts"], row["created_at_valid_game"]))
        del FAILURE_SCENARIOS[CFG["MAX_FAILURE_SCENARIOS"]:]

def choose_failure_scenario():
    candidates = [row for row in FAILURE_SCENARIOS if row["opponent"] in opponent_specs]
    if not candidates:
        return None
    weights = []
    for row in candidates:
        priority = opponent_specs[row["opponent"]].get("failure_priority", 1.0)
        unresolved = 1.0 + max(0, row["attempts"] - row["fixes"])
        weights.append(priority * unresolved / math.sqrt(1.0 + row["attempts"]))
    return random.choices(candidates, weights=weights, k=1)[0]

def record_failure_transition(scenario, spec, outcome, fixed):
    row = {"scenario_id": scenario["scenario_id"], "valid_game": valid_games,
           "opponent": scenario["opponent"], "archetype": spec["archetype"],
           "outcome": outcome, "fixed": int(fixed)}
    FAILURE_TRANSITIONS.append(row)
    key = f"{row['opponent']}\t{row['archetype']}"
    FAILURE_TRANSITION_TOTALS[key]["attempts"] += 1
    FAILURE_TRANSITION_TOTALS[key]["fixes"] += int(fixed)
    FAILURE_TRANSITION_TOTALS[key][outcome] += 1

if RESUME_PAYLOAD is not None:
    valid_games = int(RESUME_PAYLOAD.get("valid_games", 0)); attempted_games = int(RESUME_PAYLOAD.get("attempted_games", 0))
    cumulative_seconds = float(RESUME_PAYLOAD.get("cumulative_seconds", 0.0))
    BEST_STATE = RESUME_PAYLOAD.get("best_state", BEST_STATE); BEST_SCORE = float(RESUME_PAYLOAD.get("best_score", -1.0))
    HOF_STATES = RESUME_PAYLOAD.get("hof_states", [])
    FAILURE_SCENARIOS = RESUME_PAYLOAD.get("failure_scenarios", [])
    FAILURE_TRANSITIONS = RESUME_PAYLOAD.get("failure_transitions", [])
    loaded_failure_totals = RESUME_PAYLOAD.get("failure_transition_totals", {})
    if loaded_failure_totals:
        for key, stats in loaded_failure_totals.items():
            FAILURE_TRANSITION_TOTALS[key].update(stats)
    else:
        for row in FAILURE_TRANSITIONS:
            key = f"{row['opponent']}\t{row['archetype']}"
            FAILURE_TRANSITION_TOTALS[key]["attempts"] += 1
            FAILURE_TRANSITION_TOTALS[key]["fixes"] += int(row.get("fixed", 0))
            FAILURE_TRANSITION_TOTALS[key][row.get("outcome", "unknown")] += 1
    for name, stats in RESUME_PAYLOAD.get("pfsp_stats", {}).items():
        if name in opponent_specs or name.startswith("hof_"):
            PFSP_STATS[name] = stats
    KL_COEF = float(RESUME_PAYLOAD.get("kl_coef", KL_COEF))
    try:
        random.setstate(RESUME_PAYLOAD["python_random_state"]); np.random.set_state(RESUME_PAYLOAD["numpy_random_state"])
        torch.set_rng_state(RESUME_PAYLOAD["torch_random_state"])
        if torch.cuda.is_available() and RESUME_PAYLOAD.get("cuda_random_state") is not None:
            torch.cuda.set_rng_state_all(RESUME_PAYLOAD["cuda_random_state"])
    except Exception:
        pass
    existing = list(HOF_STATES); HOF_STATES = []
    for snapshot in existing:
        add_hof_snapshot(snapshot["id"], snapshot["state"], snapshot["score"])
else:
    initial_eval, _ = evaluate_model_state(BC_CONTROL_STATE, CFG["QUICK_EVAL_GAMES_PER_OPPONENT"], gated=False)
    BEST_SCORE = initial_eval["score"]; BEST_STATE = cpu_state_dict(MODEL)
    ppo_metrics.append({"valid_games": 0, "event": "bc_control_eval", "evaluation": initial_eval})

def save_checkpoint(reason):
    payload = {
        "pipeline_version": CFG["PIPELINE_VERSION"], "reason": reason,
        "resume_format_version": 2, "source_data_fingerprint": SOURCE_DATA_FINGERPRINT,
        "data_fingerprint": DATA_FINGERPRINT, "deck_hash": DECK_HASH,
        "feature_schema_hash": FEATURE_SCHEMA_HASH, "config_fingerprint": CONFIG_FINGERPRINT,
        "feature_mean": FEATURE_MEAN, "feature_std": FEATURE_STD,
        "model_state": cpu_state_dict(MODEL), "optimizer_state": OPTIMIZER.state_dict(),
        "frozen_bc_state": BC_STATE, "source_clone_state": SOURCE_CLONE_STATE,
        "best_state": BEST_STATE, "best_score": BEST_SCORE,
        "valid_games": valid_games, "attempted_games": attempted_games,
        "cumulative_seconds": cumulative_seconds + (time.time() - SESSION_STARTED),
        "pfsp_stats": PFSP_STATS, "hof_states": HOF_STATES, "kl_coef": KL_COEF,
        "failure_scenarios": FAILURE_SCENARIOS, "failure_transitions": FAILURE_TRANSITIONS[-5_000:],
        "failure_transition_totals": {key: dict(stats) for key, stats in FAILURE_TRANSITION_TOTALS.items()},
        "python_random_state": random.getstate(), "numpy_random_state": np.random.get_state(),
        "torch_random_state": torch.get_rng_state(),
        "cuda_random_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "config": CFG,
    }
    torch.save(payload, OUT / "latest_checkpoint.pt")
    torch.save({"model_state": BEST_STATE, "best_score": BEST_SCORE, "valid_games": valid_games}, OUT / "champion_checkpoint.pt")
    return payload

def rollout_learner_factory(records):
    def learner(obs):
        return model_action(MOD_LEARNER, MODEL, obs, SELECTED_DECK, TARGET_EXPERT_IDX, recorder=records,
                            stochastic=True, gated=False, anchor_agent=ANCHOR_AGENT, calibration=RUNTIME_CALIBRATION)
    learner._reset = lambda: reset_module_state(MOD_LEARNER)
    return learner

rollout = []
rollout_diag = Counter()
session_errors = 0
session_attempts = 0
PPO_STOP_REASON = None
last_checkpoint_games = valid_games
last_checkpoint_time = time.time()
last_quick_eval_games = (valid_games // CFG["QUICK_EVAL_EVERY_GAMES"]) * CFG["QUICK_EVAL_EVERY_GAMES"]
ppo_deadline = SESSION_STARTED + CFG["SESSION_SOFT_LIMIT_HOURS"] * 3600 - CFG["FINAL_EVAL_RESERVE_MINUTES"] * 60

while valid_games < CFG["PPO_TARGET_VALID_GAMES"] and time.time() < ppo_deadline:
    attempted_games += 1
    session_attempts += 1
    stage = curriculum_stage(valid_games)
    replay_scenario = choose_failure_scenario() if stage == "P1_targeted_failures" and random.random() < CFG["FAILURE_REPLAY_PROB"] else None
    if replay_scenario:
        opponent_name = replay_scenario["opponent"]
        learner_index = replay_scenario["learner_index"]
        game_seed = replay_scenario["seed"]
    else:
        opponent_name = choose_pfsp(valid_games)
        learner_index = attempted_games % 2
        game_seed = CFG["SEED"] + CFG["TRAIN_SEED_OFFSET"] + attempted_games
    spec = opponent_specs[opponent_name]
    game_records = []
    if ANCHOR_AGENT is not None:
        reset = getattr(ANCHOR_AGENT, "_reset", None)
        if callable(reset): reset()
    learner = rollout_learner_factory(game_records)
    if learner_index == 0:
        result, steps, error, _ = play_direct(learner, SELECTED_DECK, spec["agent"], spec["deck"], seed=game_seed)
    else:
        result, steps, error, _ = play_direct(spec["agent"], spec["deck"], learner, SELECTED_DECK, seed=game_seed)
    stats = PFSP_STATS.setdefault(opponent_name, {"games": 0, "wins": 0, "draws": 0, "losses": 0, "errors": 0})
    if error or result is None:
        session_errors += 1; stats["errors"] += 1
        if replay_scenario:
            record_failure_transition(replay_scenario, spec, "error", False)
        if session_attempts >= CFG["PPO_ERROR_GRACE_ATTEMPTS"] and session_errors / max(1, session_attempts) > CFG["PPO_MAX_ERROR_RATE"]:
            save_checkpoint("high_error_rate")
            PPO_STOP_REASON = f"high_error_rate:{session_errors}/{session_attempts}"
            log_event(
                "ppo_stopped_high_error_rate", errors=session_errors, session_attempts=session_attempts,
                action="checkpoint_and_continue_to_tournament_with_safe_fallback",
            )
            break
        continue
    valid_games += 1; stats["games"] += 1
    terminal_reward = 0.0 if result == 2 else (1.0 if result == learner_index else -1.0)
    if terminal_reward > 0: stats["wins"] += 1
    elif terminal_reward < 0: stats["losses"] += 1
    else: stats["draws"] += 1
    finish_gae(game_records, terminal_reward, terminal_step=steps)
    rollout.extend(game_records)
    if replay_scenario:
        replay_scenario["attempts"] += 1
        replay_scenario["fixes"] += int(terminal_reward > 0)
        replay_scenario["last_outcome"] = "win" if terminal_reward > 0 else ("draw" if terminal_reward == 0 else "loss")
        record_failure_transition(replay_scenario, spec, replay_scenario["last_outcome"], terminal_reward > 0)
    if terminal_reward < 0 and game_records:
        add_failure_scenario(opponent_name, game_seed, learner_index, game_records)
    for record in game_records:
        rollout_diag["transitions"] += 1
        rollout_diag["multi_select"] += int(record["selection_count"] > 1)
        rollout_diag["attackless_when_available"] += int(record["attack_available"] and not record["chosen_attack"])
        rollout_diag["no_backup"] += int(record["raw_state"][NUM_INDEX["own_backup_ready"]] < 0.5)
        rollout_diag["hand_deficit"] += int(record["raw_state"][NUM_INDEX["hand_diff"]] < -0.15)

    if valid_games % CFG["PPO_UPDATE_GAMES"] == 0:
        update = ppo_update(rollout)
        update.update({
            "valid_games": valid_games, "attempted_games": attempted_games, "stage": stage,
            "last_opponent": opponent_name, "failure_replay": replay_scenario is not None,
            "attackless_rate": rollout_diag["attackless_when_available"] / max(1, rollout_diag["transitions"]),
            "no_backup_rate": rollout_diag["no_backup"] / max(1, rollout_diag["transitions"]),
            "hand_deficit_rate": rollout_diag["hand_deficit"] / max(1, rollout_diag["transitions"]),
            "multi_select_rate": rollout_diag["multi_select"] / max(1, rollout_diag["transitions"]),
        })
        ppo_metrics.append(update); rollout = []; rollout_diag = Counter()

    quick_eval_due = valid_games == 5_000 or valid_games - last_quick_eval_games >= CFG["QUICK_EVAL_EVERY_GAMES"]
    if quick_eval_due:
        evaluation, _ = evaluate_model_state(cpu_state_dict(MODEL), CFG["QUICK_EVAL_GAMES_PER_OPPONENT"], gated=False)
        ppo_metrics.append({"valid_games": valid_games, "event": "quick_eval_ungated", "evaluation": evaluation})
        if evaluation["errors"] == 0 and evaluation["score"] > BEST_SCORE + 0.005:
            BEST_SCORE = evaluation["score"]; BEST_STATE = cpu_state_dict(MODEL)
            add_hof_snapshot(f"hof_{valid_games:06d}", BEST_STATE, BEST_SCORE)
        elif valid_games == 5_000 and evaluation["score"] < BEST_SCORE - 0.05:
            MODEL.load_state_dict(BEST_STATE)
            OPTIMIZER = torch.optim.AdamW(MODEL.parameters(), lr=3e-5, weight_decay=CFG["WEIGHT_DECAY"])
            ppo_metrics.append({"valid_games": valid_games, "event": "p0_regression_rollback", "score": evaluation["score"], "best_score": BEST_SCORE})
        last_quick_eval_games = valid_games

    if valid_games - last_checkpoint_games >= CFG["CHECKPOINT_EVERY_GAMES"] or time.time() - last_checkpoint_time >= CFG["CHECKPOINT_EVERY_MINUTES"] * 60:
        save_checkpoint("periodic"); last_checkpoint_games = valid_games; last_checkpoint_time = time.time()
    if valid_games % 1_000 == 0:
        print(f"PPO {valid_games}/{CFG['PPO_TARGET_VALID_GAMES']} stage={stage} errors={session_errors} best={BEST_SCORE:.3f} scenarios={len(FAILURE_SCENARIOS)} hof={len(HOF_STATES)} elapsed_h={(time.time()-SESSION_STARTED)/3600:.2f}")

if rollout:
    update = ppo_update(rollout)
    update.update({"valid_games": valid_games, "attempted_games": attempted_games, "stage": curriculum_stage(valid_games),
                   "attackless_rate": rollout_diag["attackless_when_available"] / max(1, rollout_diag["transitions"]),
                   "no_backup_rate": rollout_diag["no_backup"] / max(1, rollout_diag["transitions"]),
                   "hand_deficit_rate": rollout_diag["hand_deficit"] / max(1, rollout_diag["transitions"]),
                   "multi_select_rate": rollout_diag["multi_select"] / max(1, rollout_diag["transitions"])})
    ppo_metrics.append(update)
if PPO_STOP_REASON is None:
    PPO_STOP_REASON = "target_reached" if valid_games >= CFG["PPO_TARGET_VALID_GAMES"] else "session_soft_limit"
save_checkpoint(PPO_STOP_REASON)

with (OUT / "training_metrics.jsonl").open("w", encoding="utf-8") as f:
    for row in ppo_metrics: f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
with (OUT / "failure_scenarios.jsonl").open("w", encoding="utf-8") as f:
    for row in FAILURE_SCENARIOS: f.write(json.dumps(row, ensure_ascii=False) + "\n")
with (OUT / "failure_transition_matrix.csv").open("w", newline="", encoding="utf-8") as f:
    fieldnames = ["opponent", "archetype", "attempts", "fixes", "fix_rate", "win", "draw", "loss", "error"]
    writer = csv.DictWriter(f, fieldnames=fieldnames); writer.writeheader()
    for key, stats in sorted(FAILURE_TRANSITION_TOTALS.items()):
        opponent, archetype = key.split("\t", 1)
        writer.writerow({"opponent": opponent, "archetype": archetype, "attempts": stats["attempts"], "fixes": stats["fixes"],
                         "fix_rate": stats["fixes"] / max(1, stats["attempts"]), "win": stats["win"], "draw": stats["draw"],
                         "loss": stats["loss"], "error": stats["error"]})
with (OUT / "pfsp_matrix.csv").open("w", newline="", encoding="utf-8") as f:
    fieldnames = ["opponent", "category", "archetype", "games", "wins", "draws", "losses", "errors", "win_rate"]
    writer = csv.DictWriter(f, fieldnames=fieldnames); writer.writeheader()
    for name, stats in PFSP_STATS.items():
        if name not in opponent_specs: continue
        valid = stats["wins"] + stats["draws"] + stats["losses"]
        writer.writerow({"opponent": name, "category": opponent_specs[name]["category"], "archetype": opponent_specs[name]["archetype"],
                         **stats, "win_rate": (stats["wins"] + 0.5 * stats["draws"]) / max(1, valid)})
log_event("ppo_session_complete", valid_games=valid_games, target=CFG["PPO_TARGET_VALID_GAMES"], attempted=attempted_games,
          errors=session_errors, best_score=round(BEST_SCORE, 4), failure_scenarios=len(FAILURE_SCENARIOS),
          hall_of_fame=len(HOF_STATES), stop_reason=PPO_STOP_REASON,
          resume_required=valid_games < CFG["PPO_TARGET_VALID_GAMES"] and PPO_STOP_REASON == "session_soft_limit")

# %% [notebook cell 20]
# 10. Ungated checkpoint tournament, held-out recalibration and exact-v2 promotion
def outcome_value(result, learner_index, error):
    if error or result is None:
        return None
    if result == 2:
        return 0.5
    return 1.0 if result == learner_index else 0.0

def final_control_panel():
    names = [name for name in ("baseline_a", "baseline_b", "frozen_bc_target") if name in opponent_specs]
    clone_names = [name for name, spec in opponent_specs.items() if spec["category"] == "top_clone"]
    clone_names.sort(key=lambda name: (-opponent_specs[name].get("failure_priority", 1.0), name))
    return list(dict.fromkeys(names + clone_names))

final_panel = final_control_panel()
if not EXACT_V2_AVAILABLE or "exact_v2" not in opponent_specs:
    raise RuntimeError("Exact v2 is mandatory for paired promotion")
CONTROL_NAME = "exact_v2"
CONTROL_AGENT = opponent_specs["exact_v2"]["agent"]
CONTROL_DECK = opponent_specs["exact_v2"]["deck"]

state_candidates = [("bc_target", BC_CONTROL_STATE), ("best_quick", BEST_STATE), ("latest_ppo", cpu_state_dict(MODEL))]
for item in sorted(HOF_STATES, key=lambda row: row["score"], reverse=True)[:2]:
    state_candidates.append((item["id"], item["state"]))
unique_candidates = []
seen_state_hashes = set()
for label, state in state_candidates:
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(key.encode()); digest.update(state[key].detach().cpu().numpy().tobytes())
    state_hash = digest.hexdigest()
    if state_hash not in seen_state_hashes:
        seen_state_hashes.add(state_hash); unique_candidates.append((label, state, state_hash))

# Checkpoint ranking is deliberately ungated; no candidate may inherit stale BC calibration.
screen_rows = []
for label, state, state_hash in unique_candidates:
    summary, _ = evaluate_model_state(state, CFG["QUICK_EVAL_GAMES_PER_OPPONENT"], panel_names=final_panel, gated=False)
    screen_rows.append({"label": label, "state": state, "state_hash": state_hash, "screen": summary})
screen_rows.sort(key=lambda row: (row["screen"]["score"], -row["screen"]["errors"]), reverse=True)
shortlist_labels = {row["label"] for row in screen_rows[:2]} | {"bc_target"}
tournament_rows = []
for row in screen_rows:
    if row["label"] not in shortlist_labels:
        continue
    summary, _ = evaluate_model_state(row["state"], CFG["FINAL_EVAL_GAMES_PER_OPPONENT"], panel_names=final_panel, gated=False)
    tournament_rows.append({**row, "summary": summary})
tournament_rows.sort(key=lambda row: (row["summary"]["score"], -row["summary"]["errors"]), reverse=True)
SELECTED_ROW = tournament_rows[0]
SELECTED_STATE = SELECTED_ROW["state"]
SELECTED_LABEL = SELECTED_ROW["label"]

# Refit gates for the selected policy on target-valid and approve only on untouched target-test.
SELECTED_MODEL = AgentConditionedOptionPolicy(CFG["TOP_AGENTS"] + 1).to(DEVICE)
SELECTED_MODEL.load_state_dict(SELECTED_STATE); SELECTED_MODEL.eval()
SELECTED_CALIBRATION = fit_runtime_calibration(SELECTED_MODEL, target_valid_groups, target_test_groups)
SELECTED_CALIBRATION_GATE_PASSED = bool(SELECTED_CALIBRATION.get("passed", False))
(OUT / "selected_runtime_calibration.json").write_text(json.dumps(SELECTED_CALIBRATION, indent=2, ensure_ascii=False), encoding="utf-8")

def paired_promotion_rows(candidate_state, candidate_calibration):
    candidate_model = AgentConditionedOptionPolicy(CFG["TOP_AGENTS"] + 1).to(DEVICE)
    candidate_model.load_state_dict(candidate_state); candidate_model.eval()
    candidate_module = new_profile_module(f"paired_candidate_{random.randint(1, 10**9)}", "a")
    candidate_agent = learned_agent_factory(candidate_module, candidate_model, SELECTED_DECK, TARGET_EXPERT_IDX,
                                              gated=True, calibration=candidate_calibration)
    rows = []
    for opponent_position, opponent_name in enumerate(final_panel):
        spec = opponent_specs[opponent_name]
        completed = 0; seed_id = 0
        while completed < CFG["FINAL_EVAL_GAMES_PER_OPPONENT"]:
            seed = CFG["SEED"] + CFG["EVAL_SEED_OFFSET"] + 1_000_003 + 10_007 * opponent_position + seed_id
            for learner_index in (0, 1):
                if completed >= CFG["FINAL_EVAL_GAMES_PER_OPPONENT"]:
                    break
                def run(agent, deck):
                    if learner_index == 0:
                        return play_direct(agent, deck, spec["agent"], spec["deck"], seed=seed)
                    return play_direct(spec["agent"], spec["deck"], agent, deck, seed=seed)
                candidate_result, _, candidate_error, _ = run(candidate_agent, SELECTED_DECK)
                control_result, _, control_error, _ = run(CONTROL_AGENT, CONTROL_DECK)
                candidate_value = outcome_value(candidate_result, learner_index, candidate_error)
                control_value = outcome_value(control_result, learner_index, control_error)
                rows.append({
                    "opponent": opponent_name, "seed": seed, "seat": learner_index,
                    "candidate": candidate_value, "control": control_value,
                    "candidate_error": candidate_error, "control_error": control_error,
                    "diff": None if candidate_value is None or control_value is None else candidate_value - control_value,
                })
                completed += 1
            seed_id += 1
    return rows

PAIRED_ROWS = paired_promotion_rows(SELECTED_STATE, SELECTED_CALIBRATION)
valid_pairs = [row for row in PAIRED_ROWS if row["diff"] is not None]

def summarize_side(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    by_opponent = {}
    for name in final_panel:
        selected = [row[key] for row in rows if row["opponent"] == name and row[key] is not None]
        by_opponent[name] = {"games": len(selected), "score": float(np.mean(selected)) if selected else 0.0}
    return {
        "games": len(values), "score": float(np.mean(values)) if values else 0.0,
        "wins": sum(value == 1.0 for value in values), "draws": sum(value == 0.5 for value in values),
        "losses": sum(value == 0.0 for value in values), "errors": sum(row[key] is None for row in rows),
        "by_opponent": by_opponent,
    }

CANDIDATE_SUMMARY = summarize_side(PAIRED_ROWS, "candidate")
CONTROL_SUMMARY = summarize_side(PAIRED_ROWS, "control")

def stratified_bootstrap_interval(rows, samples):
    grouped = {
        (name, seat): np.asarray([row["diff"] for row in rows if row["opponent"] == name and row["seat"] == seat], dtype=np.float32)
        for name in final_panel for seat in (0, 1)
    }
    grouped = {key: values for key, values in grouped.items() if len(values)}
    if not grouped:
        return {"mean": -1.0, "lcb95": -1.0, "ucb95": -1.0}
    rng = np.random.default_rng(CFG["SEED"] + 991)
    boot = np.empty(samples, dtype=np.float32)
    for sample_index in range(samples):
        pieces = [rng.choice(values, size=len(values), replace=True) for values in grouped.values()]
        boot[sample_index] = np.concatenate(pieces).mean()
    observed = float(np.mean([row["diff"] for row in rows]))
    return {"mean": observed, "lcb95": float(np.quantile(boot, 0.025)), "ucb95": float(np.quantile(boot, 0.975))}

PAIR_CI = stratified_bootstrap_interval(valid_pairs, CFG["EVAL_BOOTSTRAP_SAMPLES"])
score_delta = PAIR_CI["mean"]
failure_panel = [
    name for name in final_panel
    if opponent_specs[name].get("archetype") in {"alakazam", "dragapult_cynthia"}
    or opponent_specs[name].get("failure_priority", 1.0) >= 1.4
]
failure_pairs = [row for row in valid_pairs if row["opponent"] in failure_panel]
failure_delta = float(np.mean([row["diff"] for row in failure_pairs])) if failure_pairs else -1.0
matchup_deltas = {}
major_regressions = {}
for name in final_panel:
    values = [row["diff"] for row in valid_pairs if row["opponent"] == name]
    delta = float(np.mean(values)) if values else -1.0
    matchup_deltas[name] = delta
    if delta < -CFG["MAX_MATCHUP_REGRESSION"]:
        major_regressions[name] = delta

PROMOTION_PASSED = bool(
    SELECTED_CALIBRATION_GATE_PASSED
    and CANDIDATE_SUMMARY["errors"] == 0 and CONTROL_SUMMARY["errors"] == 0
    and score_delta >= CFG["MIN_PROMOTION_DELTA"]
    and PAIR_CI["lcb95"] >= CFG["MIN_PROMOTION_LCB"]
    and failure_delta >= CFG["MIN_FAILURE_DELTA"]
    and not major_regressions
)
PROMOTION_PROVISIONAL = False

with (OUT / "paired_promotion_games.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(PAIRED_ROWS[0])); writer.writeheader(); writer.writerows(PAIRED_ROWS)
with (OUT / "checkpoint_tournament.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["label", "state_hash", "screen_score", "final_score", "wins", "draws", "losses", "errors"])
    writer.writeheader()
    for row in tournament_rows:
        summary = row["summary"]
        writer.writerow({"label": row["label"], "state_hash": row["state_hash"], "screen_score": row["screen"]["score"],
                         "final_score": summary["score"], "wins": summary["wins"], "draws": summary["draws"],
                         "losses": summary["losses"], "errors": summary["errors"]})

# Profile A/B audit is diagnostic for the co-adapted policy+deck package; it never auto-switches the trained deck.
def audit_baseline_profile(label, profile, deck):
    module = new_profile_module(f"deck_audit_{label}", profile)
    agent = baseline_agent_factory(module, deck)
    rows = []
    panel = [name for name in final_panel if name not in {"baseline_a", "baseline_b"}]
    for opponent_position, opponent_name in enumerate(panel):
        spec = opponent_specs[opponent_name]
        completed = 0; seed_id = 0
        while completed < CFG["DECK_AUDIT_GAMES_PER_OPPONENT"]:
            seed = CFG["SEED"] + CFG["EVAL_SEED_OFFSET"] + 2_000_003 + 10_007 * opponent_position + seed_id
            for learner_index in (0, 1):
                if completed >= CFG["DECK_AUDIT_GAMES_PER_OPPONENT"]: break
                if learner_index == 0:
                    result, _, error, _ = play_direct(agent, deck, spec["agent"], spec["deck"], seed=seed)
                else:
                    result, _, error, _ = play_direct(spec["agent"], spec["deck"], agent, deck, seed=seed)
                rows.append({"profile": label, "opponent": opponent_name, "seed": seed, "seat": learner_index,
                             "value": outcome_value(result, learner_index, error), "error": error})
                completed += 1
            seed_id += 1
    values = [row["value"] for row in rows if row["value"] is not None]
    return rows, {"profile": label, "deck_hash": deck_hash(deck), "games": len(values),
                  "score": float(np.mean(values)) if values else 0.0, "errors": sum(row["value"] is None for row in rows),
                  "interpretation": "policy_plus_deck_diagnostic_not_deck_only"}

deck_a_rows, deck_a_summary = audit_baseline_profile("A", "a", DECK_A)
deck_b_rows, deck_b_summary = audit_baseline_profile("B", "b", DECK_B)
DECK_AUDIT = {"fixed_training_profile": CFG["PROFILE"], "auto_switch_allowed": False,
              "profiles": [deck_a_summary, deck_b_summary],
              "note": "A deck replacement requires its own BC/PPO run and exact-v2 paired promotion; this audit alone is not proof of an optimal deck."}
with (OUT / "deck_audit.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list((deck_a_rows + deck_b_rows)[0])); writer.writeheader(); writer.writerows(deck_a_rows + deck_b_rows)
(OUT / "deck_audit.json").write_text(json.dumps(DECK_AUDIT, indent=2, ensure_ascii=False), encoding="utf-8")

evaluation_report = {
    "selected_checkpoint": SELECTED_LABEL, "selected_state_hash": SELECTED_ROW["state_hash"],
    "checkpoint_screen_mode": "ungated", "control": CONTROL_NAME, "exact_v2_control": True,
    "panel": final_panel, "failure_panel": failure_panel,
    "selected_calibration": SELECTED_CALIBRATION,
    "selected_heldout_calibration_passed": SELECTED_CALIBRATION_GATE_PASSED,
    "candidate": CANDIDATE_SUMMARY, "control_summary": CONTROL_SUMMARY,
    "paired_bootstrap": PAIR_CI, "score_delta": score_delta, "failure_delta": failure_delta,
    "matchup_deltas": matchup_deltas, "major_regressions": major_regressions,
    "deck_audit": DECK_AUDIT, "promotion_passed": PROMOTION_PASSED,
    "promotion_provisional_without_exact_v2": False,
}
(OUT / "evaluation_summary.json").write_text(json.dumps(evaluation_report, indent=2, ensure_ascii=False), encoding="utf-8")
torch.save({"model_state": SELECTED_STATE, "calibration": SELECTED_CALIBRATION, "evaluation": evaluation_report}, OUT / "selected_checkpoint.pt")

_, representative_traces = evaluate_model_state(
    SELECTED_STATE, 2, panel_names=final_panel[: min(4, len(final_panel))], trace_limit=CFG["MAX_VIS_REPLAYS"],
    gated=True, calibration=SELECTED_CALIBRATION, seed_offset=CFG["EVAL_SEED_OFFSET"] + 3_000_003,
)
for index, trace in enumerate(representative_traces):
    (OUT / "replays" / f"representative_{index:02d}.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")
log_event("checkpoint_selected", label=SELECTED_LABEL, candidate_score=round(CANDIDATE_SUMMARY["score"], 4),
          control=CONTROL_NAME, control_score=round(CONTROL_SUMMARY["score"], 4), score_delta=round(score_delta, 4),
          lcb95=round(PAIR_CI["lcb95"], 4), failure_delta=round(failure_delta, 4),
          heldout_calibration=SELECTED_CALIBRATION_GATE_PASSED, promotion_passed=PROMOTION_PASSED)

# %% [notebook cell 22]
# 11. Export the selected calibration and build the compact hybrid runtime
MODEL.load_state_dict(SELECTED_STATE); MODEL.eval()
deploy_model_path = BUILD / "policy_deploy.npz"
np.savez_compressed(
    deploy_model_path,
    feature_mean=FEATURE_MEAN.astype(np.float32), feature_std=FEATURE_STD.astype(np.float32),
    card_embedding=MODEL.card_embedding.weight.detach().cpu().numpy().astype(np.float32),
    target_expert=MODEL.expert_embedding.weight[TARGET_EXPERT_IDX].detach().cpu().numpy().astype(np.float32),
    fc1_weight=MODEL.fc1.weight.detach().cpu().numpy().astype(np.float32), fc1_bias=MODEL.fc1.bias.detach().cpu().numpy().astype(np.float32),
    fc2_weight=MODEL.fc2.weight.detach().cpu().numpy().astype(np.float32), fc2_bias=MODEL.fc2.bias.detach().cpu().numpy().astype(np.float32),
    policy_weight=MODEL.policy.weight.detach().cpu().numpy().astype(np.float32), policy_bias=MODEL.policy.bias.detach().cpu().numpy().astype(np.float32),
    q_weight=MODEL.q.weight.detach().cpu().numpy().astype(np.float32), q_bias=MODEL.q.bias.detach().cpu().numpy().astype(np.float32),
    q_coef=np.asarray([CFG["Q_COEF"]], dtype=np.float32),
    baseline_bonus=np.asarray([CFG["BASELINE_BONUS"]], dtype=np.float32),
    calibration_temperature=np.asarray([SELECTED_CALIBRATION["temperature"]], dtype=np.float32),
    global_gate=np.asarray([float(SELECTED_CALIBRATION["global"].get("enabled", False)), SELECTED_CALIBRATION["global"]["confidence"], SELECTED_CALIBRATION["global"]["margin"]], dtype=np.float32),
    context_hashes=np.asarray([MOD_A._ml_hash("runtime_context", key) for key in SELECTED_CALIBRATION["contexts"]], dtype=np.int64),
    context_gates=np.asarray([[1.0, gate["confidence"], gate["margin"]] for gate in SELECTED_CALIBRATION["contexts"].values()], dtype=np.float32).reshape(-1, 3),
)

RUNTIME_SOURCE = r"""

# ---- PTCGABC compact NumPy policy with baseline fallback ----
import os as _ml_os
import numpy as _ml_np

_baseline_agent = agent
_ML_STATS = {"model_loaded": False, "model_calls": 0, "model_overrides": 0, "fallbacks": 0, "low_confidence": 0}

def _ml_model_roots():
    roots = []
    file_value = globals().get("__file__")
    if file_value:
        try:
            roots.append(_ml_os.path.dirname(_ml_os.path.abspath(file_value)))
        except Exception:
            pass
    roots.extend(["/kaggle_simulations/agent", _ml_os.getcwd()])
    result = []
    for root in roots:
        if root and root not in result:
            result.append(root)
    return result

def _ml_load_model():
    for root in _ml_model_roots():
        model_path = _ml_os.path.join(root, "policy_deploy.npz")
        try:
            data = _ml_np.load(model_path, allow_pickle=False)
            model = {key: data[key] for key in data.files}
            if model["feature_mean"].shape[0] == _ML_NUM_DIM:
                _ML_STATS["model_loaded"] = True
                return model
        except Exception:
            continue
    return None

_ML_MODEL = _ml_load_model()

def _ml_forward(nums, cats):
    model = _ML_MODEL
    num = (_ml_np.asarray(nums, dtype=_ml_np.float32) - model["feature_mean"]) / _ml_np.maximum(model["feature_std"], 1e-8)
    cat = _ml_np.asarray(cats, dtype=_ml_np.int64)
    embedded = model["card_embedding"][cat].reshape(-1)
    x = _ml_np.concatenate([num, embedded, model["target_expert"]]).astype(_ml_np.float32, copy=False)
    h1 = _ml_np.maximum(0.0, model["fc1_weight"] @ x + model["fc1_bias"])
    h2 = _ml_np.maximum(0.0, model["fc2_weight"] @ h1 + model["fc2_bias"])
    policy = float((model["policy_weight"] @ h2 + model["policy_bias"])[0])
    q = float((model["q_weight"] @ h2 + model["q_bias"])[0])
    return policy, q

def _ml_softmax(values):
    values = _ml_np.asarray(values, dtype=_ml_np.float32)
    values = values - values.max()
    probs = _ml_np.exp(_ml_np.clip(values, -40.0, 40.0))
    return probs / max(float(probs.sum()), 1e-8)

def _ml_runtime_gate(obs):
    gate = _ML_MODEL["global_gate"]
    context_hash = _ml_hash("runtime_context", _ml_get(_ml_get(obs, "select", None), "context", "unknown"))
    hashes = _ML_MODEL["context_hashes"]
    if len(hashes):
        matches = _ml_np.flatnonzero(hashes == context_hash)
        if len(matches):
            gate = _ML_MODEL["context_gates"][int(matches[0])]
    return bool(gate[0] > 0.5), float(gate[1]), float(gate[2])

def agent(obs_dict):
    obs = to_observation_class(obs_dict)
    base = _baseline_agent(obs_dict)
    if _ML_MODEL is None or obs.select is None or not obs.select.option:
        return base
    n = len(obs.select.option)
    k = len(base) if isinstance(base, list) else 0
    if k < int(obs.select.minCount) or k > int(obs.select.maxCount) or k < 1 or k > n:
        return base
    try:
        rows = [_ml_features(obs, option, index in base) for index, option in enumerate(obs.select.option)]
        q_coef = float(_ML_MODEL["q_coef"][0])
        baseline_bonus = float(_ML_MODEL["baseline_bonus"][0])
        scores = []
        for nums, cats in rows:
            policy, q = _ml_forward(nums, cats)
            scores.append(policy + q_coef * q + baseline_bonus * float(nums[_ML_BASELINE_FLAG_INDEX]))
        temperature = max(0.25, float(_ML_MODEL["calibration_temperature"][0]))
        calibrated = _ml_np.asarray(scores, dtype=_ml_np.float32) / temperature
        probs = _ml_softmax(calibrated)
        order = _ml_np.argsort(-calibrated)
        selected = sorted(int(x) for x in order[:k])
        confidence = float(probs[selected].sum())
        margin = float(calibrated[order[k - 1]] - calibrated[order[k]]) if k < n else 1.0
        enabled, min_confidence, min_margin = _ml_runtime_gate(obs)
        _ML_STATS["model_calls"] += 1
        if not enabled or confidence < min_confidence or margin < min_margin:
            _ML_STATS["low_confidence"] += 1
            return base
        if selected != sorted(int(x) for x in base):
            _ML_STATS["model_overrides"] += 1
        return selected
    except Exception:
        _ML_STATS["fallbacks"] += 1
        return base

def submission_agent(obs_dict):
    return agent(obs_dict)
"""

hybrid_main = SELECTED_PAYLOAD["main_py"] + "\n\n" + FEATURE_CORE_SOURCE + RUNTIME_SOURCE
(BUILD / "main.py").write_text(hybrid_main, encoding="utf-8")
deploy_manifest = {
    "trained": True, "pipeline_version": CFG["PIPELINE_VERSION"], "runtime_agent": "submission_agent",
    "feature_version": FEATURE_VERSION, "feature_schema_hash": FEATURE_SCHEMA_HASH,
    "selected_checkpoint": SELECTED_LABEL, "selected_state_hash": SELECTED_ROW["state_hash"],
    "deck_sha256": DECK_HASH, "baseline_main_hash": BASELINE_MAIN_HASH,
    "model_sha256": sha256_file(deploy_model_path), "main_sha256": sha256_text(hybrid_main),
    "training": {"top_agents": CFG["TOP_AGENTS"], "bc_decisions": len(groups), "ppo_valid_games": valid_games},
    "decision_score": {"q_coef": CFG["Q_COEF"], "baseline_bonus": CFG["BASELINE_BONUS"]},
    "promotion": {"passed": PROMOTION_PASSED, "control": CONTROL_NAME, "score_delta": score_delta,
                  "lcb95": PAIR_CI["lcb95"], "failure_delta": failure_delta,
                  "heldout_calibration": SELECTED_CALIBRATION_GATE_PASSED},
    "runtime_calibration": SELECTED_CALIBRATION,
}
(BUILD / "deploy_manifest.json").write_text(json.dumps(deploy_manifest, indent=2), encoding="utf-8")

import py_compile
py_compile.compile(str(BUILD / "main.py"), doraise=True)
parity_errors = []
runtime_export_errors = []
HYBRID = None
try:
    HYBRID = load_module(BUILD / "main.py", "champion_hybrid_runtime")
    if not HYBRID._ML_STATS["model_loaded"]:
        runtime_export_errors.append("hybrid_runtime_model_not_loaded")
    else:
        parity_groups = random.sample(target_test_groups, min(100, len(target_test_groups)))
        for group in parity_groups:
            for nums, cats in zip(group["num"][:3], group["cat"][:3]):
                normalized = torch.from_numpy(((nums - FEATURE_MEAN) / FEATURE_STD).astype(np.float32)).to(DEVICE)
                cat_tensor = torch.from_numpy(cats.astype(np.int64)).to(DEVICE)
                expert = torch.tensor(TARGET_EXPERT_IDX, dtype=torch.long, device=DEVICE)
                with torch.no_grad():
                    policy, q = MODEL.option_forward(normalized[None], cat_tensor[None], expert)
                runtime_policy, runtime_q = HYBRID._ml_forward(nums.tolist(), cats.tolist())
                parity_errors.append(max(abs(float(policy.item()) - runtime_policy), abs(float(q.item()) - runtime_q)))
except Exception as exc:
    runtime_export_errors.append(f"{type(exc).__name__}:{exc}")
max_parity_error = max(parity_errors) if parity_errors else float("inf")
if max_parity_error > 2e-4:
    runtime_export_errors.append(f"trainer_runtime_parity:{max_parity_error}")
RUNTIME_EXPORT_PASSED = not runtime_export_errors
if not RUNTIME_EXPORT_PASSED:
    PROMOTION_PASSED = False
    log_event("runtime_export_rejected", errors=runtime_export_errors, action="retain_exact_v2_fallback")
log_event("runtime_export_ready", model_bytes=deploy_model_path.stat().st_size, max_parity_error=max_parity_error,
          passed=RUNTIME_EXPORT_PASSED, selected_heldout_calibration=SELECTED_CALIBRATION_GATE_PASSED)
deploy_manifest["promotion"]["passed"] = PROMOTION_PASSED
deploy_manifest["promotion"]["runtime_export_passed"] = RUNTIME_EXPORT_PASSED
deploy_manifest["promotion"]["runtime_export_errors"] = runtime_export_errors
(BUILD / "deploy_manifest.json").write_text(json.dumps(deploy_manifest, indent=2), encoding="utf-8")

# %% [notebook cell 24]
# 12. Clean-room package, latency/memory audit and final working reports
import tracemalloc

candidate_archive = ROOT / "submission_candidate.tar.gz"
final_archive = ROOT / "submission.tar.gz"
for archive_path in (candidate_archive, final_archive):
    if archive_path.exists(): archive_path.unlink()
for cache_path in list((BUILD / "cg").rglob("__pycache__")):
    shutil.rmtree(cache_path, ignore_errors=True)
for pyc_path in list((BUILD / "cg").rglob("*.pyc")):
    pyc_path.unlink(missing_ok=True)
with tarfile.open(candidate_archive, "w:gz") as tar:
    tar.add(BUILD / "main.py", arcname="main.py")
    tar.add(BUILD / "deck.csv", arcname="deck.csv")
    tar.add(BUILD / "policy_deploy.npz", arcname="policy_deploy.npz")
    tar.add(BUILD / "deploy_manifest.json", arcname="deploy_manifest.json")
    tar.add(BUILD / "cg", arcname="cg")
candidate_package_size_passed = candidate_archive.stat().st_size <= CFG["MAX_SUBMISSION_BYTES"]
candidate_validation_errors = []
if not candidate_package_size_passed:
    candidate_validation_errors.append(f"candidate_package_too_large:{candidate_archive.stat().st_size}")

clean = OUT / "clean_room"
if clean.exists(): shutil.rmtree(clean)
clean.mkdir(parents=True)
with tarfile.open(candidate_archive, "r:gz") as tar:
    members = tar.getmembers()
    for member in members:
        if member.issym() or member.islnk():
            raise RuntimeError(f"Links are not allowed in submission tar: {member.name}")
        target = (clean / member.name).resolve()
        if clean.resolve() not in target.parents and target != clean.resolve():
            raise RuntimeError(f"Unsafe tar member: {member.name}")
    tar.extractall(clean, filter="data")

clean_deck = [int(x) for x in (clean / "deck.csv").read_text(encoding="utf-8").splitlines() if x.strip()]
if len(clean_deck) != 60:
    raise RuntimeError(f"Clean-room deck có {len(clean_deck)} cards")
if sha256_text("\n".join(map(str, sorted(clean_deck)))) != DECK_HASH:
    raise RuntimeError("Clean-room deck hash khác selected v2 deck")
py_compile.compile(str(clean / "main.py"), doraise=True)

old_cwd = Path.cwd()
sys.path.insert(0, str(clean))
latency_values = []
raw_globals = {"_ML_STATS": {}}
clean_smoke = {"games": 0, "wins": 0, "errors": 0}
current_memory = 0
peak_memory = 0
tracemalloc.start()
try:
    os.chdir(clean)
    raw_code = (clean / "main.py").read_text(encoding="utf-8")
    raw_globals = {"__name__": "raw_submission_agent"}
    exec(compile(raw_code, "main.py", "exec"), raw_globals)
    if not callable(raw_globals.get("submission_agent")):
        candidate_validation_errors.append("raw_exec_missing_submission_agent")
    if not raw_globals.get("_ML_STATS", {}).get("model_loaded"):
        candidate_validation_errors.append("raw_exec_model_not_loaded")
    from kaggle_environments.agent import get_last_callable
    selected_callable = get_last_callable(raw_code, path=str(clean / "main.py"))
    if getattr(selected_callable, "__name__", "") != "submission_agent":
        candidate_validation_errors.append(f"wrong_kaggle_entrypoint:{getattr(selected_callable, '__name__', None)}")

    def timed_submission(obs_dict):
        started = time.perf_counter()
        result = raw_globals["submission_agent"](obs_dict)
        latency_values.append(time.perf_counter() - started)
        return result

    clean_random_module = new_profile_module("clean_room_random", "a")
    clean_random = random_agent_factory(clean_random_module, clean_deck)
    for game_id in range(8):
        learner_index = game_id % 2
        seed = CFG["SEED"] + CFG["EVAL_SEED_OFFSET"] + 4_000_003 + game_id // 2
        if learner_index == 0:
            result, _, error, _ = play_direct(timed_submission, clean_deck, clean_random, clean_deck, seed=seed)
        else:
            result, _, error, _ = play_direct(clean_random, clean_deck, timed_submission, clean_deck, seed=seed)
        clean_smoke["games"] += 1
        clean_smoke["errors"] += int(bool(error) or result is None)
        clean_smoke["wins"] += int(not error and result == learner_index)
    if clean_smoke["errors"]:
        candidate_validation_errors.append(f"clean_room_battle_errors:{clean_smoke['errors']}")
    if raw_globals.get("_ML_STATS", {}).get("model_calls", 0) <= 0:
        candidate_validation_errors.append("clean_room_model_calls_zero")
    current_memory, peak_memory = tracemalloc.get_traced_memory()
except Exception as exc:
    candidate_validation_errors.append(f"clean_room_exception:{type(exc).__name__}:{exc}")
finally:
    tracemalloc.stop()
    os.chdir(old_cwd)
    if str(clean) in sys.path: sys.path.remove(str(clean))

# The notebook changed cwd to BUILD while loading baseline modules; leave it before cleanup.
os.chdir(ROOT)
runtime_latency = {
    "calls": len(latency_values),
    "p50_sec": float(np.percentile(latency_values, 50)) if latency_values else float("inf"),
    "p95_sec": float(np.percentile(latency_values, 95)) if latency_values else float("inf"),
    "max_sec": float(max(latency_values)) if latency_values else float("inf"),
    "limit_p95_sec": CFG["RUNTIME_P95_LIMIT_SEC"],
}
runtime_latency["passed"] = bool(runtime_latency["calls"] > 0 and runtime_latency["p95_sec"] <= CFG["RUNTIME_P95_LIMIT_SEC"])
runtime_resources = {
    "tracemalloc_current_bytes": int(current_memory), "tracemalloc_peak_bytes": int(peak_memory),
    "model_bytes": (clean / "policy_deploy.npz").stat().st_size,
    "candidate_tar_bytes": candidate_archive.stat().st_size,
}
(OUT / "runtime_latency.json").write_text(json.dumps(runtime_latency, indent=2), encoding="utf-8")
(OUT / "runtime_resources.json").write_text(json.dumps(runtime_resources, indent=2), encoding="utf-8")
if not runtime_latency["passed"]:
    candidate_validation_errors.append(f"runtime_p95_latency:{runtime_latency['p95_sec']}")

CANDIDATE_RUNTIME_GATE_PASSED = bool(RUNTIME_EXPORT_PASSED and candidate_package_size_passed and not candidate_validation_errors)
if not CANDIDATE_RUNTIME_GATE_PASSED:
    PROMOTION_PASSED = False
    log_event("candidate_runtime_rejected", errors=candidate_validation_errors, action="retain_exact_v2_fallback")
evaluation_report["runtime_candidate_gate"] = {
    "passed": CANDIDATE_RUNTIME_GATE_PASSED,
    "export_passed": RUNTIME_EXPORT_PASSED,
    "package_size_passed": candidate_package_size_passed,
    "errors": candidate_validation_errors,
    "latency": runtime_latency,
}
evaluation_report["promotion_passed"] = PROMOTION_PASSED
(OUT / "evaluation_summary.json").write_text(json.dumps(evaluation_report, indent=2, ensure_ascii=False), encoding="utf-8")
deploy_manifest["promotion"]["passed"] = PROMOTION_PASSED
deploy_manifest["promotion"]["candidate_runtime_gate_passed"] = CANDIDATE_RUNTIME_GATE_PASSED
deploy_manifest["promotion"]["candidate_validation_errors"] = candidate_validation_errors
(BUILD / "deploy_manifest.json").write_text(json.dumps(deploy_manifest, indent=2), encoding="utf-8")
# Rebuild only to synchronize the diagnostic manifest; validated executable/model bytes are unchanged.
with tarfile.open(candidate_archive, "w:gz") as tar:
    tar.add(BUILD / "main.py", arcname="main.py")
    tar.add(BUILD / "deck.csv", arcname="deck.csv")
    tar.add(BUILD / "policy_deploy.npz", arcname="policy_deploy.npz")
    tar.add(BUILD / "deploy_manifest.json", arcname="deploy_manifest.json")
    tar.add(BUILD / "cg", arcname="cg")
runtime_resources["candidate_tar_bytes"] = candidate_archive.stat().st_size
(OUT / "runtime_resources.json").write_text(json.dumps(runtime_resources, indent=2), encoding="utf-8")

if PROMOTION_PASSED:
    shutil.copy2(candidate_archive, final_archive)
    FINAL_CHOICE = "candidate_promoted"
else:
    shutil.copy2(EXACT_V2_TAR, final_archive)
    FINAL_CHOICE = "exact_v2_retained_candidate_rejected"
shutil.copy2(BUILD / "policy_deploy.npz", OUT / "policy_deploy.npz")
shutil.copy2(BUILD / "deploy_manifest.json", OUT / "deploy_manifest.json")
shutil.copy2(candidate_archive, OUT / "submission_candidate.tar.gz")
shutil.copy2(final_archive, OUT / "submission.tar.gz")

package_manifest = {
    "final_choice": FINAL_CHOICE,
    "candidate_archive": str(candidate_archive), "candidate_sha256": sha256_file(candidate_archive),
    "candidate_bytes": candidate_archive.stat().st_size,
    "final_archive": str(final_archive), "final_sha256": sha256_file(final_archive),
    "final_bytes": final_archive.stat().st_size,
    "candidate_files": sorted(member.name for member in members if member.isfile()),
    "deck_cards": len(clean_deck), "deck_hash": DECK_HASH,
    "raw_exec_model_loaded": raw_globals.get("_ML_STATS", {}).get("model_loaded", False),
    "clean_room_smoke": clean_smoke, "clean_room_model_stats": raw_globals.get("_ML_STATS", {}),
    "candidate_runtime_gate_passed": CANDIDATE_RUNTIME_GATE_PASSED,
    "candidate_validation_errors": candidate_validation_errors,
    "runtime_parity_max_error": max_parity_error, "runtime_latency": runtime_latency,
    "runtime_resources": runtime_resources, "promotion": evaluation_report,
}
(OUT / "package_manifest.json").write_text(json.dumps(package_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

top10_lines = [
    f"| {row['rank']} | {row['team_name']} | `{row['rating_track']}` | {row['current_score']:.1f} | {row['archetype']} | "
    f"{row['deck_similarity_to_v2']:.2f} | {row['bc_decisions']:,} | {row['effective_weight']:.3f} |"
    for row in selected_rows
]
data_report = f"""# Data Report

| Rank | Team | Rating track | Current score | Archetype | Deck similarity | BC decisions | Effective share |
|---:|---|---|---:|---|---:|---:|---:|
{chr(10).join(top10_lines)}

- Daily datasets: {len(daily_roots)}
- Rating lookback dates: {rating_scan_dates}
- Expert candidates checked: {len(candidate_rows)}; backfilled into BC top-10: {backfilled_experts}
- Date range: {min(available_dates)} to {max(available_dates)}
- Episodes: {len(seen_training_episodes):,}
- Decisions/options: {len(groups):,} / {sum(len(g['y']) for g in groups):,}
- Split: {split_strategy}; episode overlap = 0
- Target-deck train/valid/test: {len(target_train_groups):,} / {len(target_valid_groups):,} / {len(target_test_groups):,}
- Parse failure rate: {parse_failure_rate:.3%}
- deckCount nonzero: own={feature_gates['own_deck_nonzero_rate']:.3%}, opp={feature_gates['opp_deck_nonzero_rate']:.3%}
- Opponent handCount std: {feature_gates['opp_hand_std']:.4f}
- Feature warnings: {feature_warnings}
- Identity caveat: TeamName+deck is stable; same-team/same-deck policies are separated only when the rating-track evidence gate passes.
"""
(REPORTS / "data_report.md").write_text(data_report, encoding="utf-8")

final_report = f"""# Champion BC + Failure-Directed PPO Run

## Training

- Top expert identities: {CFG['TOP_AGENTS']}
- BC decisions: {len(groups):,}
- Target BC valid/test accuracy: {target_valid_metrics.get('accuracy', 0):.4f} / {target_test_metrics.get('accuracy', 0):.4f}
- Selected held-out calibration: {SELECTED_CALIBRATION_GATE_PASSED}; held-out lift={SELECTED_CALIBRATION['heldout']['lift']:+.4f}
- Strict source-test clones: {len(clone_qualified)}; PFSP proxies: {len(clone_league)}
- Descriptive failure cases: {len(failure_rows):,}; replayable PPO scenarios: {len(FAILURE_SCENARIOS):,}
- PPO valid games: {valid_games:,}/{CFG['PPO_TARGET_VALID_GAMES']:,}
- PPO stage reached: {curriculum_stage(valid_games)}; stop reason: {PPO_STOP_REASON}; Hall of Fame: {len(HOF_STATES)}

## Tournament

- Selected checkpoint: {SELECTED_LABEL} (screened ungated, then recalibrated)
- Exact-v2 control score: {CONTROL_SUMMARY['score']:.4f}
- Candidate score: {CANDIDATE_SUMMARY['score']:.4f}
- Paired delta and 95% CI: {score_delta:+.4f} [{PAIR_CI['lcb95']:+.4f}, {PAIR_CI['ucb95']:+.4f}]
- Failure-panel delta: {failure_delta:+.4f}; major regressions: {major_regressions}
- Promotion passed: {PROMOTION_PASSED}
- Deck audit is diagnostic only: {DECK_AUDIT['profiles']}

## Package

- Final choice: {FINAL_CHOICE}
- Candidate: {candidate_archive}
- Final submission: {final_archive}
- Final SHA256: {package_manifest['final_sha256']}
- Runtime p50/p95/max: {runtime_latency['p50_sec']:.4f}/{runtime_latency['p95_sec']:.4f}/{runtime_latency['max_sec']:.4f} sec
- Peak traced memory: {runtime_resources['tracemalloc_peak_bytes'] / (1024**2):.2f} MiB
- Runtime max parity error: {max_parity_error:.8f}
- Candidate runtime gate: {CANDIDATE_RUNTIME_GATE_PASSED}; errors={candidate_validation_errors}

Chỉ resume trực tiếp khi stop reason là `session_soft_limit`. Nếu dừng vì high error rate, dùng exact-v2 fallback và kiểm tra opponent/error diagnostics trước khi resume. `PPO_TARGET_VALID_GAMES` là mốc tuyệt đối.
Mục tiêu >1100 là research target, không phải cam kết từ local proxy evaluation.
"""
(OUT / "final_summary.md").write_text(final_report, encoding="utf-8")

try:
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 2, figsize=(14, 9))
    names = [f"#{row['rank']}" for row in selected_rows]
    axes[0, 0].bar(names, [row["current_score"] for row in selected_rows], color="#2878B5")
    axes[0, 0].set_title("Current top-10 inferred scores")
    axes[0, 1].bar(names, [row["effective_weight"] for row in selected_rows], color="#E07A2D")
    axes[0, 1].set_title("Effective BC sample share")
    bc_points = [row for row in bc_history if "epoch" in row]
    if bc_points: axes[1, 0].plot([row["epoch"] for row in bc_points], [row["valid"]["accuracy"] for row in bc_points], marker="o", label="universal")
    if target_history: axes[1, 0].plot([row["epoch"] for row in target_history], [row["valid"]["accuracy"] for row in target_history], marker="o", label="target")
    axes[1, 0].set_title("BC validation accuracy"); axes[1, 0].legend()
    pfsp_names = [name for name, stats in PFSP_STATS.items() if stats["games"] > 0 and name in opponent_specs]
    pfsp_names = sorted(pfsp_names, key=lambda name: PFSP_STATS[name]["games"], reverse=True)[:10]
    axes[1, 1].barh(pfsp_names, [PFSP_STATS[name]["games"] for name in pfsp_names], color="#3A9D5D")
    axes[1, 1].set_title("PFSP exposure")
    figure.tight_layout(); figure.savefig(REPORTS / "training_dashboard.png", dpi=140); plt.close(figure)
except Exception as exc:
    (REPORTS / "plot_error.txt").write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")

log_event("done", elapsed_sec=round(time.time() - SESSION_STARTED, 2), final_choice=FINAL_CHOICE,
          final_archive=str(final_archive), final_bytes=final_archive.stat().st_size,
          runtime_p95_sec=runtime_latency["p95_sec"])
(OUT / "events.jsonl").write_text("\n".join(json.dumps(row, ensure_ascii=False, default=str) for row in EVENTS) + "\n", encoding="utf-8")
os.chdir(ROOT)
shutil.rmtree(clean, ignore_errors=True)
shutil.rmtree(OUT / "baselines", ignore_errors=True)
shutil.rmtree(BUILD, ignore_errors=True)
print("\n" + final_report)
