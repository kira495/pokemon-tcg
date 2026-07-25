# Extracted from penguin069__private-ptcg-rl-dataset.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
# ---- Imports & setup (CPU only) ----
import glob
import json
import math
import os
import random
import sys
import time
import pickle
import gzip
import resource
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor

# ---- Find the cg library ----
cg_paths = glob.glob('/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission/cg', recursive=True)
if cg_paths:
    sys.path.append(os.path.dirname(cg_paths[0]))
else:
    # Fallback: look in the competition dataset
    cg_paths = glob.glob('/kaggle/input/**/cg', recursive=True)
    if cg_paths:
        sys.path.append(os.path.dirname(cg_paths[0]))

from cg.api import (
    AreaType, Card, Observation, OptionType, PlayerState, Pokemon,
    SearchState, SelectContext, all_attack, all_card_data,
    search_begin, search_end, search_step, to_observation_class,
)
from cg.game import battle_start, battle_finish, battle_select

# ---- Card data ----
all_card = all_card_data()
card_table = {c.cardId: c for c in all_card}
card_count = max(all_card, key=lambda c: c.cardId).cardId + 1
attack_count = max(all_attack(), key=lambda a: a.attackId).attackId + 1
print(f"Cards: {len(all_card)}, Max Card ID: {card_count-1}, Max Attack ID: {attack_count-1}")

# ---- CPU detection (cgroup-aware, more reliable than os.cpu_count() alone) ----
def usable_cpu_count():
    if hasattr(os, 'sched_getaffinity'):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 4

N_CPUS = usable_cpu_count()
N_WORKERS = max(1, N_CPUS - 1)  # leave 1 core for the main process
print(f"Detected {N_CPUS} usable CPUs, using {N_WORKERS} worker processes")

OUTPUT_DIR = '/kaggle/working/parsed_episodes'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# %% [notebook cell 3]
# ---- Discover all episode replay JSON files ----
episode_dirs = glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-06-16')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-06-17')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-06-18')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-06-19')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-06-20')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-06-21')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-06-22')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-06-23')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-06-24')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-06-25')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-06-26')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-06-27')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-06-28')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-06-29')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-06-30')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-07-01')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-07-02')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-07-03')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-07-04')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-07-05')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-07-06')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-07-07')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-07-08')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-07-09')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-07-10')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-07-11')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-07-12')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-07-13')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-07-14')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-07-15')
episode_dirs += glob.glob('/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-2026-07-16')
# Also check the main competition dataset
episode_dirs += glob.glob('/kaggle/input/competitions/pokemon-tcg-ai-battle')

# ---- Collect files PER DIRECTORY (keep date grouping so we can interleave later) ----
files_by_dir = {}
for d in episode_dirs:
    json_files = glob.glob(os.path.join(d, '**', '*.json'), recursive=True)
    files_by_dir[d] = json_files

# Deduplicate by filename, preserving which directory each unique file came from
seen = set()
files_by_dir_dedup = defaultdict(list)
for d in episode_dirs:
    for f in files_by_dir.get(d, []):
        basename = os.path.basename(f)
        if basename not in seen:
            seen.add(basename)
            files_by_dir_dedup[d].append(f)

total_unique = sum(len(v) for v in files_by_dir_dedup.values())
print(f"Found {total_unique} unique episode replay files across {len(episode_dirs)} directories")
for d in episode_dirs:
    print(f"  {os.path.basename(d)}: {len(files_by_dir_dedup.get(d, []))} files")

# ---- Interleave files across dates (round-robin) so any prefix of the list ----
# ---- is a representative sample across the FULL date range, not just the ----
# ---- earliest dates. This matters because downstream we cap total parsed ----
# ---- samples for memory reasons, and a naive date-ordered concatenation would ----
# ---- silently drop every date after the first one or two directories.
random.seed(42)
per_dir_lists = list(files_by_dir_dedup.values())
for flist in per_dir_lists:
    random.shuffle(flist)  # shuffle within each date too, so order isn't file-creation-order

all_episode_files = []
idx = 0
while True:
    added = False
    for flist in per_dir_lists:
        if idx < len(flist):
            all_episode_files.append(flist[idx])
            added = True
    if not added:
        break
    idx += 1

print(f"Interleaved {len(all_episode_files)} files across all dates (round-robin, shuffled within date)")

# %% [notebook cell 4]
# ---- Feature Engineering ----
# Same sparse encoding scheme as the official RL sample notebook
# but with improvements for behavioral cloning from replays

NUM_WORDS_ENCODER = 24
ENCODER_SIZE = 22000

DECODER_MAIN_FEATURE = 8
DECODER_ATTACK_OFFSET = 14
DECODER_CARD_OFFSET = DECODER_ATTACK_OFFSET + attack_count
DECODER_SIZE = DECODER_CARD_OFFSET + (1 + DECODER_MAIN_FEATURE + SelectContext.RECOVER_SPECIAL_CONDITION) * card_count

MAX_ACTIONS = 64  # Max action combinations to consider

print(f"Encoder vocab size: {ENCODER_SIZE}")
print(f"Decoder vocab size: {DECODER_SIZE}")

# %% [notebook cell 5]
class SparseVector:
    """Efficient sparse input for EmbeddingBag layers."""
    def __init__(self):
        self.index = []
        self.value = []
        self.offset = []
        self.pos = 0

    def add(self, index, value):
        value = float(value)
        if value != 0.0:
            self.index.append(self.pos + index)
            self.value.append(value)

    def add_pos(self, pos):
        self.pos += pos

    def add_single(self, value):
        value = float(value)
        if value != 0.0:
            self.index.append(self.pos)
            self.value.append(value)
        self.pos += 1

    def word_start(self):
        self.offset.append(len(self.index))

def add_card(sv, card):
    if card is not None:
        sv.add(card.id, 1)
    sv.add_pos(card_count)

def add_cards(sv, cards, value):
    if cards is not None:
        for card in cards:
            sv.add(card.id, value)
    sv.add_pos(card_count)

def add_pokemon(sv, poke):
    if poke is None:
        sv.add_single(1)
        sv.add_pos(1 + 3 * card_count)
    else:
        sv.add_single(0)
        sv.add_single(poke.hp / 400)
        add_card(sv, poke)
        add_cards(sv, poke.tools, 1.0)
        add_cards(sv, poke.energyCards, 0.5)

def add_player(sv, ps):
    sv.add_single(ps.deckCount / 60)
    sv.add_single(len(ps.discard) / 60)
    sv.add_single(ps.handCount / 8)
    sv.add_single(len(ps.bench) / 5)
    sv.add(len(ps.prize), 1)
    sv.add_pos(7)
    sv.add_single(ps.poisoned)
    sv.add_single(ps.burned)
    sv.add_single(ps.asleep)
    sv.add_single(ps.paralyzed)
    sv.add_single(ps.confused)
    add_cards(sv, ps.discard, 0.25)

def get_encoder_input(obs, your_deck):
    your_index = obs.current.yourIndex
    state = obs.current
    sv = SparseVector()
    for i in range(2):
        ps = state.players[i ^ your_index]
        for j in range(8):
            sv.word_start()
            pos = sv.pos
            if j < len(ps.bench):
                add_pokemon(sv, ps.bench[j])
            else:
                add_pokemon(sv, None)
            if j != 7:
                sv.pos = pos
    for i in range(2):
        ps = state.players[i ^ your_index]
        sv.word_start()
        if len(ps.active) > 0:
            add_pokemon(sv, ps.active[0])
        else:
            add_pokemon(sv, None)
    for i in range(2):
        ps = state.players[i ^ your_index]
        sv.word_start()
        add_player(sv, ps)
    sv.word_start()
    add_cards(sv, state.players[your_index].hand, 0.25)
    sv.word_start()
    for card_id in your_deck:
        sv.add(card_id, 0.25)
    sv.add_pos(card_count)
    sv.word_start()
    add_cards(sv, state.stadium, 1.0)
    sv.word_start()
    sv.add_single(1)
    sv.add_single(state.turn / 10)
    sv.add_single(state.firstPlayer == your_index)
    return sv

def get_card(obs, area, index, player_index):
    ps = obs.current.players[player_index]
    match area:
        case AreaType.DECK: return obs.select.deck[index]
        case AreaType.HAND: return ps.hand[index]
        case AreaType.DISCARD: return ps.discard[index]
        case AreaType.ACTIVE: return ps.active[index]
        case AreaType.BENCH: return ps.bench[index]
        case AreaType.PRIZE: return ps.prize[index]
        case AreaType.STADIUM: return obs.current.stadium[index]
        case AreaType.LOOKING: return obs.current.looking[index]
        case _: return None

def decoder_main(sv, feature_index, card):
    if card is not None:
        sv.add(DECODER_CARD_OFFSET + feature_index * card_count + card.id, 1)

def decoder_card_id(sv, context, card_id):
    sv.add(DECODER_CARD_OFFSET + (DECODER_MAIN_FEATURE + context) * card_count + card_id, 1)

def decoder_card(sv, context, card):
    if card is not None:
        decoder_card_id(sv, context, card.id)

def get_decoder_input(obs, actions):
    sv = SparseVector()
    your_index = obs.current.yourIndex
    ps = obs.current.players[your_index]
    context = obs.select.context
    for action in actions:
        sv.word_start()
        if len(action) == 0:
            sv.add(0, 1)
            continue
        for i in action:
            o = obs.select.option[i]
            match o.type:
                case OptionType.END: sv.add(1, 1)
                case OptionType.YES: sv.add(2, 1)
                case OptionType.NO: sv.add(3, 1)
                case OptionType.SPECIAL_CONDITION: sv.add(4 + o.specialConditionType, 1)
                case OptionType.NUMBER: sv.add(9 + min(o.number, 4), 1)
                case OptionType.ATTACK: sv.add(DECODER_ATTACK_OFFSET + o.attackId, 1)
                case OptionType.PLAY: decoder_main(sv, 0, ps.hand[o.index])
                case OptionType.ATTACH:
                    decoder_main(sv, 1, get_card(obs, o.area, o.index, your_index))
                    decoder_main(sv, 2, get_card(obs, o.inPlayArea, o.inPlayIndex, your_index))
                case OptionType.EVOLVE:
                    decoder_main(sv, 3, get_card(obs, o.area, o.index, your_index))
                    decoder_main(sv, 4, get_card(obs, o.inPlayArea, o.inPlayIndex, your_index))
                case OptionType.ABILITY: decoder_main(sv, 5, get_card(obs, o.area, o.index, your_index))
                case OptionType.DISCARD: decoder_main(sv, 6, get_card(obs, o.area, o.index, your_index))
                case OptionType.RETREAT: decoder_main(sv, 7, ps.active[0])
                case OptionType.CARD: decoder_card(sv, context, get_card(obs, o.area, o.index, o.playerIndex))
                case OptionType.TOOL_CARD:
                    card = get_card(obs, o.area, o.index, o.playerIndex)
                    decoder_card(sv, context, card.tools[o.toolIndex])
                case OptionType.ENERGY_CARD | OptionType.ENERGY:
                    card = get_card(obs, o.area, o.index, o.playerIndex)
                    decoder_card(sv, context, card.energyCards[o.energyIndex])
                case OptionType.SKILL: decoder_card_id(sv, context, o.cardId)
    return sv

print("Feature functions loaded.")

# %% [notebook cell 6]
class EpisodeParser:
    """Parse episode replay JSONs into (state, action, reward) training samples.

    Each step in the replay contains the full observation and the action taken.
    We extract behavioral cloning targets from the WINNING player's perspective.
    """

    @staticmethod
    def parse_file(filepath):
        """Parse a single episode file. Returns list of training samples."""
        try:
            with open(filepath, 'r') as f:
                episode = json.load(f)
        except Exception:
            return []

        rewards = episode.get('rewards', [0, 0])
        steps = episode.get('steps', [])
        if not steps or len(rewards) < 2:
            return []

        rewards = [r if r is not None else 0 for r in rewards]

        # Determine winner (1 = player 0 won, -1 = player 1 won, 0 = draw)
        winner = -1
        if rewards[0] > rewards[1]:
            winner = 0
        elif rewards[1] > rewards[0]:
            winner = 1
        else:
            winner = 2  # draw

        # Extract deck lists from step 0 visualize data
        decks = [None, None]
        try:
            viz = steps[0][0].get('visualize', [{}])
            if viz and 'action' in viz[0]:
                for pi in range(2):
                    decks[pi] = viz[0]['action'][pi]
        except (IndexError, KeyError, TypeError):
            pass

        samples = []
        for step_data in steps:
            for agent_data in step_data:
                obs_dict = agent_data.get('observation', {})
                action = agent_data.get('action', [])

                # Skip if no valid observation or select
                if not obs_dict or obs_dict.get('current') is None:
                    continue
                if obs_dict.get('select') is None:
                    continue
                if not action:
                    continue

                current = obs_dict['current']
                your_index = current.get('yourIndex', 0)

                # Only learn from the winner's moves (or both if draw)
                if winner != 2 and your_index != winner:
                    continue

                try:
                    obs = to_observation_class(obs_dict)
                    if obs.select is None or not obs.select.option:
                        continue

                    num_options = len(obs.select.option)
                    if num_options <= 1:
                        continue  # trivial choice

                    deck = decks[your_index] if decks[your_index] else []

                    # Generate action combinations (same as sample notebook)
                    actions = []
                    indices = list(range(obs.select.maxCount))
                    for _ in range(MAX_ACTIONS):
                        actions.append(indices.copy())
                        for i in range(len(indices)):
                            idx = len(indices) - i - 1
                            if indices[idx] < num_options - i - 1:
                                indices[idx] += 1
                                for j in range(idx + 1, len(indices)):
                                    indices[j] = indices[j - 1] + 1
                                break
                        else:
                            break

                    if not actions:
                        continue

                    # Find which action matches the replay
                    action_set = set(action)
                    target_idx = -1
                    for ai, a in enumerate(actions):
                        if set(a) == action_set:
                            target_idx = ai
                            break

                    if target_idx < 0:
                        continue  # action not in our enumeration

                    # Compute features
                    sv_enc = get_encoder_input(obs, deck)
                    sv_dec = get_decoder_input(obs, actions)

                    # Create target: +1 for chosen action, -1 for others
                    policy_target = [-0.5] * len(actions)
                    policy_target[target_idx] = 1.0

                    # Value target: +1 for winner, -1 for loser
                    if winner == 2:
                        value_target = 0.0
                    elif your_index == winner:
                        value_target = 1.0
                    else:
                        value_target = -1.0

                    samples.append({
                        'sv_enc': sv_enc,
                        'sv_dec': sv_dec,
                        'value': value_target,
                        'policy': policy_target,
                        'n_actions': len(actions),
                    })
                except Exception:
                    continue

        return samples

print(f"EpisodeParser ready. Will process {len(all_episode_files)} files.")

# %% [notebook cell 8]
print("Parsing episode replays...")
t0 = time.time()

SHARD_SIZE = 50_000       # samples per output shard file
PARSE_CHUNK = 500         # files per executor.map() round
RAM_BUDGET_GB = 30.0      # Kaggle CPU-only session RAM ceiling (adjust if your instance differs)
RAM_SAFETY_MARGIN_GB = 6.0  # this notebook has no model/optimizer competing for RAM
RAM_CAP_GB = RAM_BUDGET_GB - RAM_SAFETY_MARGIN_GB

def current_rss_gb():
    """Resident set size of this process, in GB. ru_maxrss is in KB on Linux."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)

current_shard = []
shard_idx = 0
total_samples = 0
files_done = 0
stopped_reason = None

def flush_shard():
    global current_shard, shard_idx
    if not current_shard:
        return
    path = os.path.join(OUTPUT_DIR, f'shard_{shard_idx:04d}.pkl.gz')
    with gzip.open(path, 'wb', compresslevel=4) as f:
        pickle.dump(current_shard, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"    -> wrote {len(current_shard)} samples to {os.path.basename(path)}")
    shard_idx += 1
    current_shard = []

with ProcessPoolExecutor(max_workers=N_WORKERS) as executor:
    for chunk_start in range(0, len(all_episode_files), PARSE_CHUNK):
        chunk_files = all_episode_files[chunk_start:chunk_start + PARSE_CHUNK]

        for samples in executor.map(EpisodeParser.parse_file, chunk_files, chunksize=8):
            if samples:
                current_shard.extend(samples)
                total_samples += len(samples)
                if len(current_shard) >= SHARD_SIZE:
                    flush_shard()

        files_done = min(chunk_start + PARSE_CHUNK, len(all_episode_files))
        elapsed = time.time() - t0
        rss_gb = current_rss_gb()
        print(f"  Parsed {files_done}/{len(all_episode_files)} files, "
              f"{total_samples} samples total, {elapsed:.1f}s, RSS={rss_gb:.2f}GB", flush=True)

        if rss_gb > RAM_CAP_GB:
            stopped_reason = f"RAM cap reached ({rss_gb:.2f}GB > {RAM_CAP_GB:.1f}GB)"
            print(f"  ({stopped_reason} -- flushing and stopping)")
            break

flush_shard()  # flush any remainder

if stopped_reason is None:
    stopped_reason = "all files parsed"

print(f"\nDone. {total_samples} samples across {shard_idx} shards from {files_done}/{len(all_episode_files)} files")
print(f"Stopped because: {stopped_reason}")
print(f"Parsing time: {time.time()-t0:.1f}s ({(time.time()-t0)/60:.1f}min)")
print(f"Effective rate: {total_samples/max(files_done,1):.1f} samples/file")

# %% [notebook cell 9]
import json as _json

manifest = {
    'total_samples': total_samples,
    'n_shards': shard_idx,
    'shard_size': SHARD_SIZE,
    'files_parsed': files_done,
    'total_files_available': len(all_episode_files),
    'stopped_reason': stopped_reason,
    'parse_time_seconds': time.time() - t0,
}
with open(os.path.join(OUTPUT_DIR, 'manifest.json'), 'w') as f:
    _json.dump(manifest, f, indent=2)

print(_json.dumps(manifest, indent=2))

# %% [notebook cell 11]
# ---- Spot-check a shard to make sure everything round-trips correctly ----
check_shards = sorted(glob.glob(os.path.join(OUTPUT_DIR, 'shard_*.pkl.gz')))
print(f"{len(check_shards)} shard file(s) on disk")

if check_shards:
    with gzip.open(check_shards[0], 'rb') as f:
        sample_check = pickle.load(f)
    print(f"First shard has {len(sample_check)} samples")
    s = sample_check[0]
    print(f"Sample keys: {list(s.keys())}")
    print(f"  sv_enc: {len(s['sv_enc'].index)} nonzero indices, {len(s['sv_enc'].offset)} words")
    print(f"  sv_dec: {len(s['sv_dec'].index)} nonzero indices, {len(s['sv_dec'].offset)} words")
    print(f"  value: {s['value']}, n_actions: {s['n_actions']}")
    print(f"  policy target length: {len(s['policy'])}")

import os as _os
total_bytes = sum(_os.path.getsize(p) for p in check_shards)
print(f"\nTotal on-disk size: {total_bytes / 1e9:.2f} GB across {len(check_shards)} shards")
print("\nNext step: commit this notebook, then publish /kaggle/working/parsed_episodes "
      "as a Kaggle Dataset (e.g. 'ptcg-parsed-episodes-v1') and attach it to the training notebook.")
