# Extracted from rurururumi__ptcg-replay-triage-starter.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

INPUT_ROOT = Path('/kaggle/input')
OUTPUT_DIR = Path('/kaggle/working')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_JSON_FILES = 80

json_files_all = sorted(INPUT_ROOT.rglob('*.json')) if INPUT_ROOT.exists() else []
json_files = json_files_all[:MAX_JSON_FILES]
manifest_files = sorted(INPUT_ROOT.rglob('manifest.csv')) if INPUT_ROOT.exists() else []

print(f'Found {len(json_files_all)} JSON files under {INPUT_ROOT}')
print(f'Using {len(json_files)} JSON files (MAX_JSON_FILES={MAX_JSON_FILES})')

if manifest_files:
    manifest = pd.read_csv(manifest_files[0])
    print(f'Found manifest: {manifest_files[0]}')
    display(manifest.tail(5))

if not json_files:
    display(pd.DataFrame([
        {
            'status': 'No replay JSON files found',
            'what_to_add': 'Attach a daily episodes dataset such as pokemon-tcg-ai-battle-episodes-2026-07-03, or upload replay JSON files.',
            'output': 'The notebook will still write empty CSV templates to /kaggle/working.',
        }
    ]))
json_files[:5]

# %% [notebook cell 5]
CARD_HINT_KEYS = {
    'hp', 'cardType', 'energyCards', 'tools', 'attacks',
    'damage', 'preEvolution', 'specialConditions'
}


def walk(value: Any):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk(child)


def visible_card_ids(doc: Any, player_index=None) -> Counter[int]:
    counts: Counter[int] = Counter()
    for item in walk(doc):
        if not isinstance(item, dict):
            continue
        if player_index is not None and item.get('playerIndex') != player_index:
            continue
        card_id = item.get('cardId')
        if isinstance(card_id, int):
            counts[card_id] += 1
        generic_id = item.get('id')
        if isinstance(generic_id, int) and CARD_HINT_KEYS.intersection(item.keys()):
            counts[generic_id] += 1
    return counts


def visible_attack_ids(doc: Any, player_index=None) -> Counter[int]:
    counts: Counter[int] = Counter()
    for item in walk(doc):
        if not isinstance(item, dict):
            continue
        if player_index is not None and item.get('playerIndex') != player_index:
            continue
        attack_id = item.get('attackId')
        if isinstance(attack_id, int):
            counts[attack_id] += 1
    return counts


def card_summary(cards) -> str:
    if not cards:
        return ''
    ids = [str(c.get('id', '')) for c in cards if isinstance(c, dict)]
    return ' '.join(ids[:8])


def final_player_state(doc: dict[str, Any], player_index: int) -> dict[str, Any]:
    steps = doc.get('steps') or []
    for pair in reversed(steps):
        for entry in pair or []:
            current = ((entry or {}).get('observation') or {}).get('current') or {}
            players = current.get('players') or []
            if len(players) <= player_index:
                continue
            ps = players[player_index] or {}
            active = ps.get('active') or []
            bench = ps.get('bench') or []
            return {
                'active_ids': card_summary(active),
                'bench_ids': card_summary(bench),
                'bench_count': len([c for c in bench if c]),
                'deck_count': ps.get('deckCount'),
                'hand_count': ps.get('handCount'),
                'discard_count': len(ps.get('discard') or []),
            }
    return {
        'active_ids': '',
        'bench_ids': '',
        'bench_count': 0,
        'deck_count': None,
        'hand_count': None,
        'discard_count': 0,
    }

# %% [notebook cell 7]
ARCHETYPE_HINTS = {
    'archaludon_metal': {169, 190, 840, 666},
    'marnie_grimmsnarl': {646, 647, 648, 860},
    'alakazam_psychic': {741, 742, 743, 66, 305},
    'mega_lucario': {677, 678},
    'ogerpon_toolbox': {116, 117, 134, 712, 713, 748, 1051, 1052, 1256},
    'starmie_froslass': {1030, 1031},
    'great_tusk_crustle': {344, 345, 532},
    'hop_trevenant': {288, 289, 299, 304, 307, 308, 309, 310, 878, 879},
    'chandelure_control': {97, 98, 494},
}


def classify_archetype(card_counts: Counter[int]) -> str:
    ids = set(card_counts)
    scored = []
    for name, hints in ARCHETYPE_HINTS.items():
        overlap = len(ids & hints)
        if overlap:
            scored.append((overlap, name))
    return sorted(scored, reverse=True)[0][1] if scored else 'unknown'

# %% [notebook cell 9]
rows = []
attack_rows = []

for path in json_files:
    try:
        doc = json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        continue
    if not isinstance(doc, dict) or 'steps' not in doc:
        continue

    p0_card_counts = visible_card_ids(doc, 0)
    p1_card_counts = visible_card_ids(doc, 1)
    p0_attack_counts = visible_attack_ids(doc, 0)
    p1_attack_counts = visible_attack_ids(doc, 1)
    info = doc.get('info') or {}
    rewards = doc.get('rewards') or []
    teams = info.get('TeamNames') or []

    row = {
        'file': str(path),
        'episode_id': info.get('EpisodeId') or path.stem,
        'team_0': teams[0] if len(teams) > 0 else '',
        'team_1': teams[1] if len(teams) > 1 else '',
        'reward_0': rewards[0] if len(rewards) > 0 else None,
        'reward_1': rewards[1] if len(rewards) > 1 else None,
        'p0_bucket': classify_archetype(p0_card_counts),
        'p1_bucket': classify_archetype(p1_card_counts),
        'p0_unique_visible_cards': len(p0_card_counts),
        'p1_unique_visible_cards': len(p1_card_counts),
        'p0_top_attack_ids': ' '.join(str(k) for k, _ in p0_attack_counts.most_common(8)),
        'p1_top_attack_ids': ' '.join(str(k) for k, _ in p1_attack_counts.most_common(8)),
    }
    row.update({f'p0_{k}': v for k, v in final_player_state(doc, 0).items()})
    row.update({f'p1_{k}': v for k, v in final_player_state(doc, 1).items()})
    rows.append(row)

    for player, attack_counts, bucket in [
        (0, p0_attack_counts, row['p0_bucket']),
        (1, p1_attack_counts, row['p1_bucket']),
    ]:
        for attack_id, count in attack_counts.items():
            attack_rows.append({
                'episode_id': row['episode_id'],
                'player': player,
                'team': row[f'team_{player}'],
                'visible_archetype': bucket,
                'attack_id': attack_id,
                'count': count,
            })

episodes = pd.DataFrame(rows)
attack_usage = pd.DataFrame(attack_rows)

episode_cols = [
    'file', 'episode_id', 'team_0', 'team_1',
    'reward_0', 'reward_1',
    'p0_bucket', 'p1_bucket',
    'p0_unique_visible_cards', 'p1_unique_visible_cards',
    'p0_top_attack_ids', 'p1_top_attack_ids',
    'p0_active_ids', 'p0_bench_ids', 'p0_bench_count',
    'p0_deck_count', 'p0_hand_count', 'p0_discard_count',
    'p1_active_ids', 'p1_bench_ids', 'p1_bench_count',
    'p1_deck_count', 'p1_hand_count', 'p1_discard_count',
]
episode_summary = episodes[[c for c in episode_cols if c in episodes.columns]].copy() if not episodes.empty else pd.DataFrame(columns=episode_cols)

if not episodes.empty:
    p0_archetype_count = episodes['p0_bucket'].value_counts().rename_axis('visible_archetype').reset_index(name='player0_count')
    p1_archetype_count = episodes['p1_bucket'].value_counts().rename_axis('visible_archetype').reset_index(name='player1_count')
    archetype_summary = pd.merge(p0_archetype_count, p1_archetype_count, on='visible_archetype', how='outer').fillna(0)
    archetype_summary['total_count'] = archetype_summary['player0_count'] + archetype_summary['player1_count']
    archetype_summary = archetype_summary.sort_values('total_count', ascending=False)
else:
    p0_archetype_count = pd.DataFrame(columns=['visible_archetype', 'player0_count'])
    p1_archetype_count = pd.DataFrame(columns=['visible_archetype', 'player1_count'])
    archetype_summary = pd.DataFrame(columns=['visible_archetype', 'player0_count', 'player1_count', 'total_count'])

if not attack_usage.empty:
    attack_summary = (
        attack_usage
        .groupby(['visible_archetype', 'attack_id'], as_index=False)['count']
        .sum()
        .sort_values('count', ascending=False)
    )
else:
    attack_summary = pd.DataFrame(columns=['visible_archetype', 'attack_id', 'count'])

manual_cols = [
    'episode_id', 'review_player', 'team_0', 'team_1',
    'reward_0', 'reward_1', 'p0_bucket', 'p1_bucket',
    'seat', 'first_real_attacker_turn', 'loss_shape',
    'likely_actionable', 'notes',
]
manual_template = episodes[[c for c in manual_cols if c in episodes.columns]].copy() if not episodes.empty else pd.DataFrame(columns=manual_cols)
for col in manual_cols:
    if col not in manual_template.columns:
        manual_template[col] = ''
manual_template = manual_template[manual_cols]

# %% [notebook cell 10]
if episode_summary.empty:
    display(pd.DataFrame([
        {
            'status': 'No episode rows built',
            'reason': 'No replay JSON files were found in /kaggle/input.',
            'next_step': 'Attach one daily episodes dataset or upload replay JSON files, then rerun.',
        }
    ]))
else:
    display(episode_summary.head(20))
    display(p0_archetype_count.head(20))
    display(p1_archetype_count.head(20))
    display(attack_summary.head(30))
    display(manual_template.head(20))

# %% [notebook cell 13]
episode_summary.to_csv(OUTPUT_DIR / 'episode_summary.csv', index=False)
archetype_summary.to_csv(OUTPUT_DIR / 'archetype_summary.csv', index=False)
attack_summary.to_csv(OUTPUT_DIR / 'attack_usage_summary.csv', index=False)
manual_template.to_csv(OUTPUT_DIR / 'manual_loss_label_template.csv', index=False)

for name in [
    'episode_summary.csv',
    'archetype_summary.csv',
    'attack_usage_summary.csv',
    'manual_loss_label_template.csv',
]:
    print(OUTPUT_DIR / name)
