# Extracted from hitoshimochizuki__live-opponent-deck-prediction-from-revealed-cards.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
from collections import Counter

MILESTONES = (1, 2, 4, 8, 12, 20)

class RevealedCardsTracker:
    def __init__(self, opponent_index):
        self.opponent_index = opponent_index
        self.seen_serials = set()
        self.counts = Counter()

    def register(self, card_id, serial):
        if card_id is None or serial is None or serial in self.seen_serials:
            return
        self.seen_serials.add(serial)
        self.counts[card_id] += 1

    def register_pokemon(self, pokemon):
        self.register(pokemon.get('id'), pokemon.get('serial'))
        for zone in ('energyCards', 'tools', 'preEvolution'):
            for card in pokemon.get(zone) or []:
                if card:
                    self.register(card.get('id'), card.get('serial'))

    def process(self, observation):
        current = observation.get('current') or {}
        players = current.get('players') or []
        if len(players) > self.opponent_index:
            opponent = players[self.opponent_index]
            for pokemon in (opponent.get('active') or []) + (opponent.get('bench') or []):
                if pokemon:
                    self.register_pokemon(pokemon)
            for card in opponent.get('discard') or []:
                if card:
                    self.register(card.get('id'), card.get('serial'))
        for card in current.get('stadium') or []:
            if card and card.get('playerIndex') == self.opponent_index:
                self.register(card.get('id'), card.get('serial'))
        for event in observation.get('logs') or []:
            if event.get('playerIndex') != self.opponent_index:
                continue
            if event.get('type') in (6, 10, 11, 12):
                self.register(event.get('cardId'), event.get('serial'))
            if event.get('type') in (11, 12):
                self.register(event.get('cardIdTarget'), event.get('serialTarget'))

def true_decks(replay):
    for step in replay.get('steps', [])[:4]:
        if len(step) < 2:
            continue
        actions = [entry.get('action') for entry in step[:2]]
        if all(isinstance(action, list) and len(action) == 60 for action in actions):
            return actions
    first = (replay.get('steps') or [[{}]])[0][0]
    visualize = first.get('visualize') or []
    if visualize:
        actions = visualize[0].get('action')
        if isinstance(actions, list) and len(actions) >= 2:
            return actions[:2]
    return None

def replay_snapshots(replay, observer):
    tracker = RevealedCardsTracker(1 - observer)
    snapshots, next_milestone = [], 0
    for step in replay.get('steps', []):
        if len(step) <= observer:
            continue
        tracker.process(step[observer].get('observation') or {})
        total = sum(tracker.counts.values())
        while next_milestone < len(MILESTONES) and total >= MILESTONES[next_milestone]:
            snapshots.append((MILESTONES[next_milestone], dict(tracker.counts)))
            next_milestone += 1
    return snapshots

# %% [notebook cell 4]
from pathlib import Path
import hashlib
import itertools
import json
import math
import random
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import matplotlib.pyplot as plt

subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'kaggle==2.2.2'])
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.competitions.types.competition_api_service import ApiListTeamPublicSubmissionsRequest

SEED = 20260719
TOP_TEAMS = 100
EPISODES_PER_SUBMISSION = 5
COMPETITION = 'pokemon-tcg-ai-battle'
N_CARDS = 1268
ACE_SPEC_IDS = [10, 12, 13, 1080, 1082, 1085, 1088, 1089, 1092, 1093, 1095, 1096,
                1100, 1104, 1107, 1109, 1110, 1111, 1125, 1126, 1128, 1155, 1158,
                1159, 1165, 1167, 1169, 1247, 1249]
CARD_CAPS = np.array([0] + [60 if card_id in range(1, 9) else 4
                            for card_id in range(1, N_CARDS)], dtype=np.float32)

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
api = KaggleApi(); api.authenticate()
leaderboard = api.competition_leaderboard_view(COMPETITION, page_size=TOP_TEAMS)

REQUEST_INTERVAL_SECONDS = 1.1

def http_status(error):
    return getattr(getattr(error, 'response', None), 'status_code', None)

def call_with_retry(call, label, max_attempts=8, success_delay=0.0):
    for attempt in range(max_attempts):
        try:
            result = call()
            if success_delay:
                time.sleep(success_delay)
            return result
        except Exception as error:
            status = http_status(error)
            retriable = status is None or status in (408, 425, 429) or status >= 500
            if not retriable or attempt + 1 == max_attempts:
                raise
            headers = getattr(getattr(error, 'response', None), 'headers', {}) or {}
            retry_after = headers.get('Retry-After')
            try:
                delay = float(retry_after)
            except (TypeError, ValueError):
                delay = min(60.0, 3.0 * (2 ** attempt)) + random.random()
            print(f'{label}: HTTP {status or "unknown"}; retry '
                  f'{attempt + 1}/{max_attempts} in {delay:.1f}s')
            time.sleep(delay)

submission_ids = []
failed_team_ranks = []
with api.build_kaggle_client() as kaggle:
    client = kaggle.competitions.competition_api_client
    for rank, entry in enumerate(leaderboard[:TOP_TEAMS], 1):
        request = ApiListTeamPublicSubmissionsRequest()
        request.team_id = entry.to_dict()['teamId']
        try:
            response = call_with_retry(
                lambda: client.list_team_public_submissions(request),
                f'team {rank}',
                success_delay=REQUEST_INTERVAL_SECONDS,
            )
            submissions = response.to_dict().get('submissions', [])
            if submissions:
                submission_ids.append(submissions[0]['id'])
        except Exception as error:
            failed_team_ranks.append(rank)
            print(f'team {rank}: final failure '
                  f'({type(error).__name__}, HTTP {http_status(error) or "unknown"})')
        if rank % 20 == 0:
            print(f'teams {rank}/{TOP_TEAMS}, submissions={len(submission_ids)}')

assert not failed_team_ranks, (
    f'Failed to collect team submissions at ranks {failed_team_ranks}. '
    'Rerun after the API rate-limit window resets.'
)

episodes = {}
for index, submission_id in enumerate(submission_ids, 1):
    try:
        listed = call_with_retry(
            lambda: api.competition_list_episodes(submission_id),
            f'submission {submission_id}',
        )
    except Exception as error:
        print(f'submission {submission_id}: final failure '
              f'({type(error).__name__}, HTTP {http_status(error) or "unknown"})')
        listed = []
    for episode in listed[:EPISODES_PER_SUBMISSION]:
        data = episode.to_dict()
        if data.get('type') == 'EPISODE_TYPE_PUBLIC':
            episodes[data['id']] = data
    if index % 20 == 0:
        print(f'submissions {index}/{len(submission_ids)}, unique episodes={len(episodes)}')

replay_dir = Path('/tmp/replays')
replay_dir.mkdir(parents=True, exist_ok=True)
replays = []
for index, episode_id in enumerate(sorted(episodes), 1):
    path = replay_dir / f'episode-{episode_id}-replay.json'
    try:
        call_with_retry(
            lambda: api.competition_episode_replay(episode_id, path=str(replay_dir)),
            f'episode {episode_id}',
        )
        if path.exists():
            replay = json.loads(path.read_text(encoding='utf-8'))
            if replay.get('name') == 'cabt':
                replays.append(replay)
    except Exception as error:
        print(f'episode {episode_id}: final failure '
              f'({type(error).__name__}, HTTP {http_status(error) or "unknown"})')
    if index % 50 == 0:
        print(f'replays {index}/{len(episodes)}, valid={len(replays)}')

def deck_signature(deck):
    raw = ','.join(map(str, sorted(deck))).encode('ascii')
    return hashlib.sha256(raw).hexdigest()[:16]

records, deck_by_key = [], {}
for replay in replays:
    decks = true_decks(replay)
    if decks is None:
        continue
    for observer in (0, 1):
        target_deck = decks[1 - observer]
        key = deck_signature(target_deck)
        deck_by_key[key] = target_deck
        for milestone, counts in replay_snapshots(replay, observer):
            records.append((counts, key, milestone))

assert records, 'No training scenes were collected. Check API authentication and competition access.'
deck_keys = sorted(deck_by_key)
key_to_index = {key: index for index, key in enumerate(deck_keys)}
corpus_decks = np.asarray([deck_by_key[key] for key in deck_keys], dtype=np.int64)
target_deck_index = np.asarray([key_to_index[key] for _, key, _ in records], dtype=np.int64)
revealed_count = np.asarray([milestone for _, _, milestone in records], dtype=np.int64)
evidence = np.zeros((len(records), N_CARDS), dtype=np.float32)
for row, (counts, _, _) in enumerate(records):
    for card_id, count in counts.items():
        if 0 <= card_id < N_CARDS:
            evidence[row, card_id] = count

targets = np.zeros((len(corpus_decks), N_CARDS), dtype=np.float32)
for row, deck in enumerate(corpus_decks):
    np.add.at(targets[row], deck, 1)
card_caps = torch.from_numpy(CARD_CAPS)
ace_spec_ids = torch.tensor(ACE_SPEC_IDS, dtype=torch.long)

print(f'{len(replays):,} replays, {len(evidence):,} real snapshots, '
      f'{len(corpus_decks):,} unique complete decks')
print(pd.Series(revealed_count).value_counts().sort_index().rename('snapshots'))

# %% [notebook cell 5]
# Split by complete deck identity, never by individual snapshot.
deck_ids = np.unique(target_deck_index)
rng = np.random.default_rng(SEED)
n_val_decks = max(1, round(len(deck_ids) * 0.20))
deck_frequency = np.bincount(target_deck_index, minlength=len(deck_ids))
target_val_samples = len(target_deck_index) * 0.20
best_ids, best_error = None, float('inf')
for _ in range(1024):
    candidate = rng.choice(deck_ids, size=n_val_decks, replace=False)
    error = abs(deck_frequency[candidate].sum() - target_val_samples)
    if error < best_error:
        best_ids, best_error = candidate, error
val_decks = set(best_ids.tolist())
is_val = np.array([deck_id in val_decks for deck_id in target_deck_index])

class SnapshotDataset(Dataset):
    def __init__(self, indices):
        self.indices = np.asarray(indices)
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, item):
        index = self.indices[item]
        return (
            torch.from_numpy(evidence[index]),
            torch.from_numpy(targets[target_deck_index[index]]),
        )

train_indices = np.flatnonzero(~is_val)
val_indices = np.flatnonzero(is_val)
print(f'train={len(train_indices):,}, validation={len(val_indices):,}')
print(f'held-out deck signatures={len(val_decks):,}')

# Synthetic reveals are generated only after the deck split.
def make_synthetic(deck_ids, seed):
    local_rng = random.Random(seed)
    rows = []
    for deck_id in sorted(deck_ids):
        deck = corpus_decks[deck_id].tolist()
        counts = Counter(deck)
        unique_ids = sorted(counts)
        for card_id in unique_ids:
            rows.append(((card_id,), (1,), deck_id))
        for first, second in itertools.combinations(unique_ids, 2):
            rows.append(((first, second), (1, 1), deck_id))
        for reveal_size in (4, 8, 12, 20):
            for _ in range(2):
                revealed = Counter(local_rng.sample(deck, reveal_size))
                ids = tuple(sorted(revealed))
                rows.append((ids, tuple(revealed[i] for i in ids), deck_id))
    return rows

class SyntheticDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, item):
        return self.rows[item]

def collate_synthetic(rows):
    x = torch.zeros((len(rows), N_CARDS))
    y = []
    for row, (ids, counts, deck_id) in enumerate(rows):
        x[row, list(ids)] = torch.tensor(counts, dtype=torch.float32)
        y.append(torch.from_numpy(targets[deck_id]))
    return x, torch.stack(y)

train_decks = set(target_deck_index[train_indices].tolist())
synthetic_train = make_synthetic(train_decks, SEED)
synthetic_val = make_synthetic(val_decks, SEED + 1)
pattern_frequency = Counter(tuple(zip(ids, counts)) for ids, counts, _ in synthetic_train)
sample_weights = torch.tensor([
    1.0 / pattern_frequency[tuple(zip(ids, counts))]
    for ids, counts, _ in synthetic_train
])
synthetic_sampler = WeightedRandomSampler(
    sample_weights, min(20_000, len(synthetic_train)), replacement=True,
    generator=torch.Generator().manual_seed(SEED),
)
print(f'synthetic train={len(synthetic_train):,}, validation={len(synthetic_val):,}')

# %% [notebook cell 7]
class DeckBeliefNet(nn.Module):
    def __init__(self, n_cards=1268, hidden=256, caps=card_caps, ace_ids=ace_spec_ids):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_cards, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_cards),
        )
        self.register_buffer('caps', caps)
        self.register_buffer('ace_ids', ace_ids)
        ace_set = set(ace_ids.tolist())
        self.register_buffer('non_ace_ids', torch.tensor([
            index for index in range(n_cards) if index not in ace_set
        ]))

    @staticmethod
    def bounded_fill(logits, lower, upper, total=60.0):
        capacity = (upper - lower).clamp_min(0.0)
        target = (total - lower.sum(dim=-1, keepdim=True)).clamp_min(0.0)
        allocation = torch.zeros_like(logits)
        active = capacity > 0
        done = torch.zeros_like(target, dtype=torch.bool)
        for _ in range(logits.shape[-1]):
            masked_logits = logits.masked_fill(~active, -torch.inf)
            masked_logits = torch.where(done, torch.zeros_like(masked_logits), masked_logits)
            weights = torch.softmax(masked_logits, -1)
            remaining = (target - allocation.sum(-1, keepdim=True)).clamp_min(0.0)
            proposal = weights * remaining
            room = capacity - allocation
            saturated = active & (proposal > room + 1e-6)
            has_saturation = saturated.any(-1, keepdim=True)
            finishing = ~done & ~has_saturation
            allocation = allocation + torch.where(
                finishing, proposal, torch.where(saturated, room, torch.zeros_like(room))
            )
            done = done | finishing
            active = active & ~saturated & ~finishing
            if bool(done.all()):
                break
        return lower + allocation

    def forward(self, x):
        logits = self.net(x)
        non_logits = logits.index_select(-1, self.non_ace_ids)
        ace_logits = logits.index_select(-1, self.ace_ids)
        ace_group_logit = torch.logsumexp(ace_logits, -1, keepdim=True) - math.log(len(self.ace_ids))
        category_logits = torch.cat((non_logits, ace_group_logit), -1)
        non_lower = x.index_select(-1, self.non_ace_ids)
        ace_lower = x.index_select(-1, self.ace_ids)
        category_lower = torch.cat((non_lower, ace_lower.sum(-1, keepdim=True)), -1)
        non_caps = self.caps.expand_as(x).index_select(-1, self.non_ace_ids)
        category_caps = torch.cat((non_caps, torch.ones_like(ace_group_logit)), -1)
        categories = self.bounded_fill(category_logits, category_lower, category_caps)
        prediction = torch.zeros_like(x)
        prediction.index_copy_(-1, self.non_ace_ids, categories[..., :-1])
        extra_ace = (categories[..., -1:] - ace_lower.sum(-1, keepdim=True)).clamp_min(0.0)
        prediction.index_copy_(
            -1, self.ace_ids, ace_lower + torch.softmax(ace_logits, -1) * extra_ace
        )
        return prediction

def loss_fn(prediction, target):
    weights = 1.0 + 3.0 * (target > 0).float()
    return ((prediction - target).square() * weights).mean()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = DeckBeliefNet().to(device)

def fit_stage(model, train_loader, val_loader, epochs, lr, patience, label):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_loss, best_state, stale = float('inf'), None, 0
    history = []
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        model.eval()
        total = 0.0
        with torch.inference_mode():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                total += loss_fn(model(x), y).item() * len(x)
        val_loss = total / len(val_loader.dataset)
        history.append(val_loss)
        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch == 0 or (epoch + 1) % 20 == 0:
            print(f'{label} epoch {epoch + 1:3d}: val_loss={val_loss:.6f}')
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    return history

synthetic_history = fit_stage(
    model,
    DataLoader(
        SyntheticDataset(synthetic_train), batch_size=512,
        sampler=synthetic_sampler, collate_fn=collate_synthetic,
    ),
    DataLoader(
        SyntheticDataset(synthetic_val), batch_size=1024,
        collate_fn=collate_synthetic,
    ),
    epochs=5, lr=1e-3, patience=5, label='synthetic',
)
episode_history = fit_stage(
    model,
    DataLoader(SnapshotDataset(train_indices), batch_size=512, shuffle=True),
    DataLoader(SnapshotDataset(val_indices), batch_size=1024),
    epochs=10, lr=3e-4, patience=10, label='episode',
)
model.to('cpu').eval()
plt.plot(synthetic_history, label='synthetic validation')
plt.plot(episode_history, label='episode validation')
plt.xlabel('epoch'); plt.ylabel('validation loss'); plt.title('Leakage-safe validation')
plt.legend()
plt.show()

# %% [notebook cell 8]
# Compare against a train-scene mean prior under identical hard constraints.
class ConstantLogits(nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.register_buffer('logits', logits)
    def forward(self, x):
        return self.logits.expand(len(x), -1)

mean_train_deck = torch.from_numpy(targets[target_deck_index[train_indices]].mean(axis=0))
prior_model = DeckBeliefNet()
prior_model.net = ConstantLogits(torch.log(mean_train_deck.clamp_min(1e-5)))
prior_model.eval()

metrics = []
with torch.inference_mode():
    for milestone in sorted(np.unique(revealed_count)):
        rows = val_indices[revealed_count[val_indices] == milestone]
        model_l1 = prior_l1 = model_recall = prior_recall = floor_violations = 0
        for index in rows:
            seen = torch.from_numpy(evidence[index])
            prediction = model(seen.unsqueeze(0)).squeeze(0)
            prior_prediction = prior_model(seen.unsqueeze(0)).squeeze(0)
            truth_vector = torch.from_numpy(targets[int(target_deck_index[index])])
            hidden = (truth_vector - seen).clamp_min(0)
            hidden_total = max(1.0, hidden.sum().item())
            model_hidden = (prediction - seen).clamp_min(0)
            prior_hidden = (prior_prediction - seen).clamp_min(0)
            model_l1 += torch.abs(model_hidden - hidden).sum().item() / (2 * hidden_total)
            prior_l1 += torch.abs(prior_hidden - hidden).sum().item() / (2 * hidden_total)
            model_recall += hidden[torch.topk(model_hidden, 10).indices].sum().item() / hidden_total
            prior_recall += hidden[torch.topk(prior_hidden, 10).indices].sum().item() / hidden_total
            floor_violations += int(torch.any(prediction + 1e-6 < seen))
        count = max(1, len(rows))
        metrics.append({
            'revealed cards': milestone,
            'snapshots': len(rows),
            'model unseen L1': model_l1 / count,
            'prior unseen L1': prior_l1 / count,
            'L1 reduction': 1.0 - model_l1 / prior_l1,
            'model hidden recall@10': model_recall / count,
            'prior hidden recall@10': prior_recall / count,
            'evidence-floor violations': floor_violations / count,
        })

metrics = pd.DataFrame(metrics)
display(metrics.style.format({
    'model unseen L1': '{:.3f}',
    'prior unseen L1': '{:.3f}',
    'L1 reduction': '{:.1%}',
    'model hidden recall@10': '{:.1%}',
    'prior hidden recall@10': '{:.1%}',
    'evidence-floor violations': '{:.1%}',
}))

ax = metrics.plot(x='revealed cards', y=['model unseen L1', 'prior unseen L1'], marker='o')
ax.set_ylim(0, 1); ax.set_ylabel('normalized unseen-card L1'); ax.set_title('Real held-out replay scenes')
plt.show()

# %% [notebook cell 10]
import glob
from IPython.display import Markdown, display

def load_card_names():
    candidates = sorted(glob.glob('/kaggle/input/**/EN_Card_Data.csv', recursive=True))
    candidates += sorted(glob.glob('**/EN_Card_Data.csv', recursive=True))
    if not candidates:
        return {card_id: f'Card {card_id}' for card_id in range(N_CARDS)}
    cards = pd.read_csv(candidates[0])
    return {
        int(row['Card ID']): f"{row['Card Name']} [ID {int(row['Card ID'])}]"
        for _, row in cards[['Card ID', 'Card Name']].dropna().iterrows()
    }

def legal_point_deck(expected, observed):
    # Largest-remainder projection with the same per-card and ACE SPEC constraints.
    counts = torch.floor(expected + 1e-6).to(torch.int64)
    counts = torch.maximum(counts, observed.to(torch.int64))
    caps = card_caps.to(torch.int64)
    ace_ids = ace_spec_ids.to(torch.long)
    while int(counts.sum()) < 60:
        legal = counts < caps
        if int(counts.index_select(0, ace_ids).sum()) >= 1:
            legal[ace_ids] = False
        score = expected - counts.to(expected.dtype)
        score[~legal] = -torch.inf
        if not bool(torch.isfinite(score).any()):
            raise RuntimeError('Could not project the expectation to a legal 60-card deck.')
        counts[int(torch.argmax(score))] += 1
    return counts

four_card_rows = val_indices[revealed_count[val_indices] == 4]
assert len(four_card_rows), 'No four-card validation scene was collected.'
example_scores = []
with torch.inference_mode():
    for index in four_card_rows:
        seen = torch.from_numpy(evidence[index])
        truth = torch.from_numpy(targets[int(target_deck_index[index])])
        prediction = model(seen.unsqueeze(0)).squeeze(0)
        prior_prediction = prior_model(seen.unsqueeze(0)).squeeze(0)
        hidden = (truth - seen).clamp_min(0)
        hidden_total = hidden.sum().item()
        model_l1 = torch.abs((prediction - seen).clamp_min(0) - hidden).sum().item() / (2 * hidden_total)
        prior_l1 = torch.abs((prior_prediction - seen).clamp_min(0) - hidden).sum().item() / (2 * hidden_total)
        example_scores.append((int(index), prior_l1 - model_l1, model_l1, prior_l1))

median_improvement = float(np.median([row[1] for row in example_scores]))
example_index, improvement, example_model_l1, example_prior_l1 = min(
    example_scores, key=lambda row: abs(row[1] - median_improvement)
)
seen = torch.from_numpy(evidence[example_index])
truth = torch.from_numpy(targets[int(target_deck_index[example_index])])
with torch.inference_mode():
    expected = model(seen.unsqueeze(0)).squeeze(0)
point = legal_point_deck(expected, seen)
names = load_card_names()

revealed_table = pd.DataFrame([
    {'Revealed card': names.get(card_id, f'Card {card_id}'), 'Copies': int(seen[card_id])}
    for card_id in torch.nonzero(seen, as_tuple=False).flatten().tolist()
]).sort_values('Revealed card')

deck_card_ids = torch.nonzero((truth > 0) | (point > 0), as_tuple=False).flatten().tolist()
deck_comparison = pd.DataFrame([{
    'Card': names.get(card_id, f'Card {card_id}'),
    'Revealed': int(seen[card_id]),
    'Actual deck': int(truth[card_id]),
    'Predicted deck': int(point[card_id]),
    'Expected count': float(expected[card_id]),
} for card_id in deck_card_ids])
deck_comparison['Absolute error'] = (
    deck_comparison['Actual deck'] - deck_comparison['Predicted deck']
).abs()
deck_comparison = deck_comparison.sort_values(
    ['Actual deck', 'Predicted deck', 'Card'], ascending=[False, False, True]
)

copy_overlap = torch.minimum(truth, point).sum().item()
hidden_truth = (truth - seen).clamp_min(0)
hidden_point = (point - seen).clamp_min(0)
hidden_overlap = torch.minimum(hidden_truth, hidden_point).sum().item()
display(Markdown(
    f'**Held-out validation scene:** 4 cards revealed  '
    f'  \n**Concrete-list overlap:** {copy_overlap:.0f}/60 card copies  '
    f'  \n**Unseen-copy overlap:** {hidden_overlap:.0f}/{hidden_truth.sum().item():.0f}  '
    f'  \n**Expected unseen L1:** model {example_model_l1:.3f}, '
    f'train prior {example_prior_l1:.3f} '
    f'({improvement / example_prior_l1:.1%} relative reduction)'
))
display(revealed_table.style.hide(axis='index'))
display(deck_comparison.style.hide(axis='index').format({'Expected count': '{:.2f}'}))
