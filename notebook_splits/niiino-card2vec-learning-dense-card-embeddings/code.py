# Extracted from niiino__card2vec-learning-dense-card-embeddings.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 4]
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Kaggle environment detection
import os

import glob
csv_candidates = glob.glob("/kaggle/input/**/EN_Card_Data.csv", recursive=True)
CSV_PATH = Path(csv_candidates[0]) if csv_candidates else Path("EN_Card_Data.csv")


print(f"CSV path: {CSV_PATH}")
print(f"CSV exists: {CSV_PATH.exists()}")
print(f"PyTorch version: {torch.__version__}")

# %% [notebook cell 6]
with open(CSV_PATH, encoding="utf-8") as f:
    reader = csv.DictReader(f)
    all_rows = list(reader)

unique_ids = set(r["Card ID"] for r in all_rows)
print(f"Total rows     / 総行数       : {len(all_rows)}")
print(f"Unique cards   / ユニークカード数: {len(unique_ids)}")
print(f"Multi-move cards / 複数ワザカード: {len(all_rows) - len(unique_ids)}")
print()
print("Columns / カラム:")
for col in all_rows[0].keys():
    print(f"  - {col}")

# %% [notebook cell 7]
# Card type distribution / カード種類の分布
stage_counts = defaultdict(int)
seen_ids = set()
for r in all_rows:
    if r["Card ID"] not in seen_ids:
        stage_counts[r["Stage (Pokémon)/Type (Energy and Trainer)"]] += 1
        seen_ids.add(r["Card ID"])

labels = list(stage_counts.keys())
values = [stage_counts[l] for l in labels]

fig, ax = plt.subplots(figsize=(10, 4))
bars = ax.barh(labels, values, color="steelblue")
ax.bar_label(bars, padding=3)
ax.set_xlabel("Number of cards")
ax.set_title("Card Type Distribution")
plt.tight_layout()
plt.show()

# %% [notebook cell 8]
# Sample: a Pokémon card with two moves / 2ワザを持つポケモンカードのサンプル
card_rows_map = defaultdict(list)
for r in all_rows:
    card_rows_map[r["Card ID"]].append(r)

two_move_id = next(cid for cid, rows in card_rows_map.items() if len(rows) == 2)
print(f"Sample card (2 moves) / 2ワザカードのサンプル: ID={two_move_id}")
sample = card_rows_map[two_move_id]
print(f"  Name: {sample[0]['Card Name']}")
print(f"  Stage: {sample[0]['Stage (Pokémon)/Type (Energy and Trainer)']}")
print(f"  HP: {sample[0]['HP']}")
print(f"  Type: {sample[0]['Type']}")
print(f"  Weakness: {sample[0]['Weakness']}")
print(f"  Retreat: {sample[0]['Retreat']}")
for i, row in enumerate(sample):
    print(f"  Move {i+1}: {row['Move Name']} | Cost: {row['Cost']} | Damage: {row['Damage']}")
    if row['Effect Explanation'] and row['Effect Explanation'] != 'n/a':
        print(f"    Effect: {row['Effect Explanation'][:100]}")

# %% [notebook cell 10]
# Feature constants / 特徴量定数

CARD_TYPES = [
    "Basic Energy", "Special Energy", "Basic Pokémon", "Stage 1 Pokémon",
    "Stage 2 Pokémon", "Item", "Supporter", "Stadium", "Pokémon Tool",
]
RULES = ["n/a", "Pokémon ex", "Mega Pokémon ex", "ACE SPEC"]
CATEGORIES = ["n/a", "Ancient", "Future", "Tera", "Trainer's Pokémon", "Technical Machine", "Fossil"]
ENERGY_TYPES = ["{G}", "{R}", "{W}", "{L}", "{P}", "{F}", "{D}", "{M}", "{Y}", "{N}", "●"]
POKEMON_TYPES = ["{G}", "{R}", "{W}", "{L}", "{P}", "{F}", "{D}", "{M}", "{Y}", "{N}"]

EFFECT_KEYWORDS = [
    "draw", "search your deck", "discard", "bench", "retreat", "switch",
    "damage counter", "poison", "burn", "paralyzed", "confused", "asleep",
    "flip a coin", "heads", "tails",
    "heal", "remove damage",
    "attach", "energy",
    "evolve", "knock out",
    "active spot", "benched pokémon",
    "can't attack", "can't retreat",
    "during your next turn", "opponent's next turn",
    "prize", "extra prize",
    "shuffle", "look at the top",
    "your hand", "opponent's hand",
    "both active pokémon",
    "leave the active spot",
    "ancient", "future",
    "rule box",
    "special condition",
    "ability",
]

MAX_HP = 380.0
MAX_RETREAT = 4.0
MAX_DAMAGE = 400.0
FEATURE_DIM = 148

print(f"CARD_TYPES   : {len(CARD_TYPES)} classes")
print(f"RULES        : {len(RULES)} classes")
print(f"CATEGORIES   : {len(CATEGORIES)} classes")
print(f"EFFECT_KEYWORDS: {len(EFFECT_KEYWORDS)} keywords")
print(f"Total feature dim: {len(CARD_TYPES) + len(RULES) + len(CATEGORIES) + 1 + (len(POKEMON_TYPES)+1)*2 + 1 + (len(ENERGY_TYPES)+1+len(EFFECT_KEYWORDS))*2}")

# %% [notebook cell 11]
# Feature extraction functions / 特徴量抽出関数

def _normalize_category(raw: str) -> str:
    if raw.startswith("Tera"):
        return "Tera"
    if raw.startswith("Trainer's Pokémon"):
        return "Trainer's Pokémon"
    return raw if raw in CATEGORIES else "n/a"


def _one_hot_exact(value: str, classes: list) -> list:
    vec = [0.0] * len(classes)
    if value in classes:
        vec[classes.index(value)] = 1.0
    return vec


def _one_hot(value: str, classes: list) -> list:
    """one-hot with extra 'none' slot at the end"""
    vec = [0.0] * (len(classes) + 1)
    if value in classes:
        vec[classes.index(value)] = 1.0
    else:
        vec[-1] = 1.0
    return vec


def _parse_energy_cost(cost_str: str) -> list:
    counts = [0.0] * len(ENERGY_TYPES)
    if not cost_str or cost_str == "n/a":
        return counts
    for token in re.findall(r"\{[A-Z]\}|●", cost_str):
        if token in ENERGY_TYPES:
            counts[ENERGY_TYPES.index(token)] += 1.0
    total = sum(counts)
    return [c / total for c in counts] if total > 0 else counts


def _keyword_features(text: str) -> list:
    t = text.lower() if text and text != "n/a" else ""
    return [1.0 if kw in t else 0.0 for kw in EFFECT_KEYWORDS]


def extract_features(card_rows: list) -> np.ndarray:
    first = card_rows[0]
    f = []
    f.extend(_one_hot_exact(first.get("Stage (Pokémon)/Type (Energy and Trainer)", ""), CARD_TYPES))
    f.extend(_one_hot_exact(first.get("Rule", "n/a"), RULES))
    f.extend(_one_hot_exact(_normalize_category(first.get("Category", "n/a")), CATEGORIES))
    hp = first.get("HP", "")
    f.append(float(hp) / MAX_HP if hp and hp != "n/a" else 0.0)
    f.extend(_one_hot(first.get("Type", ""), POKEMON_TYPES))
    f.extend(_one_hot(first.get("Weakness", ""), POKEMON_TYPES))
    retreat = first.get("Retreat", "")
    f.append(float(retreat) / MAX_RETREAT if retreat and retreat != "n/a" else 0.0)
    for move_idx in range(2):
        if move_idx < len(card_rows):
            row = card_rows[move_idx]
            f.extend(_parse_energy_cost(row.get("Cost", "")))
            dmg = row.get("Damage", "")
            dmg_clean = re.sub(r"[^0-9]", "", dmg) if dmg and dmg != "n/a" else ""
            f.append(float(dmg_clean) / MAX_DAMAGE if dmg_clean else 0.0)
            f.extend(_keyword_features(row.get("Effect Explanation", "")))
        else:
            f.extend([0.0] * (11 + 1 + len(EFFECT_KEYWORDS)))
    return np.array(f, dtype=np.float32)


print("Functions defined. / 関数定義完了")

# Verify feature dim / 特徴量次元の確認
sample_feature = extract_features(card_rows_map[two_move_id])
print(f"Feature vector shape: {sample_feature.shape}  (expected: {FEATURE_DIM})")

# %% [notebook cell 12]
# Build full feature matrix / 全カードの特徴量行列を構築
card_ids = sorted(card_rows_map.keys(), key=int)
feature_matrix = np.stack([extract_features(card_rows_map[cid]) for cid in card_ids])

print(f"Feature matrix shape: {feature_matrix.shape}")
print(f"Value range: [{feature_matrix.min():.3f}, {feature_matrix.max():.3f}]")
print(f"Non-zero ratio: {(feature_matrix > 0).mean():.3f}")

# %% [notebook cell 13]
# Feature sparsity visualization / 特徴量のスパース性の可視化
feature_names = (
    [f"type:{t}" for t in CARD_TYPES] +
    [f"rule:{r}" for r in RULES] +
    [f"cat:{c}" for c in CATEGORIES] +
    ["hp"] +
    [f"pktype:{t}" for t in POKEMON_TYPES] + ["pktype:none"] +
    [f"weak:{t}" for t in POKEMON_TYPES] + ["weak:none"] +
    ["retreat"] +
    [f"mv1_cost:{t}" for t in ENERGY_TYPES] +
    ["mv1_dmg"] +
    [f"mv1_kw:{kw[:12]}" for kw in EFFECT_KEYWORDS] +
    [f"mv2_cost:{t}" for t in ENERGY_TYPES] +
    ["mv2_dmg"] +
    [f"mv2_kw:{kw[:12]}" for kw in EFFECT_KEYWORDS]
)

activation_rate = (feature_matrix > 0).mean(axis=0)

fig, ax = plt.subplots(figsize=(14, 4))
ax.bar(range(FEATURE_DIM), activation_rate, width=1.0, color="steelblue", alpha=0.8)
ax.set_xlabel("Feature index")
ax.set_ylabel("Activation rate")
ax.set_title("Feature Activation Rate Across All Cards")
plt.tight_layout()
plt.show()

# %% [notebook cell 15]
LATENT_DIM = 64


class CardAutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(FEATURE_DIM, 128),
            nn.ReLU(),
            nn.Linear(128, LATENT_DIM),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(LATENT_DIM, 128),
            nn.ReLU(),
            nn.Linear(128, FEATURE_DIM),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


model = CardAutoEncoder()
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters / 総パラメータ数: {total_params:,}")
print()
print(model)

# %% [notebook cell 17]
EPOCHS = 200
BATCH_SIZE = 64
LR = 1e-3

tensor = torch.from_numpy(feature_matrix)
dataset = TensorDataset(tensor)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

model = CardAutoEncoder()
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

loss_history = []

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    for (batch,) in loader:
        reconstructed = model(batch)
        loss = criterion(reconstructed, batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.size(0)
    avg_loss = total_loss / len(dataset)
    loss_history.append(avg_loss)
    if epoch % 20 == 0 or epoch == 1:
        print(f"Epoch {epoch:>3d}/{EPOCHS}  Loss: {avg_loss:.6f}")

print(f"\nFinal loss / 最終Loss: {loss_history[-1]:.6f}")

# %% [notebook cell 18]
# Training loss curve / 学習曲線
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(range(1, EPOCHS + 1), loss_history, color="steelblue")
ax.set_xlabel("Epoch")
ax.set_ylabel("BCELoss")
ax.set_title("Training Loss Curve")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %% [notebook cell 20]
# Extract embeddings / 埋め込みを抽出
model.eval()
with torch.no_grad():
    embeddings = model.encoder(tensor).numpy()

print(f"Embeddings shape: {embeddings.shape}")
print(f"Value range: [{embeddings.min():.3f}, {embeddings.max():.3f}]")

# %% [notebook cell 21]
# Save embeddings / 埋め込みを保存
# Keys are int (card_id). Index 0 is reserved as null/padding (zero vector).
OUTPUT_DIR = Path(".")

int_card_ids = [int(cid) for cid in card_ids]
embedding_dict = {cid: torch.from_numpy(embeddings[i]) for i, cid in enumerate(int_card_ids)}
torch.save(embedding_dict, OUTPUT_DIR / "embeddings.pt")

max_id = max(embedding_dict.keys())
dense = torch.zeros(max_id + 1, LATENT_DIM)
for cid, emb in embedding_dict.items():
    dense[cid] = emb
torch.save(dense, OUTPUT_DIR / "embeddings_tensor.pt")

torch.save(model.state_dict(), OUTPUT_DIR / "card_autoencoder.pth")

print(f"Saved embeddings.pt        : dict[int -> Tensor({LATENT_DIM},)], {len(embedding_dict)} cards")
print(f"Saved embeddings_tensor.pt : Tensor({dense.shape[0]}, {LATENT_DIM}), index=card_id (0=null)")
print(f"Saved card_autoencoder.pth : model weights")

# %% [notebook cell 23]
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
coords_2d = pca.fit_transform(embeddings)
print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
print(f"Total explained: {pca.explained_variance_ratio_.sum():.3f}")

# Color by card type / カード種類で色分け
card_types_per_card = [card_rows_map[cid][0]["Stage (Pokémon)/Type (Energy and Trainer)"] for cid in card_ids]
type_set = sorted(set(card_types_per_card))
type_to_color = {
    "Basic Pokémon": "#4C72B0",
    "Stage 1 Pokémon": "#55A868",
    "Stage 2 Pokémon": "#C44E52",
    "Item": "#DD8452",
    "Supporter": "#8172B2",
    "Stadium": "#937860",
    "Pokémon Tool": "#DA8BC3",
    "Basic Energy": "#8C8C8C",
    "Special Energy": "#CCB974",
}

fig, ax = plt.subplots(figsize=(10, 8))
for t in type_set:
    mask = [ct == t for ct in card_types_per_card]
    x = coords_2d[mask, 0]
    y = coords_2d[mask, 1]
    ax.scatter(x, y, label=t, s=8, alpha=0.7, color=type_to_color.get(t, "gray"))

ax.legend(loc="best", fontsize=8, markerscale=3)
ax.set_title("PCA of card2vec Embeddings (colored by card type)")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
plt.tight_layout()
plt.show()

# %% [notebook cell 24]
# t-SNE for better cluster visualization / より良いクラスタ可視化のためのt-SNE
from sklearn.manifold import TSNE

tsne = TSNE(n_components=2, perplexity=40, random_state=42, max_iter=1000)
coords_tsne = tsne.fit_transform(embeddings)

fig, ax = plt.subplots(figsize=(10, 8))
for t in type_set:
    mask = [ct == t for ct in card_types_per_card]
    x = coords_tsne[mask, 0]
    y = coords_tsne[mask, 1]
    ax.scatter(x, y, label=t, s=8, alpha=0.7, color=type_to_color.get(t, "gray"))

ax.legend(loc="best", fontsize=8, markerscale=3)
ax.set_title("t-SNE of card2vec Embeddings (colored by card type)")
ax.set_xlabel("t-SNE dim 1")
ax.set_ylabel("t-SNE dim 2")
plt.tight_layout()
plt.show()

# %% [notebook cell 25]
# Find most similar cards by cosine similarity / コサイン類似度で最も似たカードを検索
from sklearn.metrics.pairwise import cosine_similarity

card_id_to_idx = {int(cid): i for i, cid in enumerate(card_ids)}
card_id_to_name = {int(r["Card ID"]): r["Card Name"] for r in all_rows}

def find_similar_cards(query_id: int, top_k: int = 5):
    idx = card_id_to_idx[query_id]
    query_vec = embeddings[idx:idx+1]
    sims = cosine_similarity(query_vec, embeddings)[0]
    top_indices = np.argsort(sims)[::-1][1:top_k+1]
    print(f"Query: [{query_id}] {card_id_to_name[query_id]}")
    str_id = str(query_id)
    print(f"  Stage: {card_rows_map[str_id][0]['Stage (Pokémon)/Type (Energy and Trainer)']}")
    print(f"  HP: {card_rows_map[str_id][0]['HP']}, Type: {card_rows_map[str_id][0]['Type']}")
    print(f"Top {top_k} similar cards / 類似カード Top{top_k}:")
    for i in top_indices:
        cid_int = int_card_ids[i]
        row = card_rows_map[str(cid_int)][0]
        print(f"  [{cid_int}] {card_id_to_name[cid_int]} | "
              f"Stage: {row['Stage (Pokémon)/Type (Energy and Trainer)']} | "
              f"HP: {row['HP']} | Type: {row['Type']} | "
              f"sim={sims[i]:.4f}")

# Pick a Pokémon card to query / クエリに使うポケモンカードを選択
pokemon_ids_int = [int(cid) for cid in card_ids
                   if "Pokémon" in card_rows_map[cid][0].get("Stage (Pokémon)/Type (Energy and Trainer)", "")]

print("=" * 70)
find_similar_cards(pokemon_ids_int[100])
print("=" * 70)
find_similar_cards(pokemon_ids_int[200])

# %% [notebook cell 27]
# Verify saved embeddings
saved_dict = torch.load(OUTPUT_DIR / "embeddings.pt", map_location="cpu", weights_only=True)
saved_tensor = torch.load(OUTPUT_DIR / "embeddings_tensor.pt", map_location="cpu", weights_only=True)

sample_id = pokemon_ids_int[0]
print(f"Card: [{sample_id}] {card_id_to_name[sample_id]}")

# Dict lookup (int key)
vec_dict = saved_dict[sample_id]
print(f"Dict lookup  (int key): shape={vec_dict.shape}, first 5 dims={vec_dict[:5].numpy().round(4)}")

# Tensor lookup (index = card_id)
vec_tensor = saved_tensor[sample_id]
print(f"Tensor lookup (index) : shape={vec_tensor.shape}, first 5 dims={vec_tensor[:5].numpy().round(4)}")

print(f"\nMax diff between dict and tensor: {(vec_dict - vec_tensor).abs().max().item():.6f}")
print(f"Index 0 (null/padding) is zero : {saved_tensor[0].abs().max().item() == 0.0}")
print(f"\nembeddings.pt key type: {type(list(saved_dict.keys())[0])}")
print(f"embeddings_tensor.pt shape    : {saved_tensor.shape}  (index = card_id)")

# %% [notebook cell 30]
# v2 Model: AutoEncoder with Dropout

DROPOUT = 0.1


class CardAutoEncoderV2(nn.Module):
    def __init__(self, dropout=DROPOUT):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(FEATURE_DIM, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, LATENT_DIM),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(LATENT_DIM, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, FEATURE_DIM),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


model_v2 = CardAutoEncoderV2()
total_params_v2 = sum(p.numel() for p in model_v2.parameters())
print(f"Total parameters (v2): {total_params_v2:,}  (same architecture, Dropout added)")

# %% [notebook cell 31]
# Weighted loss

def build_loss_weights() -> torch.Tensor:
    w = torch.ones(FEATURE_DIM)
    idx = 0

    def fill(n, weight):
        nonlocal idx
        w[idx:idx + n] = weight
        idx += n

    fill(len(CARD_TYPES), 3.0)          # card type
    fill(len(RULES), 2.0)               # rule (ex / ACE SPEC)
    fill(len(CATEGORIES), 1.0)          # category
    fill(1, 2.0)                        # HP
    fill(len(POKEMON_TYPES) + 1, 2.0)   # pokemon type
    fill(len(POKEMON_TYPES) + 1, 1.5)   # weakness
    fill(1, 1.5)                        # retreat
    for _ in range(2):                  # move 1 & 2
        fill(len(ENERGY_TYPES), 1.5)    #   energy cost
        fill(1, 2.0)                    #   damage
        fill(len(EFFECT_KEYWORDS), 1.0) #   keywords

    assert idx == FEATURE_DIM, f"Weight index mismatch: {idx} != {FEATURE_DIM}"
    return w


LOSS_WEIGHTS = build_loss_weights()
bce_none = nn.BCELoss(reduction='none')


def weighted_bce_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    per_element = bce_none(pred, target)  # (batch, 148)
    return (per_element * LOSS_WEIGHTS).mean()


# Visualize per-dimension weights
fig, ax = plt.subplots(figsize=(14, 3))
ax.bar(range(FEATURE_DIM), LOSS_WEIGHTS.numpy(), width=1.0, color="steelblue", alpha=0.8)
ax.set_xlabel("Feature index")
ax.set_ylabel("Loss weight")
ax.set_title("Per-dimension Loss Weights")
ax.set_yticks([1.0, 1.5, 2.0, 3.0])
plt.tight_layout()
plt.show()
print(f"Weight range: [{LOSS_WEIGHTS.min().item():.1f}, {LOSS_WEIGHTS.max().item():.1f}]")

# %% [notebook cell 32]
# Train v2

EPOCHS_V2 = 200
LR_V2 = 1e-3

model_v2 = CardAutoEncoderV2()
optimizer_v2 = torch.optim.Adam(model_v2.parameters(), lr=LR_V2)

loss_history_v2 = []

for epoch in range(1, EPOCHS_V2 + 1):
    model_v2.train()
    total_loss = 0.0
    for (batch,) in loader:
        reconstructed = model_v2(batch)
        loss = weighted_bce_loss(reconstructed, batch)
        optimizer_v2.zero_grad()
        loss.backward()
        optimizer_v2.step()
        total_loss += loss.item() * batch.size(0)
    avg_loss = total_loss / len(dataset)
    loss_history_v2.append(avg_loss)
    if epoch % 20 == 0 or epoch == 1:
        print(f"Epoch {epoch:>3d}/{EPOCHS_V2}  Loss: {avg_loss:.6f}")

print(f"\nFinal loss (v2): {loss_history_v2[-1]:.6f}")

# %% [notebook cell 33]
# Loss comparison: v1 vs v2 / 損失の比較
# Note: v1 uses uniform BCELoss, v2 uses weighted BCELoss — absolute values are not directly comparable.
# We compare the learning curves normalized to their own starting loss.
# 注意: v1は均一BCELoss、v2は重み付きBCELossのため絶対値は比較不可。
# それぞれの初期損失で正規化した学習曲線を比較します。

v1_norm = [l / loss_history[0] for l in loss_history]
v2_norm = [l / loss_history_v2[0] for l in loss_history_v2]

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(range(1, EPOCHS + 1), v1_norm, label="v1 (uniform BCE)", color="steelblue", alpha=0.8)
ax.plot(range(1, EPOCHS_V2 + 1), v2_norm, label="v2 (weighted BCE + Dropout)", color="coral", alpha=0.8)
ax.set_xlabel("Epoch")
ax.set_ylabel("Normalized Loss (loss / initial loss)")
ax.set_title("Training Loss Comparison: v1 vs v2")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %% [notebook cell 34]
# Extract v2 embeddings and compare similarity results

model_v2.eval()
with torch.no_grad():
    embeddings_v2 = model_v2.encoder(tensor).numpy()

print(f"Embeddings v2 shape: {embeddings_v2.shape}")


def find_similar_cards_v2(query_id: int, top_k: int = 5):
    idx = card_id_to_idx[query_id]
    sims = cosine_similarity(embeddings_v2[idx:idx+1], embeddings_v2)[0]
    top_indices = np.argsort(sims)[::-1][1:top_k+1]
    print(f"Query: [{query_id}] {card_id_to_name[query_id]}")
    str_id = str(query_id)
    print(f"  Stage: {card_rows_map[str_id][0]['Stage (Pokémon)/Type (Energy and Trainer)']}")
    print(f"  HP: {card_rows_map[str_id][0]['HP']}, Type: {card_rows_map[str_id][0]['Type']}")
    print(f"Top {top_k} similar (v2):")
    for i in top_indices:
        cid_int = int_card_ids[i]
        row = card_rows_map[str(cid_int)][0]
        print(f"  [{cid_int}] {card_id_to_name[cid_int]} | "
              f"Stage: {row['Stage (Pokémon)/Type (Energy and Trainer)']} | "
              f"HP: {row['HP']} | Type: {row['Type']} | sim={sims[i]:.4f}")


print("=" * 70)
find_similar_cards(pokemon_ids_int[100])    # v1
print()
find_similar_cards_v2(pokemon_ids_int[100]) # v2
print("=" * 70)
find_similar_cards(pokemon_ids_int[200])    # v1
print()
find_similar_cards_v2(pokemon_ids_int[200]) # v2

# %% [notebook cell 35]
# t-SNE: v1 vs v2 side by side / t-SNEの並列比較

tsne_v2 = TSNE(n_components=2, perplexity=40, random_state=42, max_iter=1000)
coords_tsne_v2 = tsne_v2.fit_transform(embeddings_v2)

fig, axes = plt.subplots(1, 2, figsize=(18, 7))

for ax, coords, title in [
    (axes[0], coords_tsne, "v1: Uniform BCE"),
    (axes[1], coords_tsne_v2, "v2: Weighted BCE + Dropout"),
]:
    for t in type_set:
        mask = [ct == t for ct in card_types_per_card]
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   label=t, s=8, alpha=0.7, color=type_to_color.get(t, "gray"))
    ax.set_title(f"t-SNE — {title}")
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    ax.legend(loc="best", fontsize=7, markerscale=3)

plt.suptitle("card2vec Embeddings: v1 vs v2", fontsize=13)
plt.tight_layout()
plt.show()

# %% [notebook cell 36]
# Save v2 embeddings / v2埋め込みを保存

embedding_dict_v2 = {cid: torch.from_numpy(embeddings_v2[i]) for i, cid in enumerate(int_card_ids)}
torch.save(embedding_dict_v2, OUTPUT_DIR / "embeddings_v2.pt")

dense_v2 = torch.zeros(max_id + 1, LATENT_DIM)
for cid, emb in embedding_dict_v2.items():
    dense_v2[cid] = emb
torch.save(dense_v2, OUTPUT_DIR / "embeddings_tensor_v2.pt")

torch.save(model_v2.state_dict(), OUTPUT_DIR / "card_autoencoder_v2.pth")

print(f"Saved embeddings_v2.pt        : dict[int -> Tensor({LATENT_DIM},)], {len(embedding_dict_v2)} cards")
print(f"Saved embeddings_tensor_v2.pt : Tensor({dense_v2.shape[0]}, {LATENT_DIM}), index=card_id (0=null)")
print(f"Saved card_autoencoder_v2.pth : model weights")

# %% [notebook cell 38]
from gensim.models import Word2Vec
print(f"gensim version: {__import__('gensim').__version__}")

# %% [notebook cell 39]
# Parse battle logs
import json

episode_dirs = [
    Path(d)
    for d in glob.glob("/kaggle/input/datasets/organizations/kaggle/pokemon-tcg-ai-battle-episodes-*/**", recursive=True)
    if Path(d).is_dir()
]

# Local path (commented out — do not use on Kaggle)
# episode_dirs = sorted(Path("/path/to/local/episodes").iterdir())

DECK_SENTENCES_CACHE = OUTPUT_DIR / "deck_sentences.json"
COMBO_SENTENCES_CACHE = OUTPUT_DIR / "combo_sentences.json"

# Load from cache if available
if DECK_SENTENCES_CACHE.exists() and COMBO_SENTENCES_CACHE.exists():
    with open(DECK_SENTENCES_CACHE) as f:
        deck_sentences = json.load(f)
    with open(COMBO_SENTENCES_CACHE) as f:
        combo_sentences = json.load(f)
    print(f"Loaded from cache.")
    print(f"Deck sentences : {len(deck_sentences):,}")
    print(f"Combo sentences: {len(combo_sentences):,}")
else:
    def extract_field_ids(obs: dict) -> list[int]:
        """Extract card IDs of the field Pokémon for one player."""
        ids = []
        try:
            for player in obs["current"]["players"]:
                for poke in (player.get("active") or []):
                    if poke and (cid := poke.get("id")):
                        ids.append(cid)
                for poke in (player.get("bench") or []):
                    if poke and (cid := poke.get("id")):
                        ids.append(cid)
        except (KeyError, TypeError):
            pass
        return ids

    deck_sentences = []
    combo_sentences = []
    n_episodes = 0

    for date_dir in episode_dirs:
        json_paths = sorted(date_dir.glob("*.json"))
        n_files = len(json_paths)
        print(f"[{date_dir.name}] {n_files} files ...", flush=True)

        for i, json_path in enumerate(json_paths):
            try:
                with open(json_path, encoding="utf-8") as f:
                    ep = json.load(f)
            except Exception:
                continue

            steps = ep.get("steps", [])
            if len(steps) < 3:
                continue

            n_episodes += 1

            # Deck sentences: deduplicated card list per player deck
            for p in range(2):
                deck = steps[1][p].get("action", [])
                if isinstance(deck, list) and len(deck) == 60:
                    unique_deck = list(dict.fromkeys(deck))  # preserve order, remove duplicates
                    deck_sentences.append([str(cid) for cid in unique_deck])

            # Combo sentences: per-player field sequence throughout the game.
            # Mixing both players into one sequence would create false co-occurrences
            # between cards that appeared at the boundary of consecutive turns.
            player_sequences: list[list[str]] = [[], []]
            for step_idx in range(2, len(steps)):
                for p in range(2):
                    obs = steps[step_idx][p].get("observation", {})
                    if obs:
                        player_sequences[p].extend(
                            [str(cid) for cid in extract_field_ids(obs)]
                        )
            for seq in player_sequences:
                if seq:
                    combo_sentences.append(seq)

            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{n_files} files  episodes={n_episodes:,}", flush=True)

        print(f"  done: {n_files} files  episodes={n_episodes:,}", flush=True)

    print(f"\nTotal episodes : {n_episodes:,}")
    print(f"Deck sentences : {len(deck_sentences):,}")
    print(f"Combo sentences: {len(combo_sentences):,}")

    with open(DECK_SENTENCES_CACHE, "w") as f:
        json.dump(deck_sentences, f)
    with open(COMBO_SENTENCES_CACHE, "w") as f:
        json.dump(combo_sentences, f)
    print(f"\nSaved to {DECK_SENTENCES_CACHE} and {COMBO_SENTENCES_CACHE}")

deck_vocab = set(w for s in deck_sentences for w in s)
combo_vocab = set(w for s in combo_sentences for w in s)
print(f"Deck vocab size : {len(deck_vocab)} unique card IDs")
print(f"Combo vocab size: {len(combo_vocab)} unique card IDs")

# %% [notebook cell 40]
# Train Word2Vec models
import time

W2V_EPOCHS = 20

# Deck embedding: large window to treat the full deck as context
t0 = time.time()
model_deck_w2v = Word2Vec(
    sentences=deck_sentences,
    vector_size=LATENT_DIM,
    window=30,
    min_count=1,
    sg=1,          # Skip-gram
    workers=4,
    epochs=W2V_EPOCHS,
    seed=42,
)
print(f"Deck  Word2Vec vocab: {len(model_deck_w2v.wv)} cards  ({time.time() - t0:.1f}s)")

# Combo embedding: small window to capture temporal co-occurrence on the field
# Significantly slower than deck: each sentence spans a full game (~140 steps x 6 cards),
# producing far more skip-gram pairs than the short deck sentences.
t0 = time.time()
model_combo_w2v = Word2Vec(
    sentences=combo_sentences,
    vector_size=LATENT_DIM,
    window=5,
    min_count=1,
    sg=1,
    workers=4,
    epochs=W2V_EPOCHS,
    seed=42,
)
print(f"Combo Word2Vec vocab: {len(model_combo_w2v.wv)} cards  ({time.time() - t0:.1f}s)")

# %% [notebook cell 41]
# Extract embeddings with AutoEncoder v2 fallback

def build_w2v_embeddings(
    w2v_model: Word2Vec,
    card_ids: list[int],
    fallback_embeddings: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Build embedding matrix from Word2Vec. Falls back to AutoEncoder for unseen cards."""
    result = np.zeros((len(card_ids), LATENT_DIM), dtype=np.float32)
    n_fallback = 0
    for i, cid in enumerate(card_ids):
        if str(cid) in w2v_model.wv:
            result[i] = w2v_model.wv[str(cid)]
        else:
            result[i] = fallback_embeddings[i]
            n_fallback += 1
    return result, n_fallback


embeddings_deck, n_fb_deck = build_w2v_embeddings(model_deck_w2v, int_card_ids, embeddings_v2)
embeddings_combo, n_fb_combo = build_w2v_embeddings(model_combo_w2v, int_card_ids, embeddings_v2)

print(f"Deck  embeddings shape: {embeddings_deck.shape}  (fallback: {n_fb_deck} cards)")
print(f"Combo embeddings shape: {embeddings_combo.shape}  (fallback: {n_fb_combo} cards)")

# %% [notebook cell 42]
# Similar card comparison: AutoEncoder vs Deck vs Combo

def find_similar(query_id: int, emb_matrix: np.ndarray, label: str, top_k: int = 5):
    idx = card_id_to_idx[query_id]
    sims = cosine_similarity(emb_matrix[idx:idx+1], emb_matrix)[0]
    top_indices = np.argsort(sims)[::-1][1:top_k+1]
    print(f"  [{label}]")
    for i in top_indices:
        cid_int = int_card_ids[i]
        row = card_rows_map[str(cid_int)][0]
        print(f"    [{cid_int}] {card_id_to_name[cid_int]} | "
              f"{row['Stage (Pokémon)/Type (Energy and Trainer)']} | "
              f"HP:{row['HP']} | sim={sims[i]:.4f}")


for query_id in [pokemon_ids_int[100], pokemon_ids_int[200]]:
    print("=" * 70)
    print(f"Query: [{query_id}] {card_id_to_name[query_id]}")
    find_similar(query_id, embeddings, "AutoEncoder (v1)")
    find_similar(query_id, embeddings_deck, "Deck co-occurrence")
    find_similar(query_id, embeddings_combo, "Combo co-occurrence")

# %% [notebook cell 43]
# t-SNE: AutoEncoder vs Deck vs Combo

tsne_deck = TSNE(n_components=2, perplexity=40, random_state=42, max_iter=1000)
tsne_combo = TSNE(n_components=2, perplexity=40, random_state=42, max_iter=1000)
coords_deck = tsne_deck.fit_transform(embeddings_deck)
coords_combo = tsne_combo.fit_transform(embeddings_combo)

fig, axes = plt.subplots(1, 3, figsize=(24, 7))

for ax, coords, title in [
    (axes[0], coords_tsne, "AutoEncoder (v1)"),
    (axes[1], coords_deck, "Deck co-occurrence"),
    (axes[2], coords_combo, "Combo co-occurrence"),
]:
    for t in type_set:
        mask = [ct == t for ct in card_types_per_card]
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   label=t, s=8, alpha=0.7, color=type_to_color.get(t, "gray"))
    ax.set_title(f"t-SNE — {title}")
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    ax.legend(loc="best", fontsize=7, markerscale=3)

plt.suptitle("card2vec: AutoEncoder vs Co-occurrence Embeddings", fontsize=13)
plt.tight_layout()
plt.show()

# %% [notebook cell 44]
# Save co-occurrence embeddings

for name, emb_array in [("deck", embeddings_deck), ("combo", embeddings_combo)]:
    emb_dict = {cid: torch.from_numpy(emb_array[i]) for i, cid in enumerate(int_card_ids)}
    torch.save(emb_dict, OUTPUT_DIR / f"embeddings_{name}.pt")

    dense = torch.zeros(max_id + 1, LATENT_DIM)
    for cid, emb in emb_dict.items():
        dense[cid] = emb
    torch.save(dense, OUTPUT_DIR / f"embeddings_tensor_{name}.pt")

    print(f"Saved embeddings_{name}.pt        : {len(emb_dict)} cards")
    print(f"Saved embeddings_tensor_{name}.pt : Tensor({dense.shape[0]}, {LATENT_DIM})")
