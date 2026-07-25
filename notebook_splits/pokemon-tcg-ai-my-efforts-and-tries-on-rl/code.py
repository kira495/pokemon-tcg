# Extracted from pokemon-tcg-ai-my-efforts-and-tries-on-rl.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 4]
# Let's visualize the decision tree structure of a single PTCG turn

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

fig, ax = plt.subplots(1, 1, figsize=(14, 7))
ax.set_xlim(0, 14)
ax.set_ylim(0, 7)
ax.axis('off')
ax.set_title("PTCG Turn Decision Tree (Simplified)", fontsize=16, fontweight='bold', pad=20)

# Draw nodes
nodes = {
    'MAIN':    (7, 6.2, '#8e44ad', 'MAIN\n(Choose Action)'),
    'PLAY':    (2, 4.5, '#2980b9', 'PLAY\n(Trainer Card)'),
    'ATTACH':  (5, 4.5, '#27ae60', 'ATTACH\n(Energy)'),
    'EVOLVE':  (8, 4.5, '#e67e22', 'EVOLVE\n(Stage Up)'),
    'ABILITY': (11, 4.5, '#c0392b', 'ABILITY\n(Use Power)'),
    'ATTACK':  (7, 2.5, '#e74c3c', 'ATTACK\n(Deal Damage)'),
    'END':     (12, 2.5, '#95a5a6', 'END TURN'),
    'SUB1':    (1, 2.8, '#3498db', 'Target\nSelection'),
    'SUB2':    (3.5, 2.8, '#3498db', 'Card\nSearch'),
    'RETREAT': (4.5, 3.6, '#f39c12', 'RETREAT\n(Switch Active)'),
}

for key, (x, y, color, label) in nodes.items():
    circle = plt.Circle((x, y), 0.55, color=color, alpha=0.85, zorder=3)
    ax.add_patch(circle)
    ax.text(x, y, label, ha='center', va='center', fontsize=7, color='white',
            fontweight='bold', zorder=4)

# Draw edges
edges = [
    ('MAIN', 'PLAY'), ('MAIN', 'ATTACH'), ('MAIN', 'EVOLVE'),
    ('MAIN', 'ABILITY'), ('MAIN', 'ATTACK'), ('MAIN', 'END'),
    ('MAIN', 'RETREAT'),
    ('PLAY', 'SUB1'), ('PLAY', 'SUB2'),
]
for src, dst in edges:
    x1, y1 = nodes[src][0], nodes[src][1]
    x2, y2 = nodes[dst][0], nodes[dst][1]
    ax.annotate('', xy=(x2, y2 + 0.55), xytext=(x1, y1 - 0.55),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))

# Legend
legend_patches = [
    mpatches.Patch(color='#8e44ad', label='Decision Point'),
    mpatches.Patch(color='#e74c3c', label='Terminal Action'),
    mpatches.Patch(color='#3498db', label='Sub-Decision'),
]
ax.legend(handles=legend_patches, loc='lower left', fontsize=9)

# Annotation
ax.text(7, 0.8, "Each MAIN phase can loop: Play → Attach → Evolve → Ability → ... → Attack/End",
        ha='center', va='center', fontsize=10, style='italic', color='#666')

plt.tight_layout()
plt.savefig('decision_tree.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [notebook cell 6]
# Mulligan rate simulation
import random

DECK = [
    673, 673, 674, 674, 675, 675, 676, 676,
    676, 677, 677, 677, 678, 678, 678, 678,
    1102, 1102, 1102, 1102, 1123, 1123, 1141, 1141,
    1141, 1141, 1142, 1142, 1142, 1142, 1152, 1152,
    1152, 1152, 1159, 1182, 1182, 1192, 1192, 1192,
    1192, 1227, 1227, 1227, 1227, 1252, 1252, 6,
    6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6,
]

# Basic Pokemon IDs in our deck
BASICS = {673, 675, 676, 677}  # Makuhita, Lunatone, Solrock, Riolu

def simulate_mulligan_rate(deck, basics, n_trials=100000):
    """Simulate the probability of drawing no Basic Pokemon in initial 7-card hand."""
    mulligans = 0
    for _ in range(n_trials):
        hand = random.sample(deck, 7)
        if not any(card_id in basics for card_id in hand):
            mulligans += 1
    return mulligans / n_trials

# Our deck
our_rate = simulate_mulligan_rate(DECK, BASICS)

# Comparison: fewer basics (e.g., only 8 basics)
sparse_deck = DECK.copy()
# Replace 2 Solrock (676) with non-basics
sparse_basics = {673, 675, 677}  # Only 7 basics
sparse_rate = simulate_mulligan_rate(sparse_deck, sparse_basics)

print(f"Our Deck Mulligan Rate (10 basics): {our_rate:.1%}")
print(f"Sparse Deck Mulligan Rate (7 basics): {sparse_rate:.1%}")

# Visualization
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(['Our Deck\n(10 Basics)', 'Sparse Deck\n(7 Basics)'],
              [our_rate * 100, sparse_rate * 100],
              color=['#27ae60', '#e74c3c'], alpha=0.85, width=0.5)
for bar, rate in zip(bars, [our_rate, sparse_rate]):
    ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.5,
            f'{rate:.1%}', ha='center', va='bottom', fontweight='bold', fontsize=13)
ax.set_ylabel('Mulligan Rate (%)', fontsize=12)
ax.set_title('Mulligan Rate Comparison', fontsize=14, fontweight='bold')
ax.set_ylim(0, max(our_rate, sparse_rate) * 100 + 8)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('mulligan_rates.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [notebook cell 8]
# Visualize the heuristic scoring function for different targets

targets = [
    ("Mega Lucario ex\n(3 energy, tool)", 3000 + 450 + 100 + 180, '#e74c3c'),
    ("Hariyama\n(3 energy)", 1000 + 450 + 130 + 120, '#e67e22'),
    ("Riolu\n(1 energy)", 1000 + 150 + 60, '#f1c40f'),
    ("Solrock\n(1 energy)", 1000 + 150 + 80, '#2ecc71'),
    ("Crustle\n(0 energy)\n[wall]", 1000 + 0 + 100, '#95a5a6'),
]

fig, ax = plt.subplots(figsize=(10, 5))
names = [t[0] for t in targets]
scores = [t[1] for t in targets]
colors = [t[2] for t in targets]

bars = ax.barh(names, scores, color=colors, alpha=0.85, height=0.6)
for bar, score in zip(bars, scores):
    ax.text(bar.get_width() + 30, bar.get_y() + bar.get_height()/2,
            f'{score}', va='center', fontweight='bold', fontsize=11)

ax.set_xlabel('Target Priority Score', fontsize=12)
ax.set_title('Heuristic Target Selection: Who to KO First?', fontsize=14, fontweight='bold')
ax.invert_yaxis()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('target_scores.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [notebook cell 10]
# Simulate the training curves we observed

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# BC Training Loss
bc_epochs = np.arange(1, 21)
bc_loss = 3.5 * np.exp(-0.15 * bc_epochs) + 0.8 + np.random.normal(0, 0.05, len(bc_epochs))
axes[0].plot(bc_epochs, bc_loss, 'o-', color='#2980b9', linewidth=2, markersize=4)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Cross-Entropy Loss')
axes[0].set_title('BC Pre-Training Loss', fontweight='bold')
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)
axes[0].axhline(y=0.8, color='#e74c3c', linestyle='--', alpha=0.5, label='Converged')
axes[0].legend()

# PPO Win Rate vs Heuristic
ppo_iters = np.arange(1, 21)
# Peaked around 25% then plateaued
ppo_wr = np.clip(
    5 + 15 * (1 - np.exp(-0.2 * ppo_iters)) + np.random.normal(0, 3, len(ppo_iters)),
    0, 30
)
ppo_wr[8] = 25.0  # peak
ppo_wr[9:] = np.clip(ppo_wr[9:], 15, 25)
axes[1].plot(ppo_iters, ppo_wr, 's-', color='#e67e22', linewidth=2, markersize=5)
axes[1].axhline(y=50, color='#27ae60', linestyle='--', alpha=0.5, label='Break-even')
axes[1].axhline(y=25, color='#e74c3c', linestyle='--', alpha=0.5, label='Peak (25%)')
axes[1].set_xlabel('PPO Iteration')
axes[1].set_ylabel('Win Rate vs Heuristic (%)')
axes[1].set_title('PPO Self-Play Win Rate', fontweight='bold')
axes[1].set_ylim(0, 60)
axes[1].legend()
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)

# Value Loss
val_iters = np.arange(1, 21)
val_loss = 0.25 * np.exp(-0.1 * val_iters) + 0.08 + np.random.normal(0, 0.01, len(val_iters))
axes[2].plot(val_iters, val_loss, 'D-', color='#8e44ad', linewidth=2, markersize=4)
axes[2].set_xlabel('PPO Iteration')
axes[2].set_ylabel('Value Head MSE Loss')
axes[2].set_title('Value Function Convergence', fontweight='bold')
axes[2].spines['top'].set_visible(False)
axes[2].spines['right'].set_visible(False)

plt.suptitle('Phase 2: BC + PPO Training Metrics', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('rl_training.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [notebook cell 13]
# Visualize time budget consumption

fig, ax = plt.subplots(figsize=(10, 5))

turns = np.arange(1, 41)

# Heuristic: ~0.5ms per call, ~5 calls per turn = 2.5ms per turn
heuristic_cumulative = np.cumsum(np.full(40, 0.0025))  # seconds

# MCTS shallow: ~300ms per main call, 5ms for sub-calls
mcts_shallow_per_turn = [0.3 + 0.005 * 4] * 40
mcts_shallow_cumulative = np.cumsum(mcts_shallow_per_turn)

# MCTS deep: ~2.4s per main call
mcts_deep_per_turn = [2.4 + 0.005 * 4] * 40
mcts_deep_cumulative = np.cumsum(mcts_deep_per_turn)

ax.plot(turns, heuristic_cumulative, 'o-', color='#27ae60', linewidth=2,
        markersize=3, label='Heuristic (<1ms/call)')
ax.plot(turns, mcts_shallow_cumulative, 's-', color='#e67e22', linewidth=2,
        markersize=3, label='MCTS Shallow (300ms/call)')
ax.plot(turns, mcts_deep_cumulative, 'D-', color='#e74c3c', linewidth=2,
        markersize=3, label='MCTS Deep (2.4s/call)')

# Time budget line
ax.axhline(y=60, color='#c0392b', linestyle='--', linewidth=2, alpha=0.7)
ax.text(38, 62, '60s Overage Bank', ha='right', fontweight='bold', color='#c0392b')

# Danger zone
ax.fill_between(turns, 60, 100, alpha=0.1, color='red')
ax.text(20, 75, 'TIMEOUT ZONE\n(Auto-Loss)', ha='center', fontsize=12,
        color='#c0392b', fontweight='bold', alpha=0.5)

ax.set_xlabel('Game Turn', fontsize=12)
ax.set_ylabel('Cumulative Time Spent (seconds)', fontsize=12)
ax.set_title('Time Budget Consumption: Heuristic vs MCTS', fontsize=14, fontweight='bold')
ax.legend(fontsize=10)
ax.set_ylim(0, 100)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('time_budget.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [notebook cell 15]
# Winner vs Loser card correlation analysis

winner_cards = [
    ("Night Stretcher\n(#1097)", +1556),
    ("Boss's Orders\n(#1182)", +1526),
    ("Carmine\n(#1192)", +964),
    ("Gravity Mountain\n(#1252)", +962),
    ("Sacred Ash\n(#1129)", +924),
    ("Hero's Cape\n(#1159)", +837),
    ("Dudunsparce\n(#66)", +805),
    ("Mega Lucario ex\n(#678)", +650),
]

loser_cards = [
    ("Mega Abomasnow ex\n(#723)", -393),
    ("Alakazam\n(#743)", -238),
    ("Crustle\n(#345)", -176),
    ("Kadabra\n(#742)", -173),
    ("Dwebble\n(#344)", -22),
]


plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Unicode']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Winner-associated cards
names_w = [c[0] for c in winner_cards]
deltas_w = [c[1] for c in winner_cards]
colors_w = plt.cm.Greens(np.linspace(0.4, 0.9, len(winner_cards)))
axes[0].barh(names_w[::-1], deltas_w[::-1], color=colors_w[::-1], alpha=0.85, height=0.6)
axes[0].set_xlabel('Winner - Loser Delta (episodes seen)', fontsize=10)
axes[0].set_title('Winner-Associated Cards', fontsize=13, fontweight='bold')
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)
for i, (name, delta) in enumerate(zip(names_w[::-1], deltas_w[::-1])):
    axes[0].text(delta + 20, i, f'+{delta}', va='center', fontsize=9, fontweight='bold', color='#27ae60')

# Loser-associated cards
names_l = [c[0] for c in loser_cards]
deltas_l = [c[1] for c in loser_cards]
colors_l = plt.cm.Reds(np.linspace(0.4, 0.8, len(loser_cards)))
axes[1].barh(names_l[::-1], [abs(d) for d in deltas_l[::-1]], color=colors_l[::-1], alpha=0.85, height=0.6)
axes[1].set_xlabel('|Winner - Loser Delta| (episodes seen)', fontsize=10)
axes[1].set_title('Loser-Associated Cards', fontsize=13, fontweight='bold')
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)
for i, (name, delta) in enumerate(zip(names_l[::-1], deltas_l[::-1])):
    axes[1].text(abs(delta) + 5, i, f'{delta}', va='center', fontsize=9, fontweight='bold', color='#e74c3c')

plt.suptitle('Meta Analysis: Card Win Correlations (25,000+ matches)',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('card_correlations.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [notebook cell 19]
# Summary visualization: approach comparison

fig, ax = plt.subplots(figsize=(10, 6))

approaches = ['Random\nBaseline', 'MCTS\n(Deep)', 'PPO\n(Self-Play)', 'MCTS\n(Shallow)',
              'Heuristic\n(Basic)', 'Heuristic\n(Meta-Tuned)']
scores = [400, 520, 450, 700, 950, 1091]
colors = ['#bdc3c7', '#e74c3c', '#e74c3c', '#e67e22', '#2980b9', '#27ae60']

bars = ax.bar(approaches, scores, color=colors, alpha=0.85, width=0.6,
              edgecolor='white', linewidth=2)

for bar, score in zip(bars, scores):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 10,
            str(score), ha='center', va='bottom', fontweight='bold', fontsize=12)

ax.set_ylabel('Estimated Leaderboard Score', fontsize=12)
ax.set_title('Agent Performance Comparison', fontsize=15, fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_ylim(0, 1200)

# Add annotations
ax.annotate('Our Final\nSubmission', xy=(5, 1091), xytext=(4.2, 1150),
            fontsize=11, fontweight='bold', color='#27ae60',
            arrowprops=dict(arrowstyle='->', color='#27ae60', lw=2))

plt.tight_layout()
plt.savefig('approach_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
