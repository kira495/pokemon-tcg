# Mega Abomasnow ex Water-38 Gamble Agent

> Extracted from `makimakiai__mega-abomasnow-ex-water-38-gamble-agent.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Mega Abomasnow ex Water-38 Gamble Agent

![Mega Abomasnow ex Water-38 Gamble Agent](attachment:abomasnow-water38-frostline-keyvisual.jpg)

This private-staged notebook builds a Pokemon TCG AI Battle submission package from Kaggle Notebook Inputs.

The agent source is not pasted into notebook cells. It is mounted from the `ptcg-abomasnow-water38-agent-inputs` Dataset, then copied into `/kaggle/working` and packaged with the official `cg` runtime.

<!-- notebook cell 2 -->

## Key cards

Japanese and English card images are paired directly. The full card text is already visible on the cards.

### Mega Abomasnow ex x4

Main attacker

| Japanese | English |
|---|---|
| ![Mega Abomasnow ex Japanese](attachment:card_0723_abomasnow_ex.jpg) | ![Mega Abomasnow ex English](attachment:card_0723_abomasnow_ex_en.jpg) |

### Snover x4

Evolution base

| Japanese | English |
|---|---|
| ![Snover Japanese](attachment:card_0722_snover.jpg) | ![Snover English](attachment:card_0722_snover_en.jpg) |

### Kyogre x2

Riptide backup

| Japanese | English |
|---|---|
| ![Kyogre Japanese](attachment:card_0721_kyogre.jpg) | ![Kyogre English](attachment:card_0721_kyogre_en.jpg) |

### Ultra Ball x4

Search

| Japanese | English |
|---|---|
| ![Ultra Ball Japanese](attachment:card_1121_ultra_ball.jpg) | ![Ultra Ball English](attachment:card_1121_ultra_ball_en.jpg) |

<!-- notebook cell 3 -->

## Inputs

- Competition input: `pokemon-tcg-ai-battle`
- Dataset input: `makimakiai/ptcg-abomasnow-water38-agent-inputs`

The next cell fails fast if the Dataset input is not mounted.

<!-- notebook cell 5 -->

## Ideal operating line

The intended play pattern is deliberately linear: build the Abomasnow attacker, cash in the Water-heavy deck with Hammer-lanche, then use Kyogre to recycle Water Energy when the deck or discard pile says the gamble is getting dangerous.

### Setup: Snover + Ultra Ball

![Setup card_0722_snover.png](attachment:setup_card_0722_snover.jpg)
![Setup card_1121_ultra_ball.png](attachment:setup_card_1121_ultra_ball.jpg)

**Goal:** Put Snover down early and find the Mega Abomasnow ex line.

**Why:** The deck is intentionally linear: make the attacker first, then attach Water.

### Attack online: Mega Abomasnow ex + Water Energy

![Attack online card_0723_abomasnow_ex.png](attachment:attack_online_card_0723_abomasnow_ex.jpg)

**Goal:** Attach two Water Energy and start Hammer-lanche while the deck is still thick.

**Why:** With 38 Water Energy, the top-six discard has high burst-damage odds.

### Pressure: Mega Abomasnow ex

![Pressure card_0723_abomasnow_ex.png](attachment:pressure_card_0723_abomasnow_ex.jpg)

**Goal:** Keep using Hammer-lanche while deck count is safe.

**Why:** This is the gamble payoff: accept discard variance for large prize-race swings.

### Recovery: Kyogre

![Recovery card_0721_kyogre.png](attachment:recovery_card_0721_kyogre.jpg)

**Goal:** Use Riptide after Water Energy piles up in discard or the deck gets thin.

**Why:** Riptide turns discarded Water back into deck fuel and gives a backup attacker line.

<!-- notebook cell 6 -->

## Deck and validation tables

These tables come from the mounted Dataset input, not from pasted constants in the notebook.

<!-- notebook cell 8 -->

## Policy shape

The policy is deliberately simple: estimate Water Energy density, prefer `Hammer-lanche` while the deck is safe, and pivot toward `Kyogre` + `Riptide` when discard/deck pressure rises. This keeps the gamble concept readable without adding a fragile opponent-specific router.

<!-- notebook cell 10 -->

## Copy agent files from input

The package source files are copied from the Dataset input into `/kaggle/working`.

<!-- notebook cell 12 -->

## Add the official runtime and export `submission.tar.gz`

<!-- notebook cell 14 -->

## Notes

Validation snapshot: official4 g10 = 19/40, errors = 0. Iono remains weak, so this should be framed as a readable gamble-deck experiment, not as a top leaderboard claim.
