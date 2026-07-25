# Mega Venusaur ex Deck V1: Grass Setup Rule-Based Agent

> Extracted from `yukichacha0227__mega-venusaur-ex-deck-v1-rule-based-agent.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Mega Venusaur ex Deck V1: Grass Setup Rule-Based Agent

This notebook defines **Venusaur Deck V1** for **The Pokémon Company - PTCG AI Battle Challenge Simulation**.

The goal of this version is not to explain the Kaggle workflow in detail, but to provide a clean first implementation of a **Mega Venusaur ex / Grass deck rule-based agent**.

## Version policy

| Item | Description |
|---|---|
| Version | `v1` |
| Deck archetype | Mega Venusaur ex / Grass setup |
| Agent type | Rule-based heuristic agent |
| Submission file | `submission.tar.gz` |
| Required archive contents | `main.py`, `deck.csv`, `cg/` |

This notebook treats the Venusaur deck as the starting point of this project: **Venusaur Deck V1**.

<!-- notebook cell 3 -->

## V1 deck list

The submitted deck is represented as **60 Card IDs** in `deck.csv`.

| Card ID | Card name | Count | Role |
|---:|---|---:|---|
| 1 | Basic Grass Energy / 基本【草】エネルギー | 13 | Main energy |
| 650 | Bulbasaur / フシギダネ | 4 | Basic evolution base |
| 651 | Ivysaur / フシギソウ | 4 | Stage 1 evolution |
| 652 | Mega Venusaur ex / メガフシギバナex | 3 | Main attacker |
| 1071 | Meowth ex / ニャースex | 1 | Secondary basic Pokémon |
| 96 | Teal Mask Ogerpon ex / オーガポン みどりのめんex | 4 | Early board support / attacker |
| 1126 | Precious Carry / プレシャスキャリ | 1 | Basic Pokémon setup |
| 1122 | Pokégear 3.0 / ポケギア3.0 | 4 | Supporter access |
| 1094 | Bug Catching Set / むしとりセット | 4 | Grass Pokémon / Energy access |
| 1121 | Ultra Ball / ハイパーボール | 4 | Evolution search |
| 1123 | Switch / ポケモンいれかえ | 4 | Active management |
| 1229 | Mitsuru's Consideration / ミツルの思いやり | 4 | Recovery / sustain |
| 1227 | Lillie's Determination / リーリエの決心 | 4 | Draw support |
| 1182 | Boss's Orders / ボスの指令 | 2 | Target selection |
| 1261 | Vitality Forest / 活力の森 | 4 | Grass support stadium |

Total: **60 cards**

<!-- notebook cell 4 -->

## V1 strategy concept

Venusaur Deck V1 is designed around the following plan.

1. Establish a Grass board with **Bulbasaur** and **Teal Mask Ogerpon ex**.
2. Progress the evolution line toward **Mega Venusaur ex**.
3. Use Grass-oriented search and draw cards to reduce early-game failure.
4. Attach Grass Energy to attackers that can contribute to the next attack plan.
5. Avoid ending the turn while meaningful legal options remain.

## Current limitations

This is a V1 rule-based implementation. It does not yet include:

- matchup-specific policies
- learned action selection from expert logs
- MCTS/search-based planning
- reinforcement learning
- detailed card-by-card optimal sequencing

Those should be added after the first valid Venusaur submission is confirmed.

<!-- notebook cell 5 -->

## Create `deck.csv`

`deck.csv` must contain exactly **60 lines**, with one Card ID per line.

This notebook writes the Venusaur Deck V1 list to `deck.csv`.

Important: `deck.csv` and the card constants inside `main.py` must stay consistent. If the deck list is changed later, update the agent logic as well.

<!-- notebook cell 7 -->

## Validate `deck.csv`

The next cell checks that the generated `deck.csv` contains 60 rows and prints the first few Card IDs.

<!-- notebook cell 9 -->

## Write `main.py`

`main.py` contains the V1 rule-based agent.

The agent receives the current observation and legal options from the competition environment, scores the legal options using heuristics, and returns the selected option index.

The V1 policy prioritizes:

- Bulbasaur → Ivysaur → Mega Venusaur ex setup
- Grass Energy attachment to useful attackers
- Teal Mask Ogerpon ex as early support / attacker
- search and draw Trainer usage in early turns
- attacking when a legal attack is available
- avoiding premature turn end

<!-- notebook cell 11 -->

## Build `submission.tar.gz`

The competition submission is a compressed archive.

Expected structure:

```text
submission.tar.gz
├── main.py
├── deck.csv
└── cg/
```

Submission caution:

- Submit `submission.tar.gz`, not `deck.csv` alone.
- Submit `submission.tar.gz`, not `main.py` alone.
- `main.py` must be at the top level of the archive.
- Do not put `main.py` inside an extra parent folder.
- Include `cg/`, because the agent imports modules from `cg.api`.

<!-- notebook cell 13 -->

## Archive check

The next cell prints the archive contents.

The archive is valid only if `main.py` appears at the top level.

<!-- notebook cell 15 -->

## Submission notes for V1

Before submitting this Venusaur V1 agent, confirm the following.

| Check | Required state |
|---|---|
| `deck.csv` | 60 Card IDs |
| `main.py` | Exists at archive root |
| `cg/` | Included |
| `submission.tar.gz` | Generated successfully |
| Archive structure | No extra parent folder |

Recommended submission flow:

```text
Save Version
→ Save & Run All
→ Open the completed version
→ Output
→ Select submission.tar.gz
→ Submit to Competition
→ Check My Submissions
```

If the submission fails, download the agent logs and inspect the error before using another daily submission attempt.

## Next development steps

After V1 becomes valid, improve in this order:

1. Check validation logs and self-play behavior.
2. Compare Venusaur V1 against the baseline agent.
3. Refine Energy attachment and evolution priorities.
4. Add matchup-specific rules.
5. Collect expert play logs.
6. Train an imitation model or value model.
7. Integrate search or MCTS if runtime allows.
