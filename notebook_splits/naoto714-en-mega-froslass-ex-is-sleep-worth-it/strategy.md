# Mega Froslass ex: Is Sleep Still Worth It If They Can Switch?

> Extracted from `naoto714__en-mega-froslass-ex-is-sleep-worth-it.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Mega Froslass ex: Is Sleep Still Worth It If They Can Switch?


## TL;DR

- Mega Froslass ex has two attacks that create an unusual decision: damage based on the opponent's hand size, or 150 damage plus Sleep.
- The strongest local policy in this run was not pure damage-first. A Sleep-forward policy was slightly ahead, with a 45.4% weighted win rate.
- On Kaggle public evaluation, the first publicScore I observed was 708.0. After 46 PUBLIC episodes, it had moved to 673.7.
- The main lesson: Sleep did not need to be a hard lock. In this environment, it could still function as a tempo tax.

## Deck at a Glance

| Item | Summary |
|---|---|
| Main axis | Mega Froslass ex / Snorunt |
| Main plan | Use Resentful Refrain when the opponent has a large hand; use Absolute Snow when their hand is low enough that Sleep matters |
| Target matchups | Hand-building and tempo decks such as Starmie, Hop, and Dragapult variants |
| Accepted risk | High-HP Metal benchmark decks centered on Archaludon ex |
| Agent style | Lightweight rule-based agent |

The question behind this submission was simple: Sleep is easy to escape with switching or retreating, but is it still worth using as a tempo tool?

## Why Mega Froslass ex?

Resentful Refrain turns the opponent's hand size into damage. Six cards means 300 damage. Seven cards means 350 damage. Several of my local benchmark opponents draw and search aggressively, so there are turns where the opponent naturally keeps a large hand.

That also creates a constraint: I did not want to use hand disruption as the main plan. Reducing the opponent's hand also reduces Mega Froslass ex's damage. The deck tries to punish the cards the opponent naturally holds, rather than forcing both players into smaller hands.

Absolute Snow asks a different question. It does 150 damage and inflicts Sleep. Since Resentful Refrain also does 150 damage when the opponent has exactly three cards in hand, Sleep starts to matter most when the opponent's hand is small.

## Deck / Agent Concept

Mega Froslass ex gives up three Prize cards, so the deck cannot afford many turns where the main attacker is not attacking. I used a thick 4-4 Snorunt / Mega Froslass ex line, then added Buddy-Buddy Poffin, Dusk Ball, Ultra Ball, Mega Signal, and Hyper Aroma to make the evolution plan more consistent.

Dunsparce / Dudunsparce and Fezandipiti ex are support pieces. The deck runs 12 Basic Water Energy: enough to attack early with Resentful Refrain, while still reaching Absolute Snow in games where Sleep looks valuable.

Here is the deck list I submitted. IDs are competition card IDs.

| Count | Card | ID |
|---:|---|---:|
| 4 | Snorunt | 860 |
| 4 | Mega Froslass ex | 861 |
| 2 | Dunsparce | 305 |
| 2 | Dudunsparce | 66 |
| 1 | Fezandipiti ex | 140 |
| 12 | Basic {W} Energy | 3 |
| 4 | Buddy-Buddy Poffin | 1086 |
| 2 | Dusk Ball | 1102 |
| 3 | Ultra Ball | 1121 |
| 3 | Mega Signal | 1145 |
| 1 | Hyper Aroma | 1082 |
| 2 | Night Stretcher | 1097 |
| 2 | Energy Retrieval | 1118 |
| 2 | Switch | 1123 |
| 2 | Powerglass | 1163 |
| 2 | Surfing Beach | 1262 |
| 2 | Boss’s Orders | 1182 |
| 3 | Hilda | 1225 |
| 3 | Lillie's Determination | 1227 |
| 2 | Carmine | 1192 |
| 2 | Salvatore | 1189 |


## The Policy Test: Damage First or Sleep Forward?

I compared three policies.

- Damage-first: prefer Resentful Refrain when the opponent has at least three cards in hand.
- Sleep-forward: use Absolute Snow more often when the opponent has three or fewer cards, and sometimes at four cards against a main Active Pokémon with multiple Energy attached.
- Hybrid: mostly Sleep-forward, but move back toward damage-first when a Dragapult line is visible.

The Sleep-forward version was slightly ahead in this run. The margin was small, but it was enough to change my view of the card: Sleep is not only a lock condition. It can be a tempo tax.

## Local Evaluation

Each policy was tested for 1000 games against each of six local benchmark opponents, so 6000 games per policy. The weighted column is not a simple average: it uses my local meta weights of Archaludon/Cinderace 35%, Starmie 25%, Alakazam 20%, Lucario 10%, Hop 5%, and Dragapult 5%.

| Policy | Weighted | Archaludon/Cinderace | Starmie | Alakazam | Lucario | Hop | Dragapult |
|---|---:|---:|---:|---:|---:|---:|---:|
| Damage-first | 44.9% | 20.1% | 81.3% | 35.7% | 35.7% | 72.6% | 63.1% |
| Sleep-forward | 45.4% | 20.0% | 83.0% | 33.9% | 39.5% | 73.0% | 64.7% |
| Hybrid | 43.9% | 17.4% | 81.9% | 33.6% | 37.6% | 72.3% | 64.6% |


In local validation, the deck looked competitive against Starmie, Hop, and Dragapult-style opponents. With the Sleep-forward policy, it reached 83.0% into Starmie, 73.0% into Hop, and 64.7% into Dragapult.

The hard wall was Archaludon/Cinderace. That matchup stayed near 20%. High-HP Metal Pokémon, Hero's Cape, and Full Metal Lab were too much for Mega Froslass ex to answer cleanly.

## Public Result

A PUBLIC episode is a public evaluation game added by Kaggle, and publicScore is Kaggle's public score for the submission. After the first PUBLIC episode completed, I checked around 2026-07-02 09:00 JST and saw a publicScore of 708.0. Later, around 2026-07-02 18:10 JST, after 46 PUBLIC episodes, the same submission was at 673.7 publicScore.

I do not treat that as a final strength estimate. publicScore moves as more games arrive. But it was still better than I expected from the local weighted result. One possible explanation is that the public environment had less Archaludon/Cinderace pressure than my local weighting assumed, or more hand-building tempo decks for Mega Froslass ex to punish.

## What Worked

Sleep worked better when I stopped asking it to be a full lock.

Absolute Snow does not need to keep the opponent asleep for several turns. If it forces an escape resource, changes an Energy attachment, or buys one more attack turn for a three-Prize attacker, that can already matter.

The other part that worked was avoiding hand disruption. Resentful Refrain wants the opponent's hand to stay large, so the deck is more coherent when it punishes natural draw/search patterns instead of shrinking both hands.

## What Did Not Work

The deck still has a structural problem into high-HP Metal decks.

It is tempting to add a bigger anti-Metal package, but that quickly changes the identity of the deck. At some point it stops being a Mega Froslass ex experiment and becomes another deck with Mega Froslass ex attached.

For this submission, I kept the focus on the two Mega Froslass ex attacks and accepted the Archaludon/Cinderace weakness as the main risk.

## Next Questions

If I continue this axis, I would not try to beat Archaludon head-on. I would first test whether Boss's Orders can target lower-HP support Pokémon on the Archaludon side, such as Cinderace, Relicanth, or Duraludon, often enough to change the Prize race.

The other direction is meta timing. This is not a universal deck, but it may be a useful public-ladder read when hand-building tempo decks are common and high-HP Metal is less common.

## Takeaway

Special Conditions can be underrated if we only evaluate them as locks. In AI battles, forcing the opponent to spend a switch, retreat, or Energy attachment can be enough to change a race.

Mega Froslass ex made that lesson visible.

## Code and Deck

The following cells are the exact submitted `deck.csv` and `main.py` for reproducibility. The competition-provided `cg/` engine files are not included here. Card IDs are the competition card IDs.
