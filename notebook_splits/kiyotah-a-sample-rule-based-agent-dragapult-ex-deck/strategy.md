# Kiyotah  A Sample Rule Based Agent Dragapult Ex Deck

> Extracted from `kiyotah__a-sample-rule-based-agent-dragapult-ex-deck.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

![Deck](https://ptcgvis.heroz.jp/img/pnlksjwueblpgmez/ovdlahohocipayi.png)

<!-- notebook cell 2 -->

## Rule-Based Agent for Dragapult ex

### Overview of this code
In simple terms, the code works in the following flow:
1. Receive the board state information (obs_dict)
2. List the available actions (select.option)
3. Score each available action
4. Return the action with the highest score

<!-- notebook cell 3 -->

## Deck Concept
### Core Concept
This deck is an aggressive Dragapult ex deck that runs four cards of _Crispin_.
Because of that, it is important not only to set up the board in the early game, but also to start attacking as early as possible.

For this reason, the deck does not focus only on building the board. Instead, it emphasizes preparing for attacks early and maintaining offensive tempo.
From the mid game onward, the main attacker is Dragapult ex, which can deal high damage, but the speed of the early-game development is also an important part of the strategy.

### Policy
This agent assigns a score to each available action and chooses the action with the highest score.

However, this score does not directly represent the absolute strength of each action.
In this code, the idea is to assign higher scores to actions that should be processed earlier in the turn.

For example, when there are multiple possible actions such as:
- Evolving
- Playing a card
- Attaching Energy
- Attacking

the score is determined not only by which action is strongest, but also by which action order makes the intended behavior easier to control in code.

### Key Points of This Design
- Why evolving tends to receive a high score
  - Evolving first makes it easier to control the actions that come afterward.
- Why attacking tends to receive a low score
  - Attacking is usually the final action of the turn.
  - So it does not receive a low score because it is weak, but because it is an action that should be taken later.
