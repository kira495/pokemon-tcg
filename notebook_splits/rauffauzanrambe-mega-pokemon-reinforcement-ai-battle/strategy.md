# Rauffauzanrambe  Mega Pokemon Reinforcement Ai Battle

> Extracted from `rauffauzanrambe__mega-pokemon-reinforcement-ai-battle.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

![Pokemon](https://techcrunch.com/2023/10/18/after-50000-hours-this-ai-can-play-pokemon-red/)

<!-- notebook cell 2 -->

## **Mega Pokemon Reinforcement AI Battle**

## 🗺️ Project Overview

**Mega Pokémon Reinforcement AI Battle** is a simulation ecosystem where Artificial Intelligence (AI) agents compete against each other in the Pokémon Trading Card Game (TCG). The primary focus of this project is to optimize the performance of the **Mega Lucario ex Deck**—a Fighting-type deck that relies on high aggression, precise energy management, and dynamic prize card calculation.

This AI does not operate on rigid, hard-coded rules; instead, it utilizes a combination of advanced heuristic functions and Reinforcement Learning to determine the optimal move based on the current board state.

## 🧠 AI Architecture & Decision Logic

The AI system functions by evaluating the game state as it changes every turn, assigning a numerical score to each available action.

### 1. Target Scoring Heuristic

Before launching an attack, the AI scans all of the opponent's Pokémon (both Active and on the Bench) and calculates their weight priority (score). This decision-making formula takes several factors into account:

* **Prize Cards Count:** Targets that yield more Prize cards (such as *ex* or *Mega ex* Pokémon) are heavily prioritized (boosting the score by $+1000$ to $+3000$).
* **Resource Investment:** Opposing Pokémon with multiple Energy cards or *Tools* attached receive higher priority scores to be knocked out immediately.
* **Weakness & Resistance:** The AI automatically multiplies the damage by $2\times$ if the opponent's Pokémon is weak to Fighting-types, ensuring efficient one-shot KOs.

### 2. Dynamic Energy Management

Energy is the primary fuel in the Pokémon TCG. The AI agent is equipped with a smart energy attachment logic:

* **Attacker Priority:** The AI calculates the remaining energy required by the main attackers (such as *Mega Lucario ex*, which requires 2 Energy, or *Hariyama*, which requires 3 Energy).
* **Hand Efficiency:** If the AI detects a *Basic Fighting Energy* in its hand and energy has not yet been attached this turn, it will prioritize attaching it to the Pokémon most ready to attack.

### 3. Contextual Trainer Card Logic (Supporter & Items)

The AI is trained to use supporting cards contextually:

* **Hand-size Optimization:** Cards like *Carmine* or *Lillie's Determination* are given a higher score if the AI's hand size is small (fewer than 6 cards).
* **Board Control (Gusting/Switching):** *Boss's Orders* is utilized only when the AI detects a high-scoring benched Pokémon that can be knocked out during that specific turn.

## 📋 Core Components & Tech Stack

The system is built on top of the Kaggle Environment infrastructure with the following dependencies:

* **`cg.api` (Card Game API):** The core module providing object representations of the game state, such as `Observation`, `AreaType` (Hand, Deck, Active, Bench, Discard), and `OptionType`.
* **`main.py`:** The main agent file containing the `AttackPlan` class and the `agent()` function. This function receives the game status (`observation dict`) from the simulator and returns the index of the best action.
* **`deck.csv`:** A configuration file containing the exact list of 60 card IDs that make up the player's deck.
* **Automated Packager (`submission.tar.gz`):** An automated compilation pipeline using the `tarfile` and `glob` modules to compress the agent code, `cg` library, and deck data into a single deployment-ready package within seconds.

## ⚔️ AI Combat Strategy Scenarios

* **Early Game (Setup):** The AI prioritizes placing basic Pokémon with utility functions or high HP, such as *Solrock* or *Riolu*, into the Active position.
* **Mid Game (Evolution & Acceleration):** The AI accumulates energy in the Discard Pile to fuel *Mega Lucario ex*'s initial attacks, while evolving *Makuhita* into *Hariyama* on the bench as an alternative attacker.
* **Late Game (Sweeping):** The AI tracks the opponent's remaining prize cards. If victory is within reach, the AI will bypass defensive plays and unleash the *Mega Brave* attack (270 damage) to close out the match instantly.
