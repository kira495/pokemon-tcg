# Rauffauzanrambe  Pokemon Ai Battle Best Ptcg Advanced

> Extracted from `rauffauzanrambe__pokemon-ai-battle-best-ptcg-advanced.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

![Deck](https://statik.tempo.co/data/2025/07/25/id_1415914/1415914_720.jpg)

<!-- notebook cell 2 -->

### 🔄 Core Execution Loop

The agent processes the game environment using a standard sense-think-act cycle. This cycle ensures that every decision is made logically and structurally based on the real-time state of the board.

#### Workflow Breakdown:

1. **Receive Board State (`obs_dict`)**
The agent reads and analyzes all information from the game environment data (`obs_dict`), such as Pokémon positions, remaining Energy, and cards in hand.
2. **List Available Actions (`select.option`)**
Based on the current board state, the agent compiles a list of all legal action choices available for that turn.
3. **Score Actions Based on Rules**
Each action choice is evaluated using a heuristic system. Scores are assigned not based on the absolute power of the action, but according to the optimal sequencing priority.
4. **Return Action with Highest Score**
The agent selects and returns the single action with the highest weight value to be immediately executed within the game.

<!-- notebook cell 3 -->

## Deck Overview: Crispin-Accelerated Dragapult ex

This deck introduces a high-tempo, aggressive twist to the traditional **Dragapult ex** archetype by maxing out on a full playset of **Crispin**. By pivoting away from slow, defensive board setups, this list focuses on raw speed, immediate offensive pressure, and strict sequencing logic to overwhelm opponents from the very first turns.

### 🧠 Core Strategy: High-Velocity Aggression

The defining feature of this deck is its reliance on **four copies of Crispin** to bypass the standard, slower setup phases usually associated with Dragapult ex.

* **Early Game:** The primary objective is establishing an immediate presence. The deck prioritizes rapid energy attachment and evolution searching over long-term bench scaling.
* **Mid-to-Late Game:** Once established, Dragapult ex takes center stage as the primary engine of destruction, utilizing its massive damage output and bench-sniping damage counters to dismantle the opponent's strategy.
* **The Bottom Line:** The deck's win rate lives and dies by the speed and consistency of its opening turns.

### 📊 Scoring Policy & Heuristics: Logic Over Raw Power

To ensure flawless execution, the deck utilizes a strict heuristic scoring system to evaluate and order its choices.

> ⚠️ **Crucial Note:** The heuristic score does **not** measure how strong an action is in a vacuum. Instead, it measures **sequencing priority**—ensuring the most critical setup actions happen in the exact order required to maximize their value.

The system evaluates typical turn actions (Evolving, playing Trainers, attaching Energy, and Attacking) based on how cleanly they allow the player to predict and control the resulting board state.

### 🏗️ Key Architectural Design Points

* **🚀 High Priority: Early Evolution**
Evolving Pokémon early in the turn is heavily prioritized and assigned a high heuristic score. Doing this immediately updates the board state, unlocks powerful new Abilities, and clarifies which strategic path to take for the rest of the turn.
* **🛑 Low Priority: Declaring Attacks**
Declaring an attack is assigned a mathematically low score. This isn't because attacking is weak—it's because attacking automatically ends the turn. Penalizing its score ensures the deck fully exhausts every possible preparatory move, Trainer card, and Energy attachment before safely closing out the turn.

<!-- notebook cell 5 -->

### General Description

This script is specifically designed for data science competition environments (such as Kaggle or similar platforms). Its primary function is to gather essential components from both the working directory and the input directory, and then compress them into a single archive file named `submission.tar.gz`. This archive file is typically required for final submission to automated evaluation systems.

### Key Code Components

* **`tarfile.open("submission.tar.gz", "w:gz")`**: Creates a new archive file using write mode (`w`) with Gzip compression (`gz`). This format is highly efficient for reducing the file size of code and data.
* **`glob` Module with `recursive=True**`: Enables file searching using wildcard patterns (like `/*`). This is incredibly useful in Kaggle because input directories often have long or dynamic system-generated folder structures.
* **Conditional Safeguard System**: Before any file is added to the archive, the code verifies that the `glob` search actually found a match. If a file is missing, the system skips it and prints a warning instead of causing the program to crash.

### File Structure within `submission.tar.gz`

By using the `arcname` parameter, the code flattens and remaps the original complex file paths into a clean root structure inside the archive. Here is how the contents of `submission.tar.gz` look:

```text
submission.tar.gz/
├── main.py        # The main script file for model execution
├── cg             # The library/executable file from the cg-lib directory
└── deck.csv       # The deck configuration data file from the input dataset

```

### Post-Compression Process (Cleanup)

In the final lines, the code performs a double-check:

1. It verifies that `submission.tar.gz` was successfully created in the working directory.
2. It verifies that the local `main.py` file still exists.

If both conditions are met, `os.remove('main.py')` runs to delete the main script file from the external working directory. This cleanup step keeps the workspace tidy and prevents submission systems from getting confused when reading the final output files.
