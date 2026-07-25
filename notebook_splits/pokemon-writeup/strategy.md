# Technical Report: Deep Learning-Driven Strategic Embeddings & Genetic Deck Optimization for the Pokémon TCG AI Battle Challenge

> Extracted from `pokemon-writeup.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Technical Report: Deep Learning-Driven Strategic Embeddings & Genetic Deck Optimization for the Pokémon TCG AI Battle Challenge

This technical report details the end-to-end architecture, implementation framework, and performance metrics for a dual-GPU accelerated deep representation learning model. The system maps strategic vectors for the Pokémon Trading Card Game (TCG), optimizes deck compilation via an array-vectorized Genetic Algorithm, and applies strict structural policy action masking for live game simulation.

---

## 1. High-Throughput Data Pipeline & Distributed Preprocessing

To handle structural variations across Pokémon, Trainer, and Energy cards, the preprocessing pipeline applies robust normalization rules before mapping cards into tensor formats.

### Data Sanitization & Normalization
* **Numerical Parsing:** Non-creature cards (Trainers/Energy) lack raw Hit Points; the pipeline fills these blank structural elements with a default value of `0` and casts them to `float32`.
* **Damage Extraction via Regular Expressions:** Text damage strings frequently include operational modifiers (e.g., `30+`, `120x`, `10-`). The system isolates core numeric values using a regular expression string-extract pattern (`r'(\d+)'`), filling non-damaging utility elements with `0`.
* **Categorical Feature Encoding:** Four foundational structural attributes are normalized and transformed using Label Encoders:
  1. `Stage (Pokémon)/Type (Energy and Trainer)`
  2. `Category`
  3. `Type`
  4. `Weakness`

### Distributed Execution Infrastructure
The input pipeline coordinates workloads across **Dual Tesla T4 GPUs** using TensorFlow's `MirroredStrategy`. To avoid hardware bottlenecks and maintain a balanced memory footprint, the pipeline aggregates data into highly optimized data loaders:

| Pipeline Configuration Parameter | Technical Value | Execution Strategy |
| :--- | :--- | :--- |
| **Per-Replica Memory Footprint** | 256 Samples | Maintained locally on each Tesla T4 core |
| **Global Operations Batch Size** | 512 Samples | Aggregate synchronous batch width |
| **Data Shuffle Buffer Space** | 20,000 Elements | Randomizes alignment profiles across steps |
| **Prefetch Resource Allocation** | `tf.data.AUTOTUNE` | Dynamic overlap of GPU training with CPU I/O |

---

<!-- notebook cell 3 -->

## 2. Siamese Deep Neural Network & Strategy Embeddings

To quantify semantic synergy across the 2,022 unique cards in the dataset, a **Deep Siamese Neural Network Architecture** was implemented. The system constructs 100,000 synthetic card pairs, assigning a ground-truth alignment index of `1` if the cards share an elemental archetype (`Type_encoded`), and `0` otherwise.

<!-- notebook cell 6 -->

### Shared Encoder Core Sub-Network
Each network arm processes an input vector representing card structural attributes (`HP`, `Damage`, `Category_encoded`, and `Stage_encoded`) through an identical, weight-shared latent space mapping engine:
* **Feature Projection Layer:** Dense projection to 512 dimensions utilizing the **Swish** non-linear activation function $f(x) = x \cdot \text{sigmoid}(x)$.
* **Regularization Protocols:** Scale normalization via Batch Normalization, followed by a 20% Dropout rate layer to prevent co-adaptation of features.
* **Latent Space Compression:** A middle dense block maps representations into a 256-dimension Swish environment, followed by a final linear latent projection layer producing a **128-dimension strategy embedding**.

### Metric Distance Interaction Layer
Rather than using basic feature concatenation, symmetry is enforced across the structural arms using a `Subtract` layer combined with a custom `Lambda` module that extracts absolute scalar differences:

$$\text{Interaction Vector} = |\mathbf{v}_{\text{arm\_a}} - \mathbf{v}_{\text{arm\_b}}|$$

This difference vector is passed through a 64-node Swish dense interaction classifier, concluding with a single-node Sigmoid layer that computes the final **Synergy Index**.

### Distributed Training Metrics
The model was compiled within the `strategy.scope()` using the Adam optimizer ($\text{Learning Rate} = 0.001$) and Binary Crossentropy loss. It was configured with a 20-epoch Early Stopping threshold.

<!-- notebook cell 10 -->

## 3. Vectorized Genetic Algorithm Deck Optimizer

Using the 128-dimensional strategy embeddings, a pure NumPy-vectorized **Genetic Optimization Engine** was constructed to compile a legal, high-synergy 60-card battle deck.

### Mathematical Fitness Function Evaluation
The target evaluation function scores candidate decks across multiple dimensions, running entirely via matrix-dot operations to maintain performance speed:
1. **Hard Structural Constraints:** Decks must contain at least 1 Basic Pokémon card and no more than 4 copies of any card design (excluding Basic Energy assets). Violations trigger a severe 90% penalty multiplier.
2. **Heuristic Balance Trackers:** Penalties are applied if structural allocations deviate from standard ratios:
   * Pokémon distribution margin: 10 to 30 cards.
   * Trainer utility margin: 15 to 40 cards.
   * Energy distribution margin: 4 to 20 cards.
3. **Synergy Maximization Score:** Computes the mean pairwise cosine similarity across all 60 selected card embedding vectors, applying an extra 150% weight bonus to similarities matching a designated anchor card:

$$\text{Cosine Similarity} = \frac{\mathbf{v}_a \cdot \mathbf{v}_b}{\|\mathbf{v}_a\| \|\mathbf{v}_b\| + 10^{-9}}$$

### Optimization Performance Log
The genetic engine tracked 150 unique deck populations across a 40-generation loop, optimizing for the anchor card **Enriching Energy**:

* **Generation 00** $\rightarrow$ Initial Seed Synergy: `0.2363`
* **Generation 08** $\rightarrow$ Refined Structural Balance Synergy: `0.2663`
* **Generation 37** $\rightarrow$ Global Synergy Convergence: `0.2826`

### Compiled Battle Deck Manifest (`optimized_battle_deck.csv`)

The optimization process generated a balanced, tournament-legal 60-card deck distribution:

| Card Classification | Included Card Names & Quantities |
| :--- | :--- |
| **Energy Engine** *(21 Cards)* | Mist Energy (3), Enriching Energy (2), Legacy Energy (2), Grow Grass Energy (2), Ignition Energy (2), Spiky Energy (1), Basic {F} Energy (1) |
| **Trainer Support** *(19 Cards)* | Academy at Night (2), Grand Tree (2), Gravity Mountain (2), Heavy Baton (1), Waitress (1), Briar (1), Hassel (1), Awakening Drum (1), Postwick (1), Potion (1), Larry’s Skill (1), Fighting Gong (1), Ethan's Adventure (1), Ciphermaniac’s Codebreaking (1), Eri (1), Ruffian (1), Wondrous Patch (1), Levincia (1), Poké Pad (1), Team Rocket's Transceiver (1), Arven's Sandwich (1), Perilous Jungle (1), Bug Catching Set (1), Energy Coin (1), Neutralization Zone (1), Team Rocket's Giovanni (1) |
| **Pokémon Framework** *(20 Cards)* | Milotic (1), Centiskorch (1), Coalossal (1), Krookodile (1), Ethan's Magcargo (1), Mega Venusaur ex (1), Applin (1), Slowpoke (1), Team Rocket's Nidoking ex (1), Exeggcute (1), Mega Diancie ex (1), Larry's Komala (1), Clawitzer (1), PalossandEX (1), Huntail (1), Farigiraf ex (1), Rotom (1), Pikachu (1) |

---

## 4. Real-Time Policy Simulation & Strategic Action Masking

To deploy the deep-learning model into live match environments, the standalone card encoder was integrated into a game-state decision engine wrapped in a protective **Action Mask Filter**.

### Real-Time Utility Calculation
During live turns, hand choices are mapped against the Active Pokémon using real-time feature encoders. The action engine ranks moves based on an adjusted cosine similarity score:

$$\text{Action Utility} = \text{Cosine Similarity}(\mathbf{v}_{\text{active}}, \mathbf{v}_{\text{candidate}}) + \mathbf{\omega}_{\text{action}}$$

Where the dynamic priority modifier vector ($\mathbf{\omega}_{\text{action}}$) grants $+0.20$ for explicit Energy attachments and $+0.10$ for strategic Trainer utility item plays.

### Action Masking Constraints Processing
To prevent reinforcement learning models from attempting illegal plays, an absolute rules validation layer intercepts and evaluates choices prior to final selection:

<!-- notebook cell 16 -->

* **Rule Intercept 1:** Prevents evolution forms (Stage 1, Stage 2, Mega, BREAK) from being placed directly onto basic benched asset tracks.
* **Rule Intercept 2:** Blocks attempting to play Energy items as Supporter cards.

### Execution Log Analysis
In a simulation with `Mega Venusaur ex` active, the raw choice weights initially favored playing a second duplicate `Mega Venusaur ex` card to the bench due to a perfect identity cosine score of `1.0000`:


**Result:** The Action Mask Filter intervened, flagging the duplicate `Mega Venusaur ex` bench play as illegal. The policy engine quickly adjusted, selecting `Pikachu` ($\text{Utility} = 0.6853$) as the mathematically optimal legal move.

---

<!-- notebook cell 18 -->


## 5. Latent Space Cluster Map Visualization

To analyze the structural properties of the 128-dimensional strategy vectors, a t-SNE dimensionality reduction projection ($128\text{D} \rightarrow 2\text{D}$) was rendered using a perplexity index of 30 across 1,000 learning iterations.

The exported chart (`pokemon_strategy_space_clusters.png`) shows clear, distinct spatial groupings across the structural classes:

* **Pokémon Archetype Track:** Clusters into a broad, continuous spatial region. Variations in coordinate density reflect variations in structural stages and elemental card alignments.
* **Trainer Support Systems:** Forms a compact, dense cluster separate from the creature assets. This highlights the distinct structural signatures of Item, Supporter, and Stadium cards in the embedding space.
* **Energy Systems Matrix:** Groups into a highly localized cluster. This isolation shows the network successfully distinguished basic and special acceleration energy vectors from standard utility and active combat assets.
