# Validated Rule-Based Agent + Matchup Tests

> Extracted from `borealis27__elo-1050-rule-based-agent-matchup-tests.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Validated Rule-Based Agent + Matchup Tests

Mega Lucario ex V2. The notebook writes `deck.csv`, writes a readable `main.py`, packages `submission.tar.gz`, and runs a small matchup check.

<!-- notebook cell 6 -->

## Matchup Tests

<!-- notebook cell 9 -->

# Conclusion

From my perspective as the developer, this notebook represents a concrete, validated step toward a solid rule-based baseline for the PTCG AI Battle Challenge. My goal was not simply to produce a valid `submission.tar.gz`, but to build a pipeline that is trustworthy, reproducible, and extensible. The notebook defines the deck transparently, encodes the agent's decision rules in a structured manner, packages everything using the official `cg` SDK, and validates the result through local matchup testing.

## Deck Construction and Management

For deck construction, I chose to encode the complete **Mega Lucario ex** deck directly as a Python array before exporting it to `deck.csv`. This keeps the deck list explicit, version-friendly, and easy to modify. Any card-count adjustments or substitutions require changes in only one location, ensuring that updates automatically propagate through local testing and submission packaging.

To reduce configuration mistakes, I included validation checks that verify deck size and card uniqueness before execution. These safeguards help catch common deck-building errors early, rather than discovering them through obscure runtime failures within the game engine.

## Rule-Based Agent Design

The core of the project resides in `main.py`, where I implemented a rule-based policy centered around the deck's most important cards. Key cards such as:

* `PREMIUM_POWER_PRO`
* `BOSS_ORDERS`
* `CARMINE`
* `LILLIE_DETERMINATION`
* `GRAVITY_MOUNTAIN`

are governed through explicit scoring functions that evaluate the current game state and assign action priorities accordingly.

For example, the `_low_deck()` helper acts as a global safeguard against excessive card draw when the remaining deck size becomes dangerously small. Similarly, supporter usage is monitored to prevent wasting valuable supporter actions on low-impact plays. These mechanisms allow the agent to capture practical human-like heuristics such as:

* Avoid decking out.
* Avoid wasting supporter cards.
* Preserve resources when they provide little immediate value.

## Modular Decision Logic

To improve maintainability and testing, I decomposed the policy into specialized helper functions:

* `_score_gravity_mountain`
* `_low_deck`
* `_score_attach`
* `_score_evolve`
* `_score_ability`
* `_remember_lunatone_ability`

Each helper addresses a focused subproblem.

### Energy Attachment

`_score_attach()` evaluates both the card being attached and the intended target Pokémon. The function prioritizes critical attackers, particularly those that still require energy to become operational. It also provides special handling for tools such as `HERO_CAPE` when attached to strategically important Pokémon like:

* `RIOLU`
* `MEGA_LUCARIO_EX`

### Evolution Decisions

`_score_evolve()` considers both evolution value and current energy investment while also handling edge cases. For example, it avoids evolving `MAKUHITA` in situations where no meaningful target or strategic advantage exists.

### Ability Usage

`_score_ability()` and `_remember_lunatone_ability()` manage once-per-turn abilities and prevent redundant or low-value activations. This ensures that abilities such as `LUNATONE` are used only when they contribute meaningful strategic value.

## Preventing Catastrophic Errors

A major design goal in this version was the reduction of high-impact mistakes.

Several safeguards were introduced:

* `PREMIUM_POWER_PRO` is only considered when an attack can realistically be executed.
* Draw supporters such as `CARMINE` and `LILLIE_DETERMINATION` are suppressed when deck size becomes critically low.
* Evolution plays that generate little or no value are down-scored.
* Stadium replacements are discouraged when the current stadium already provides sufficient utility.

Although these rules are relatively simple, they significantly reduce the frequency of poor decisions that can immediately lose otherwise favorable games.

## Packaging and SDK Integration

On the infrastructure side, considerable effort was devoted to improving integration with the official `cg` SDK.

Rather than relying on a single hard-coded path, the notebook searches across multiple likely SDK locations, including competition and sample directories. Once located, the SDK is copied into a local `cg` folder and packaged using the `add_clean_tree()` helper.

This helper recursively traverses the project structure while excluding:

* `__pycache__`
* `.pyc` files
* `.pyo` files

As a result, the generated `submission.tar.gz` remains clean, deterministic, and compliant with competition requirements.

## Archive Validation

To further improve reliability, the notebook performs post-build validation by reopening the generated archive and verifying the presence of critical files:

* `main.py`
* `deck.csv`
* `cg/api.py`
* `cg/libcg.so`

The validation stage also ensures that no unwanted cache files are included.

If any required file is missing or an invalid file appears within the archive, the build process immediately fails with a clear diagnostic message. While this may seem redundant during normal development, it provides valuable protection against future refactoring errors and packaging regressions.

## Local Evaluation Framework

Another important component of the notebook is a lightweight local evaluation framework.

A `LOCAL_MATCHUP_RESULTS` table is used to record performance statistics across several matchups, including:

* `lucario_v2` vs. the original Lucario baseline
* `lucario_v2` vs. the official Random Agent
* `lucario_v2` vs. the public Dragapult Agent

In addition, I implemented a simple `play_game()` loop that leverages:

* `battle_start`
* `battle_select`
* `battle_finish`

from the `cg` API to run head-to-head simulations between arbitrary agents and deck configurations.

This framework provides rapid local feedback without requiring a full Kaggle competition submission for every modification.

## Experimental Results

The initial results are encouraging.

Across local testing:

* `lucario_v2` consistently outperforms the earlier Lucario baseline.
* The agent decisively defeats the official Random Agent.
* Strong performance is observed against the public Dragapult Agent.

Although these evaluations are not exhaustive benchmarks, they provide evidence that the implemented rule refinements and safety checks improve overall decision quality.

The primary metrics tracked include:

* Win rate
* Average game length (steps)
* Error counts

Together, these metrics provide a concise overview of both agent effectiveness and implementation stability.

## Reproducibility

One aspect of the project that I am particularly satisfied with is its reproducibility.

The notebook automates the entire workflow:

1. Generate `deck.csv`
2. Generate `main.py`
3. Locate and copy the `cg` SDK
4. Build `submission.tar.gz`
5. Validate archive contents
6. Execute optional local matchup evaluations

Because every stage is scripted, the project can be reproduced from start to finish without relying on manual intervention. This makes future development, collaboration, and experimentation significantly easier.

## Future Work

Several natural directions exist for extending the current system.

### Richer Planning

The current policy remains largely local and heuristic. Future versions could incorporate more explicit planning concepts, including:

* Prize mapping
* Multi-turn energy allocation
* Turn sequencing around key power spikes
* Strategic stadium timing

### More Nuanced Scoring

Many scoring values are currently hand-tuned and relatively coarse.

Future improvements may include:

* Context-sensitive weighting
* Dynamic priority adjustment
* Lightweight search procedures
* Rollout-based evaluation layered on top of the existing rule system

### Broader Matchup Coverage

Current validation focuses primarily on baseline agents and the public Dragapult archetype.

Expanding evaluation to a wider range of decks and play styles would:

* Improve robustness
* Reduce overfitting
* Better represent the competitive metagame

### Enhanced Debugging and Logging

While the existing logging is sufficient for diagnosing obvious failures, deeper introspection would improve development efficiency.

Potential improvements include:

* Rule activation traces
* Decision-score breakdowns
* Turn-by-turn action explanations
* Automated replay diagnostics

## Final Remarks

In its current form, this notebook successfully achieves its primary objective: delivering a readable, maintainable, and validated rule-based **Mega Lucario ex** agent.

The project provides:

* A transparent deck definition
* A modular rule-based policy in `main.py`
* A reliable packaging workflow built around the `cg` SDK
* A lightweight local matchup testing framework

These components establish a stable foundation for future experimentation. With the core pipeline validated and baseline performance already strong, I can continue iterating confidently through improved rules, deeper planning mechanisms, and broader evaluation strategies.
