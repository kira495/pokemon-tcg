# Explainable PTCG Agent with Legal Ogerpon Deck

> Extracted from `pcxxxxxx__explainable-ptcg-agent-with-legal-ogerpon-deck.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Explainable PTCG Agent with Legal Ogerpon Deck

This notebook presents a reproducible baseline for **The Pokémon Company - PTCG AI Battle Challenge Simulation**.

The goal is not to start directly from a black-box reinforcement learning policy. Instead, this notebook focuses on three engineering foundations that are necessary before more advanced methods become useful:

1. Build a legal 60-card deck from the official card pool.
2. Implement the official `agent(obs_dict)` interface correctly.
3. Use an explainable scoring-based action selector that can be debugged and improved.

The submitted package passed Kaggle validation with a score of **600.0**.

> This is intended as a clear baseline and engineering reference, not a final optimized agent.

<!-- notebook cell 2 -->

## 1. What this notebook covers

This notebook covers the full path from a legal deck to a validated submission:

- Official submission interface
- Legal deck construction
- Common validation issues
- Explainable scoring-agent design
- Mock decision evaluation
- Submission package structure
- Practical next steps

The main lesson is simple: before reinforcement learning or MCTS can help, the agent must first satisfy the official runtime protocol and deck legality constraints.

<!-- notebook cell 4 -->

## 2. Official submission interface

The official sample submission uses a single entry point:

```python
def agent(obs_dict: dict) -> list[int]:
    ...
```

There are two phases.

### Initial deck selection

When `obs.select is None`, the agent must return a legal 60-card deck as a list of official card IDs.

### Action selection

During gameplay, the agent must return a **list of selected option indices**, not a single integer.

Each selected index must satisfy:

```text
0 <= index < len(obs.select.option)
```

The number of selected indices must satisfy:

```text
obs.select.minCount <= len(action) <= obs.select.maxCount
```

This is one of the easiest places to make a validation error.

<!-- notebook cell 6 -->

## 3. Legal Ogerpon baseline deck

The deck is written first in a human-readable format, then converted into the official `deck.csv` format using official card IDs.

The current legal baseline keeps only one ACE SPEC card and avoids Unicode card-name corruption.

Important validation lessons:

- The deck must contain exactly 60 cards.
- Most non-basic-energy cards cannot exceed 4 copies.
- ACE SPEC cards should be limited to 1 total card.
- Official card names must match exactly.
- Curly apostrophes matter, for example:
  - `Boss’s Orders`
  - `Explorer’s Guidance`

If these names become `Boss?s Orders` or `Explorer?s Guidance`, card-ID mapping fails.

<!-- notebook cell 10 -->

## 4. Explainable scoring-agent design

The agent does not select actions randomly. It scores each candidate action using transparent strategic features.

The scoring features are designed to represent practical PTCG priorities:

- taking prize cards
- enabling attacks
- increasing damage pressure
- attaching or recovering energy
- setting up the bench
- using search and draw cards
- switching when poorly positioned
- using gust effects for prize routes
- recovering resources in late-game states

This design makes the agent easier to debug because a selected action can be explained by its score components.

<!-- notebook cell 14 -->

## 5. Mock decision evaluation

Before submitting to Kaggle, I used mock decision scenarios to check whether the agent selected strategically reasonable actions.

The aim was not to prove final playing strength, but to test whether the scoring logic behaves correctly in important tactical situations.

Examples of tested scenarios:

- energy development
- direct knockout
- bench setup
- gust-based prize route
- late-game resource recovery

<!-- notebook cell 17 -->

## 6. Submission package structure

The validated submission package follows the official style:

```text
submission.tar.gz
├── main.py
├── deck.csv
├── cg/
├── src/
└── configs/
```

Key implementation details:

- `main.py` exposes `agent(obs_dict)`.
- `deck.csv` contains exactly 60 official card IDs.
- The official `cg/` directory is included.
- The internal explainable agent is called through a Kaggle adapter.
- During gameplay, the agent returns `list[int]`, not `int`.

The first successful Kaggle validation produced a score of **600.0**.

<!-- notebook cell 19 -->

## 7. Reproducibility workflow

The local engineering workflow used to build and check the submission package was:

```bash
python scripts/profile_deck_v2.py
python scripts/build_official_deck_csv.py
python scripts/build_official_style_submission.py
python scripts/check_official_style_submission.py
python scripts/run_agent_regression_suite.py
```

The final upload file was:

```text
submissions/submission.tar.gz
```

This workflow helped catch several validation issues before resubmission.

<!-- notebook cell 20 -->

## 8. What went wrong before validation passed

The failed validation attempt was useful because it isolated the issue to deck legality.

Main issues fixed:

1. **Extra ACE SPEC cards**
   - The early deck contained more than one ACE SPEC card.
   - The corrected deck keeps only `Prime Catcher`.

2. **Unicode card-name corruption**
   - `Boss’s Orders` and `Explorer’s Guidance` were accidentally written with `?` instead of the official curly apostrophe.
   - This caused card-ID mapping failure.
   - The final deck uses the correct Unicode apostrophe.

3. **Official return format**
   - The official runtime expects `list[int]`.
   - Returning a single integer is not valid.

These are small details, but they are enough to make a validation episode fail.

<!-- notebook cell 21 -->

## 9. Next steps

This notebook is a baseline. The next improvements should focus on playing strength rather than package validation.

Planned improvements:

- Parse official observations more accurately.
- Add replay-based failure analysis.
- Improve prize-route planning.
- Add matchup-specific scoring weights.
- Add better target selection.
- Extend from scoring rules to search-enhanced decision making.
- Use MCTS or hybrid RL only after the rule/scoring baseline is stable.

The main takeaway is that a reliable PTCG agent should be built in layers:

```text
legal deck → official interface → explainable scoring → validation → replay analysis → stronger planning
```

<!-- notebook cell 22 -->

## 10. Conclusion

This notebook provides a validated, explainable baseline for the PTCG AI Battle Challenge Simulation track.

The contribution is not a final high-ranking policy. The contribution is a stable engineering foundation:

- legal Ogerpon-oriented deck
- official `agent(obs_dict)` interface
- transparent scoring-based action selection
- local regression checks
- successful Kaggle validation

I hope this helps other participants avoid early validation errors and build stronger agents on top of a reproducible baseline.
