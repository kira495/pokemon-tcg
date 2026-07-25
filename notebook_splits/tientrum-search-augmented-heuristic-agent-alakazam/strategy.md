# A search-augmented heuristic agent for PTCG AI Battle

> Extracted from `tientrum__search-augmented-heuristic-agent-alakazam.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# A search-augmented heuristic agent for PTCG AI Battle

Sharing an agent from earlier in our run (an Alakazam / Powerful Hand build), in case the approach is useful to others. This is **not** our current live submission — it's an older, since-superseded checkpoint we're sharing for visibility. It's a fully working, self-contained agent (deck + policy), runnable as-is.

## Result

This checkpoint converged to **1034.6 Elo** on the real ladder (submission scored 2026-07-05). We don't have an exact rank snapshot from that date on hand, but for reference the current (mid-competition) leaderboard cutoff for the top ~100 sits in the ~980-1000 range, so this build was competitive with that tier at the time it was live.

## Approach

**Heuristic base**: every legal option the engine offers gets a priority score from a big hand-tuned weight table (`WEIGHTS` dict) — e.g. "play a basic Pokémon" scores differently depending on which one and the board state, energy attachments are prioritized by what they unlock, trainer cards are scored by their situational value (draw engine vs. late-game recovery vs. disruption). The weights started as pure hand-tuning and were later refined with a simple evolutionary/memetic search (mutate a weight, re-run local head-to-head, keep it if it wins more) — you can see the two layers in the code: a hand-picked seed set of weights, then a block of memetic-tuned overrides baked on top.

**Search layer**: on top of the heuristic, we added a lightweight 2-ply, belief-sampled search using the engine's native `search_begin`/`search_step`/`search_end` API:
- Take the heuristic's top-K candidate options (not all legal options — just the ones the heuristic itself already ranks highest, to keep the branching factor sane).
- For each candidate, sample a handful of "determinizations" — concrete guesses at the hidden information (opponent's hand/deck order, our own deck order) consistent with everything we've actually observed so far.
- Play out 1 of our turns + a greedy-heuristic reply from the opponent + a bit more, and score the resulting board with a simple leaf evaluation (prize differential, HP totals, board development).
- Only override the heuristic's own top pick if the search finds something that wins by a real margin (roughly half a prize's worth of value) across enough of the sampled determinizations — otherwise defer to the heuristic, since a single bad determinization sample shouldn't override an otherwise-good move.
- Opponent belief-sampling is normally informed by scouted archetype templates (matching observed opponent cards against known decklists to narrow down what they're likely holding); that template data isn't included in this share, so in this standalone version it falls back to a uniform guess over remaining unseen cards, which is still a perfectly functional (if slightly less sharp) belief model.
- Hard time budget of 0.8s per decision, with a safe fallback to the pure heuristic if search can't complete in time.

We found this kind of search layer added a real, measurable win-rate improvement over the heuristic alone in our own testing — the single biggest lever in our whole project, bigger than any amount of further heuristic tuning.

## Caveats

- This is an older checkpoint. We've since found and fixed several real bugs in the heuristic (an opponent ability that made one of our attacks do 0 damage in a specific matchup, causing us to grind uselessly instead of retreating) and experimented with tie-breaking randomization for robustness — none of that is in this version.
- The deck list below is specific to this Alakazam / Powerful Hand build; the search+heuristic *pattern* is fairly general and we've reused it on a couple of other archetypes with similar results.
- We tried several avenues that did *not* pan out for us, in case it saves someone else the time: genetic/evolutionary weight search using a small local win-rate signal is very prone to "winner's curse" (the search finds a set of weights that got lucky against the specific opponents/samples used to evaluate it, which evaporates on a larger, independent test) — we only trust genetic-search results after re-validating on a fresh, larger, independent sample. We also tried a learned value network on top of the heuristic (trained on real self-play outcomes) a few times; it always looked good on offline metrics but never actually improved real decision quality in the specific "two options ranked adjacently at a close call" spots we needed help with, which we now think is more of a credit-assignment problem (attributing one close in-game decision to a whole game's later outcome is very high-variance) than a data or model-capacity issue.

Happy to answer questions in the comments.
