# Brainstorming Brief: Heuristics and Search for the Pokémon TCG Agent

This is a standalone context packet for brainstorming with ChatGPT. It
summarizes the current project as of 2026-07-28 without requiring access to the
codebase.

> **Historical snapshot:** this packet intentionally preserves the
> pre-implementation questions from July 28. As of 2026-07-31, phases 1–7 have
> initial implementations under `heuristics/`, `search/`, `learning/`, and the
> strategic policy adapters. Use
> [heuristic_search_design.md](heuristic_search_design.md) for the live
> contracts and
> [strategic_agent_future_path.md](strategic_agent_future_path.md) for current
> next work. Statements below about missing modules describe the snapshot, not
> today's tree.
>
> **2026-08-07 addendum:** the implementation has since added transition-aware
> plan reachability, hierarchical heuristic/milestone ordering, an
> open-world hierarchical opponent posterior, decision-conditioned world
> strata with explicit mass semantics, root-safe successor projection, typed
> chance/dependency override evidence, trace v10, a semantic decision lab, and
> a seat-swapped battle telemetry harness. See
> [changes_since_origin_labs_f02b001.md](changes_since_origin_labs_f02b001.md)
> for the detailed change record and rationale.

## Suggested prompt

Paste this document into a new chat, then say:

> Act as a research and design partner for this agent. Help me turn the
> existing representation and native forward model into a practical hybrid
> heuristic/search system. Distinguish hard tactical facts from soft priors,
> account for imperfect information, and optimize for decision quality under a
> finite CPU/time budget. Challenge vague ideas by asking what the search node,
> candidate set, belief model, leaf evaluator, and experiment would actually
> be. Do not propose reimplementing legality or card rules; CABT already owns
> those.

## One-paragraph project summary

The project is building a Pokémon TCG agent on top of CABT, the official native
game engine. CABT owns legality, card interactions, state transitions, random
outcomes, and the list of legal choices. The Python project already has a
careful typed representation of observations, legal prompts, runtime card
instances, static card definitions, card-effect semantics, and runtime-to-static
identity links. It also retains several simple or deck-specific reference
policies. What does **not** exist yet is the new shared heuristic layer, belief
state, search wrapper/tree, evaluator, or training/evaluation stack. The target
architecture is a hybrid: reliable tactical oracles and mechanic-level
heuristics generate high-recall candidates and fallback decisions; bounded
forward search compares the uncertain or long-horizon lines; learned models
may later improve priors and leaf values.

## The most important boundary

Do not build another rules engine.

- CABT supplies the authoritative current state.
- CABT supplies only legal options for the current selection prompt.
- The agent returns one or more **positions in that option list**.
- CABT executes the selection and advances through all card rules.
- Search should use CABT's native forward model, not execute the project's
  descriptive Effect IR.
- Static card/effect data helps interpret options, build features, order
  actions, and evaluate states. It is not an independent legality oracle.

This separation lets the agent reason strategically without needing perfect
Python implementations of all card text.

## What a decision actually looks like

A CABT decision is a selection prompt, not necessarily a complete human-level
"move."

```text
SelectionPrompt
  select_type
  context
  min_count
  max_count
  options[]              # legal, position-stable choices
  context_card           # source card for some activation prompts
  effect                 # card whose effect is currently resolving
  deck                   # exposed search/look candidates, when applicable
  remain_damage_counter
  remain_energy_cost
```

The response is a tuple/list of distinct option positions satisfying
`min_count <= count <= max_count`. Some prompts choose one option; others
choose a subset, count, target, discard payment, Energy contribution, effect
order, or yes/no branch.

The main option families are:

| Option | Meaning |
| --- | --- |
| `PLAY(hand_index)` | Play a card from an exact hand position. |
| `ATTACH(source, target)` | Attach an Energy/card to an in-play Pokémon. |
| `EVOLVE(source, target)` | Evolve a specific in-play Pokémon. |
| `ABILITY(area, index)` | Use an ability on an in-play card. |
| `RETREAT` | Take CABT's legal retreat action. |
| `ATTACK(attack_id)` | Use an exact globally identified attack. |
| `END` | End the current main phase/turn as CABT defines it. |
| `CARD(area, index, player)` | Choose a positional card or Pokémon. |
| `ENERGY_CARD` / `TOOL_CARD` | Choose a physical attachment. |
| `ENERGY(count)` | Choose an attachment's effective Energy contribution. |
| `NUMBER`, `YES`, `NO` | Resolve counts and binary decisions. |
| `SKILL`, `SPECIAL_CONDITION` | Resolve effect order or a condition choice. |

The `context` explains why the selection exists. Important examples include:

```text
MAIN, SETUP_ACTIVE_POKEMON, SETUP_BENCH_POKEMON,
SWITCH, TO_ACTIVE, TO_BENCH, TO_FIELD, TO_HAND,
DISCARD, TO_DECK, TO_DECK_BOTTOM, TO_PRIZE,
DAMAGE_COUNTER, DAMAGE, HEAL,
EVOLVES_FROM, EVOLVES_TO, DEVOLVE,
ATTACH_FROM, ATTACH_TO, DETACH_FROM,
LOOK, EFFECT_TARGET,
DISCARD_ENERGY_CARD, DISCARD_TOOL_CARD, DISCARD_ENERGY,
SKILL_ORDER, ATTACK, DISABLE_ATTACK, EVOLVE,
DRAW_COUNT, DAMAGE_COUNTER_COUNT,
IS_FIRST, MULLIGAN, ACTIVATE, COIN_HEAD
```

Consequences for search:

1. A card play can create several dependent prompts. For example, "play Ultra
   Ball" is followed by discard and tutor prompts.
2. A tree depth of two prompts is not necessarily "2-ply" in a strategic sense.
3. Search horizons should be described by semantic boundaries such as
   "complete this effect," "complete our turn," or "complete one opponent
   reply," not just raw prompt depth.
4. Multi-select prompts can create combinatorial actions. Candidate generation
   may need to propose legal subsets, not merely rank individual options.
5. During effect resolution, the player being asked to select can differ from
   the player whose turn it is. Do not infer alternation from prompt count.

## Runtime observation schema

Every parsed observation combines five coordinated views:

```text
ParsedObservation
  snapshot               # current materialized state
  actionable_prompt      # legal decision surface, if active and valid
  events[]               # visible/redacted delta since the prior selection
  definition_links       # option/event -> card/component/effect identities
  search_begin_input     # opaque native-search root token
  issues[]               # diagnostics; unknowns are not silently guessed
```

### Game state

```text
GameSnapshot
  turn
  players[2]             # fixed absolute seats 0 and 1
  decision_player_index  # whose prompt this is
  view_player_index      # perspective used for us/opponent
  turn_player_index      # whose turn it actually is
  first_player_index
  turn_usage
  stadium[]
  looking[]
  result
```

Turn usage contains:

```text
supporter_played
stadium_played
energy_attached
retreated
turn_action_count
```

Each player snapshot contains:

```text
active[0..1]             # positional; a hidden occupied slot may be null
bench[]                  # positional
bench_max
hand[] or null           # own hand normally visible; opponent hand hidden
hand_count
deck[] or null
deck_count
discard[]
prize[]                  # hidden slots remain null and retain positions
```

Each in-play Pokémon contains:

```text
card_id, serial, player_index
zone, position
hp, max_hp
appeared_this_turn
effective_energy_units[]
physical_energy_cards[]
tools[]
pre_evolution_stack[]
special_conditions
```

Important details:

- `card_id` identifies the card definition; `serial` identifies a physical
  copy within the match.
- Array positions are never compacted. CABT options refer to these positions.
- Effective Energy units and physical Energy cards are different. One Special
  Energy card may contribute multiple effective units.
- Status is a product: at most one of Asleep/Paralyzed/Confused, plus
  independent Poisoned and Burned flags.
- Missing, malformed, hidden, and future-unknown values remain explicit rather
  than becoming zero/false/player 0.

### Events and public knowledge

CABT exposes ordered event deltas for shuffles, turn boundaries, visible or
redacted draws/moves, switches, plays, attachments, evolution/devolution,
attacks, HP changes, status changes, coin outcomes, and terminal results.

This is enough to build a future public-knowledge tracker:

- decrement known deck composition as cards become visible;
- track revealed searches and cards returned to hidden zones;
- distinguish a known card in the opponent's hand from an anonymous hand slot;
- retain correlations created by searches rather than treating every hidden
  slot as independently uniform;
- update archetype/decklist likelihood from observed card IDs;
- preserve uncertainty when an event is redacted.

There is no implemented `PublicKnowledgeState` or posterior yet.

## Static definitions available to heuristics

The static card database contains 1,267 current card definitions and 1,556
attacks. A simplified view is:

```text
CardDefinition
  card_id, name
  kind                    # Pokémon / Trainer / Energy
  stage or trainer/energy subtype
  hp, retreat
  weakness, resistance, energy type
  traits                  # ex, Mega ex, Tera, ACE SPEC, etc.
  evolves_from
  prize_worth
  attacks[]
  skills[]                # abilities, play effects, attach effects
  card_level_effects[]

AttackDefinition
  attack_id               # global, exact CABT identity
  name
  energy_cost[]
  printed_damage          # preserves fixed / multiplier / plus notation
  base_damage
  semantic_effects[]

SkillDefinition
  stable component identity
  kind
  name, text
  semantic_effects[]
```

The compiled Effect IR describes activation, costs, target queries, atomic
operations, choices, conditions, randomness, persistent rules, and lifetimes.
Opaque fragments are explicitly marked when compilation is incomplete. The IR
is useful for feature extraction and general mechanic roles such as draw,
tutor, discard, gust, heal, attach, status, or damage. It should not be used to
simulate state transitions.

At runtime, legal options are joined to:

- their subject and target physical cards when provable;
- the corresponding card definitions;
- exact attack components where `attack_id` is present;
- same-card candidate skills when CABT does not expose an exact skill ID;
- stable semantic-effect IDs.

Links can be `EXACT`, `AMBIGUOUS`, `CARD_ONLY`, `UNRESOLVED`, or
`NOT_APPLICABLE`. Search features should preserve that confidence instead of
guessing across ambiguity.

## Snapshot-era policy baseline

The current policy contract is intentionally small:

```text
Decision
  selected_indices[]
  ranked_options[]        # choice index, score, reason
  diagnostics
```

The retained registry contains deterministic baselines and reviewed ports of
public notebook strategies. They prove that typed observations and identity
links are usable, but they are reference/regression agents rather than the new
shared architecture.

The deck-agnostic generic reference is a useful description of the starting
point's limitations. It uses large immediate priorities such as evolve, play a
Pokémon, use an ability, attach, play a Trainer, attack, or end; its attack
score mostly uses base damage, weakness/resistance, and immediate knockout; its
card values mostly use HP, attached Energy, stage, and duplicates. It does not
have a resource-obligation model, Prize-route planner, belief model, full
effect-aware damage oracle, turn-plan scorer, calibrated evaluator, or forward
search.

This is why simply tuning its scalar weights is unlikely to be enough. It is
still valuable as:

- a legal and deterministic fallback;
- a source of initial action ordering;
- a rollout baseline;
- a regression target while richer modules are added.

## Native forward-search API

CABT already exposes a branchable forward model.

Conceptually:

```python
root = search_begin(
    observation,          # contains opaque search_begin_input
    your_deck,
    your_prize,
    opponent_deck,
    opponent_prize,
    opponent_hand,
    opponent_active,
    manual_coin=False,
)

child = search_step(root.search_id, selected_option_positions)
```

`search_begin` creates a fully specified hidden world by inserting supplied
card IDs into every hidden slot:

- our remaining deck, except when CABT is already exposing deck candidates;
- our Prize cards;
- the opponent's deck;
- the opponent's Prize cards;
- the opponent's hand;
- a face-down opponent Active Pokémon during setup, when needed.

These lists must cover the corresponding current zone sizes. Therefore, search
is naturally **determinization-based**: a belief sampler supplies one concrete
world consistent with public evidence.

`search_step(parent_id, selection)`:

- validates the selection against the parent's legal prompt;
- clones the parent state, so the parent can be reused for another branch;
- executes the choice through the real rules engine;
- automatically advances through engine-internal steps until the next
  actionable prompt or terminal state;
- returns a new observation and a **new child search ID**.

The child ID, not the original root ID, must be used for the next step in that
line. Search states persist until individually released or the search arena is
cleared, so memory lifecycle and node release matter.

With `manual_coin=True`, coin outcomes can be exposed as choices, allowing
explicit chance branching. With it off, CABT consumes its random stream.

Snapshot-era implementation gap: the native engine/source contains this API and
the observation layer preserves `search_begin_input`, but the active project
does not yet have a project-owned typed Python search wrapper or search-node
schema. That is an early implementation task.

## Imperfect-information model

The game is stochastic and partially observable. A practical search design
must answer four different uncertainty questions:

1. **Our remaining deck order and Prize assignment.** The remaining multiset is
   mostly constrained by our known 60-card deck and visible zones, but deck
   order and hidden Prizes are not known.
2. **Opponent deck identity.** The initial prior may be a mixture over known
   decklists/archetypes, then updated from revealed cards.
3. **Opponent hidden allocation.** Even under a candidate decklist, cards must
   be allocated consistently among deck, Prize, and hand, respecting observed
   searches, draws, returns, and reveals.
4. **Future randomness.** Draw order, shuffles, and coin outcomes require
   sampling or chance branches.

Useful design rules:

- Compare candidate root actions on the **same sampled worlds** (common random
  numbers) to reduce variance.
- Aggregate across determinizations before overriding a good heuristic.
- Consider mean value together with uncertainty, failure probability, lower
  quantile, or regret. A brittle line that wins in one fantasy hand should not
  dominate a robust line.
- Avoid strategy fusion: the agent cannot choose a different root action after
  learning which hidden world was sampled.
- Reuse public history in the posterior; do not repeatedly resample hidden
  zones as if earlier observations never happened.
- Treat an archetype guess as a distribution, not a fact.

## Intended heuristic core

The shared layer should express reusable mechanics, not card-name scripts.
For example, Ultra Ball should compose tutor-target value, discard shadow cost,
and future resource obligations; Boss's Orders should compose gust-target
value, Prize route, threat denial, and Supporter opportunity cost.

### Tier 1: near-oracles and hard facts

- exact attack readiness, damage, immunity/prevention, knockout, Prize award,
  multi-KO, and immediate lethal;
- terminal loss from no Active/Bench, deck-out, or an opponent's guaranteed
  winning attack;
- Prize-route mapping such as `2-2-2`, `3-2-1`, or spread-damage lines;
- visible/believed resource ledger, scarcity, recoverability, and obligations;
- current-attacker and next-attacker continuity.

These can create hard overrides or provable dominance:

- take guaranteed game-winning damage;
- do not pass with a productive decisive attack;
- do not draw into self-deck-out without necessity;
- avoid a no-board loss when a legal survival body exists;
- do not spend resources after lethal is locked unless required.

### Tier 2: universal soft planners

- attack selection;
- Energy attachment;
- Bench-slot management;
- evolution planning;
- retreat, switching, and promotion.

### Tier 3: effect-class planners

- safe information sequencing and draw;
- tutor target selection;
- discard-cost selection;
- gust;
- recovery;
- Tools and Stadiums;
- hand disruption and control.

Every score should ideally return:

```text
total_score
component_scores
confidence
reason_codes
hard_fact / soft_preference / uncertain
obligations_completed
obligations_preserved
obligations_destroyed
```

The heuristics serve several roles at once:

- immediate safe fallback;
- action prior and move ordering;
- role-diverse candidate generation;
- rollout policy;
- opponent model;
- leaf-evaluation features;
- diagnostics and future learning labels.

## Candidate generation and pruning

The quality goal for candidate generation is **recall**, not picking the winner.
Search is responsible for precision among the retained candidates.

Prefer:

- always retain lethal and forced-survival lines;
- retain the best candidate from distinct strategic roles;
- search role champions first, then progressively widen;
- hard-prune only provably dominated or genuinely equivalent actions;
- record the best discarded candidate offline to measure prune recall.

Example for a promotion choice:

```text
keep:
  best attack-ready promotion
  best wall/survivor
  best cheap pivot
  best low-Prize-liability option
  any line enabling immediate lethal
```

This is safer than keeping the top two under a single readiness score.

Important macro-action idea: collapse mandatory or tightly coupled prompt
sequences into a candidate **turn plan** for scoring and caching, while still
executing every CABT prompt underneath. Examples:

```text
Ultra Ball:
  play card + choose two discards + choose tutor target

Boss's Orders:
  play Supporter + choose gust target + choose resulting attack

Energy line:
  attach target + optional switch/retreat + chosen attack
```

The full cross-product may be huge, so prompt-specific high-recall proposal
functions are needed.

## Leaf evaluation

A useful initial decomposition is:

```text
terminal outcome
+ Prize-route progress
+ current attack readiness
+ next-attacker readiness
+ board survival and redundancy
+ resource sufficiency and recoverability
+ hand/action capacity
+ mobility
+ opponent threat denial
- Prize liability
- stranded investment
- resource exhaustion
- deck-out risk
```

Do not assume this is one fixed linear formula. Feature interactions and phase
matter:

- HP only matters relative to relevant damage thresholds.
- Energy only matters if it becomes usable before the game ends.
- hand size may be raw card advantage, attack damage, discard liability, or
  deck-out pressure depending on the matchup;
- Prize differential is less informative than the remaining feasible Prize
  route;
- a wall is valuable only if the extra turn converts into a real attacker or
  win condition.

Useful leaf boundaries to compare experimentally:

1. after resolving the candidate's complete effect;
2. at the end of our turn;
3. after one opponent turn;
4. after our next forced tactical response.

Full-game rollouts are likely noisy and expensive. A shorter search with a
better evaluator may be stronger.

## Opponent policy inside search

Pure minimax may be too pessimistic in a stochastic deck game, while a weak
greedy opponent inflates fragile plans.

Possibilities:

- exact tactical best response for lethal/KO/forced survival;
- deck-specific heuristic opponent for ordinary turn completion;
- softmax or top-k sampling to represent plausible mistakes/variation;
- a mixture over opponent archetypes and policy strengths;
- shallow adversarial search only in tactically sharp states.

The opponent's prompt observation is generated from their perspective, so
their own determinized hand becomes visible to their simulated policy while
ours is hidden appropriately.

## A practical first search experiment

Build the smallest system that can falsify the design:

1. Add a typed wrapper for `search_begin`, `search_step`, release, and cleanup.
2. Build a conservative public-knowledge ledger and a determinization sampler.
3. Implement hard lethal/terminal checks and a transparent leaf evaluator.
4. At a `MAIN` prompt, generate a small role-diverse candidate set from the
   heuristic prior.
5. For every candidate, reuse the same small batch of determinizations.
6. Force the candidate, greedily resolve its dependent prompts, complete our
   turn, simulate one bounded opponent reply, and evaluate the leaf.
7. Aggregate values and uncertainty across worlds.
8. Override the heuristic only when the estimated advantage exceeds a margin;
   otherwise keep the stable heuristic choice.
9. On timeout, invalid state, or wrapper fault, return the validated heuristic
   fallback.
10. Log a complete search trace: candidate roles, sampled-world IDs, leaves,
    evaluator components, uncertainty, elapsed time, and override reason.

Do not begin with generic deep MCTS. Existing project research suggests that
bounded, policy-guided search is more plausible under the CPU and finite
per-game time budget. Public examples have used top-k root candidates, a few
determinizations, roughly one-turn/opponent-reply horizons, and hard
per-decision budgets. Their reported gains are useful hypotheses, not proof for
this agent.

## High-value benchmark scenarios

Create small, reproducible decision suites before relying only on match win
rate:

- guaranteed lethal versus unnecessary setup;
- attack versus `END`;
- zero-damage/immunity lock requiring retreat;
- Boss's Orders for immediate KO, future Prize route, energy denial, or stall;
- Ultra Ball play/hold, tutor target, and two-card discard combinations;
- draw-before-search versus search-before-draw;
- Energy on the current attacker versus next attacker;
- promotion of attacker versus wall versus free pivot;
- benching a survival body versus preserving the final slot;
- evolving now versus preserving Rare Candy/evolution pieces;
- disruption versus setup;
- recovery whose cards cannot be used before game end;
- self-deck-out avoidance;
- hidden-world robustness where the best action changes across plausible hands.

For every benchmark, record:

- exhaustive best action when tractable;
- whether candidate generation retained it;
- heuristic rank;
- search choice;
- evaluator error at each horizon;
- sensitivity to determinization and opponent policy;
- latency and node count.

## Questions worth brainstorming

### Search representation

- Should the public search object model individual prompts, effect-resolution
  macro-actions, complete turn plans, or all three?
- What is the canonical key for transpositions? Which serials/positions are
  strategically relevant, and when are duplicate physical cards equivalent?
- How should a multi-select prompt expose candidate subsets without enumerating
  every combination?
- Which semantic boundary gives the best value-per-node: complete effect, turn,
  or opponent reply?

### Beliefs

- What is the minimal persistent public-knowledge schema?
- How should known decklists and an "unknown deck" prior be mixed?
- How are search/reveal events represented so hand/deck correlations survive?
- Should root sampling use independent worlds, particles carried across the
  match, or an exact constrained multiset model?
- What risk statistic should decide between a high-mean brittle line and a
  slightly lower-mean robust line?

### Heuristics and evaluation

- Which mechanics can become exact oracles immediately using CABT rollouts?
- What is the right representation for future obligations and deadlines?
- How should Prize routes be enumerated and compared?
- Which features should be relative thresholds rather than raw counts?
- How can evaluator confidence signal that search should widen or defer?
- Which reason codes will make replay review fastest?

### Budget allocation

- Search every `MAIN` prompt, or only high-impact/uncertain prompts?
- How should budget scale with remaining match time, branching factor, turn
  phase, policy margin, and tactical volatility?
- When should search stop early because one candidate dominates across sampled
  worlds?
- Which nodes or completed turn plans can be cached safely?

### Evaluation science

- How will candidate-pruning recall be measured?
- How will heuristic, search, belief model, and evaluator changes be ablated?
- Can paired deals/common random numbers compare near-identical policies?
- What scenario metrics catch missed lethal, bad Boss targets, bad Ultra Ball
  discards, over-attachment, deck-out, and fallback use?
- What promotion gate is strong enough to resist noisy match results?

## Existing evidence to treat carefully

The project corpus suggests:

- specialized deterministic heuristics remain strong baselines;
- contextual turn planning is generally more promising than rigid isolated
  action priorities;
- bounded search can help a weak or uncertain base policy but can also make a
  strong policy worse;
- belief/opponent gating may recover value where indiscriminate search fails;
- move ordering, lethal detection, pruning, and leaf quality matter more than
  the search algorithm's label;
- deep generic MCTS faces large branching, stochasticity, imperfect
  information, CPU limits, and a finite per-game time bank;
- full rollouts can be noisy;
- leaderboard scores and small local samples are too noisy for tuning.

These are experiment priors, not settled conclusions.

## Things that did not exist in this snapshot

To avoid talking past the actual codebase:

- no shared heuristic feature/score schema;
- no public-knowledge or belief-state schema;
- no project-owned Python search wrapper;
- no search node/tree/transposition schema;
- no shared tactical oracle;
- no calibrated leaf evaluator;
- no current tournament/evaluation/training/submission stack.

The representation, card database, Effect IR, identity links, legal policy
contract, and native CABT simulator are the foundation those systems should
consume.

Current status: the shared heuristic schema and tactical facts, observer-scoped
knowledge/redaction, typed native wrapper, belief/world sampler, semantic
horizons, paired search/override gate, trace schema, authenticated
trace-to-dataset bridge, reference prior/value models, advisor adapters,
held-out gates, and self-play manifests now exist. A promoted learned artifact
still does not. A small policy-label-matched, seat-swapped legality and
telemetry runner now exists, but it deliberately does not claim controlled
simulator randomness or counterfactual rescue/harm labels. The current next
step is to execute and freeze a reproducible empirical benchmark around that
harness and the semantic decision lab.

## Source map inside the repository

This brief was distilled primarily from:

```text
docs/architecture.md
docs/schema.md
docs/heuristic_core.md
docs/insights/discord.md
docs/insights/kaggle_discussion.md
src/pokemon_tcg_ai/{actions,state,observation,events,models}.py
src/pokemon_tcg_ai/policies/
simulator/ptcg_engine/{Search.h,Api.h,Export.cpp,ToJson.h}
notebook_splits/tientrum-search-augmented-heuristic-agent-alakazam/
```
