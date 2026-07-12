# V1 Policy

> **2026-07 update.** The lexicographic policy documented here is now the
> FROZEN v1 baseline (ADR-0003): `policy.py` is never edited, and a parity
> suite pins the new runtime to it bit-for-bit (including its legacy
> CABT-index tie behavior, which measurement showed decides ~44% of its
> decisions). New policies implement the two-level interface in
> `src/pokemon_tcg_ai/policies/` (ADR-0002) and deploy behind hybrid context
> dispatch with v1 fallback (ADR-0012). See
> [learned-policy-architecture.md](learned-policy-architecture.md).

This document explains the current baseline policy without requiring a code
read. The v1 policy is intentionally simple: CABT decides which actions are
legal, we convert each legal option into a feature vector, then a lexicographic
predictor ranks the options.

## Decision Flow

```mermaid
flowchart TD
    Obs["CABT observation"] --> State["parse_snapshot"]
    Obs --> Actions["parse_action_options"]
    State --> StateFeatures["build_state_feature_values"]
    Actions --> StateFeatures
    Actions --> ActionFeatures["build_action_feature_values"]
    State --> ActionFeatures
    StateFeatures --> StateVector["VectorSpec.state_vector"]
    ActionFeatures --> ActionVector["VectorSpec.action_vector"]
    StateVector --> Policy["LexicographicPriorityPredictor"]
    ActionVector --> Policy
    Policy --> Scores["ActionScore(score, reasons)"]
    Scores --> Sort["sort by score descending, then lower action index"]
    Sort --> Choice["return selected legal option index"]
```

The public shape is:

```python
score_actions(snapshot, legal_actions, cards, vector_spec, predictor)
choose_action(snapshot, legal_actions, cards, vector_spec, predictor=None)
```

`scripts/run_battles.py` wires this into the built-in `v1` agent. When
`--debug-policy` is enabled, each decision is written as JSONL:

```text
outputs/evals/<run>/battle_0001/p0_policy.jsonl
```

Each row includes the CABT select context, chosen action indexes, ranked action
scores, human-readable reasons, and raw CABT action payloads.

The research layer can normalize those legacy debug rows into versioned
`DecisionTrace` records for loss analysis and future training-data export. See
[`docs/research.md`](research.md) for the trace schema, metrics, and decision
miner workflow.

## Inputs

The policy reads ordered v1 feature subsets from:

- `configs/features/v1_state.txt`
- `configs/features/v1_action.txt`

The broad registry and vector ordering live in `features_registry.py`; computed
values live in `features.py`.

Important state features include prizes, deck and hand counts, bench size and
open slots, ready and one-attach bench attacker counts, active HP, active
energy, total energy in play, once-per-turn usage flags, legal-action flags,
active best attack damage, active energy shortfall, and simple hand effect
counts.

Important action features include CABT action kind, raw select context, card
type, effect tags, whether the action consumes a turn resource, whether it can
KO/take a prize, and target Pokemon facts:

- target exists
- target active or bench
- target HP and HP ratio
- target energy count
- target best attack damage
- target energy shortfall for best attack
- target has a Pokemon Tool

## Context Dispatch

The predictor first chooses a scoring key by action context:

```python
if choose_prize:
    choose_prize_priority
elif discard_context:
    discard_priority
elif energy_discard_context:
    energy_discard_priority
elif promote_context:
    promote_priority
elif setup_active_context:
    setup_active_priority
elif setup_bench_context:
    bench_priority
elif search_or_pick_context:
    pick_to_hand_priority
else:
    main_priority
```

Known forced contexts currently include setup active, setup bench, choose new
active, switch/promote context `4`, choose prize, energy discard, and choose
turn order. The action parser also names confirmed card-effect prompts such as
discard costs, deck-to-bench picks, discard recovery, attach-effect source and
target choices, attack/effect targets, Rare Candy evolution, optional
ability/effect yes-no prompts, and setup number choices. CABT remains the
legality source; these names only help the policy score known option types and
make traces readable.

## Lexicographic Scoring

Scores are tuples. Python compares tuples left to right, so earlier fields are
more important than later fields. Higher is better. The final sort is:

```python
sorted(rows, key=lambda row: (row.score, -row.action.index), reverse=True)
```

That means score wins first; for exact score ties, lower CABT option index wins.

### Main Action Priority

Used for normal turn actions.

```python
main_priority = (
    forced_action_priority,
    wins_now,
    takes_prize,
    kos_opp_active,
    attacks_with_lethal,
    prevents_loss,
    guards_against_board_wipe,
    creates_attack_backup,
    convert_pressure_attack,
    not_end_turn,
    active_attach_enables_attack,
    plays_hand_refresh_when_hand_is_bad,
    plays_targeted_search_when_needed,
    develops_board_when_needed,
    plays_simple_draw_when_needed,
    bench_attach_creates_ready_backup,
    bench_attach_creates_near_backup,
    safe_retreat,
    avoids_wasting_once_per_turn_resource,
    attacks_productively,
)
```

Current meaning:

- `wins_now`: attack takes final prize.
- `takes_prize` / `kos_opp_active`: our action KOs opponent active and takes a
  prize.
- `attacks_with_lethal`: attack is already lethal into opponent active.
- `prevents_loss`: opponent active appears lethal and our action KOs it.
- `guards_against_board_wipe`: if our active is threatened and we have no
  bench, prefer benching a Basic Pokemon before other setup.
- `creates_attack_backup`: if our active is threatened and we have no ready or
  near-ready bench attacker, prefer the bench energy attach that creates one.
- `convert_pressure_attack`: once attacking is legal and nonzero, prefer
  attacking over extra setup when board wipe and backup needs are covered.
- `not_end_turn`: still keeps doing legal work before ending the turn, but only
  after the high-priority prize, loss-prevention, backup, and pressure checks.
- `active_attach_enables_attack`: active manual attach scores when it unlocks an
  attack now or creates an immediate KO.
- `plays_hand_refresh_when_hand_is_bad`: hand refresh only scores when hand
  count is at most 3.
- `plays_targeted_search_when_needed`: search/search Pokemon/search Energy only
  scores when setup is needed, such as no attack, board wipe risk, bad hand, or
  missing backup.
- `develops_board_when_needed`: board development is gated by the same setup
  need instead of always outranking attack conversion.
- `plays_simple_draw_when_needed`: non-refresh draw scores when hand is bad or
  no attack is ready.
- `bench_attach_creates_ready_backup`: bench energy attach scores when it turns
  a bench attacker on and no ready backup already exists.
- `bench_attach_creates_near_backup`: bench energy attach scores when it creates
  a near-ready backup while a backup is urgently needed.
- `safe_retreat`: retreat only scores as a defensive action when opponent active
  is lethal, we have a bench, and we cannot already attack.
- `avoids_wasting_once_per_turn_resource`: avoids using energy/supporter/retreat
  or Tool slot when the action has no useful payoff.
- `attacks_productively`: nonlethal attack with positive damage after stronger
  attack reasons have already been considered.

The important behavior change is pressure conversion: the policy no longer
keeps developing forever once a legal attack is available and the board already
has enough protection from immediate wipeout.

### Choose Prize Priority

Prize choices are hidden. v1 does not try to infer prize contents.

```python
choose_prize_priority = (
    forced_action_priority,
)
```

All prize options tie unless CABT order breaks the tie.

### Discard Priority

Used for generic discard prompts.

```python
discard_priority = (
    forced_discard_required,
    is_low_value_trainer,
    is_extra_basic_when_bench_full,
    preserves_energy,
    preserves_supporter,
    preserves_tool,
    preserves_pokemon,
    preserves_evolution,
)
```

Current meaning:

- Items and Stadiums are treated as lower-value discard candidates than
  Energy, Supporters, Tools, or Pokemon.
- Basic Pokemon become more discardable only when the bench is full.
- Energy is not considered safe to discard just because it is duplicated.
- This does not yet understand true deck-specific dead cards.

### Energy Discard Priority

Used when CABT asks which Energy to discard.

```python
energy_discard_priority = (
    forced_energy_discard_required,
    discards_excess_energy,
    discards_wrong_type_energy,
    preserves_attack_required_energy,
    preserves_special_energy,
    preserves_energy_on_key_attacker,
)
```

Current implementation is still conservative and limited:

- `preserves_attack_required_energy` scores when our active no longer needs
  more energy for its best attack.
- Special Energy and active-targeted energy are preserved when possible.
- `discards_excess_energy` and `discards_wrong_type_energy` are placeholders
  until typed energy requirements are modeled.

### Promote Priority

Used when choosing a new active Pokemon, including switch/promote context `4`.

```python
promote_priority = (
    forced_action_priority,
    can_attack_now,
    can_survive_next_attack,
    has_energy_ready,
    has_good_hp_ratio,
    has_useful_attack_damage,
    is_low_value_pivot,
)
```

Current meaning:

- `can_attack_now`: target has attack damage and no best-attack energy
  shortfall.
- `can_survive_next_attack`: target HP is greater than opponent active best
  attack damage.
- `has_energy_ready`: target energy count, capped at 3.
- `has_good_hp_ratio`: target HP ratio.
- `has_useful_attack_damage`: target best attack damage, capped around 100.
- `is_low_value_pivot`: target has no energy and low attack damage.

This is target-feature based; it no longer tries to infer these from the card
being selected from hand.

### Setup Active Priority

Used during opening setup active choice.

```python
setup_active_priority = (
    forced_action_priority,
    is_basic_pokemon,
    has_setup_effect,
    avoids_starting_evolution,
)
```

Current meaning:

- Prefer legal Basic Pokemon.
- Prefer Pokemon with draw/search tags as crude setup cards.
- Avoid evolution cards, though setup should normally only offer Basics.

### Bench Priority

Used during setup bench and bench-targeted card choices.

```python
bench_priority = (
    forced_action_priority,
    is_basic_pokemon,
    bench_has_open_slot,
    develops_basic_pokemon,
    has_setup_effect,
)
```

Current meaning:

- Prefer Basic Pokemon while there is bench space.
- Setup effect is draw/search tags only; no real evolution-line planning yet.

### Pick To Hand Priority

Used for constrained card-pick/search contexts that select a card into hand.

```python
pick_to_hand_priority = (
    forced_action_priority,
    picks_basic_if_bench_open,
    picks_energy_to_attack_now,
    picks_evolution_for_board,
    picks_draw_or_search_when_hand_is_bad,
    picks_switch_or_gust,
    picks_high_general_value_card,
)
```

Current meaning:

- Pick Basic Pokemon if the board is thin and bench has room.
- Pick Energy if our active is one energy short of attacking, or if hand has no
  energy.
- Pick evolution cards when we have a bench to evolve.
- Prefer draw/search cards only when hand count is at most 3.
- Prefer switch/gust effects after the more direct setup needs.
- General value currently means Supporter, Item, or Energy.

## Debugging Workflow

After a run with `--debug-policy`, inspect one decision:

```bash
python3 - <<'PY'
import json
path = "outputs/evals/v1_vs_mega_lucario_ex_50/battle_0001/p0_policy.jsonl"
for i, line in enumerate(open(path), 1):
    row = json.loads(line)
    top = row["ranked_actions"][0]
    print(i, row["select"], "chosen=", row["chosen"], top["kind"], top["score"], top["reasons"])
PY
```

To inspect alternatives, print every ranked action in a decision:

```bash
python3 - <<'PY'
import json
path = "outputs/evals/v1_vs_mega_lucario_ex_50/battle_0001/p0_policy.jsonl"
decision = 5
row = json.loads(open(path).read().splitlines()[decision - 1])
for action in row["ranked_actions"]:
    print(action["index"], action["kind"], action["score"], action["reasons"], action["raw"])
PY
```

Useful checks:

- If an action reason looks wrong, check whether the matching feature is
  actually computed in `features.py`.
- If an action kind is `unknown`, inspect `(select_type, context, raw_type)` and
  add a known mapping in `actions.py` only after confirming it from logs.
- If a result is `unknown` in summary output, inspect rewards/statuses. Current
  runs often show `[1, None]` and `["DONE", "ERROR"]`, meaning p0 received a
  reward but p1 errored, not a clean normal win.

Confirmed card-effect triples now named by `actions.py`:

```text
(1, 8, 3)   card_discard_cost      # e.g. Ultra Ball discard cost
(1, 5, 3)   pick_to_bench          # e.g. Precious Trolley deck-to-bench choice
(1, 9, 3)   recover_from_discard   # e.g. Energy Recycler discard selection
(1, 10, 3)  bottom_deck_cost       # e.g. ability cost: put a hand card on bottom of deck
(1, 11, 3)  reset_prizes           # e.g. Redeemable Ticket prize refresh
(1, 13, 3)  move_damage_source     # damage-counter movement prompt, likely source
(1, 15, 3)  attack_effect_target   # e.g. attack/effect Pokemon target choice
(1, 16, 3)  move_damage_target     # damage-counter movement prompt, likely destination
(1, 18, 3)  evolution_effect_source # choose Pokemon that can be evolved by an effect
(1, 19, 3)  evolution_effect_card   # choose the next evolution card from deck/effect pool
(1, 21, 3)  attach_effect_target   # choose Pokemon receiving an effect attach
(1, 22, 3)  attach_effect_source   # choose card/energy source for effect attach
(1, 24, 3)  inspect_prize          # inspect an opponent face-down Prize card
(0, 0, 11)  play_fossil_as_pokemon # e.g. Antique Plume Fossil as a Basic Pokemon
(4, 31, 6)  return_energy_to_hand  # put energy attached to this Pokemon into hand
(4, 33, 6)  move_energy_effect     # move energy from one Pokemon to another
(6, 36, 13) choose_attack_to_disable # choose attack blocked during opponent's next turn
(7, 37, 9)  effect_evolve          # e.g. Rare Candy evolution choice
(8, 38, 0)  number_choice          # setup numeric prompt, likely mulligan draw count
(9, 42, 1)  yes                    # mulligan-related 0/1-style choice
(9, 42, 2)  no                     # mulligan-related 0/1-style choice
(9, 43, 1)  yes                    # optional ability/effect yes
(9, 43, 2)  no                     # optional ability/effect no
(9, 44, 1)  yes                    # top-deck reorder vs shuffle/bottom choice
(9, 44, 2)  no                     # top-deck reorder vs shuffle/bottom choice
```

Damage counters are not a separate HP unit in our model yet. In the TCG, one
damage counter normally represents 10 damage already on a Pokemon. Effects like
Alakazam-style movement relocate existing counters between Pokemon; they are not
the same as dealing fresh attack damage, even though the board HP totals change.
For now the parser names the prompt family so traces stop being `unknown`; later
policy work can add specific features for source-vs-destination counter choices.

## Known Limits

V1 is a baseline, not a good player yet.

- It does not execute or simulate effects.
- It does not know deck-specific card value.
- It does not model typed energy requirements beyond total attack cost.
- It does not know true discard dead cards.
- It does not plan multi-action sequences except through local action features.
- It does not model hidden-information belief features.
