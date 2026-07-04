# V1 Policy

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

## Inputs

The policy reads ordered v1 feature subsets from:

- `configs/features/v1_state.txt`
- `configs/features/v1_action.txt`

The broad registry and vector ordering live in `features_registry.py`; computed
values live in `features.py`.

Important state features include prizes, deck and hand counts, active HP,
active energy, total energy in play, once-per-turn usage flags, legal-action
flags, active best attack damage, active energy shortfall, and simple hand
effect counts.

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
turn order. CABT remains the legality source; these names only help the policy
score known option types.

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
    prevents_loss,
    takes_prize,
    kos_opp_active,
    attacks_with_lethal,
    reduces_threat,
    attaches_energy_productively,
    plays_targeted_search,
    develops_board,
    plays_simple_draw,
    plays_hand_refresh_when_hand_is_bad,
    avoids_wasting_once_per_turn_resource,
    attacks_productively,
    ends_turn_penalty,
)
```

Current meaning:

- `wins_now`: attack takes final prize.
- `prevents_loss`: opponent active appears lethal and action reduces threat.
- `takes_prize` / `kos_opp_active`: our attack KOs opponent active.
- `attaches_energy_productively`: manual attach targets a Pokemon that still
  needs energy; active attack unlocks score higher than generic development.
- `plays_targeted_search`: card has search/search Pokemon/search Energy tags.
- `develops_board`: benches/plays Pokemon, attaches energy, or attaches Tool.
- `plays_simple_draw`: draw effect that is not hand refresh or discard-cost.
- `plays_hand_refresh_when_hand_is_bad`: hand refresh only scores when hand
  count is at most 3.
- `avoids_wasting_once_per_turn_resource`: avoids using energy/supporter/retreat
  or Tool slot when the action has no useful payoff.
- `attacks_productively`: nonlethal attack scaled by active best damage.
- `ends_turn_penalty`: end turn receives `-1`.

Attacking is intentionally near the end unless it wins, takes a prize, or
prevents loss, because attacking usually ends the turn.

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
    picks_energy_to_attack_now,
    picks_basic_if_bench_open,
    picks_draw_or_search_card,
    picks_switch_or_gust,
    picks_high_general_value_card,
)
```

Current meaning:

- Pick Energy if our active has an energy shortfall.
- Pick Basic Pokemon if bench has room.
- Prefer draw/search cards, then switch/gust effects.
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

## Known Limits

V1 is a baseline, not a good player yet.

- It does not execute or simulate effects.
- It does not know deck-specific card value.
- It does not model typed energy requirements beyond total attack cost.
- It does not know true discard dead cards.
- It does not plan multi-action sequences except through local action features.
- It does not model hidden-information belief features.
