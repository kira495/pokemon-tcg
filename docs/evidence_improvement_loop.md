# The evidence → improvement loop

There are two intelligence loops, and they do different jobs:

```text
292k external replays
  → learn what the field and strong agents do
  → produce strategic hypotheses, priors and value targets

our CABT scenarios / search
  → test alternatives counterfactually
  → determine whether those hypotheses actually improve decisions
```

Replays *discover*. The simulator *validates*. Nothing ships on discovery alone.

That division is not bureaucratic caution. A recorded ladder game shows one
action being taken and one outcome following it. It never shows what the other
action would have done, and the agents in the corpus are not a random sample —
they differ by deck, skill, seat and meta period. So replay evidence is
excellent at finding things to investigate and structurally incapable of
settling them. `docs/architecture.md` already says this:

> Replay results are observational evidence; they do not establish
> counterfactual action quality and do not become live hidden-state inputs.

This package turns that sentence from a statement into a contract.

## The four modules

| Module | Question it answers |
| --- | --- |
| `evidence/tiers.py` | How strongly is this claim supported? |
| `evidence/authority.py` | What is this *kind* of evidence allowed to be used for? |
| `evidence/strategy_record.py` | What exactly is being claimed, and where does it fail? |
| `evidence/lifecycle.py` | Where is this case in the pipeline, and who decided? |
| `evidence/charter.py` | What had to be true — decided before we looked? |

The package is deliberately import-light: it pulls in no heuristics, search, or
native-engine code, so triage tooling and CI checks can use it without loading a
simulator. The single duplicated helper (`canonical_json`) is guarded by
`tests/evidence/test_fingerprint.py`, which imports both implementations and
asserts they agree.

## The evidence ladder

1. **Descriptive** — strong agents often choose this. A frequency.
2. **Matched association** — among comparable states, this choice is followed by
   better trajectories.
3. **Held-out predictive** — the relationship survives on time periods, policy
   instances and decks withheld from its discovery.
4. **Simulator-validated** — a controlled experiment shows the action beats the
   alternatives from the same position.

Only rung 4 is close to causal, and only rung 4 may justify changing how the
agent plays. Rungs 1–3 are genuinely valuable — they are how we decide what to
spend simulator time on — but they are hypotheses.

Crucially, **a kind of evidence has a ceiling it cannot exceed no matter how
much of it you collect**. Replay evidence tops out at held-out predictive.
Ten more days of mining makes an interval tighter; it does not make it causal.
`StrategyRecord` enforces this: constructing a record that claims a rung its
evidence cannot reach raises.

## The authority map

Each evidence kind carries an explicit list of permitted uses, and every
forbidden pairing carries the *reason* it is forbidden. The reasons are the
durable part — they are the argument, so a future reader can disagree with one
on purpose rather than by accident.

The rules that matter most:

- Only **semantic cases** may define correctness. They are the only evidence
  where somebody looked at the position and decided what the right play was.
- Only **controlled evidence** (arena outcomes, counterfactual experiments) may
  justify promotion. `justifies_promotion()` refuses a stack of correlational
  and diagnostic evidence however tall it gets — accumulating observations does
  not eventually become an experiment.
- **Heuristic shadow** localizes a defect to one of our layers but never proves
  the recorded ladder action was right. Our heuristic differing from a ladder
  agent means the two differ; it does not say which is wrong.
- **Replay value** labels are observational: the replay shows only what followed
  the action taken, so they are a state value, never an action value.

## The case lifecycle

```text
observed → shadow_reproduced → triaged → adjudicated → patch_candidate
  → development → regression → confirmation → promoted | rejected | deferred
```

The separation this enforces is between two things that look similar in a
spreadsheet and are not remotely the same:

- **Automated triage** is a machine's guess at which layer diverged first — the
  `earliest_likely_layer` field the replay case bank emits. It is a routing
  hint, and it is wrong sometimes by construction.
- **Adjudication** is a reviewer stating what correct play was, with a rationale
  and an identity.

A case cannot enter `ADJUDICATED` without an `Adjudication`, and an
`Adjudication` cannot be built without naming who made it. The expensive failure
mode in a pipeline like this is a plausible automated tag being quoted
downstream as a confirmed finding, so the type system refuses to let one become
the other. Likewise only a case adjudicated as a defect can become a patch
candidate, and promotion re-checks the authority map against all evidence the
case accumulated.

## The promotion charter

A charter is an ordered list of stages with thresholds that are **fingerprinted
before any result exists**. `evaluate_charter()` requires the precommitted
fingerprint and refuses to run against a charter that has changed.

The failure mode this prevents is not dishonesty. It is the ordinary human
tendency to discover, after seeing a 0.48 win rate, that 0.50 was always a bit
arbitrary.

Stages run cheapest-and-most-targeted to most-expensive-and-most-independent:

1. `targeted_shadow_slice` — did the change move the decisions it targeted,
   offline and for free? A change that alters nothing cannot fix anything, and
   one that alters everything is too broad.
2. `confirmed_semantic_cases` — pass/fail against adjudicated correctness.
3. `affected_deck_arena` — controlled games on the decks it touches.
4. `stable_regression_core` — did anything else break?
5. `versioned_meta_annex` — record the meta assumptions relied on, so a later
   shift has something concrete to invalidate.
6. `untouched_confirmation` — evidence never used during development.

The charter owns **sequencing and precommitment only**. The statistics stay in
`arena/promotion.py::iut_promotion_gate` and
`learning/gates.py::run_generalization_gate`; `arena_stage_outcome()` adapts the
former's report into a stage outcome rather than reimplementing it.

## What this does not do

It does not read the replay lake, build atlases, run the shadow, or construct
the case bank — those are the replay pipeline's job, and this consumes their
output. It defines the contract at the boundary so that the two halves can be
built independently and still meet.
