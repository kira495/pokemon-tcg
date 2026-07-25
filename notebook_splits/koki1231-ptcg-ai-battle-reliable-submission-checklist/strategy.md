# PTCG AI Battle: Reliable Submission Checklist

> Extracted from `koki1231__ptcg-ai-battle-reliable-submission-checklist.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# PTCG AI Battle: Reliable Submission Checklist

A short, practical checklist for getting a Pokémon TCG AI Battle agent to **run at all**
on the Kaggle harness — before you worry about *how well* it plays.

Most of my early wasted submission slots were not strategy problems. They were **deployment**
problems: the agent errored out on the very first move because of how the harness loads and
runs `main.py`. Every item below comes from real debugging of failed submissions on this
competition. None of it reveals agent logic — it's all about the loader, paths, imports,
timing, and how to test faithfully **before** you spend a slot.

> TL;DR: the harness `exec`s your `main.py` (no `__file__`), restores `sys.path` after loading,
> and gives you a generous *total* time budget rather than a tight per-move one. Test your
> bundle the same way the harness loads it, and you'll stop losing slots to `NameError` /
> `ModuleNotFoundError`.

<!-- notebook cell 2 -->

## 1. Problem symptoms

You submit, the agent shows up as **ERROR**, and it never made a move. The usual culprits:

| Symptom | Most likely cause |
|---|---|
| `NameError: name '__file__' is not defined` | You used `__file__` in `main.py`. The harness `exec`s the source, so `__file__` doesn't exist in that namespace. |
| `ModuleNotFoundError` at **call time** (works locally, fails live) | You imported your own package lazily *inside* `agent()`. The harness restores `sys.path` after loading, so the agent directory is no longer importable when `agent()` runs. |
| `FileNotFoundError` for your deck / weights | You opened a path relative to the wrong working directory instead of the agent directory. |
| Timeout / TLE | Usually a real cost problem, but sometimes it's re-initializing an expensive object on every call instead of once at load. |
| Passes locally, errors live | You imported `main` as a module in your test instead of `exec`-ing the source the way the harness does — which hides both of the top two bugs. |

The rest of this notebook is the checklist that prevents each of these, plus a faithful local
harness so you catch them before submitting.

<!-- notebook cell 3 -->

## 2. The checklist

1. **No `__file__` in `main.py`.** Resolve the agent directory from a known mount point with a
   `cwd` fallback (pattern in section 3). Note: modules you *import* still get a normal
   `__file__` — only the exec'd `main.py` doesn't.
2. **Import everything you need at module load time**, at the top of `main.py` — not lazily
   inside `agent()`. During load, the agent directory is on `sys.path`; after load it may not be.
   Importing at load caches your modules in `sys.modules`, so later internal imports hit the
   cache regardless of `sys.path`.
3. **Build expensive objects once, at load time.** Construct your agent / load any weights / warm
   caches at module scope so `agent()` is just a fast dispatch. This also avoids per-call
   re-initialization that can blow the time budget.
4. **Robust path loading.** Read decks / data / weights relative to the resolved agent directory,
   never relative to an assumed `cwd`.
5. **Wrap `agent()` in a try/except with a minimal legal fallback.** An unhandled exception, or an
   illegal / malformed action, loses the game. A safe fallback that always returns a legal action
   means an unexpected state costs you *one bad move*, not the whole game.
6. **Test the way the harness loads you:** `exec` the source with no `__file__`, then strip the
   agent dir from `sys.path`, then drive a full game (section 4).
7. **Validate:** zero illegal moves, zero exceptions, and reasonable per-call latency over a full
   game — on both seats.
8. **After submitting, confirm your expensive code actually ran** using the episode overage trace
   (section 5). Silent fallbacks can make a broken agent *look* fine.

<!-- notebook cell 4 -->

## 3. Minimal robust path-loading pattern

Put this near the top of `main.py`. It resolves the agent directory without ever touching
`__file__`, adds it to `sys.path` so your package imports resolve, and gives you a helper for
reading bundled files. The Kaggle mount point for the agent is `/kaggle_simulations/agent`;
fall back to the current working directory when running locally.

<!-- notebook cell 6 -->

**Why each piece matters**

- `AGENT_DIR` with a `cwd` fallback works both on the harness and locally, and never references
  `__file__`.
- Imports and object construction happen at **module load** (when `AGENT_DIR` is on `sys.path`),
  so they're cached before `sys.path` is restored.
- `agent()` is a thin, guarded dispatch. The `try/except` guarantees a legal return even from a
  board state you didn't anticipate. Keep the fallback genuinely minimal and always legal.

<!-- notebook cell 7 -->

## 4. Minimal faithful exec test

The single most useful thing in this notebook. **Importing `main` as a module hides the two most
common bugs** — it defines `__file__` and never restores `sys.path`. Instead, reproduce the
harness: `exec` the source into a fresh namespace with **no** `__file__`, then **remove** the
agent dir from `sys.path`, then call `agent(obs)` through a full game.

Below is a generic skeleton. Plug in your own local game driver (the competition ships an engine
you can call locally); the point is the *loading protocol*, not the driver.

<!-- notebook cell 9 -->

What this catches that a plain `import main` does **not**:

- **`__file__` usage** — the exec namespace has no `__file__`, so any reference raises immediately.
- **Lazy imports inside `agent()`** — the agent dir is removed from `sys.path` after load, so a
  first-call `import my_package` fails here just like it would live.
- **First-move / deck-selection handling** — driving a real game exercises the `select is None`
  branch and the min/max count contract, not just a hand-picked observation.

Run it on **both seats** (the seat swap above) and over a few full games so you see worst-case
per-call latency, not just the opening.

<!-- notebook cell 10 -->

## 5. Inspecting episode overage traces

This competition gives a **generous total time budget per game**, surfaced to your agent as
`obs["remainingOverageTime"]`, rather than a tight per-move limit. That has a subtle consequence:
if your agent silently falls back to a cheap heuristic whenever your expensive code throws, a
**broken expensive path looks identical to a working cheap one** in the standings — until you
realize you're not actually searching.

`stderr` often can't tell you which happened (a silent `except` prints nothing). But the
**overage trace can**: read `remainingOverageTime` across the episode's steps. Expensive moves
consume measurable chunks; a heuristic-only agent consumes essentially nothing per move.

The sketch below pulls an episode replay for one of your submissions and prints, per seat, how
much overage time was consumed and on which steps. Replace the placeholders with your own team
name and submission id.

<!-- notebook cell 12 -->

**How to read it.** If your expensive code is genuinely running, you'll see the overage budget
tick down in visible chunks on the moves where you spend compute, and the initial value tells
you the total budget you were granted. If the trace shows ~zero consumption per move, your
expensive path is not executing on the harness — probably a silent fallback swallowing an
exception. Either way you now *know*, instead of guessing from an unchanged score.

> Tip: make the check a habit on the first episode of every new submission. It's a cheap canary
> that your load-time construction, imports, and any compute-heavy code all survived the trip to
> the harness.

<!-- notebook cell 13 -->

## 6. Final pre-submit checklist

- [ ] `main.py` never references `__file__`.
- [ ] Agent directory resolved via `/kaggle_simulations/agent` with a `cwd` fallback.
- [ ] All imports are at module load time (top of `main.py`), none lazily inside `agent()`.
- [ ] Expensive objects (agent, weights, caches, decks) are built once at load time.
- [ ] Bundled files are read relative to the resolved agent directory.
- [ ] `agent()` is wrapped in try/except with an always-legal minimal fallback.
- [ ] Tested via **exec-with-no-`__file__` + `sys.path` strip**, not `import main`.
- [ ] Full games driven on **both seats**: zero exceptions, zero illegal moves.
- [ ] Worst-case per-call latency looks sane over a whole game.
- [ ] After submitting, the episode **overage trace** confirms your expensive code actually ran.

---

*These are deployment lessons from real debugging on this competition — the kind of failures that
cost a submission slot before the agent makes a single move. Nothing here touches strategy, deck
choice, or search internals; it's purely about getting your bundle to load and run faithfully.
Hope it saves you a few slots. Corrections and additions welcome in the comments.*
