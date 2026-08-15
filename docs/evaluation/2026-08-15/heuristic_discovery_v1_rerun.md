# Heuristic discovery v1 — re-run, and what it measured

Five runs of the frozen 1,004-game `heuristic-discovery-v1` schedule, on
`pokemon-cpu-1` (32 vCPU) at 28 workers. The re-run was started because the
baseline `docs/evaluation/heuristic_discovery_v1_findings.md` cites
(`outputs/heuristic/discovery-v1/report.json`) had not been reproduced here.
It ended up measuring something more useful than a baseline.

## Result

| run | code | engine | machine | W/N | win rate | 95% CI |
| --- | --- | --- | --- | ---: | ---: | --- |
| kira | `e48b45a` | kira's build | kira | 297/1004 | 0.2958 | [0.2684, 0.3248] |
| old-code | `e48b45a` | ours | this box | 317/1004 | 0.3157 | [0.2877, 0.3451] |
| vultr-1 | `915a8a4` | ours | this box | 346/1004 | 0.3446 | [0.3159, 0.3746] |
| vultr-2 | `915a8a4` | ours | this box | 363/1004 | 0.3616 | [0.3324, 0.3917] |
| shipped | `915a8a4` | **Kaggle's shipped ELF** | this box | 361/1002 | 0.3603 | [0.3311, 0.3905] |

All five report execution fingerprint `2b5dd653e4cc…` and plan fingerprint
`0f8e6ef26d95…`: the same schedule, decks, card database and step limit.

**Same code, different machines** (kira vs old-code): z = **−0.97**. Not
significant. The environment is not a factor.

**Same machine, code changed** (`e48b45a` → `915a8a4`, three new-code runs
pooled): 0.3157 → 0.3555, delta **+0.0397**, z = **+2.29**.

**Run-to-run noise**, identical code and machine (vultr-1 vs vultr-2): spread
0.0169, z = −0.79.

So the ~4-point gap between kira's checked-in baseline and this box is the
effect of commit `915a8a4` ("Add v1 lexicographic policy and promotion
tooling"), which added roughly two thousand lines to the heuristic core the
`strategic` candidate runs on — a new `damage.py`, new primitive/allocation/
discard planners, and rewritten attack, energy, information and turn planners.
kira's baseline is simply the older agent.

Note the effect is only about 2.3× the observed run-to-run spread. It is real
at this sample size but not comfortably so, and per-suite differences between
the two same-code runs are not individually significant.

## What went wrong on the way to that conclusion

The first comparison available was kira (`e48b45a`) against vultr-1
(`915a8a4`), which differ by both machine and code. The suite pattern —
`cross_style_ring_generic` moving 32 wins out of 160, about 5σ, while
`cross_archetype_discovery` sat at exactly 54/288 in two independent runs —
was correctly read as systematic rather than noise, and then **misattributed to
the environment**, with the locally compiled `libcg.so` as prime suspect.

Running the campaign against Kaggle's own shipped `libcg.linux-x86_64.so`
refuted that: it agrees with our build (z = +0.73 and −0.06) and still differs
from kira (z = −3.07). That negative result is what redirected attention to the
commit history. As a side effect it is also a clean parity check — **our
locally compiled engine behaves like the shipped competition engine.**

## The provenance defect this exposes

All five runs carry the same execution fingerprint. `HeuristicDiscoveryExecution`
covers the plan, resolved decks, card database path and episode step limit — it
does **not** cover the agent's source revision or the engine binary.

Two campaigns spanning two different engines and two materially different
agents are therefore indistinguishable by provenance. That is precisely how a
"before versus after" comparison silently compares two different things, and it
is why the gap above took four campaigns to attribute.

Recommendation: extend the execution fingerprint, or the report's provenance
block, with the repository revision (plus dirty-tree diff hash) and the
`sha256` of the installed `libcg.so`. `/data/ops/fingerprint.sh` already records
both and can be lifted.

## Reproduction

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PYTHONPATH=src .venv/bin/python scripts/arena/run_heuristic_discovery.py \
  --out outputs/heuristic/discovery-v1 --prepare-only
PYTHONPATH=src .venv/bin/python scripts/arena/run_heuristic_discovery.py \
  --out outputs/heuristic/discovery-v1 --resume --workers 28
```

The thread pinning is not optional: unpinned, each episode spawns its own BLAS
pool and consumes about 3.3 CPUs, driving load average to 59 on 32 cores.
Pinned, an episode is one core and a game costs ~26 s of CPU, so the campaign
is ~7 CPU-hours (about 50 minutes at 28 workers).

To re-run older code with everything else held constant, use a worktree so the
shared, gitignored `data/` and engine are reused:

```bash
git worktree add /tmp/wt <commit> && cd /tmp/wt && ln -s /path/to/repo/data data
```

Match outcomes are **not** reproducible run to run: every report here records
`simulator_rng_controlled: false`. Seat swaps and policy seeds are matched
labels, not common random numbers. `simulator/patches/cabt_seeded_battle_start.patch`
adds a seeded entry point that would make them pairable; these runs predate its
use.

## Files

| file | what it is |
| --- | --- |
| `heuristic_discovery_v1_e48b45a.md` / `.json` | old code, this box — the "before" side |
| `heuristic_discovery_v1_915a8a4.md` / `.json` | current code, this box (vultr-2) |

Raw per-match JSONL, the 1.4 MB job manifest and ~5 GB of decision traces are
not committed; they are reproducible from the commands above and live under the
gitignored `outputs/` tree.

## Incidental findings

- **Report generation was blocked** by orphaned trace envelopes left when a
  worker is rebuilt mid-game and re-executes under the same `attempt_index`.
  All 1,004 games had completed legally. Fixed in `load_discovery_traces`,
  which now discards envelopes that do not match the retained telemetry while
  verifying that every declared fingerprint is still matched.
- The shipped-engine run recorded 2 game failures where our build recorded 0
  (1002 vs 1004 legal). Not investigated.
