# Extracted from koki1231__ptcg-ai-battle-reliable-submission-checklist.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 5]
import os
import sys

# Resolve the agent directory WITHOUT __file__ (it does not exist in exec'd main.py).
# Kaggle mounts the agent bundle at /kaggle_simulations/agent; locally, fall back to cwd.
AGENT_DIR = "/kaggle_simulations/agent"
if not os.path.isdir(AGENT_DIR):
    AGENT_DIR = os.getcwd()

# Make bundled packages importable AT LOAD TIME (see checklist item 2).
if AGENT_DIR not in sys.path:
    sys.path.insert(0, AGENT_DIR)

def bundled(*parts):
    """Absolute path to a file shipped inside the agent bundle."""
    return os.path.join(AGENT_DIR, *parts)

# --- Import your whole stack HERE, at module load, while AGENT_DIR is on sys.path. ---
# import my_package.something  # noqa: F401  (cached in sys.modules for call time)

# --- Build expensive objects ONCE, at load time, not inside agent(). ---
# DECK = load_my_deck(bundled("deck.csv"))
# BOT = build_my_agent(DECK)  # warm caches / load weights here

def _minimal_legal_action(obs):
    """Always-legal fallback so an unexpected state costs one move, not the game."""
    select = obs.get("select")
    if select is None:
        # Deck-selection step: return your 60-card deck.
        return DECK  # noqa: F821  (defined at load time above)
    # Return the minimum required number of the first legal option(s).
    min_count = obs.get("minCount", 1)
    return list(range(min_count))

def agent(obs):
    try:
        return BOT(obs)          # noqa: F821  (your real logic, built at load time)
    except Exception:
        return _minimal_legal_action(obs)

# %% [notebook cell 8]
import os
import sys
import time

def load_agent_like_harness(bundle_dir):
    """Load bundle_dir/main.py EXACTLY like the Kaggle harness:

    - exec the source (no __file__ in the namespace),
    - cwd = bundle dir during load,
    - agent dir on sys.path ONLY during load; removed afterwards.
    Returns the agent callable. Raises if load itself fails.
    """
    bundle_dir = os.path.abspath(bundle_dir)
    src = open(os.path.join(bundle_dir, "main.py")).read()
    ns = {}
    cwd = os.getcwd()
    try:
        os.chdir(bundle_dir)
        sys.path.insert(0, bundle_dir)
        # NO __file__ key in ns -> matches the harness exec environment.
        exec(compile(src, "main.py", "exec"), ns)
    finally:
        os.chdir(cwd)
        while bundle_dir in sys.path:
            sys.path.remove(bundle_dir)   # restore path -> catches lazy-import bugs
    assert "agent" in ns, "main.py did not define agent(obs)"
    return ns["agent"]

def check_agent(bundle_dir, opponent, play_game, games=4):
    """Drive full games through the loaded agent and assert it never errors.

    `play_game(agent0, agent1) -> result` and `opponent` are YOUR local harness
    pieces (the competition engine). This function only enforces the invariants
    that matter for deployment: no exceptions, legal every move, sane latency.
    """
    agent = load_agent_like_harness(bundle_dir)
    stats = {"calls": 0, "max_ms": 0.0}

    def timed(obs):
        t0 = time.time()
        out = agent(obs)                 # if this raises, the test fails loudly
        stats["calls"] += 1
        stats["max_ms"] = max(stats["max_ms"], 1000 * (time.time() - t0))
        return out

    wins = 0
    for g in range(games):
        # Swap seats so you exercise going first AND second.
        if g % 2 == 0:
            r = play_game(timed, opponent)
            won = (r.winner == 0)
        else:
            r = play_game(opponent, timed)
            won = (r.winner == 1)
        assert getattr(r, "error_player", None) is None, f"agent errored: {r}"
        wins += int(won)

    print(f"OK: {games} games, 0 errors, {wins} wins, "
          f"{stats['calls']} calls, max_call={stats['max_ms']:.0f}ms")
    return stats

# Example (wire in your own engine driver + opponent):
# check_agent("my_submission", opponent=my_baseline, play_game=my_play_game, games=6)

# %% [notebook cell 11]
# Pseudocode / sketch — needs the Kaggle API and your own submission id.
# from kaggle.api.kaggle_api_extended import KaggleApi

TEAM_NAME = "<your team name>"     # as it appears in episode info.TeamNames
SUBMISSION_ID = 0                    # your submission id (an int)

def overage_trace(replay_json, team_name):
    """Print, per seat, total overage consumed and the steps that consumed >50ms."""
    import json
    j = replay_json if isinstance(replay_json, dict) else json.load(open(replay_json))
    teams = j.get("info", {}).get("TeamNames", [])
    seats = [teams.index(team_name)] if team_name in teams else [0, 1]
    for seat in seats:
        trace = []
        for t, step in enumerate(j["steps"]):
            obs = step[seat].get("observation") or {}
            rot = obs.get("remainingOverageTime")
            if rot is not None:
                trace.append((t, round(float(rot), 2)))
        if not trace:
            print(f"seat {seat}: no remainingOverageTime in obs")
            continue
        consumed = trace[0][1] - trace[-1][1]
        big = [(t, round(a - b, 2))
               for (t, a), (_, b) in zip(trace, trace[1:]) if a - b > 0.05]
        print(f"seat {seat}: overage {trace[0][1]} -> {trace[-1][1]}  "
              f"consumed={consumed:.2f}s over {len(trace)} steps")
        print(f"  steps consuming >50ms (t, seconds): {big[:15]}")

# How to fetch a replay and run it (uncomment when you have credentials + a submission):
# api = KaggleApi(); api.authenticate()
# eps = api.competition_list_episodes(submission_id=SUBMISSION_ID)
# ep_id = eps[0].id
# api.competition_episode_replay(ep_id, path=".", quiet=True)
# overage_trace(f"episode-{ep_id}-replay.json", TEAM_NAME)
