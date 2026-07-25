# Extracted from godhand__en-submission-sanity-checker-0.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
import glob, os, sys, random, tarfile

# find the cg lib that ships with the comp data
cgp = glob.glob('/kaggle/input/**/cg/api.py', recursive=True)
if not cgp:
    raise FileNotFoundError("cant find the cg lib under /kaggle/input. add the comp data / sample submission as input")
sys.path.append(os.path.dirname(os.path.dirname(cgp[0])))

from cg.api import to_observation_class
from cg.game import battle_start, battle_select, battle_finish

print("cg loaded. doctor is in, take a seat")

# %% [notebook cell 5]
def deck_check(deck):
    if len(deck) != 60:
        return False, f"deck has {len(deck)} cards, needs exactly 60. thats not a deck thats a vibe"
    obs, start = battle_start(deck, deck)
    if start.errorPlayer < 0:
        battle_finish()
        return True, "deck is legal, the ref has no notes"
    msg = {
        1: "theres a card id in here that doesnt exist. typo somewhere in ur list",
        2: "more than 4 copies of the same card (basic energy is exempt). the 4-of rule got u",
        3: "no Basic Pokemon in the deck. u literally cannot start the game lol",
        4: "more than one ACE SPEC. u get exactly one, pick a favorite",
    }.get(start.errorType, f"deck error type {start.errorType}, check the rules")
    return False, msg

# %% [notebook cell 6]
good = [673,673,674,674,675,675,676,676,676,677,677,677,678,678,678,678,1102,1102,1102,1102,1123,1123,1141,1141,1141,1141,1142,1142,1142,1142,1152,1152,1152,1152,1159,1182,1182,1192,1192,1192,1192,1227,1227,1227,1227,1252,1252,6,6,6,6,6,6,6,6,6,6,6,6,6]

print(deck_check(good))             # legal
print(deck_check(good[:59]))        # only 59, busted
print(deck_check(good[:59] + [999999]))  # 60 but one fake id

# %% [notebook cell 8]
def bundle_check(path="submission.tar.gz"):
    if not os.path.exists(path):
        return False, f"{path} doesnt exist yet, build it first champ"
    with tarfile.open(path) as t:
        names = t.getnames()
    problems = []
    if "main.py" not in names:
        nested = [n for n in names if n.endswith("/main.py")]
        if nested:
            problems.append(f"main.py is buried at '{nested[0]}', it HAS to be top level or kaggle cant find it")
        else:
            problems.append("no main.py anywhere, thats the entire agent btw")
    if "deck.csv" not in names and not any(n.endswith("/deck.csv") for n in names):
        problems.append("no deck.csv in the box")
    if not any(n == "cg" or n.startswith("cg/") for n in names):
        problems.append("no cg/ folder, the engine wont import and u instantly die")
    if problems:
        return False, " | ".join(problems)
    return True, "box is packed right. main.py up top, deck.csv and cg/ riding along"

# %% [notebook cell 9]
# lets build a deliberately WRONG bundle and watch the doctor catch it
os.makedirs("oops", exist_ok=True)
open("oops/main.py", "w").write("def agent(o): return []\n")
with tarfile.open("bad_submission.tar.gz", "w:gz") as t:
    t.add("oops/main.py")   # buried in a folder, classic mistake
print(bundle_check("bad_submission.tar.gz"))

# %% [notebook cell 11]
def load_agent_like_kaggle(main_path="main.py"):
    src = open(main_path).read()
    ns = {}
    # kaggle loads u with exec() and there is NO __file__. if ur code touches it at import, it dies right here
    exec(compile(src, "<agent>", "exec"), ns)
    return ns["agent"]

def random_move(obs_dict):
    obs = to_observation_class(obs_dict)
    return random.sample(range(len(obs.select.option)), obs.select.maxCount)

def survive_check(deck, games=5):
    try:
        agent = load_agent_like_kaggle()
    except Exception as e:
        return False, f"ur agent crashed ON LOAD: {type(e).__name__}: {e}. if thats __file__, scroll down to check 4"
    crashes = 0
    bad_output = 0
    for g in range(games):
        obs, start = battle_start(deck, deck)
        if start.errorPlayer >= 0:
            return False, "cant smoke test, deck is illegal. go fix check 1 first"
        me = g % 2
        while obs["current"]["result"] < 0:
            if obs["current"]["yourIndex"] == me:
                o = to_observation_class(obs)
                n = len(o.select.option)
                try:
                    mv = agent(obs)
                    ok = (isinstance(mv, list) and len(set(mv)) == len(mv)
                          and all(isinstance(x, int) and 0 <= x < n for x in mv)
                          and o.select.minCount <= len(mv) <= o.select.maxCount)
                    if not ok:
                        bad_output += 1
                        mv = random_move(obs)
                except Exception:
                    crashes += 1
                    mv = random_move(obs)
            else:
                mv = random_move(obs)
            obs = battle_select(mv)
        battle_finish()
    if crashes or bad_output:
        return False, f"played {games} games but ur agent threw {crashes} times and returned {bad_output} illegal moves. on kaggle every throw is a turn u auto lose"
    return True, f"played {games} games start to finish, 0 crashes, 0 illegal moves. it can at least stand up"

# %% [notebook cell 12]
# point this at YOUR main.py. here we just show the call.
# survive_check(good)
print("drop ur own main.py in the working dir, then run: survive_check(good)")

# %% [notebook cell 14]
# this is basically what kaggle does to load ur agent. notice: no __file__ in the namespace
bad_src = "import os\nDECK_DIR = os.path.dirname(__file__)\nprint('loaded', DECK_DIR)\n"
try:
    exec(compile(bad_src, "<agent>", "exec"), {})
except NameError as e:
    print("boom:", e)

# %% [notebook cell 16]
good_src = '''
import os
try:
    HERE = os.path.dirname(__file__)
except NameError:
    HERE = ""   # kaggle exec() has no __file__, just fall back
deck_path = "deck.csv"
if not os.path.exists(deck_path):
    deck_path = "/kaggle_simulations/agent/deck.csv"
print("loaded clean, no drama")
'''
exec(compile(good_src, "<agent>", "exec"), {})

# %% [notebook cell 18]
def agent(obs_dict):
    try:
        return real_agent(obs_dict)   # ur actual brain
    except Exception:
        # never ERROR the whole game over one bad turn. just do something legal.
        obs = to_observation_class(obs_dict)
        if obs.select is None:
            return MY_DECK
        return random.sample(range(len(obs.select.option)), obs.select.maxCount)
