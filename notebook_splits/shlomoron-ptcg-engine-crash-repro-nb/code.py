# Extracted from shlomoron__ptcg-engine-crash-repro-nb.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 4]
import os, sys, glob, shutil, subprocess, textwrap, json, hashlib

hits = glob.glob("/kaggle/input/**/cg/game.py", recursive=True)
assert hits, "Official engine not found -- add the 'pokemon-tcg-ai-battle' competition as a data source."
CG_SRC = os.path.dirname(hits[0])                 # .../sample_submission/cg
PKG_PARENT = os.path.dirname(CG_SRC)              # .../sample_submission (contains the `cg` package)
WORK = "/kaggle/working"
if os.path.isdir(os.path.join(WORK, "cg")):
    shutil.rmtree(os.path.join(WORK, "cg"))
shutil.copytree(CG_SRC, os.path.join(WORK, "cg"))

print("Official engine:", CG_SRC)
for so in sorted(glob.glob(os.path.join(WORK, "cg", "*.so"))):
    print(f"  {os.path.basename(so):18} {os.path.getsize(so):>9} bytes   md5 {hashlib.md5(open(so,'rb').read()).hexdigest()}")

# %% [notebook cell 6]
CRASH_DECK = [659,659,659,659, 660,660, 663,663,663, 62,62,62, 1227,1227,1227, 1207,1207,1207,
              1187,1187,1187,1187, 1152,1152, 1205, 1135,1135,1135,1135, 1203,1203, 1267,1267, 1107,
              2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2, 1174, 1083, 1177, 1118, 1157, 1168, 1097, 1156, 1161]
NO_AMARYS    = [2 if c == 1207 else c for c in CRASH_DECK]
NO_NINETALES = [2 if c == 660  else c for c in CRASH_DECK]

for nm, d in [("CRASH_DECK", CRASH_DECK), ("NO_AMARYS", NO_AMARYS), ("NO_NINETALES", NO_NINETALES)]:
    assert len(d) == 60, nm
    print(f"{nm:14} : {len(d)} cards  (legal)")

# card names, from the official public card data
sys.path.insert(0, PKG_PARENT)
from cg.api import all_card_data
NAMES = {c.cardId: c.name for c in all_card_data()}
print("\nKey cards:")
for i in (659, 660, 663, 1207, 2):
    print(f"  {i:5} = {NAMES.get(i, '?')}")

# %% [notebook cell 8]
WORKER = os.path.join(WORK, "play_worker.py")
with open(WORKER, "w") as f:
    f.write(textwrap.dedent(r'''
        import os, sys, json, random
        sys.path.insert(0, "/kaggle/working")          # the copied official `cg` package
        os.chdir("/kaggle/working")
        from cg.game import battle_start, battle_select, battle_finish
        deck = json.loads(sys.argv[1]); N = int(sys.argv[2]); random.seed(0)   # seed = our POLICY only
        done = 0
        for g in range(N):
            try:
                obs, start = battle_start(deck, deck)   # self-play: same deck both seats
                if not start.battlePtr:                  # mulligan / illegal start -> skip
                    continue
                while True:
                    cur = obs.get("current")
                    if cur is not None and cur.get("result", -1) != -1:   # battle finished
                        break
                    sel = obs.get("select")
                    if sel is None:
                        break
                    nopt = len(sel["option"])
                    k = min(sel["maxCount"], nopt)       # exactly the sample agent's choice
                    obs = battle_select(random.sample(range(nopt), k))   # <-- SIGSEGV happens in here
                battle_finish()
            except Exception:
                try: battle_finish()
                except Exception: pass
            done += 1
            if done % 20 == 0:
                print("games_completed", done, flush=True)
        print("ALL_DONE", done, flush=True)
    '''))

def run_deck(label, deck, n_games):
    print(f"=== {label}: up to {n_games} self-play games via the OFFICIAL public API ===", flush=True)
    p = subprocess.run([sys.executable, WORKER, json.dumps(deck), str(n_games)], capture_output=True, text=True)
    completed = 0
    for ln in (p.stdout or "").split():
        if ln.isdigit():
            completed = int(ln)
    if p.returncode == -11:
        print(f"  >>> ENGINE CRASHED -- child terminated by SIGSEGV (signal 11) after {completed} completed games.")
    elif p.returncode == 0:
        print(f"  >>> OK -- completed {completed} games cleanly, no crash (exit 0).")
    else:
        print(f"  >>> child exited rc={p.returncode} after {completed} games.  stderr: {(p.stderr or '')[-200:]}")
    return p.returncode

print("worker written; ready to run.")

# %% [notebook cell 10]
rc_crash = run_deck("CRASH_DECK (Ninetales + Amarys)", CRASH_DECK, 500)

# %% [notebook cell 12]
rc_a = run_deck("CONTROL NO_AMARYS  (Amarys -> Basic {R} Energy)", NO_AMARYS, 200)

# %% [notebook cell 13]
rc_b = run_deck("CONTROL NO_NINETALES  (Ninetales -> Basic {R} Energy)", NO_NINETALES, 200)

# %% [notebook cell 15]
print("CRASH_DECK   :", "SIGSEGV (crash reproduced)" if rc_crash == -11 else f"rc={rc_crash}")
print("NO_AMARYS    :", "clean" if rc_a == 0 else f"rc={rc_a}")
print("NO_NINETALES :", "clean" if rc_b == 0 else f"rc={rc_b}")
if rc_crash == -11 and rc_a == 0 and rc_b == 0:
    print("\n==> The official engine SIGSEGVs on CRASH_DECK during normal play, and removing EITHER")
    print("    Ninetales OR Amarys stops it -- i.e. the Ninetales 'Supernatural Shapeshifter' x Amarys")
    print("    (delayed-effect Supporter) interaction is the trigger.")
