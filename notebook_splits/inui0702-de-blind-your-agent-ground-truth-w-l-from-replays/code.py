# Extracted from inui0702__de-blind-your-agent-ground-truth-w-l-from-replays.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
import base64, json, urllib.request
AUTH = None
try:
    from kaggle_secrets import UserSecretsClient
    _s = UserSecretsClient()
    AUTH = base64.b64encode((_s.get_secret("KAGGLE_USERNAME")+":"+_s.get_secret("KAGGLE_KEY")).encode()).decode()
except Exception:
    print("Add KAGGLE_USERNAME and KAGGLE_KEY in Add-ons -> Secrets, then Run All.")

COMPETITION = "pokemon-tcg-ai-battle"
SUBMISSION_ID = 0   # your submission id (the number in the Submissions-page URL)
MY_TEAM_ID    = 0   # your team id (appears as an agent teamId in any of your episodes)

# %% [notebook cell 5]
def list_episodes(submission_id):
    req = urllib.request.Request(
        "https://www.kaggle.com/api/i/competitions.EpisodeService/ListEpisodes",
        data=json.dumps({"submissionId": submission_id}).encode(),
        headers={"Authorization": "Basic " + AUTH, "Content-Type": "application/json", "User-Agent": "kaggle"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())["episodes"]

def download_replay(episode_id):
    url = f"https://www.kaggleusercontent.com/episodes/{episode_id}.json"
    return json.loads(urllib.request.urlopen(url, timeout=120).read())

eps = list_episodes(SUBMISSION_ID) if (AUTH and SUBMISSION_ID) else []
print(f"{len(eps)} episodes for submission {SUBMISSION_ID}")
if not eps:
    print("Set AUTH (Secrets), SUBMISSION_ID and MY_TEAM_ID above, then Run All.")

# %% [notebook cell 7]
from statistics import median
W = L = D = 0
opp_ratings = []
for e in eps:
    me  = next((a for a in e["agents"] if a.get("teamId") == MY_TEAM_ID), None)
    opp = next((a for a in e["agents"] if a.get("teamId") != MY_TEAM_ID), None)
    if not me:
        continue
    r = me.get("reward", 0)
    W += r > 0; L += r < 0; D += r == 0
    if opp and opp.get("updatedScore") is not None:
        opp_ratings.append(opp["updatedScore"])
n = W + L
print(f"real W/L: {W}-{L}-{D}  win-rate {W/n:.3f}" if n else "no decisive games yet")
if opp_ratings:
    print(f"opponents faced: n={len(opp_ratings)}  median rating {median(opp_ratings):.0f}  "
          f"[{min(opp_ratings):.0f}, {max(opp_ratings):.0f}]")

# %% [notebook cell 9]
rows = []
for e in eps:
    a = next((x for x in e["agents"] if x.get("teamId") == MY_TEAM_ID), None)
    if a and a.get("updatedScore") is not None:
        rows.append((e.get("endTime") or e.get("createTime") or "", a["updatedScore"]))
rows.sort()
scores = [s for _, s in rows]
if len(scores) >= 8:
    print("last 12:", [round(s) for s in scores[-12:]])
    print(f"peak {max(scores):.0f}  |  current {scores[-1]:.0f}  |  settled median(last 8) {median(scores[-8:]):.0f}")
    if len(scores) >= 10:
        recent, prior = median(scores[-5:]), median(scores[-10:-5])
        print("trend:", "RISING" if recent > prior + 8 else "FALLING" if recent < prior - 8 else "STABLE")

# %% [notebook cell 11]
if eps:
    # Extract (observation, chosen-option-index) pairs for one of your games, with the off-by-one fix.
    d = download_replay(eps[0]["id"])
    seat = [a.get("teamId") for a in eps[0]["agents"]].index(MY_TEAM_ID)
    steps = d["steps"]
    decisions = []
    for t in range(len(steps) - 1):
        s   = steps[t][seat] if len(steps[t]) > seat else None
        nxt = steps[t + 1][seat] if len(steps[t + 1]) > seat else None
        if not s:
            continue
        sel = (s.get("observation") or {}).get("select")
        act = nxt.get("action") if nxt else None          # <-- off-by-one
        if not sel or not act:
            continue
        opts = sel.get("option") or []
        if act and 0 <= act[0] < len(opts):
            decisions.append((sel.get("context"), len(opts), act[0]))
    print(f"{len(decisions)} decoded decisions in this game")
    print("first few (select_context, n_options, chosen_index):", decisions[:8])
