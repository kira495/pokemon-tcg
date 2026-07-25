# Extracted from abiolatti__custom-engine-with-vectorized-env-2m-sample-sec.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
# [IPython command] !pip install /kaggle/input/datasets/abiolatti/ptcg-engine/wheels/kaggle_ptcg_engine-0.1.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl

# %% [notebook cell 3]
def expand_deck(pairs):
    deck = []
    for card_id, count in pairs:
        deck.extend([card_id] * count)
    assert len(deck) == 60
    return deck

MEGA_LUCARIO = expand_deck([
    (673, 2), (674, 2), (675, 2), (676, 3), (677, 3), (678, 4),
    (1102, 4), (1123, 2), (1141, 4), (1142, 4), (1152, 4),
    (1159, 1), (1182, 2), (1192, 4), (1227, 4), (1252, 2),
    (6, 13),
])

# %% [notebook cell 4]
import os

os.environ["PTCG_BACKEND"] = "native"
os.environ["PTCG_NATIVE_SEED"] = "1"

from ptcg.cg.game import battle_start, battle_select, battle_finish

obs, start = battle_start(MEGA_LUCARIO, MEGA_LUCARIO)
assert obs is not None, start

try:
    for step in range(5):
        cur = obs["current"]
        sel = obs["select"]
        print({
            "step": step,
            "turn": cur["turn"],
            "player": cur["yourIndex"],
            "context": sel["context"],
            "actions": len(sel.get("option") or []),
            "result": cur.get("result", -1),
        })
        if cur.get("result", -1) >= 0 or not sel.get("option"):
            break
        obs = battle_select([0])
finally:
    battle_finish()

# %% [notebook cell 6]
import numpy as np
import ptcg_engine as E

seed = 1
state = E.new_game(MEGA_LUCARIO, MEGA_LUCARIO, seed)
print("engine:", E.version())
print("obs dim:", E.rl_obs_dim())

for step in range(5):
    observation_features = np.asarray(E.rl_encode_obs(state))
    action_features = np.asarray(E.rl_action_features(state))
    n_options, mask = E.rl_legal_mask(state)
    print({
        "step": step,
        "turn": state.turn,
        "player": state.yourIndex,
        "result": state.result,
        "observation": observation_features.shape,
        "action": action_features.shape,
        "legal_actions": int(n_options),
    })
    if state.result >= 0 or n_options <= 0:
        break
    action = int(np.flatnonzero(np.asarray(mask))[0])
    seed = E.rl_step(state, action, seed)

# %% [notebook cell 8]
batch_size = 8
vec = E.VectorEnv(MEGA_LUCARIO, MEGA_LUCARIO, batch_size, 1)
features, mask, player, result = vec.observe()

features = np.asarray(features)
mask = np.asarray(mask)
player = np.asarray(player)
result = np.asarray(result)

print("features:", features.shape)
print("mask:", mask.shape)
print("players:", np.bincount(player, minlength=2))
print("unfinished:", int((result < 0).sum()))

for step in range(3):
    actions = np.zeros(batch_size, dtype=np.int32)
    for i, row in enumerate(mask):
        valid = np.flatnonzero(row)
        actions[i] = int(valid[0]) if len(valid) else 0
    features, reward, done, mask, player, result = vec.step(actions)
    mask = np.asarray(mask)
    print({
        "step": step,
        "done": int(np.asarray(done).sum()),
        "mean_reward": float(np.asarray(reward).mean()),
        "unfinished": int((np.asarray(result) < 0).sum()),
    })

# %% [notebook cell 9]
