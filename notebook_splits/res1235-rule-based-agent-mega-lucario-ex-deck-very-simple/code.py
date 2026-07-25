# Extracted from res1235__rule-based-agent-mega-lucario-ex-deck-very-simple.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
# [IPython cell magic] %%writefile agent.py
import os
from collections import defaultdict

from cg.api import (
    AreaType,
    CardType,
    SelectContext,
    OptionType,
    Pokemon,
    all_card_data,
    to_observation_class,
)

"""
Minimal rule-based agent for 1st submit.

このコードの目的:
- 公開 Notebook の Mega Lucario ex deck.csv を使う
- まずは提出できる main.py の形を理解する
- 強い agent ではなく、読みやすい rule-based agent にする

基本方針:
1. Riolu / Mega Lucario ex を育てる
2. Energy を attacker に付ける
3. 進化できるなら進化する
4. Ability / Trainer / Pokémon play で盤面を作る
5. 最後に攻撃する
"""


# ============================================================
# 1. deck.csv を読む
# ============================================================

def load_deck():
    """
    deck.csv から 60枚の card ID を読む。

    Kaggle Notebook では deck.csv、
    submit 後の環境では /kaggle_simulations/agent/deck.csv を見る。
    """
    path = "deck.csv"
    if not os.path.exists(path):
        path = "/kaggle_simulations/agent/deck.csv"

    with open(path, "r") as f:
        deck = [int(x.strip()) for x in f.read().splitlines() if x.strip()]

    if len(deck) != 60:
        raise ValueError(f"deck.csv must have 60 cards, got {len(deck)}")

    return deck


MY_DECK = load_deck()


# ============================================================
# 2. カード ID
#    公開 Notebook の Mega Lucario ex deck と同じ ID
# ============================================================

Riolu = 677
Mega_Lucario_ex = 678
Makuhita = 673
Hariyama = 674
Lunatone = 675
Solrock = 676

Dusk_Ball = 1102
Fighting_Gong = 1142
Poke_Pad = 1152
Carmine = 1192
Lillie_Determination = 1227
Switch = 1123
Boss_Orders = 1182
Hero_Cape = 1159
Basic_Fighting_Energy = 6


# カードメタデータ
CARD_TABLE = {c.cardId: c for c in all_card_data()}


# ============================================================
# 3. 小さな helper
# ============================================================

def get_card(obs, area, index, player_index):
    """
    option が指している card / Pokémon を取り出す。

    公開 Notebook と同じ考え方。
    option.area, option.index, option.playerIndex から
    実際のカードを読むための helper。
    """
    player = obs.current.players[player_index]

    if area == AreaType.HAND:
        return player.hand[index]
    if area == AreaType.ACTIVE:
        return player.active[index]
    if area == AreaType.BENCH:
        return player.bench[index]
    if area == AreaType.DISCARD:
        return player.discard[index]
    if area == AreaType.PRIZE:
        return player.prize[index]
    if area == AreaType.DECK:
        return obs.select.deck[index]
    if area == AreaType.STADIUM:
        return obs.current.stadium[index]
    if area == AreaType.LOOKING:
        return obs.current.looking[index]

    return None


def count_field_and_hand(my_state):
    """
    自分の場と手札に、どの card ID が何枚あるか数える。

    例:
    - Riolu が場にいるか
    - Mega Lucario ex が手札にあるか
    - Energy が手札にあるか
    """
    field_counts = defaultdict(int)
    hand_counts = defaultdict(int)

    for p in my_state.active + my_state.bench:
        if p is not None:
            field_counts[p.id] += 1

    for c in my_state.hand:
        if c is not None:
            hand_counts[c.id] += 1

    return field_counts, hand_counts


# ============================================================
# 4. 戦略スコア
# ============================================================

def score_setup_card(card, field_counts, hand_counts):
    """
    戦略1:
    Riolu -> Mega Lucario ex の進化ラインを優先する。

    この関数は、
    「この card を手札に加える / 場に出す価値があるか」
    をざっくり評価する。
    """
    if card is None:
        return 0

    card_id = card.id

    # まず Riolu を1体は場に出したい
    if card_id == Riolu:
        existing = field_counts[Riolu] + field_counts[Mega_Lucario_ex]
        if existing == 0:
            return 500
        if existing == 1:
            return 200
        return -100

    # Riolu がいるなら Mega Lucario ex はかなり欲しい
    if card_id == Mega_Lucario_ex:
        if field_counts[Riolu] > 0:
            return 600
        return 50

    # secondary attacker / setup pieces
    if card_id == Makuhita:
        return 200
    if card_id == Hariyama and field_counts[Makuhita] > 0:
        return 300
    if card_id == Solrock and field_counts[Solrock] == 0:
        return 250
    if card_id == Lunatone and field_counts[Lunatone] == 0:
        return 200

    return 0


def score_energy_target(pokemon):
    """
    戦略2:
    Energy は attacker に付けたい。

    Riolu / Mega Lucario ex:
        main attacker なので優先

    Makuhita / Hariyama:
        secondary attacker なので次点

    Solrock:
        1 energy で使える可能性があるので少し評価
    """
    if pokemon is None:
        return 0

    energy_count = len(pokemon.energies)

    if pokemon.id in {Riolu, Mega_Lucario_ex}:
        return 800 + max(0, 2 - energy_count) * 200

    if pokemon.id in {Makuhita, Hariyama}:
        return 500 + max(0, 3 - energy_count) * 100

    if pokemon.id == Solrock:
        return 300 if energy_count == 0 else 0

    return 0


def score_target(pokemon):
    """
    戦略3:
    相手 Pokémon を選ぶ場面では、
    prize value と energy の多さをざっくり見る。
    """
    if pokemon is None:
        return 0

    data = CARD_TABLE.get(pokemon.id)

    prize = 1
    if data is not None:
        if data.megaEx:
            prize = 3
        elif data.ex:
            prize = 2

    return prize * 1000 + len(pokemon.energies) * 100 + pokemon.hp


# ============================================================
# 5. option type ごとの評価
# ============================================================

def score_card(option, obs, field_counts, hand_counts):
    """
    OptionType.CARD の評価。

    CARD option は context によって意味が変わる。
    例:
    - setup で active Pokémon を選ぶ
    - search card で手札に加えるカードを選ぶ
    - switch で active に出す Pokémon を選ぶ
    """
    state = obs.current
    context = obs.select.context
    my_index = state.yourIndex

    card = get_card(obs, option.area, option.index, option.playerIndex)
    if card is None:
        return 0

    # 初期 active Pokémon 選択
    if context == SelectContext.SETUP_ACTIVE_POKEMON:
        if card.id == Riolu:
            return 500
        if card.id == Solrock:
            return 300
        if card.id == Makuhita:
            return 200
        return 0

    # switch / active に出す Pokémon 選択
    if context == SelectContext.SWITCH or context == SelectContext.TO_ACTIVE:
        if option.playerIndex == my_index and isinstance(card, Pokemon):
            return score_energy_target(card)

        if option.playerIndex != my_index and isinstance(card, Pokemon):
            return score_target(card)

    # search / draw で手札に加えるカード選択
    if context == SelectContext.TO_HAND:
        return score_setup_card(card, field_counts, hand_counts)

    # attach 系の効果で対象を選ぶ場面
    if context == SelectContext.ATTACH_FROM:
        if option.playerIndex == my_index and isinstance(card, Pokemon):
            return score_energy_target(card)

        if card.id == Basic_Fighting_Energy:
            return 300

    # fallback:
    # よく分からない CARD 選択でも、落ちないように最低限評価する
    if option.playerIndex != my_index and isinstance(card, Pokemon):
        return score_target(card)

    return score_setup_card(card, field_counts, hand_counts)


def score_play(option, obs, field_counts, hand_counts):
    """
    OptionType.PLAY の評価。

    戦略4:
    盤面を作るために Pokémon / Trainer を使う。

    ただし、Switch のように雑に使うと損するカードは低めにする。
    """
    my_index = obs.current.yourIndex
    card = get_card(obs, AreaType.HAND, option.index, my_index)
    if card is None:
        return 0

    data = CARD_TABLE.get(card.id)

    # Pokémon を場に出す
    if data is not None and data.cardType == CardType.POKEMON:
        return 2000 + score_setup_card(card, field_counts, hand_counts)

    # search / draw 系 Trainer は高め
    if card.id in {Dusk_Ball, Fighting_Gong, Poke_Pad, Carmine, Lillie_Determination}:
        return 1500

    # Boss / Switch は強いが、雑に使うと弱いので低め
    if card.id in {Boss_Orders, Switch}:
        return 300

    return 800


def score_attach(option, obs):
    """
    OptionType.ATTACH の評価。

    戦略5:
    Energy / Tool をどの Pokémon に付けるか決める。
    """
    my_index = obs.current.yourIndex

    card = get_card(obs, AreaType.HAND, option.index, my_index)
    target = get_card(obs, option.inPlayArea, option.inPlayIndex, my_index)

    if card is None or target is None:
        return 0

    # Hero Cape は main attacker に付けたい
    if card.id == Hero_Cape:
        if target.id == Mega_Lucario_ex:
            return 1800
        if target.id == Riolu:
            return 1200
        return 600

    # Fighting Energy
    if card.id == Basic_Fighting_Energy:
        return 1000 + score_energy_target(target)

    return 500


def score_evolve(option, obs):
    """
    OptionType.EVOLVE の評価。

    戦略6:
    進化できるなら基本的には進化する。
    """
    my_index = obs.current.yourIndex

    base = get_card(obs, option.inPlayArea, option.inPlayIndex, my_index)
    evolve_card = get_card(obs, AreaType.HAND, option.index, my_index)

    score = 2500

    if evolve_card is not None:
        if evolve_card.id == Mega_Lucario_ex:
            score += 800
        elif evolve_card.id == Hariyama:
            score += 300

    if base is not None:
        score += len(base.energies) * 100

    return score


def score_attack(option):
    """
    OptionType.ATTACK の評価。

    戦略7:
    攻撃は大事だが、多くの場合ターンが終わる。
    そのため、setup 行動より少し低めにしておく。

    これにより:
    - 先に Energy を付ける
    - 先に進化する
    - 先に Trainer を使う
    - 最後に攻撃する
    という流れになりやすい。
    """
    score = 1000

    # 公開 Notebook では Mega Brave の attackId が使われている
    if option.attackId == 983:
        score += 200

    return score


def score_option(option, obs, field_counts, hand_counts):
    """
    すべての option をここで score に変換する。

    ここが rule-based agent の中心。
    """
    if option.type == OptionType.NUMBER:
        return option.number

    if option.type == OptionType.YES:
        return 1

    if option.type == OptionType.CARD:
        return score_card(option, obs, field_counts, hand_counts)

    if option.type == OptionType.PLAY:
        return score_play(option, obs, field_counts, hand_counts)

    if option.type == OptionType.ATTACH:
        return score_attach(option, obs)

    if option.type == OptionType.EVOLVE:
        return score_evolve(option, obs)

    if option.type == OptionType.ABILITY:
        # Ability は盤面や手札を改善することが多いので高め
        return 2200

    if option.type == OptionType.RETREAT:
        # 雑に逃げると弱いので低め
        return 100

    if option.type == OptionType.ATTACK:
        return score_attack(option)

    if option.type == OptionType.END:
        return -1000

    # 想定外の option でも落ちないようにする
    return 0


# ============================================================
# 6. agent 本体
# ============================================================

def agent(obs_dict: dict) -> list[int]:
    """
    Kaggle environment から呼ばれる関数。

    deck selection phase:
        obs.select is None
        → 60枚の deck list を返す

    normal phase:
        obs.select.option に score を付ける
        → score が高い option の index を返す
    """
    obs = to_observation_class(obs_dict)

    # 初期デッキ選択
    if obs.select is None:
        return MY_DECK

    state = obs.current
    select = obs.select
    my_state = state.players[state.yourIndex]

    field_counts, hand_counts = count_field_and_hand(my_state)

    scores = []
    for option in select.option:
        score = score_option(option, obs, field_counts, hand_counts)
        scores.append(score)

    # score が高い順に option index を選ぶ
    ranked_indices = [
        i for i, _ in sorted(
            enumerate(scores),
            key=lambda x: x[1],
            reverse=True,
        )
    ]

    return ranked_indices[:select.maxCount]

# %% [notebook cell 4]
# [IPython cell magic] %%writefile main.py
"""
Kaggle submission entrypoint.

実際の戦略ロジックは agent.py に置く。
Kaggle / cabt 側は main.py から agent 関数を読むので、
ここでは agent.py の agent を再 export するだけ。
"""

from agent import agent

__all__ = ["agent"]

# %% [notebook cell 5]
import glob
import os
import tarfile

with tarfile.open("submission.tar.gz", "w:gz") as tar:
    tar.add("agent.py", arcname="agent.py")
    tar.add("main.py", arcname="main.py")
    tar.add(glob.glob('/kaggle/input/**/cg-lib/cg', recursive=True)[0], arcname="cg")
    tar.add(glob.glob('/kaggle/input/datasets/**/deck.csv', recursive=True)[0], arcname="deck.csv")

os.remove('agent.py')
os.remove('main.py')
