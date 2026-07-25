# Extracted from itsuki9180__japanese-language-ex.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 7]
# [IPython cell magic] %%writefile main.py
import os
import sys
from collections import defaultdict

from cg.api import AreaType, CardType, EnergyType, Observation, SelectContext, OptionType, Card, Pokemon, all_card_data, to_observation_class

"""
Mega Lucario ex Deck
Intermediate Level
This deck battles by strategically switching between Mega Lucario ex as the main attacker, and Hariyama and Solrock as secondary attackers.
"""

# カードプールが示されているdeck.csvをロード
file_path = "deck.csv"
if not os.path.exists(file_path):
    file_path = "/kaggle_simulations/agent/" + file_path
with open(file_path, "r") as file:
    csv = file.read().split("\n")
my_deck = []
for i in range(60):
    my_deck.append(int(csv[i]))

# カードデータベースを取得し、ID対カードの対応表を作成
all_card = all_card_data()
card_table = {c.cardId:c for c in all_card}

# デッキ構築に使用するカード
# 例えばリオルはidが677のカードであることを意味する
Makuhita = 673  # ×2
Hariyama = 674  # ×2
Lunatone = 675  # ×2
Solrock = 676  # ×3
Riolu = 677  # ×3
Mega_Lucario_ex = 678  # ×4
Dusk_Ball = 1102  # ×4
Switch = 1123  # ×2
Premium_Power_Pro = 1141  # ×4
Fighting_Gong = 1142  # ×4
Poke_Pad = 1152  # x4
Hero_Cape = 1159  # ×1
Boss_Orders = 1182  # ×2
Carmine = 1192  # ×4
Lillie_Determination = 1227  # ×4
Gravity_Mountain = 1252  # ×2
Basic_Fighting_Energy = 6  # ×13


# 攻撃の計画
class AttackPlan:
    attacker = -1
    target = -1
    attack_index = -1
    remain_hp = -1
    energy = False


plan = AttackPlan()
pre_turn = 0
ability_used = False

# カードを特定の場所から取得する関数
# 特に変更する必要はない
def get_card(obs: Observation, area: AreaType, index: int, player_index: int) -> Pokemon | Card | None:
    """Helper function to safely extract a Card or Pokemon object from specific zones."""
    ps = obs.current.players[player_index]
    match area:
        case AreaType.DECK:
            return obs.select.deck[index]
        case AreaType.HAND:
            return ps.hand[index]
        case AreaType.DISCARD:
            return ps.discard[index]
        case AreaType.ACTIVE:
            return ps.active[index]
        case AreaType.BENCH:
            return ps.bench[index]
        case AreaType.PRIZE:
            return ps.prize[index]
        case AreaType.STADIUM:
            return obs.current.stadium[index]
        case AreaType.LOOKING:
            return obs.current.looking[index]
        case _:
            return None

# 取れるサイドの数をカウントする関数
# 特に変更する必要はない
def prize_count(pokemon: Pokemon) -> int:
    """Calculates how many Prize cards a Pokémon yields upon being Knocked Out, factoring in modifiers."""
    data = card_table[pokemon.id]
    count = 3 if data.megaEx else 2 if data.ex else 1
    for card in pokemon.energyCards:
        if card.id == 12:  # レガシーエネルギーによる特殊効果（取れるサイドが減る）
            count -= 1
    for card in pokemon.tools:
        if card.id == 1172 and "Lillie" in data.name:  # リーリエのしんじゅによる特殊効果（取れるサイドが減る）
            count -= 1
    return max(0, count)

# 相手の場にいるポケモンをどのくらい優先的に狙うかを評価計算する関数
"""
この関数は自分の戦略に合わせて変更することができます。
サイドが多く取れる、エネルギーがたくさん付いているなどのポケモンを優先的に狙うなどは基本ですが、
現時点ではそれに加え特定のポケモンのとき、スコアを加減算するというのみの記述になっています。
どの様な状態のポケモンを集中的に狙うべきか？を考えながら再設計することになります。
"""
def pokemon_score(pokemon: Pokemon) -> int:
    """Heuristically evaluates the tactical worth of targeting a specific Pokémon on the opponent's field."""
    data = card_table[pokemon.id]
    score = prize_count(pokemon) * 1000
    score += len(pokemon.energies) * 150
    score += len(pokemon.tools) * 100
    if data.stage2:
        score += 250
    elif data.stage1:
        score += 130
    
    id = pokemon.id
    # Squawkabilly ex, Noctowl, Fan Rotom, Archaludon ex
    # イキリンコex, ヨルノゾク, スピンロトム, ブリジュラスexのとき
    if id == 144 or id == 322 or id == 323 or id == 337:
        score -= 200
    if id == 112 and len(pokemon.energies) >= 1:  # Munkidori（マシマシラのとき）
        score += 300
    score += pokemon.hp
    return score

# エージェントのメイン関数
"""
この関数は自分のデッキや戦略に合わせて変更することができます。
現時点ではメガルカリオexのメガブレイブを攻撃の基準としつつ、
ソルロックやハリテヤマでも戦えるような構成になっています。
"""
def agent(obs_dict: dict) -> list[int]:
    """Main Agent Function.

    Each element in the returned list must be >= 0 and < len(obs.select.option).
    The list length must be between obs.select.minCount and obs.select.maxCount (inclusive), with no duplicate elements.
    
    Returns:
        list[int]: A list of option index.
    """
    obs = to_observation_class(obs_dict) # 状態を観測する
    # obs.selectがNoneのときデッキを返す
    if obs.select == None:
        # In the initial selection, the obs.select is None, and it is necessary to return the deck.
        # The deck is a list of 60 card IDs.
        # The deck must comply with the Pokémon Trading Card Game rules.
        return my_deck
        
    state = obs.current
    select = obs.select
    context = select.context
    my_index = state.yourIndex
    my_state = state.players[my_index]
    op_state = state.players[1 - my_index]
    my_prize = len(my_state.prize)

    global plan
    global pre_turn
    global ability_used
    # ターンが変わったとき攻撃や特性の使用フラグをリセット
    if pre_turn != state.turn:
        pre_turn = state.turn
        plan = AttackPlan()
        ability_used = False

    # フィールド、手札、トラッシュの枚数をカウントする
    # 何が何枚あるかを取得するためdictを使う
            
    field_counts = defaultdict(int)  # Number of cards per card ID on the Bench and in the Active Spot
    hand_counts = defaultdict(int)  # Number of cards per card ID in hand
    discard_counts = defaultdict(int)  # Number of cards per card ID in discard pile

    # アタッカーのポケモンが育っているか
    attacker1 = False # ルカリオ系
    attacker2 = False # ハリテヤマ系
    for card in my_state.active + my_state.bench:
        if card == None:
            continue
        field_counts[card.id] += 1
        if card.id == Makuhita or card.id == Hariyama:
            if len(card.energies) >= 3:
                attacker2 = True
        elif card.id == Riolu or card.id == Mega_Lucario_ex:
            if len(card.energies) >= 2:
                attacker1 = True

    for card in my_state.hand:
        hand_counts[card.id] += 1

    for card in my_state.discard:
        discard_counts[card.id] += 1

    stadium_id = 0
    for card in state.stadium:
        stadium_id = card.id

    # 攻撃できるか
    can_attack = False
    if context == SelectContext.MAIN:
        can_switch = False #交代できるか
        can_op_switch = False # 相手を交代させられるか
        can_use_mega_brave = False # メガルカリオexのメガブレイブが使えるか
        for o in select.option:
            if o.type == OptionType.PLAY:
                card = get_card(obs, AreaType.HAND, o.index, my_index)
                if card.id == Switch:
                    can_switch = True
                elif card.id == Boss_Orders:
                    can_op_switch = True
            elif o.type == OptionType.EVOLVE:
                card = get_card(obs, AreaType.HAND, o.index, my_index)
                if card.id == Hariyama:
                    can_op_switch = True
            elif o.type == OptionType.RETREAT:
                can_switch = True
            elif o.type == OptionType.ATTACK:
                can_attack = True
                if o.attackId == 983:  # Mega Brave
                    can_use_mega_brave = True
        
        my_cards = [my_state.active[0]]
        for pokemon in my_state.bench:
            my_cards.append(pokemon)
        op_cards = [op_state.active[0]]
        for pokemon in op_state.bench:
            op_cards.append(pokemon)

        if state.turn >= 2:
            best_score = -1 # 行動プランの評価値の最大値（適当な負の数で初期化）
            # 場にいる
            for i, my_pokemon in enumerate(my_cards):
                # i==0： バトル場のポケモン
                # i!=0: ベンチポケモン
                if i != 0 and not can_switch:
                    # ベンチポケモンで交代できないならbreak
                    break

                # 各ポケモンの技を見る
                for a in range(2):
                    energy_required = 0 # 必要なエネルギー
                    base_damage = 0 # 基本ダメージ
                    base_score = 0 # 行動プランの評価値
                    # メガルカリオexのときの技
                    if my_pokemon.id == Mega_Lucario_ex:
                        if a == 0:
                            # はどうづき
                            energy_required = 1
                            base_damage = 130
                            base_score += 60 * min(3, discard_counts[Basic_Fighting_Energy]) # トラッシュから拾えるエネルギーに比例して評価値を上げる
                        else:
                            # メガブレイブ
                            energy_required = 2
                            base_damage = 270
                        if my_prize == 2 or my_prize == 3:
                            # 残りサイドが少なくて負けそうなとき, 評価値を下げてメガルカリオexをバトルに使う行動が選択されにくいようにする
                            # ただし残りサイドが1枚ならどのポケモンでも負けなので判定に1を含めない
                            base_score -= 500
                    elif a == 1:
                        # メガルカリオ以外は2つめの技を見ない
                        # マクノシタは技が2つあるが進化させた方がいいので見ない（？）
                        break
                    elif my_pokemon.id == Hariyama:
                        # ハリテヤマのワイルドプレス
                        energy_required = 3
                        base_damage = 210
                    elif my_pokemon.id == Makuhita:
                        # マクノシタ
                        for o in select.option:
                            if o.type == OptionType.EVOLVE:
                                index = o.inPlayIndex
                                if o.inPlayArea == AreaType.BENCH:
                                    index += 1
                                if index == i:
                                    break
                        else:
                            break
                        # 進化してハリテヤマでワイルドプレスする
                        base_score -= 100 # 進化できるとは限らないので少し評価を下げる
                        energy_required = 3
                        base_damage = 210
                    elif my_pokemon.id == Solrock:
                        # ソルロック
                        if field_counts[Lunatone] >= 1:
                            #ベンチにルナトーンがいるなら攻撃できる
                            energy_required = 1
                            base_damage = 70

                    if base_damage <= 0:
                        # ダメージが与えられないとき、技を見直す
                        continue
                    
                    more_energy = False # エネルギー貼りが必要か
                    energy_count = len(my_pokemon.energies) #ポケモンに貼られたエネルギー
                    if a == 1 and i == 0 and energy_count >= 2 and not can_use_mega_brave:
                        # 技2つめ、バトル場のポケモン、エネルギーが2つ以上付いている、メガブレイブが使えない
                        # このとき何もしない
                        break
                    if energy_count < energy_required:
                        # エネルギーが足りない
                        if hand_counts[Basic_Fighting_Energy] >= 1 and not state.energyAttached:
                            # 手札にエネルギーがあり、まだエネルギー貼りをしていないとき
                            energy_count += 1
                            if energy_count < energy_required:
                                # まだエネルギーが足りないとき
                                continue
                            else:
                                # エネルギーが足りるとき
                                more_energy = True
                        else:
                            # すでにエネルギー貼りをしているかエネルギーが手札にない
                            continue

                    # 相手のカードについて見ていく
                    for j, op_pokemon in enumerate(op_cards):
                        # j==0： バトル場のポケモン
                        # j!=0: ベンチポケモン
                        if j != 0 and not can_op_switch:
                            # ベンチポケモンかつ交代してバトル場に出せないなら見ない
                            break
                        damage = base_damage # 先ほど計算した基礎ダメージ
                        data = card_table[op_pokemon.id]
                        if data.weakness == EnergyType.FIGHTING:
                            damage *= 2 # 弱点を突ける場合
                        elif data.resistance == EnergyType.FIGHTING:
                            damage -= 30 # 耐性を持っている場合
                        prize = 0
                        score = pokemon_score(op_pokemon) # そのポケモンを狙う価値
                        if op_pokemon.hp <= damage:
                            prize = prize_count(op_pokemon) # 相手を気絶させられるとき
                        else:
                            score *= damage / op_pokemon.hp # 気絶させられないとき、HPに対しどのくらいの割合ダメージを稼げるか
                        score += base_score # 行動のスコアを加算
                            
                        if len(op_state.prize) <= prize:
                            # （残りサイド数<=取れるサイド数）のとき勝ちが確定するので最優先にする
                            score = 50000
                        
                        if i == 0:
                            # 自分のポケモンを交代させずに済む場合少し評価を上げる
                            score += 220
                        if j == 0:
                            # 相手のポケモンを交代させずに済む場合少し評価を上げる
                            score += 300
                        score += energy_count # エネルギーが貼られているカードを少しだけ評価する
                        if best_score < score:
                            # 評価値がより良い行動が見つかった場合その行動に更新
                            best_score = score
                            plan.attacker = i # 自分のアタッカーポケモン
                            plan.target = j # 狙う相手ポケモン
                            plan.attack_index = a # 使う技
                            plan.remain_hp = op_pokemon.hp - damage # 相手の残りHP
                            plan.energy = more_energy # エネルギー貼りの必要性
    
    # Attach energy score
    # エネルギー貼りについてどのポケモンに行うべきかを評価する関数
    def energy_score(pokemon: Pokemon, active: bool) -> int:
        energy_count = len(pokemon.energies) # いくつエネルギーが付いているか
        score = 8000 # ポケモンのエネルギー貼りについて評価値、高いほどつける価値がある
        if active:
            # バトル場にいる場合少し評価を上げる
            score += 10
        if pokemon.id == Makuhita or pokemon.id == Hariyama:
            # ハリテヤマ系
            if pokemon.id == Hariyama:
                # ハリテヤマを優先
                score += 1
            if energy_count < 3:
                # エネルギーが3枚貼られていないとき優先的に貼る（ワイルドプレスのため）
                score += 100
            if attacker2:
                # 他にハリテヤマ系が育っていれば優先度を下げる
                score -= 50
        elif pokemon.id == Lunatone:
            # ルナトーンをアタッカーとして使うことは少ないため評価を下げる
            score -= 100
        elif pokemon.id == Solrock:
            # ソルロックはアタッカーとして使えなくはないが1エネで十分
            if energy_count < 1:
                score += 20 # エネルギーが0個のとき
            else:
                score -= 100 # エネルギーが1個以上のとき
        elif pokemon.id == Riolu or pokemon.id == Mega_Lucario_ex:
            # ルカリオ系
            if pokemon.id == Mega_Lucario_ex:
                # メガルカリオexを優先
                score += 1
            if energy_count < 2:
                # エネルギーが2枚未満のとき優先的にエネルギーを貼る（メガブレイブのため）
                score += 100
            if attacker1:
                # 他にルカリオ系が育っていれば優先度を下げる
                score -= 50
        return score

    # Iterate over every possible option and assign a heuristic score.
    # 行動可能な選択を全て列挙し、その評価値を計算し決定
    scores = []  # Score for each action
    for o in select.option:
        score = 0  # スコアを0で初期化
        if o.type == OptionType.NUMBER:
            score = o.number  # カードをX枚引くなどのときXを代入
        elif o.type == OptionType.YES:
            score = 1  # YES/NOの選択ができるときYESを優先
        elif o.type == OptionType.CARD:
            # カードを選択するとき
            card = get_card(obs, o.area, o.index, o.playerIndex)
            if card != None:
                #カードが何かしら選択できるとき
                energy_count = 0
                if isinstance(card, Pokemon):
                    energy_count = len(card.energies)
                if context == SelectContext.SWITCH or context == SelectContext.TO_ACTIVE:
                    # にげるや交代などの理由でバトル場に出すポケモンを決める
                    # Selection of the Pokémon to send to the Active Spot
                    if o.playerIndex == my_index:
                        # 自分のポケモンを選ぶとき
                        score += energy_count * 2 # エネルギーがついていれば優先
                        if o.index == plan.attacker - 1:
                            score += 100
                        if card.id == Mega_Lucario_ex:
                            if my_prize == 2 or my_prize == 3:
                                score += 8
                            else:
                                score += 20
                        elif card.id == Hariyama and energy_count >= 2:
                            score += 15
                        elif card.id == Makuhita and energy_count >= 2:
                            score += 10
                        elif card.id == Solrock:
                            score += 5
                        elif card.id == Riolu:
                            score += 4
                    else:
                        # 相手のポケモンを選ぶとき
                        if o.index == plan.target - 1:
                            # 先ほど決めた計画とアタッカーが一致すれば評価値を上げる
                            score += 100
                elif context == SelectContext.SETUP_ACTIVE_POKEMON:
                    # Prioritize playing Riolu if going first, and Solrock if going second.
                    # 最初にバトル場に出すポケモン
                    # 先攻のときリオルを優先、後攻のときソルロックを優先
                    if card.id == Solrock:
                        if state.firstPlayer == my_index:
                            score = 2
                        else:
                            score = 4
                    elif card.id == Riolu:
                        score = 3
                    elif card.id == Makuhita:
                        score = 1
                elif context == SelectContext.TO_HAND:
                    # 山札などからカードを選んで手札に加えるとき
                    score = 200 - hand_counts[card.id] * 100

                    # 基本的にすでに場にいるか手札にいる場合は評価値を下げる
                    # 進化ポケモンの場合進化元がいないときは評価値を下げる
                    if card.id == Makuhita:
                        if field_counts[card.id] >= 1:
                            score -= 10
                        else:
                            score += 10
                    elif card.id == Hariyama:
                        if field_counts[Makuhita] >= 1:
                            score += 20
                        else:
                            score -= 20
                    elif card.id == Lunatone:
                        if field_counts[card.id] >= 1:
                            score -= 250
                        else:
                            score += 60
                    elif card.id == Solrock:
                        if field_counts[card.id] >= 1:
                            score -= 250
                        else:
                            score += 50
                    elif card.id == Riolu:
                        if field_counts[card.id] + field_counts[Mega_Lucario_ex] >= 2:
                            score -= 150
                        elif field_counts[card.id] + field_counts[Mega_Lucario_ex] >= 1:
                            score -= 3
                        else:
                            score += 40
                    elif card.id == Mega_Lucario_ex:
                        if field_counts[Riolu] >= 1:
                            score += 40
                        else:
                            score -= 15
                    elif card.id == Basic_Fighting_Energy:
                        if not ability_used or not state.energyAttached:
                            score += 30
                        else:
                            score -= 1
                elif context == SelectContext.ATTACH_FROM:
                    score = energy_score(card, o.area == AreaType.ACTIVE)
        elif o.type == OptionType.PLAY:
            # 手札を使う選択
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            data = card_table[card.id]
            if data.cardType == CardType.POKEMON:
                # カードがポケモンのとき積極的にベンチに送る
                # ただしルナトーンやソルロックは2体以上送る必要性が低い
                # ルカリオ系も2体以上場に送る必要性が低い
                score = 20000
                if card.id == Lunatone or card.id == Solrock:
                    if field_counts[card.id] >= 1:
                        score = -1
                elif card.id == Riolu:
                    if field_counts[card.id] + field_counts[Mega_Lucario_ex] >= 2:
                        score = -1
            else:
                # トレーナーズに関する選択（結構細かい）
                score = 10000
                if card.id == Switch:
                    # ポケモンいれかえのとき
                    if plan.attacker <= 0:
                        score = -1
                    else:
                        # 計画したアタッカーポケモンに入れ替えられるので優先
                        score = 6000
                elif card.id == Premium_Power_Pro:
                    # パワープロテインのとき
                    if state.supporterPlayed and plan.remain_hp <= 0:
                        # サポートカードを使っていてかつ相手ポケモンの残りHPが0以下になるとき使わないようにする
                        score = -1
                    elif not can_attack:
                        # 攻撃できないとき
                        if not state.supporterPlayed and hand_counts[Carmine] > 0 and hand_counts[Lillie_Determination] == 0:
                            # サポートを使っていなくて　かつ　Carmine(ゼイユ)が手札にあって　かつ　リーリエの決心が手札にないときちょっと優先
                            # 正直なんでこのスコアになるのか詳細がわかっていません…
                            # この後ゼイユを使う場合どうせ手札を全トラッシュするから？
                            score = 3050
                        else:
                            # 攻撃できないので使わない
                            score = -1
                    else:
                        # それ以外のとき普通に使えるので優先寄り
                        score = 5000
                elif card.id == Boss_Orders:
                    # ボスの指令のとき
                    if plan.target >= 1:
                        # 狙いたい相手ポケモンがベンチにいる場合優先度まあまあ高め
                        score = 3200
                    else:
                        # そうでないなら使わない
                        score = -1
                elif card.id == Carmine:
                    # Carmine（ゼイユ）のとき優先度は普通くらい
                    score = 3000
                elif card.id == Lillie_Determination:
                    # リーリエの決心のとき優先度そこそこ
                    score = 3100
                elif card.id == Gravity_Mountain:
                    # グラビティマウンテンのとき
                    if stadium_id == 0: # なぜかゼロ？
                        # このデッキに2進化はいないためデメリットはなく、とりあえず使って良いはず…
                        score = -1
                        
        elif o.type == OptionType.ATTACH:
            # 道具やエネルギーをつける選択
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            if card.id == Hero_Cape:
                # ヒーローマントのとき
                # ルカリオ系に優先してつける
                score = 7000
                if pokemon.id == Riolu:
                    score += 100
                elif pokemon.id == Mega_Lucario_ex:
                    score += 200
            else:
                # ヒーローマントでないとき（エネルギーのとき）
                # エネルギーをつける計画があり、エネルギー貼りが成功すると攻撃が成功する
                # という状況に対して高い評価をする
                # たとえば
                # 1. ベンチのメガルカリオexが1エネ
                # 2. 手札に基本闘エネルギーがある
                # 3. ポケモンいれかえ もある
                # 4. 1枚貼ればメガブレイブできる
                # なら、そのメガルカリオexへのエネ貼りがかなり高く評価される
                score = energy_score(pokemon, o.inPlayArea == AreaType.ACTIVE)
                if o.inPlayArea == AreaType.ACTIVE:
                    if plan.attacker == 0 and plan.energy:
                        score += 200
                else:
                    if plan.attacker == 1 + o.inPlayIndex and plan.energy:
                        score += 200
                        
        elif o.type == OptionType.EVOLVE:
            # 進化についての選択
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            score = 9000 + len(pokemon.energies) # エネルギーが貼られていればさらに高く評価
            if pokemon.id == Makuhita and plan.target == 0:
                # マクノシタからハリテヤマに進化させるとき特性が発動する
                # 狙っているポケモンをベンチに下げてしまう場合選ばないようにする
                score = -1
        elif o.type == OptionType.ABILITY:
            # ポケモンの特性やスタジアムの効果などを使う選択
            card = get_card(obs, o.area, o.index, my_index)
            if card.id == 1267:  # Lumiose City（ミアレシティ）のとき
                # たねポケモンを山札からベンチに出せるが、自分のターンが終わるため優先度は非常に低い
                score = 1
            else:
                # ルナトーンの特性などはリスクが低いので優先度を非常に高く設定する
                score = 30000
        elif o.type == OptionType.RETREAT:
            # 逃げるについての選択
            if plan.attacker >= 1:
                # メインアタッカーがバトル場にいないなら逃げるを使う価値がある
                score = 2000
            else:
                score = -1
        elif o.type == OptionType.ATTACK:
            # 攻撃についての選択
            # 事前に計画した攻撃プランに従う
            score = 1000
            if plan.attack_index == 1:
                if o.attackId == 983:  # Mega Brave（メガブレイブ）
                    score += 100
            else:
                if o.attackId != 983:
                    score += 100

        scores.append(score) # 評価値の配列に追加

    # Select in descending order of score
    # 選択とそのスコアを降順にソートする
    desc_indices = [i for i, _ in sorted(enumerate(scores), key=lambda x: x[1], reverse=True)]
    if context == SelectContext.MAIN:
        # MAINフェーズのとき
        o = select.option[desc_indices[0]] # 一番優先度の高い選択を行う
        if o.type == OptionType.ABILITY:
            # 特性を使う選択のとき
            card = get_card(obs, o.area, o.index, my_index)
            if card.id == Lunatone:
                # カードがルナトーンのとき特性を使ったことにする
                ability_used = True
    return desc_indices[:select.maxCount] # 優先度の高い順にいくつか候補を返す

# %% [notebook cell 9]
import glob
import os
import tarfile

with tarfile.open("submission.tar.gz", "w:gz") as tar:
    tar.add("main.py", arcname="main.py")
    tar.add(glob.glob('/kaggle/input/**/cg-lib/cg', recursive=True)[0], arcname="cg")
    tar.add(glob.glob('/kaggle/input/datasets/**/deck.csv', recursive=True)[0], arcname="deck.csv")
    #tar.add('/kaggle/input/yourdatasets/rainforcement_network.py') # プログラムを追加する例
    #tar.add('/kaggle/input/yourdatasets/netowork_weight.pt') # 重みファイルを追加する例
os.remove('main.py')
