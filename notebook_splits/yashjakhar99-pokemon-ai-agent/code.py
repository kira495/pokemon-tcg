# Extracted from yashjakhar99__pokemon-ai-agent.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
from pathlib import Path

# card_id : copies
DECK_COUNTS = {
    745: 4, # Ralts
    746: 4, # Kirlia
    747: 2, # Mega Gardevoir ex 
    112: 3, # Munkidori 
    272: 1, # Lillie’s Clefairy ex 
    # 140: 1, # Fezandipiti ex used instead of Mew ex - Psychic 
    969: 1, # Scream Tail ex 
    140: 2, # Fezandipiti ex
    597: 1,  # Frillish 
    1213: 4, # Judge used instead of iono
    1227: 3, # Lillie's Determination 
    1086: 4,# buddy buddy poffin #Arven replacement and nest ball replacement and artazon replacement 
    1121: 4,# ultraball
    1157: 2, # Rescue Board
    1182: 2,# boss's order replacement for counter catcher
    1079: 3,# rare candy also use instead of technical machine evolution
    1097: 3,# night stretcher , also use it instead of super rod
    # 1092: 1,# Secret box
    1122: 1,# Pokégear 3.0
    1118: 2, # Energy Retrieval
    1184: 1, # Lana's Aid
    1080: 1, # unfair stamp
    767: 2, # Mimikyu
    5: 7,   # basic energy P
    7: 3,   # basic energy D
    
    
    
}

# Expand into full deck list
DECK = []
for card_id, copies in DECK_COUNTS.items():
    DECK.extend([card_id] * copies)

if len(DECK) != 60:
    raise ValueError(
        f"Deck must contain exactly 60 cards, got {len(DECK)}"
    )

output_path = "/kaggle/working/deck.csv"

with open(output_path, "w") as f:
    for card_id in DECK:
        f.write(f"{card_id}\n")

print("Saved:", output_path)
print("Deck size:", len(DECK))

# Verify
with open(output_path) as f:
    lines = f.read().splitlines()

print("Rows written:", len(lines))
print("Unique cards:", len(DECK_COUNTS))
print("First 10 IDs:", lines[:10])

# %% [notebook cell 4]
# [IPython cell magic] %%writefile main.py
from __future__ import annotations
import os
from collections import defaultdict

from cg.api import (
    AreaType, Card, CardType, EnergyType, Observation, OptionType,
    Pokemon, SelectContext, all_card_data, to_observation_class,
)

# ---------------------------------------------------------------------------
# Deck loader
# ---------------------------------------------------------------------------
DECK_PATH = "deck.csv"
if not os.path.exists(DECK_PATH):
    DECK_PATH = "/kaggle_simulations/agent/deck.csv"
with open(DECK_PATH, "r", encoding="utf-8") as f:
    my_deck = [int(line) for line in f.read().splitlines() if line.strip()]

all_card   = all_card_data()
card_table = {c.cardId: c for c in all_card}

# ---------------------------------------------------------------------------
# Card IDs
# ---------------------------------------------------------------------------
class C:
    RALTS           = 745
    KIRLIA          = 746
    MEGA_GARD_EX    = 747
    MUNKIDORI       = 112
    LILLIE_CLEF     = 272
    FEZANDIPITI     = 140
    SCREAM_TAIL     = 969
    MIMIKYU         = 767

    BUDDY_POFFIN    = 1086
    ULTRA_BALL      = 1121
    RESCUE_BOARD    = 1157
    RARE_CANDY      = 1079
    NIGHT_STRETCHER = 1097
    POKEGEAR        = 1122
    ENERGY_RET      = 1118
    UNFAIR_STAMP    = 1080

    JUDGE           = 1213
    LILLIES_DET     = 1227
    BOSS_ORDERS     = 1182
    LANAS_AID       = 1184

    PSYCHIC_ENERGY  = 5
    DARK_ENERGY     = 7

BASICS    = {C.RALTS, C.MUNKIDORI, C.LILLIE_CLEF, C.FEZANDIPITI, C.SCREAM_TAIL, C.MIMIKYU}
LOW_DECK  = 8

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_card(obs: Observation, area: AreaType, index: int, player_index: int):
    player = obs.current.players[player_index]
    try:
        if area == AreaType.DECK:    return (obs.select.deck or [])[index]
        if area == AreaType.HAND:    return (player.hand or [])[index]
        if area == AreaType.DISCARD: return player.discard[index]
        if area == AreaType.ACTIVE:  return player.active[index]
        if area == AreaType.BENCH:   return player.bench[index]
        if area == AreaType.PRIZE:   return player.prize[index]
        if area == AreaType.LOOKING: return (obs.current.looking or [])[index]
    except (IndexError, TypeError):
        return None
    return None

# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------
class GardevoirPolicy:
    def __init__(self, obs: Observation):
        self.obs   = obs
        self.state = obs.current
        self.sel   = obs.select
        self.ctx   = self.sel.context
        self.mi    = self.state.yourIndex
        self.oi    = 1 - self.mi
        self.me    = self.state.players[self.mi]
        self.opp   = self.state.players[self.oi]

        # Card tallies
        self.hand    = defaultdict(int)
        self.field   = defaultdict(int)
        self.discard = defaultdict(int)
        self.prizes  = defaultdict(int)
        self._tally()

        # Derived flags
        self.turn         = self.state.turn
        self.active       = self.me.active[0] if self.me.active else None
        self.active_id    = self.active.id if self.active else -1
        self.active_hp_r  = (self.active.hp / max(self.active.maxHp, 1)
                              if self.active and self.active.maxHp else 1.0)
        self.bench_n      = sum(1 for p in self.me.bench if p)
        self.bench_ids    = {p.id for p in self.me.bench if p}

        # ---- Prize-awareness: what's locked away? ----
        self.gard_line_in_prizes = (
            self.prizes[C.MEGA_GARD_EX] +
            self.prizes[C.KIRLIA] +
            self.prizes[C.RALTS]
        )
        # Can we still realistically build Gardevoir?
        gard_line_accessible = (
            self.hand[C.MEGA_GARD_EX] + self.field[C.MEGA_GARD_EX] +
            self.hand[C.KIRLIA]       + self.field[C.KIRLIA] +
            self.hand[C.RALTS]        + self.field[C.RALTS]
        )
        # Prize-lock threshold: if all Gardevoirs AND most Kirlia/Ralts are prizes
        self.gardevoir_plan_dead = (
            self.prizes[C.MEGA_GARD_EX] >= 2 and
            gard_line_accessible == 0
        )

        # Who is our best available attacker?
        self.gardevoir_up = self.field[C.MEGA_GARD_EX] > 0
        self.munkidori_up = self.field[C.MUNKIDORI] > 0
        self.fezand_up    = self.field[C.FEZANDIPITI] > 0

        # Pivot mode: when Gardevoir plan is dead, go Munkidori/Fezandipiti
        self.pivot_mode = self.gardevoir_plan_dead

        # Search need: do we already have what we need?
        self.need_search = not (
            self.hand[C.MEGA_GARD_EX] > 0 and
            (self.field[C.RALTS] > 0 or self.field[C.KIRLIA] > 0)
        ) if not self.pivot_mode else True

    def _tally(self):
        if self.me.hand:
            for c in self.me.hand:
                self.hand[c.id] += 1
        for p in (self.me.active or []) + list(self.me.bench):
            if p: self.field[p.id] += 1
        for c in self.me.discard:
            self.discard[c.id] += 1
        for c in (self.me.prize or []):
            if c: self.prizes[c.id] += 1

    # -----------------------------------------------------------------------
    def choose(self) -> list[int]:
        opts = self.sel.option
        if not opts or self.sel.maxCount == 0:
            return [0]
        scores = [self._score(i, o) for i, o in enumerate(opts)]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        lo = max(self.sel.minCount, 1)
        hi = min(self.sel.maxCount, len(opts))
        result = ranked[:max(lo, hi)]
        used = set(result)
        for i in range(len(opts)):
            if len(result) >= lo: break
            if i not in used: result.append(i)
        return result[:hi] if result else [0]

    # -----------------------------------------------------------------------
    def _score(self, idx: int, opt) -> float:
        t = opt.type
        if t == OptionType.END:     return -9999.0
        if t == OptionType.YES:     return 0.0 if self.ctx == SelectContext.IS_FIRST else 100.0
        if t == OptionType.NO:      return 100.0 if self.ctx == SelectContext.IS_FIRST else 0.0
        if t == OptionType.NUMBER:  return float(opt.number)
        if t == OptionType.EVOLVE:  return self._score_evolve(opt)
        if t == OptionType.ATTACH:  return self._score_attach(opt)
        if t == OptionType.PLAY:    return self._score_play(opt)
        if t == OptionType.ABILITY: return 5000.0
        if t == OptionType.RETREAT: return self._score_retreat()
        if t == OptionType.ATTACK:  return self._score_attack(opt)
        if t in (OptionType.CARD, OptionType.ENERGY_CARD, OptionType.TOOL_CARD):
            return self._score_card(opt)
        return 0.0

    # -----------------------------------------------------------------------
    # EVOLVE
    # -----------------------------------------------------------------------
    def _score_evolve(self, opt) -> float:
        card = get_card(self.obs, AreaType.HAND, opt.index, self.mi)
        if card is None: return 0.0
        if card.id == C.MEGA_GARD_EX: return 100000.0
        if card.id == C.KIRLIA:       return  40000.0
        return 5000.0

    # -----------------------------------------------------------------------
    # ATTACH energy
    # -----------------------------------------------------------------------
    def _score_attach(self, opt) -> float:
        pokemon = get_card(self.obs, opt.inPlayArea, opt.inPlayIndex, self.mi)
        if not isinstance(pokemon, Pokemon): return 0.0
        e = len(pokemon.energies)
        base = 20000.0

        if self.pivot_mode:
            # No Gardevoir plan — power up Munkidori/Fezandipiti
            if pokemon.id == C.MUNKIDORI:    return base + 8000.0 + max(0, 2-e)*2000.0
            if pokemon.id == C.FEZANDIPITI:  return base + 7000.0 + max(0, 2-e)*1800.0
            if pokemon.id == C.SCREAM_TAIL:  return base + 5000.0
            if pokemon.id == C.MIMIKYU:      return -5000.0
            return base + 1000.0

        # Normal Gardevoir plan
        if pokemon.id == C.MEGA_GARD_EX: return base + 8000.0 + max(0, 3-e)*2000.0
        if pokemon.id == C.MUNKIDORI:    return base + 4000.0 + max(0, 2-e)*1000.0
        if pokemon.id == C.FEZANDIPITI:  return base + 3500.0 + max(0, 2-e)*800.0
        if pokemon.id == C.SCREAM_TAIL:  return base + 2500.0
        if pokemon.id == C.KIRLIA:       return base + 1500.0
        if pokemon.id == C.RALTS:        return base + 300.0
        if pokemon.id == C.MIMIKYU:      return -5000.0
        if pokemon.id == C.LILLIE_CLEF:  return -3000.0
        return base

    # -----------------------------------------------------------------------
    # PLAY a card from hand
    # -----------------------------------------------------------------------
    def _score_play(self, opt) -> float:
        card = get_card(self.obs, AreaType.HAND, opt.index, self.mi)
        if card is None: return 0.0
        data = card_table.get(card.id)
        if data is None: return 1000.0

        # Basic Pokémon to bench
        if data.cardType == CardType.POKEMON:
            return self._score_play_basic(card.id)

        # Rare Candy — critical combo
        if card.id == C.RARE_CANDY:
            if self.pivot_mode: return -1.0  # useless without Gardevoir plan
            has_target = self.field[C.RALTS] > 0 or self.field[C.KIRLIA] > 0
            has_gard   = self.hand[C.MEGA_GARD_EX] > 0
            if has_target and has_gard: return 90000.0
            if has_target:              return 15000.0
            return -1.0

        # Search items
        if card.id == C.ULTRA_BALL:
            # In pivot mode, search for Munkidori/Fezandipiti
            # In normal mode, search for Gardevoir line
            return 25000.0

        if card.id == C.BUDDY_POFFIN:
            if self.bench_n >= 5: return -1.0
            basics_in_hand = sum(self.hand[b] for b in BASICS)
            if self.bench_n >= 4: return 5000.0
            if basics_in_hand >= 3: return 10000.0
            return 25000.0

        if card.id == C.NIGHT_STRETCHER:
            useful = (self.discard[C.MEGA_GARD_EX] + self.discard[C.KIRLIA] +
                      self.discard[C.MUNKIDORI] + self.discard[C.FEZANDIPITI] +
                      self.discard[C.RALTS] + self.discard[C.PSYCHIC_ENERGY] +
                      self.discard[C.DARK_ENERGY])
            return 20000.0 if useful > 0 else 5000.0

        if card.id == C.POKEGEAR:
            if self.state.supporterPlayed: return -1.0
            return 18000.0

        if card.id == C.ENERGY_RET:
            e_disc = self.discard[C.PSYCHIC_ENERGY] + self.discard[C.DARK_ENERGY]
            return 15000.0 if e_disc >= 2 else (8000.0 if e_disc == 1 else -1.0)

        if card.id == C.RESCUE_BOARD:
            return 6000.0

        if card.id == C.UNFAIR_STAMP:
            opp_prizes = sum(1 for p in self.opp.prize if p is not None)
            return 9000.0 if opp_prizes <= 3 else -1.0

        # Supporters
        if card.id == C.BOSS_ORDERS:
            return 22000.0 if self._good_gust_target() else -1.0

        if card.id == C.LILLIES_DET:
            if self.me.deckCount <= LOW_DECK: return -1.0
            return 22000.0

        if card.id == C.JUDGE:
            opp_hand = self.opp.handCount
            if opp_hand >= 6: return 20000.0
            if opp_hand >= 4: return 15000.0
            return 10000.0

        if card.id == C.LANAS_AID:
            if self.active_hp_r < 0.6: return 18000.0
            return 8000.0

        return 5000.0

    def _score_play_basic(self, card_id: int) -> float:
        if self.bench_n >= 5: return -1.0

        if self.pivot_mode:
            # In pivot mode: prioritise Munkidori and Fezandipiti over Ralts
            if card_id == C.MUNKIDORI:
                if self.field[C.MUNKIDORI] >= 3: return -1.0
                return 30000.0
            if card_id == C.FEZANDIPITI:
                if self.field[C.FEZANDIPITI] >= 2: return -1.0
                return 28000.0
            if card_id == C.SCREAM_TAIL:
                if self.field[C.SCREAM_TAIL] >= 1: return -1.0
                return 20000.0
            if card_id == C.RALTS:
                # Still bench Ralts if we might draw Gardevoir from prizes later
                if self.prizes[C.MEGA_GARD_EX] >= 1:
                    return 15000.0   # keep hope alive
                return 8000.0
            if card_id == C.MIMIKYU:
                if self.field[C.MIMIKYU] >= 1: return -1.0
                return 5000.0
            if card_id == C.LILLIE_CLEF:
                if self.field[C.LILLIE_CLEF] >= 1: return -1.0
                return 3000.0
            return 2000.0

        # Normal Gardevoir plan
        if card_id == C.RALTS:
            total = (self.field[C.RALTS] + self.field[C.KIRLIA] +
                     self.field[C.MEGA_GARD_EX])
            if total >= 3: return 2000.0
            return 30000.0
        if card_id == C.MUNKIDORI:
            if self.field[C.MUNKIDORI] >= 2: return -1.0
            return 18000.0
        if card_id == C.FEZANDIPITI:
            if self.field[C.FEZANDIPITI] >= 1: return -1.0
            return 14000.0
        if card_id == C.SCREAM_TAIL:
            if self.field[C.SCREAM_TAIL] >= 1: return -1.0
            return 10000.0
        if card_id == C.MIMIKYU:
            if self.field[C.MIMIKYU] >= 1: return -1.0
            return 5000.0
        if card_id == C.LILLIE_CLEF:
            if self.field[C.LILLIE_CLEF] >= 1: return -1.0
            return 4000.0
        return 3000.0

    # -----------------------------------------------------------------------
    # RETREAT
    # -----------------------------------------------------------------------
    def _score_retreat(self) -> float:
        if not self.active: return -1.0
        has_better = self.gardevoir_up or self.munkidori_up or self.fezand_up

        # Retreat if active is dying and we have a better attacker
        if self.active_hp_r < 0.35 and has_better:
            return 15000.0
        # Retreat non-attacker if Gardevoir ready
        if self.active_id in {C.RALTS, C.KIRLIA} and self.gardevoir_up:
            return 12000.0
        # Retreat 0-energy active if attacker ready
        if self.active and len(self.active.energies) == 0 and has_better:
            return 10000.0
        # In pivot mode: retreat Ralts/Kirlia for Munkidori
        if self.pivot_mode and self.active_id in {C.RALTS, C.KIRLIA} and self.munkidori_up:
            return 8000.0
        return -1.0

    # -----------------------------------------------------------------------
    # ATTACK
    # -----------------------------------------------------------------------
    def _score_attack(self, opt) -> float:
        dmg = getattr(opt, 'damage', 0) or 0
        return 50000.0 + dmg * 10.0

    # -----------------------------------------------------------------------
    # CARD selection
    # -----------------------------------------------------------------------
    def _score_card(self, opt) -> float:
        card = get_card(self.obs, opt.area, opt.index, opt.playerIndex)
        if card is None: return 0.0
        ctx = self.ctx

        # Setup: place active
        if ctx == SelectContext.SETUP_ACTIVE_POKEMON:
            if self.pivot_mode:
                pri = [C.MUNKIDORI, C.FEZANDIPITI, C.SCREAM_TAIL, C.RALTS, C.MIMIKYU, C.LILLIE_CLEF]
            else:
                pri = [C.RALTS, C.MUNKIDORI, C.FEZANDIPITI, C.SCREAM_TAIL, C.MIMIKYU, C.LILLIE_CLEF]
            return float(len(pri) - pri.index(card.id)) * 100.0 if card.id in pri else 0.0

        # Setup bench / place to bench
        if ctx in (SelectContext.SETUP_BENCH_POKEMON, SelectContext.TO_BENCH, SelectContext.TO_FIELD):
            if self.pivot_mode:
                pri = [C.MUNKIDORI, C.FEZANDIPITI, C.SCREAM_TAIL, C.RALTS, C.MIMIKYU, C.LILLIE_CLEF]
            else:
                pri = [C.RALTS, C.MUNKIDORI, C.FEZANDIPITI, C.SCREAM_TAIL, C.MIMIKYU, C.LILLIE_CLEF]
            base = float(len(pri) - pri.index(card.id)) * 100.0 if card.id in pri else 0.0
            base -= self.field.get(card.id, 0) * 300.0
            return base

        # Switch / To Active
        if ctx in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
            if opt.playerIndex != self.mi:
                return 1000.0 - (card.hp if isinstance(card, Pokemon) else 0)
            if isinstance(card, Pokemon):
                score = len(card.energies) * 200.0
                if card.id == C.MEGA_GARD_EX: score += 8000.0
                elif card.id == C.MUNKIDORI:  score += 4000.0
                elif card.id == C.FEZANDIPITI: score += 3500.0
                elif card.id == C.SCREAM_TAIL: score += 2000.0
                return score
            return 0.0

        # Deck search / look
        if ctx in (SelectContext.LOOK, SelectContext.TO_HAND):
            return self._search_priority(card.id)

        # Discard
        if ctx == SelectContext.DISCARD:
            trash = [C.MIMIKYU, C.LILLIE_CLEF, C.UNFAIR_STAMP,
                     C.RESCUE_BOARD, C.SCREAM_TAIL, C.POKEGEAR]
            if card.id in trash:
                return float(len(trash) - trash.index(card.id)) * 100.0
            if card.id in {C.MEGA_GARD_EX, C.RARE_CANDY, C.KIRLIA, C.RALTS}:
                return -2000.0
            if card.id in {C.PSYCHIC_ENERGY, C.DARK_ENERGY}:
                return -1000.0
            return 10.0

        # Attach target from effect
        if ctx == SelectContext.ATTACH_FROM and isinstance(card, Pokemon):
            return self._energy_prio(card)

        # Effect target: snipe weakest opponent
        if ctx == SelectContext.EFFECT_TARGET:
            if opt.playerIndex != self.mi and isinstance(card, Pokemon):
                return 2000.0 - card.hp
            return 0.0

        # Evolution contexts
        if ctx == SelectContext.EVOLVES_TO:
            if card.id == C.MEGA_GARD_EX: return 9000.0
            if card.id == C.KIRLIA:        return 5000.0
            return 1000.0

        if ctx == SelectContext.EVOLVES_FROM:
            if card.id == C.KIRLIA: return 9000.0
            if card.id == C.RALTS:  return 5000.0
            return 1000.0

        return 50.0

    def _search_priority(self, card_id: int) -> float:
        already = self.hand.get(card_id, 0)

        if self.pivot_mode:
            # Pivot: search for alternative attackers
            if card_id == C.MUNKIDORI:   return 5000.0 - already * 400.0
            if card_id == C.FEZANDIPITI: return 4500.0 - already * 400.0
            if card_id == C.SCREAM_TAIL: return 3500.0 - already * 300.0
            if card_id == C.DARK_ENERGY: return 3000.0 - already * 200.0
            if card_id == C.PSYCHIC_ENERGY: return 2800.0 - already * 200.0
            # Still grab Gardevoir if available (might unlock from prizes)
            if card_id == C.MEGA_GARD_EX: return 2000.0 - already * 300.0
            if card_id == C.BOSS_ORDERS:   return 2200.0 - already * 400.0
            if card_id == C.LILLIES_DET:   return 2000.0 - already * 300.0
            if card_id == C.JUDGE:         return 1800.0 - already * 300.0
            return 500.0

        # Normal Gardevoir plan
        if card_id == C.MEGA_GARD_EX:  return 5000.0 - already * 500.0
        if card_id == C.RARE_CANDY:
            if self.field[C.RALTS] > 0 or self.field[C.KIRLIA] > 0:
                return 4500.0 - already * 400.0
            return 1000.0
        if card_id == C.KIRLIA:        return 4000.0 - already * 400.0
        if card_id == C.RALTS:
            on_field = (self.field[C.RALTS] + self.field[C.KIRLIA] +
                        self.field[C.MEGA_GARD_EX])
            return 3500.0 - on_field * 300.0 - already * 200.0
        if card_id == C.MUNKIDORI:     return 2500.0 - already * 300.0
        if card_id == C.FEZANDIPITI:   return 2000.0 - (self.field[C.FEZANDIPITI]+already)*400.0
        if card_id == C.SCREAM_TAIL:   return 1500.0 - (self.field[C.SCREAM_TAIL]+already)*400.0
        if card_id == C.BOSS_ORDERS:   return 2200.0 - already * 500.0
        if card_id == C.LILLIES_DET:   return 2000.0 - already * 400.0
        if card_id == C.JUDGE:         return 1800.0 - already * 300.0
        if card_id == C.LANAS_AID:     return 1200.0 - already * 400.0
        if card_id == C.BUDDY_POFFIN:  return 1500.0 - already * 300.0
        if card_id == C.ULTRA_BALL:    return 1400.0 - already * 300.0
        if card_id == C.NIGHT_STRETCHER: return 1300.0 - already * 300.0
        if card_id == C.PSYCHIC_ENERGY:
            e_on_field = sum(len(p.energies) for p in
                             (self.me.active or []) + list(self.me.bench) if p)
            return 1600.0 - e_on_field * 100.0 - already * 200.0
        if card_id == C.DARK_ENERGY:   return 800.0 - already * 200.0
        if card_id == C.MIMIKYU:       return 300.0 - already * 300.0
        if card_id == C.LILLIE_CLEF:   return 200.0 - already * 300.0
        return 50.0

    def _energy_prio(self, pokemon: Pokemon) -> float:
        e = len(pokemon.energies)
        if self.pivot_mode:
            if pokemon.id == C.MUNKIDORI:   return 8000.0 + max(0, 2-e)*1000.0
            if pokemon.id == C.FEZANDIPITI: return 7000.0 + max(0, 2-e)*900.0
            if pokemon.id == C.SCREAM_TAIL: return 5000.0
            if pokemon.id == C.MIMIKYU:     return -3000.0
            return 300.0
        if pokemon.id == C.MEGA_GARD_EX: return 8000.0 + max(0, 3-e)*1000.0
        if pokemon.id == C.MUNKIDORI:    return 5000.0 + max(0, 2-e)*500.0
        if pokemon.id == C.FEZANDIPITI:  return 4000.0 + max(0, 2-e)*400.0
        if pokemon.id == C.SCREAM_TAIL:  return 3000.0
        if pokemon.id == C.KIRLIA:       return 2000.0
        if pokemon.id == C.RALTS:        return 500.0
        if pokemon.id == C.MIMIKYU:      return -3000.0
        return 300.0

    def _good_gust_target(self) -> bool:
        for p in self.opp.bench:
            if p is None: continue
            if p.hp < 120: return True
            if p.id in BASICS: return True
        return False


# ---------------------------------------------------------------------------
# Agent entry point
# ---------------------------------------------------------------------------
def agent(obs_dict: dict) -> list[int]:
    try:
        obs = to_observation_class(obs_dict)
    except Exception:
        return my_deck if obs_dict.get("select") is None else [0]

    if obs.select is None:
        return my_deck

    if not obs.select.option:
        return [0]

    try:
        result = GardevoirPolicy(obs).choose()
        n = len(obs.select.option)
        result = [i for i in result if 0 <= i < n]
        lo = max(obs.select.minCount, 1)
        hi = min(obs.select.maxCount, n)
        if len(result) < lo:
            used = set(result)
            for i in range(n):
                if len(result) >= lo: break
                if i not in used: result.append(i)
        return result[:hi] if result else [0]
    except Exception:
        n = len(obs.select.option)
        return list(range(max(min(obs.select.minCount, n), 1)))

# %% [notebook cell 6]
import glob, os, shutil, tarfile
from pathlib import Path

def find_cg_dir():
    for pattern in ["/kaggle/input/**/cg-lib/cg", "/kaggle/input/**/cg"]:
        for path in glob.glob(pattern, recursive=True):
            if os.path.isdir(path) and os.path.exists(os.path.join(path, "api.py")):
                return path
    raise FileNotFoundError("cg SDK not found")

cg_path = find_cg_dir()
if os.path.exists("cg"): shutil.rmtree("cg")
shutil.copytree(cg_path, "cg")

with tarfile.open("submission.tar.gz", "w:gz") as tar:
    tar.add("main.py", arcname="main.py")
    tar.add("deck.csv", arcname="deck.csv")
    for item in sorted(Path("cg").rglob("*")):
        if item.is_file() and "__pycache__" not in str(item) and item.suffix not in {".pyc", ".pyo"}:
            tar.add(item, arcname=str(item))

print("Done!", Path("submission.tar.gz").stat().st_size, "bytes")
