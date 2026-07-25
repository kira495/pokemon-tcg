# Manderson240  Pokemon Tcg Steel Aggro 20260625 1923

> Extracted from `manderson240__pokemon-tcg-steel-aggro-20260625-1923.ipynb`. Notebook outputs and executable code are excluded.

_This notebook contains no Markdown narrative cells. The material below was recovered from code comments and docstrings._

## Recovered code annotations

### Code cell 2

── Competition engine (Kaggle only) ─────────────────────────────────────────

── Deck: Steel Aggro (verified against EN_Card_Data.csv 2026-06-24) ─────────
Core: Zacian ex (336) self-attaches Metal energy via Steel Armament.
Slashing Strike (2 energy) = 210 + 50 (Maximum Belt) = 260 → one-shots 220 HP ex
Rotated with Hop's Zacian ex (299) which has no can't-reuse clause at 240 dmg.
Mega Mawile ex (695) = 260 unconditionally (3 energy), powered by Reboot Pod.

4× Zacian ex — HP 220, Steel Armament (attach Metal), Slashing Strike 210

2× Hop's Zacian ex — HP 230, Brave Slash 240 (no restriction)

2× Mega Mawile ex — HP 270, Huge Bite 260 (no restriction)

— Pokémon Tools (8) —
4× Maximum Belt — +50 damage to attacks

2× Hero's Cape — +100 HP (Zacian → 320 HP)

2× Air Balloon — reduce retreat cost by 2

— Supporters (11) —
4× Cyrano — search 3 Pokémon ex from deck

3× Cheren — draw 3 cards

2× Boss's Orders — switch opponent's benched to active

2× Larry's Skill — search Pokemon + Supporter + Energy

— Items (17) —
4× Master Ball — search any Pokemon

3× Ultra Ball — discard 2, search any Pokemon

3× Reboot Pod — attach Basic Energy from discard to each Metal Pokemon

2× Prime Catcher — item gust (switch opponent's bench to active)

2× Switch — swap active/bench

2× Pokégear 3.0 — look at 7, find Supporter

1× Iron Defender — Metal takes 30 less from ex attacks

— Basic {M} Energy (16) —

── Action helpers ────────────────────────────────────────────────────────────

── Main agent entry point ────────────────────────────────────────────────────

Deck declaration — called before the game starts

YES/NO confirmations (coin flips, ability triggers) — always YES

Setup phase — put highest-HP Basic active

Setup bench — fill as many slots as allowed

Main turn: Attack > Attach Energy > Play Card > End Turn

End turn

Retreat decision — retreat to a benched Pokémon with energy already attached

Prize card selection — always take first available

Discard / select from hand — minimize (keep energy + key cards)

Generic fallback: return minimum required selections
