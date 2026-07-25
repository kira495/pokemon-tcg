# 🥄🤖🥄 Alakazam that runs on rule-based logic instead of psychic power. 🥄🤖🥄

> Extracted from `ryotasueyoshi__rule-based-not-psychic-alakazam-best-5th.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# 🥄🤖🥄 Alakazam that runs on rule-based logic instead of psychic power. 🥄🤖🥄
![スクリーンショット 2026-06-17 22.45.29.png](https://storage.googleapis.com/kaggle-script-versions/328346074/output/deck_en.jpg?X-Goog-Algorithm=GOOG4-RSA-SHA256&X-Goog-Credential=databundle-worker-v2%40kaggle-161607.iam.gserviceaccount.com%2F20260705%2Fauto%2Fstorage%2Fgoog4_request&X-Goog-Date=20260705T042529Z&X-Goog-Expires=345600&X-Goog-SignedHeaders=host&X-Goog-Signature=6238d9c1485a337728b94305e5520d3339423652d2a243a12c6a917c871527ad80d7903c2c40839fc3cc25b996543c5dca375f1599d8ccd4c2dac8c2123d5795afe9151f2a9f135a77cdae9415929c9e0a9319b57af44c6b860ab68b304659446c2f4abca6a980adfed429f5de0cd2a22c9d87907e97719385c6a3a1691b053f39a6da57f92a3330ae3bb2afe307f2e0572efe1de7eca46750a4af81fbd4d5edfb2437dd3c9ea09b50a580afa95216280cf57c6e4212dcd211abdf86a7bce5b27bde0294dc28a1636b6fd71f64b8aaa82afee8f402aadd5d045952ab66669809e75a59a5190595ee276870d65ae708383e4696ae1cfd0c379ea5522a3b3b47a8)


Welcome! On the **Second day** of the competition, My Alakazam deck sat at the 5th place of the leaderboard. This notebook opens up that exact agent so you can understand it.

As another competitor have mentioned below, I chose the Alakazam deck because it’s easy to handle on rule-based logic.

https://www.kaggle.com/code/heiseimikiko/why-alakazam-is-a-good-baseline-for-ai

Alakazam deck deck is used by many players in actual official tournaments, and its strength is well-established.

<!-- notebook cell 2 -->

## Playing Principles

My Alakazam deck operates according to the following principles. However, these principles are not accurately expressed in code, and they are not the best approach, so there are probably many areas that need improvement.

### First Turn

* **Top Priority:** First, place one **Abra** and one **Dunsparce** on your Bench.
* Next, place two additional **Abra**.
    * If possible, attach **Telepath Psychic Energy** when putting them into play.
    * If you cannot do so, put them into play using **Buddy-Buddy Poffin**.


* If you have any remaining **Buddy-Buddy Poffin**, put an additional **Dunsparce** into play.
* If you have a **Poke Pad**, use it to search for **Dudunsparce** and **Kadabra**.
* Ensure that you keep at least one open slot on your Bench.

### Turn 2 and Onward

* If the remaining HP of the opponent's Active Pokémon is **30 or less**, attack with **Kadabra**'s **Super Psy Bolt**.
* If the remaining HP of the opponent's Active Pokémon is **greater than 30**, plan your actions while calculating the maximum and minimum damage **Alakazam**'s **Powerful Hand** can deal during this turn.
    * If there are only **Abra** on your field, prioritize evolving an **Abra** that has no Energy attached into **Kadabra**. If you draw a **Rare Candy**, evolve an **Abra** with Energy attached into **Alakazam**.


* If you can win the game by taking all your remaining **Prize cards** upon knocking out the opponent's Active Pokémon, aim to attack and knock it out.
    * If you cannot knock it out even with your maximum damage output, use **Boss's Orders** to bring a Pokémon from the opponent's Bench to the Active Spot—specifically one that you can knock out and that yields the highest number of **Prize cards**—and aim to knock it out.


* If knocking out the opponent's Active Pokémon does not let you take all your remaining **Prize cards**, aim to knock out the Pokémon (including those on the Bench) that will yield the "highest number of Prize cards."
    * If there are multiple Pokémon that yield the same number of **Prize cards**, aim to knock out the one with the highest remaining HP that falls within your maximum damage range.


* Since the damage calculation for **Powerful Hand** is "**the number of cards in your hand × 20**," determine your maximum damage based on "how much you can increase your hand size during this turn."
    * The factors that can increase your hand size are as follows:
        * An **Abra** is on your field: **+1** (drawing via its Ability upon evolution)
        * A **Kadabra** is on your field: **+2** (drawing via its Ability upon evolution)
        * A **Dunsparce** is on your field: **+2** (drawing via its Ability upon evolution)
        * A **Dudunsparce** is on your field: **+3** (drawing via using its Ability)
        * A **Fezandipiti** is on your field: **+3** (drawing via using its Ability)
        * A **Fezandipiti** is in your hand and can be placed on the Bench: **+2** (drawing via using its Ability)
        * Hand increase from playing a Supporter (choose only one of the following):
            * **Hilda**: **+1** (may increase chain-reactively depending on the cards chosen from the deck)
            * **Dawn**: **+2** (may increase chain-reactively depending on the cards chosen from the deck)
            * **Boss's Orders**: **-1** (your hand size decreases, but you can target a Benched Pokémon)
        * Attaching a **Rich Energy**: **+3** (can only be used if the attacking **Alakazam** already has a Psychic Energy attached to it this turn)
        * Using any other cards will decrease your hand size by 1.



---

### Other Precautions

* If your opponent has not used an **ACE SPEC** card yet, and you have **Genesect** or **Poke Pad** along with a **Lucky Helmet**, place **Genesect** on the Bench and attach the **Lucky Helmet** to it.
* If you only have a **Lucky Helmet**, attach it to your Active Pokémon.
* If **Duskull** appears on your opponent's field, you must put **Psyduck** into play.
* If **Slowpoke**, **Froakie**, **Wellspring Mask Ogerpon ex**, or **N's Darumaka** appears on your opponent's field, you must put **Shaymin** into play.
* Always keep track of the remaining number of **Abra**, **Kadabra**, and **Alakazam** across your field, hand, and deck.
* Make sure at least one **Abra** or **Kadabra** always remains on your Bench. Ideally, try to have three of them in play.
    * If you are short on them, use **Buddy-Buddy Poffin**, **Poke Pad**, **Night Stretcher**, or **Sacred Ash** to get them onto your Bench.


* If you can knock out the target without increasing your hand size any further, do not use the Ability of the **Dudunsparce** on your Bench.
* If you can knock out the target Pokémon with **Powerful Hand** even if your hand size decreases, use **Buddy-Buddy Poffin** to ensure your field has three **Abra** (including **Kadabra** and **Alakazam**) and two **Dunsparce** (including **Dudunsparce**). Perform evolutions using **Poke Pad**. The priority for evolution is: **Alakazam (Active Spot) → Kadabra → Dudunsparce → Alakazam (Bench)**.
* If the target Pokémon has a **Mist Energy** or **Rock Fighting Energy** attached, check the number of **Enhanced Hammer** cards in your hand right before playing **Boss's Orders**. Compare this to the total number of **Mist Energy** and **Rock Fighting Energy** attached to the target Pokémon. If you have an equal or greater number of **Enhanced Hammer** cards, play them to discard all **Mist Energy** and **Rock Fighting Energy** from the target Pokémon. If you have fewer **Enhanced Hammer** cards, change your target.
    * *Note: Playing **Enhanced Hammer** will reduce your hand size, which in turn lowers the damage of **Powerful Hand**.*


* Attach **Basic {P} Energy** and **Telepath Psychic Energy** to **Abra**, **Kadabra**, or **Alakazam**.
* Attach **Enriching Energy** to **Dunsparce** or **Dudunsparce**.
* If **Dreepy**, **Drakloak**, or **Dragapult ex** is on your opponent's field, you must play **Battle Cage**.
* Do not attach two or more Energy cards to the same Pokémon.
* If there is no **Duskull** on your opponent's field, do not put **Psyduck** into play.
* If **Slowpoke**, **Froakie**, **Wellspring Mask Ogerpon ex**, or **N's Darumaka** is not on your opponent's field, do not put **Shaymin** into play.
* If you cannot attack without retreating your Active Pokémon, you may attach an Energy card to the Active Pokémon, ignoring other rules.
* Do not let the remaining number of cards in your deck fall below the remaining number of your **Prize cards**. However, if you can take all your remaining **Prize cards** to win the game with this turn's attack, your deck size may reach 0.
* If you can knock out the target without using **Flip the Script**, do not put **Fezandipiti ex** into play. Try to knock out targets without relying on **Fezandipiti ex** as much as possible.
* If drawing a **Boss's Orders**, **Rare Candy**, **Alakazam**, or Energy card allows you to knock out the target with **Powerful Hand**, you may place **Fezandipiti ex** on the Bench and use **Flip the Script**.
