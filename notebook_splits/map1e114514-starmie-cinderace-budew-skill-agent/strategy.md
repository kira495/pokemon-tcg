# Starmie / Cinderace / Budew Agent

> Extracted from `map1e114514__starmie-cinderace-budew-skill-agent.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Starmie / Cinderace / Budew Agent
## Public-Info Skill Agent for Pokemon TCG

This notebook explains the submitted deck and the rule-scoring agent in Japanese and English.

<!-- notebook cell 2 -->

## &#26085;&#26412;&#35486;&#35299;&#35500;

### &#12371;&#12428;&#12399;&#20309;&#12398;&#12487;&#12483;&#12461;&#12363;

&#12371;&#12428;&#12399; **Starmie / Cinderace / Budew** &#12398;&#39640;&#36895;&#12486;&#12531;&#12509;&#12487;&#12483;&#12461;&#12391;&#12377;&#12290;Staryu&#12434;&#26089;&#12367;&#22580;&#12395;&#20986;&#12375;&#12289;Mega Signal&#12420;Salvatore&#12363;&#12425;Mega Starmie ex&#12408;&#36914;&#21270;&#12375;&#12289;Cinderace&#12391;&#25915;&#25731;&#28310;&#20633;&#12434;&#25903;&#12360;&#12289;Budew&#12391;&#30456;&#25163;&#12398;Item&#23637;&#38283;&#12434;&#36933;&#12425;&#12379;&#12414;&#12377;&#12290;

### &#23455;&#38555;&#12398;60&#26522;&#12487;&#12483;&#12461;

| &#26522;&#25968; | Card ID | Card |
|---:|---:|---|
| 4 | 1030 | Staryu |
| 3 | 1031 | Mega Starmie ex |
| 4 | 666 | Cinderace |
| 1 | 235 | Budew |
| 4 | 1086 | Buddy-Buddy Poffin |
| 4 | 1145 | Mega Signal |
| 4 | 1122 | Pokegear 3.0 |
| 1 | 1121 | Ultra Ball |
| 4 | 1120 | Crushing Hammer |
| 2 | 1097 | Night Stretcher |
| 4 | 1189 | Salvatore |
| 2 | 1182 | Boss's Orders |
| 3 | 1229 | Wally's Compassion |
| 1 | 1225 | Hilda |
| 4 | 1227 | Lillie's Determination |
| 1 | 1129 | Sacred Ash |
| 1 | 1159 | Hero's Cape |
| 9 | 3 | Basic Water Energy |
| 4 | 17 | Ignition Energy |

&#21512;&#35336;: 60&#26522;

### &#12487;&#12483;&#12461;&#12398;&#29401;&#12356;

- Staryu&#12434;&#26089;&#12367;&#32622;&#12365;&#12289;Mega Starmie ex&#12408;&#36914;&#21270;&#12377;&#12427;&#12290;
- Mega Starmie ex&#12391;&#30456;&#25163;&#12424;&#12426;&#20808;&#12395;&#25915;&#25731;&#12486;&#12531;&#12509;&#12434;&#21462;&#12427;&#12290;
- Budew&#12398;Item&#12525;&#12483;&#12463;&#12391;&#30456;&#25163;&#12398;Poffin&#12420;&#26908;&#32034;&#12459;&#12540;&#12489;&#12434;&#27490;&#12417;&#12427;&#12290;
- Cinderace&#12392;Ignition Energy&#12391;&#25915;&#25731;&#28310;&#20633;&#12434;&#26089;&#12417;&#12427;&#12290;
- Boss's Orders&#12392;Crushing Hammer&#12391;&#30456;&#25163;&#12398;&#28310;&#20633;&#28168;&#12415;&#12450;&#12479;&#12483;&#12459;&#12540;&#12420;&#12456;&#12493;&#12523;&#12462;&#12540;&#12434;&#23849;&#12377;&#12290;

### &#12459;&#12540;&#12489;&#12398;&#24441;&#21106;

**Staryu / Mega Starmie ex**  
&#12371;&#12398;&#12487;&#12483;&#12461;&#12398;&#20027;&#36600;&#12391;&#12377;&#12290;Staryu&#12434;&#32622;&#12369;&#12394;&#12356;&#12392;Mega Starmie ex&#12408;&#36914;&#21270;&#12391;&#12365;&#12394;&#12356;&#12383;&#12417;&#12289;Poffin&#12289;Mega Signal&#12289;Pokegear&#12289;Salvatore&#12391;&#26089;&#12356;&#23637;&#38283;&#12434;&#29401;&#12356;&#12414;&#12377;&#12290;Mega Starmie ex&#12399;&#12513;&#12452;&#12531;&#12450;&#12479;&#12483;&#12459;&#12540;&#12391;&#12377;&#12290;

**Cinderace**  
&#31532;&#20108;&#12398;&#25915;&#25731;&#12503;&#12521;&#12531;&#12391;&#12377;&#12290;Starmie&#12364;&#36933;&#12428;&#12383;&#26178;&#12391;&#12418;&#30436;&#38754;&#12434;&#32173;&#25345;&#12375;&#12289;&#25915;&#25731;&#12486;&#12531;&#12509;&#12434;&#33853;&#12392;&#12375;&#12395;&#12367;&#12367;&#12375;&#12414;&#12377;&#12290;

**Budew**  
&#24207;&#30436;&#12398;&#22952;&#23475;&#24441;&#12391;&#12377;&#12290;Item&#12525;&#12483;&#12463;&#12391;&#30456;&#25163;&#12398;&#21021;&#21205;&#12434;&#36933;&#12425;&#12379;&#12414;&#12377;&#12290;&#12383;&#12384;&#12375;Budew&#21336;&#39438;&#12399;&#36000;&#12369;&#31563;&#12395;&#12418;&#12394;&#12427;&#12383;&#12417;&#12289;&#12456;&#12540;&#12472;&#12455;&#12531;&#12488;&#12399;Budew&#12384;&#12369;&#12391;&#28961;&#39364;&#12395;&#21205;&#12365;&#32154;&#12369;&#12394;&#12356;&#12424;&#12358;&#12395;&#12375;&#12390;&#12356;&#12414;&#12377;&#12290;

**Trainer / Supporter**  
Poffin&#12289;Mega Signal&#12289;Pokegear&#12289;Ultra Ball&#12289;Salvatore&#12391;&#23637;&#38283;&#12434;&#23433;&#23450;&#12373;&#12379;&#12414;&#12377;&#12290;Boss's Orders&#12289;Crushing Hammer&#12289;Wally's Compassion&#12289;Night Stretcher&#12289;Sacred Ash&#12399;&#12289;&#22952;&#23475;&#12420;&#31435;&#12390;&#30452;&#12375;&#12395;&#20351;&#12356;&#12414;&#12377;&#12290;

### &#12371;&#12428;&#12399;&#12393;&#12358;&#12356;&#12358;&#12456;&#12540;&#12472;&#12455;&#12531;&#12488;&#12363;

&#12371;&#12398;&#12456;&#12540;&#12472;&#12455;&#12531;&#12488;&#12399;&#12289;&#12502;&#12521;&#12483;&#12463;&#12508;&#12483;&#12463;&#12473;&#22411;&#12398;&#23398;&#32722;&#12514;&#12487;&#12523;&#12391;&#12399;&#12354;&#12426;&#12414;&#12379;&#12435;&#12290;**&#20844;&#38283;&#24773;&#22577;&#12384;&#12369;&#12434;&#20351;&#12387;&#12390;&#21512;&#27861;&#25163;&#12434;&#25505;&#28857;&#12377;&#12427;&#12523;&#12540;&#12523;&#22411;&#12456;&#12540;&#12472;&#12455;&#12531;&#12488;**&#12391;&#12377;&#12290;

&#20351;&#12358;&#24773;&#22577;&#12399;&#12289;&#33258;&#20998;&#12398;&#25163;&#26413;&#12289;&#20844;&#38283;&#30436;&#38754;&#12289;&#20844;&#38283;&#12373;&#12428;&#12390;&#12356;&#12427;&#30456;&#25163;&#12459;&#12540;&#12489;&#12289;&#29694;&#22312;&#36984;&#12409;&#12427;&#21512;&#27861;&#25163;&#12289;&#23665;&#26413;&#26522;&#25968;&#12289;&#12469;&#12452;&#12489;&#26522;&#25968;&#12289;HP&#12289;&#12456;&#12493;&#12523;&#12462;&#12540;&#12394;&#12393;&#12391;&#12377;&#12290;

&#20351;&#12431;&#12394;&#12356;&#24773;&#22577;&#12399;&#12289;&#30456;&#25163;&#12398;&#38750;&#20844;&#38283;&#25163;&#26413;&#12289;&#38750;&#20844;&#38283;&#12398;&#23665;&#26413;&#38918;&#12289;&#38750;&#20844;&#38283;&#12398;&#12469;&#12452;&#12489;&#20013;&#36523;&#12289;&#26410;&#26469;&#12398;&#12489;&#12525;&#12540;&#12289;&#12522;&#12503;&#12524;&#12452;ID&#12289;&#30456;&#25163;&#21517;&#12394;&#12393;&#12391;&#12377;&#12290;

### &#12393;&#12398;&#12424;&#12358;&#12395;&#21205;&#12367;&#12363;

1. &#12466;&#12540;&#12512;&#38283;&#22987;&#26178;&#12399;&#22266;&#23450;60&#26522;&#12487;&#12483;&#12461;&#12434;&#36820;&#12375;&#12414;&#12377;&#12290;
2. &#34892;&#21205;&#36984;&#25246;&#26178;&#12399;&#12289;Kaggle&#29872;&#22659;&#12363;&#12425;&#28193;&#12373;&#12428;&#12383;&#21512;&#27861;&#25163;&#12384;&#12369;&#12434;&#20505;&#35036;&#12395;&#12375;&#12414;&#12377;&#12290;
3. `skills/universal`&#12289;`skills/deck`&#12289;`skills/matchup` &#12398;&#12523;&#12540;&#12523;&#12434;&#35501;&#12415;&#36796;&#12415;&#12414;&#12377;&#12290;
4. &#21508;&#20505;&#35036;&#12395;&#21152;&#28857;&#12539;&#28187;&#28857;&#12434;&#20184;&#12369;&#12414;&#12377;&#12290;
5. Starmie / Cinderace / Budew&#23554;&#29992;&#12398;&#23433;&#20840;&#12460;&#12540;&#12489;&#12434;&#36861;&#21152;&#12375;&#12414;&#12377;&#12290;
6. &#26368;&#32066;&#12473;&#12467;&#12450;&#12364;&#19968;&#30058;&#39640;&#12356;&#21512;&#27861;&#25163;&#12434;&#36820;&#12375;&#12414;&#12377;&#12290;

### &#20195;&#34920;&#30340;&#12394;&#21028;&#26029;&#12523;&#12540;&#12523;

- &#22522;&#26412;&#30340;&#12395;&#24460;&#25915;&#12434;&#39640;&#12367;&#35413;&#20385;&#12375;&#12414;&#12377;&#12290;Budew&#12398;Item&#12525;&#12483;&#12463;&#12289;Cinderace&#12398;&#21152;&#36895;&#12289;Salvatore&#12363;&#12425;&#12398;&#36914;&#21270;&#25915;&#25731;&#12434;&#26089;&#12367;&#20351;&#12356;&#12420;&#12377;&#12356;&#12383;&#12417;&#12391;&#12377;&#12290;
- &#24207;&#30436;&#12398;&#12510;&#12522;&#12460;&#12531;&#36861;&#21152;&#12489;&#12525;&#12540;&#12399;&#26368;&#22823;&#26522;&#25968;&#12434;&#21462;&#12426;&#12420;&#12377;&#12367;&#12375;&#12414;&#12377;&#12290;&#23637;&#38283;&#26413;&#12434;&#25506;&#12377;&#20385;&#20516;&#12364;&#39640;&#12356;&#12363;&#12425;&#12391;&#12377;&#12290;
- Budew&#21336;&#39438;&#12391;Staryu&#12364;&#12356;&#12394;&#12356;&#26178;&#12289;Mega Signal&#12434;&#28961;&#39364;&#25731;&#12385;&#12375;&#12395;&#12367;&#12367;&#12375;&#12414;&#12377;&#12290;
- &#25915;&#25731;&#12391;&#12365;&#12427;Budew&#12395;&#12399;&#20313;&#20998;&#12394;&#12456;&#12493;&#12523;&#12462;&#12540;&#12434;&#36028;&#12425;&#12378;&#12289;Item&#12525;&#12483;&#12463;&#25915;&#25731;&#12434;&#20778;&#20808;&#12375;&#12414;&#12377;&#12290;
- Damage Wall&#12420;Mist Energy&#12391;&#27490;&#12414;&#12427;&#25915;&#25731;&#12434;&#32368;&#12426;&#36820;&#12373;&#12378;&#12289;Boss&#12289;Hammer&#12289;&#21029;&#25915;&#25731;&#12394;&#12393;&#12434;&#25506;&#12375;&#12414;&#12377;&#12290;
- &#23665;&#26413;&#12364;&#23569;&#12394;&#12356;&#26178;&#12399;&#20313;&#35336;&#12394;&#12489;&#12525;&#12540;&#12434;&#36991;&#12369;&#12414;&#12377;&#12290;
- &#25915;&#25731;&#12391;&#12365;&#12427;&#22580;&#38754;&#12391;&#24847;&#21619;&#12394;&#12367;End&#12375;&#12394;&#12356;&#12424;&#12358;&#12395;&#12375;&#12414;&#12377;&#12290;

### &#19968;&#35328;&#12391;&#35328;&#12358;&#12392;

&#12371;&#12398;&#12487;&#12483;&#12461;&#12399; **Mega Starmie ex&#12391;&#36895;&#12367;&#25915;&#12417;&#12289;Budew&#12391;&#30456;&#25163;&#12398;&#21021;&#21205;&#12434;&#27490;&#12417;&#12289;Cinderace&#12391;&#12486;&#12531;&#12509;&#12434;&#25903;&#12360;&#12427;&#12487;&#12483;&#12461;**&#12391;&#12377;&#12290;  
&#12371;&#12398;&#12456;&#12540;&#12472;&#12455;&#12531;&#12488;&#12399; **&#20844;&#38283;&#24773;&#22577;&#12384;&#12369;&#12434;&#20351;&#12356;&#12289;&#21213;&#12385;&#31563;&#12289;&#20107;&#25925;&#22238;&#36991;&#12289;&#28961;&#39364;&#34892;&#21205;&#12398;&#31105;&#27490;&#12434;&#28857;&#25968;&#21270;&#12375;&#12390;&#21205;&#12367;&#35500;&#26126;&#21487;&#33021;&#12394;AI**&#12391;&#12377;&#12290;

---

<!-- notebook cell 3 -->

## English Explanation

### What deck is this?

This is a **Starmie / Cinderace / Budew** fast-tempo deck. It places Staryu early, evolves into Mega Starmie ex through Mega Signal and Salvatore, uses Cinderace to support attack tempo, and uses Budew to slow the opponent's Item-based setup.

### Actual 60-card deck

| Count | Card ID | Card |
|---:|---:|---|
| 4 | 1030 | Staryu |
| 3 | 1031 | Mega Starmie ex |
| 4 | 666 | Cinderace |
| 1 | 235 | Budew |
| 4 | 1086 | Buddy-Buddy Poffin |
| 4 | 1145 | Mega Signal |
| 4 | 1122 | Pokegear 3.0 |
| 1 | 1121 | Ultra Ball |
| 4 | 1120 | Crushing Hammer |
| 2 | 1097 | Night Stretcher |
| 4 | 1189 | Salvatore |
| 2 | 1182 | Boss's Orders |
| 3 | 1229 | Wally's Compassion |
| 1 | 1225 | Hilda |
| 4 | 1227 | Lillie's Determination |
| 1 | 1129 | Sacred Ash |
| 1 | 1159 | Hero's Cape |
| 9 | 3 | Basic Water Energy |
| 4 | 17 | Ignition Energy |

Total: 60 cards

### Deck plan

- Place Staryu early and evolve into Mega Starmie ex.
- Use Mega Starmie ex to take attack tempo before the opponent stabilizes.
- Use Budew's Item lock to slow Poffin and search-heavy openings.
- Use Cinderace and Ignition Energy to accelerate attack setup.
- Use Boss's Orders and Crushing Hammer to break ready attackers and Energy plans.

### Card roles

**Staryu / Mega Starmie ex**  
This is the main line of the deck. Without Staryu, Mega Starmie ex cannot come online, so Poffin, Mega Signal, Pokegear, and Salvatore are used to reach it quickly. Mega Starmie ex is the main attacker.

**Cinderace**  
Cinderace is the second attack plan. It keeps pressure when Starmie is delayed and helps the deck avoid depending on a single attacker.

**Budew**  
Budew is the early disruption card. Its Item lock slows the opponent's opening. However, solo Budew can also become a losing board state, so the agent avoids wasting turns around dead Budew lines.

**Trainer / Supporter package**  
Poffin, Mega Signal, Pokegear, Ultra Ball, and Salvatore stabilize setup. Boss's Orders, Crushing Hammer, Wally's Compassion, Night Stretcher, and Sacred Ash disrupt the opponent or rebuild the board.

### What kind of agent is this?

This is not a black-box learning policy. It is a **public-information rule-scoring agent** that scores legal actions one by one.

It uses only own hand, public board state, visible opponent cards, legal choices, deck count, prize count, HP, and Energy.

It does not use hidden opponent hand, hidden deck order, hidden prize contents, future draws, replay ID, team names, or out-of-game information.

### How it acts

1. At game start, it returns this fixed 60-card deck.
2. During the game, it only considers legal actions supplied by the Kaggle environment.
3. It loads rules from `skills/universal`, `skills/deck`, and `skills/matchup`.
4. It gives each candidate action positive and negative scores.
5. It adds Starmie / Cinderace / Budew-specific safety guards.
6. It returns the legal action with the highest final score.

### Example rules

- It usually prefers going second, because Budew Item lock, Cinderace acceleration, and Salvatore evolution attacks become available faster.
- It usually takes maximum mulligan bonus draw early, because setup cards matter more than deckout risk at that stage.
- It avoids dead Mega Signal when solo Budew has no Staryu in play.
- It avoids attaching extra Energy to a Budew that can already attack, preferring the Item lock attack.
- It avoids repeating attacks that are blocked by Damage Wall or Mist Energy.
- It avoids extra draw when the deck is low.
- It avoids ending the turn when a meaningful attack is available.

### In one sentence

This deck **attacks quickly with Mega Starmie ex, slows the opponent with Budew, and keeps tempo with Cinderace**.  
This agent **uses only public information and turns practical tactics into explainable action scores**.
