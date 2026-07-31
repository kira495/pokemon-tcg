# Pokémon TCG AI Battle — Discord strategy intelligence

## Scope and reliability

- This is a July 2026 evidence snapshot, not a current implementation
  inventory. References to "our current approaches" mean the approaches being
  compared when the report was generated. See
  [the current future path](../strategic_agent_future_path.md) for live project
  priorities.
- Analyzed **819 unique text messages** from **3 files scanned**; duplicate JSON/JSONL copies were removed.
- Participants represented: **87**.
- This is an evidence miner, not proof of causality. Leaderboard results are self-reported and the corpus may be incomplete.
- Evidence labels: **measured self-report** (first-person + numeric metric), **self-report**, **community observation**, **hypothesis**, and **question**.

## Bottom line

The corpus favors a **hybrid, evaluation-heavy direction**: keep a strong deck-specific heuristic baseline; replace rigid action priorities with state-conditioned turn-plan scoring; bootstrap learning with deck-matched replays/rules; then use self-play/PPO against a rolling matchup curriculum. The clearest engineering risks are leaderboard noise, missing card identity/effect information, stale-meta BC, and search cost.

## 1. What appears to work and produce results

### Specialized heuristics plus deck selection were the strongest early baseline

Multiple participants attributed the early top leaderboard to deck-tuned, rule-based agents. This is partly consensus/speculation, but it is supported by several self-reported 900–1000+ heuristic results.

**Implication for us:** Keep a strong deterministic baseline and treat deck/policy pairing as one optimization problem, not two independent choices.

- **[msg 584] Taichi Akiyama** (measured self report, Wednesday, 8 July 2026 at 7:44 AM): “I am curious to know how many people participating are actually using a RL-based model vs heuristic AI as well. I've gotten a RL based model up to ~900 +/- 100 points per submission, but I have no idea how that stacks up against heuristic vs RL-based models.” Metrics: score_or_elo: 900 +/- 100 points.
- **[msg 548] Chris K** (self report, Friday, 3 July 2026 at 7:23 AM): “Running a similar way just opposite direction 😂 . First week I spent on a 1 turn look ahead heuristic model to lock in the deck and base tactics for the agent. Reducing the variance in scoring to ensure the structure was solid. Then going to implement a decision matrix based off the replay logs curated over the week. Hoping to see some major gains”
- **[msg 585] YS Lam** (self report, Wednesday, 8 July 2026 at 7:45 AM): “It's the opposite for me LOL. I've managed to get a heuristic-based agent to around 900+ on my latest submission, but it drops off pretty quickly after the first 10–20 matches. It's currently hovering around 700, so I'm also trying to figure out where the ceiling is for heuristics before RL starts to have a clear advantage.”
- **[msg 590] Master-Zero1** (hypothesis, Wednesday, 8 July 2026 at 4:08 PM): “same for me, my best was 937, and i think the heuristics based agent can get to atleast a 1000+ score. If i can manage to get to a 1000, then i will start looking for RL (although i have no idea about it 😭 )”
- **[msg 412] Vedant A.** (hypothesis, Sunday, 21 June 2026 at 10:13 PM): “my MCTS solution can’t crack 1000 but yea wonder if heuristic based would do much better”

### The most credible direction is staged: rules or BC bootstrap, then self-play/PPO

Participants repeatedly propose rules-first or BC-first systems that transition into self-play or reinforcement learning, rather than expecting an uninitialized learner to discover competent play immediately. This is a recurring design pattern, not yet a demonstrated winning recipe in the dump.

**Implication for us:** Use rules/BC to create competent initial trajectories, then optimize context-dependent decisions with self-play against a matchup curriculum.

- **[msg 811] Ryan Rumble** (self report, Wednesday, 22 July 2026 at 10:14 PM): “I haven't reached a ceiling on PPO training (my elo is incredibly low). The plan currently is train on BC to have a starting agent -> selfplay against other popular decks in the top10% of the leaderboard. If I do not have data for a deck, I create a simple rules-based policy myself (I play PTCG so I know the general strategy) , or do PPO with an agent that…”
- **[msg 766] Ryan Rumble** (self report, Monday, 20 July 2026 at 8:28 PM): “IDK much, assuming your BC training was with a popular deck like Alakazam or Crustle. I've tried BC training to train a 'generalist' but it's not working very well with my deck that isn't sharing many cards with the decks in the replays. Have you tried changing your reward structure or switching to self-play? In a handful of Orbit Wars and other 'game' Kagg…”
- **[msg 548] Chris K** (self report, Friday, 3 July 2026 at 7:23 AM): “Running a similar way just opposite direction 😂 . First week I spent on a 1 turn look ahead heuristic model to lock in the deck and base tactics for the agent. Reducing the variance in scoring to ensure the structure was solid. Then going to implement a decision matrix based off the replay logs curated over the week. Hoping to see some major gains”
- **[msg 585] YS Lam** (self report, Wednesday, 8 July 2026 at 7:45 AM): “It's the opposite for me LOL. I've managed to get a heuristic-based agent to around 900+ on my latest submission, but it drops off pretty quickly after the first 10–20 matches. It's currently hovering around 700, so I'm also trying to figure out where the ceiling is for heuristics before RL starts to have a clear advantage.”

### Fast local evaluation is a competitive capability, not just infrastructure

Successful iteration stories emphasize local battles, replay review, simulation speedups, and repeated controlled comparisons.

**Implication for us:** Prioritize throughput and reproducibility before adding a more complex policy; every model change needs enough games to beat variance.

- **[msg 543] Evan Kim** (measured self report, Thursday, 2 July 2026 at 11:08 PM): “Day 2 for me... played like 100 games on the leaderboard and floating around 300-500 😆 , optimized my local simulation times down 100x from hours to minutes so i can iterate faster. My poor laptop only has 8 cores unfortunately but that should be fine for now. , developing good theories on what actually matters as the optimization metric , developing a deck…” Metrics: score_range: 300-500; speed: 100x; compute: 8 cores.
- **[msg 510] Chris K** (self report, Tuesday, 30 June 2026 at 4:38 PM): “i started doing something similar myself i also download the replays and curate the logs for benchmarking and reviews. been useful. watching replays is super helpful. Thank you for the tips”
- **[msg 371] Anthony Ellis** (community observation, Sunday, 21 June 2026 at 7:45 AM): “Instead best measure of your progress is being able to consistently improve win rates in sets of like 100 against different decks locally”

### Contextual turn-level planning is a promising upgrade over isolated action priorities

Participants report ceilings from scoring only the immediate choice and move toward a full-turn matrix, one-turn lookahead, or decision matrix.

**Implication for us:** Replace a rigid lexicographic action key with a scorer over candidate turn plans, while retaining hard legality/safety constraints.

- **[msg 547] Richard McCrae** (measured self report, Friday, 3 July 2026 at 7:22 AM): “Yes, exactly what i am doing. Ive focused this week mostly on my system's architecture, less on improving my agent. i want as many skills/parameters to be deck agnostic. in that way i can step from my simple starmie/cinderace deck into more complicated decks, building upon previous training and blunder corrections. Using a scoring for just the immediate dec…” Metrics: score_range: 800-900.
- **[msg 548] Chris K** (self report, Friday, 3 July 2026 at 7:23 AM): “Running a similar way just opposite direction 😂 . First week I spent on a 1 turn look ahead heuristic model to lock in the deck and base tactics for the agent. Reducing the variance in scoring to ensure the structure was solid. Then going to implement a decision matrix based off the replay logs curated over the week. Hoping to see some major gains”

### Training and evaluation against the actual ladder archetypes matters

Agents that learn one deck or one replay distribution can regress when the meta changes; stronger proposals use popular decks and hard matchups as a curriculum.

**Implication for us:** Maintain a rolling opponent suite weighted by current top archetypes, plus adversarial counters and older metas to prevent forgetting.

- **[msg 774] Orion** (measured self report, Tuesday, 21 July 2026 at 11:27 AM): “i tried bc before during alakazam meta (7/10 player in top 10 play that spoon-creature) and can reach to top 10 but regressive to top 50 after 3-4 days after new meta arrives” Metrics: rank: top 10, top 50.
- **[msg 776] Orion** (measured self report, Tuesday, 21 July 2026 at 11:31 AM): “also the meta above 1000 elo is difference than the below one, i submitted my agent twice, one can get over 1080 elo easily, the others just stuck around 800” Metrics: score_or_elo: 1000 elo, 1080 elo.
- **[msg 811] Ryan Rumble** (self report, Wednesday, 22 July 2026 at 10:14 PM): “I haven't reached a ceiling on PPO training (my elo is incredibly low). The plan currently is train on BC to have a starting agent -> selfplay against other popular decks in the top10% of the leaderboard. If I do not have data for a deck, I create a simple rules-based policy myself (I play PTCG so I know the general strategy) , or do PPO with an agent that…”
- **[msg 708] peeta pit** (self report, Wednesday, 15 July 2026 at 7:34 PM): “depends on how you want to approach the project. before just diving in pick an archetype you want to run, I would advise that you look at the top 10 users replays and see what types of archetypes they run.” Metrics: rank: top 10.

## 2. What appears to underperform

### Naive RL commonly underperformed competent heuristics

Several participants report RL being substantially worse than simple heuristics, especially before representation, reward, and data issues were solved.

**Implication for us:** Do not use leaderboard score as the first RL debugging signal; first prove learning on small decks, fixed opponent suites, and targeted tactical tests.

- **[msg 584] Taichi Akiyama** (measured self report, Wednesday, 8 July 2026 at 7:44 AM): “I am curious to know how many people participating are actually using a RL-based model vs heuristic AI as well. I've gotten a RL based model up to ~900 +/- 100 points per submission, but I have no idea how that stacks up against heuristic vs RL-based models.” Metrics: score_or_elo: 900 +/- 100 points.
- **[msg 432] Bryan Wade** (measured self report, Monday, 22 June 2026 at 10:40 PM): “Anyone have any luck on an actual RL model? I can get a heuristics model up to 800 ELO, but RL is way worse.” Metrics: score_or_elo: 800 ELO.
- **[msg 586] Taichi Akiyama** (self report, Wednesday, 8 July 2026 at 7:54 AM): “To go back to your original question, it'll be very obvious after the first few iterations that an RL-based approach is not straight-forward, at least it sure as heck wasn't for me as someone who hadn't touched anything ML related in a decade+, so if you want to build one, I would start asap so you hit the pitfalls early. The good thing is that you can cont…”
- **[msg 542] Patrick Graham** (hypothesis, Thursday, 2 July 2026 at 10:22 PM): “I tried some RL with very few naive parameters but was still really poor performing. I feel like the way to go is to iterate on rules, building up a longer and longer list of parameters and ways the parameters can interact with eachother with reasonable defaults chosen that get things to behave well enough so you're eliminating misplays. The idea would be t…”

### Immediate scoring and manual priority systems show a ceiling

Manual priorities can produce a useful baseline, but reports describe difficulty improving them and a plateau around 800–900 when scoring only the current choice.

**Implication for us:** Keep priority tuples as features or fallback rules, not the final policy. Add state-conditioned interactions and plan-level evaluation.

- **[msg 547] Richard McCrae** (measured self report, Friday, 3 July 2026 at 7:22 AM): “Yes, exactly what i am doing. Ive focused this week mostly on my system's architecture, less on improving my agent. i want as many skills/parameters to be deck agnostic. in that way i can step from my simple starmie/cinderace deck into more complicated decks, building upon previous training and blunder corrections. Using a scoring for just the immediate dec…” Metrics: score_range: 800-900.
- **[msg 347] Philip Wallis** (question, Saturday, 20 June 2026 at 10:59 AM): “Are y'all implementing any kind of RL/mcts on this? I can't seem to improve my performance compared to a regular agent with manual priorities”

### Deep MCTS is constrained by branching, stochasticity, and CPU budget

Reports cite massive trees, changing random worlds, CPU-only execution, and significant time consumption even at modest depth.

**Implication for us:** Prefer bounded tactical search with learned/heuristic pruning and caching over generic deep MCTS at every decision.

- **[msg 490] Gregory Poist** (self report, Friday, 26 June 2026 at 2:08 AM): “I've done exactly one ladder submission so far - learned that the pytorch device is "cpu", and that my 100 deep MCTS consumed ~20% of the 600 "seconds" allotted in a 216 turn (long) game.”
- **[msg 498] Tommy Mancino** (self report, Sunday, 28 June 2026 at 10:48 PM): “The RLVR is a tough angle here, as is using AlphaGo-style MCTS-type plays, given the massive trees available. I have a network implementation that can do OK, but not great. I am more interested in the strategy contest than in doing well in the arena game, but both are interesting. Starting at the beginning, I am crafting a value function around the win cond…”
- **[msg 347] Philip Wallis** (question, Saturday, 20 June 2026 at 10:59 AM): “Are y'all implementing any kind of RL/mcts on this? I can't seem to improve my performance compared to a regular agent with manual priorities”

### Behavior cloning fails when deck/card distributions do not match

A generalist cloned from popular replay decks may not transfer to a deck sharing few cards, and BC-only agents can regress as the ladder meta changes.

**Implication for us:** BC data must be conditioned on deck/archetype and followed by on-policy self-play; track out-of-distribution cards and matchups explicitly.

- **[msg 766] Ryan Rumble** (self report, Monday, 20 July 2026 at 8:28 PM): “IDK much, assuming your BC training was with a popular deck like Alakazam or Crustle. I've tried BC training to train a 'generalist' but it's not working very well with my deck that isn't sharing many cards with the decks in the replays. Have you tried changing your reward structure or switching to self-play? In a handful of Orbit Wars and other 'game' Kagg…”
- **[msg 774] Orion** (measured self report, Tuesday, 21 July 2026 at 11:27 AM): “i tried bc before during alakazam meta (7/10 player in top 10 play that spoon-creature) and can reach to top 10 but regressive to top 50 after 3-4 days after new meta arrives” Metrics: rank: top 10, top 50.
- **[msg 801] Ryan Rumble** (self report, Wednesday, 22 July 2026 at 11:59 AM): “(my best agent is ~200 rank, so careful trusting me lol) My understanding is BC just teaches your agent to copy a good bot - in theory, it will never surpass the agents it is trying to mimic/copy. Other training like PPO is required. If you don't have 'forward-based' thinking, your bot will have a harder time in these imperfect-information games.”

### A policy cannot learn distinctions that its observation encoding erases

One concrete failure rewarded the correct supporter choice while the network only saw a generic 'Supporter card', not which supporter it selected.

**Implication for us:** Audit observability before reward tuning: encode card identity, effect semantics, ownership, zones, and relevant history.

- **[msg 783] Ryan Rumble** (self report, Tuesday, 21 July 2026 at 7:45 PM): “Had my reward set correctly on whether my agent used one supporter or the other, but I didn't set up my agent to actually know if it was choosing the correct supporter or not. 🤦”

## 3. Repeated facts and learned truths

### Leaderboard score is extremely noisy for model selection

Identical submissions were reported hundreds of Elo apart, sometimes spanning roughly 670–1100 or much more. Early matchmaking can lock copies into different rating regions.

**Implication for us:** Use paired duplicate submissions only as a noise diagnostic. Select agents from local confidence intervals across a fixed opponent panel.

- **[msg 367] djschmit** (measured self report, Sunday, 21 June 2026 at 7:28 AM): “Has anyone ran into the issue where leaderboard scoring is inconsistent? I submitted the exact same agent twice a few hours apart (41 vs 52 episodes so far), and one is at a score of 763 while the other is at a score of 941.” Metrics: score_or_elo: score of 763, score of 941.
- **[msg 548] Chris K** (self report, Friday, 3 July 2026 at 7:23 AM): “Running a similar way just opposite direction 😂 . First week I spent on a 1 turn look ahead heuristic model to lock in the deck and base tactics for the agent. Reducing the variance in scoring to ensure the structure was solid. Then going to implement a decision matrix based off the replay logs curated over the week. Hoping to see some major gains”
- **[msg 441] djschmit** (measured self report, Tuesday, 23 June 2026 at 3:50 AM): “to add to this, I just submitted two identical agents (submission ids 53957772 and 53957319). After two hours of play one has a score of 1082.8 and the other 637.3 🙃” Metrics: score_or_elo: score of 1082.8.
- **[msg 738] Julian** (hypothesis, Thursday, 16 July 2026 at 2:49 AM): “i submitted the exact same agent twice, and one hit 1100 and the other is stuck at around 900. i think it depends on your luck in the early matchups below 800”

### The ladder behaves like multiple matchup strata

Participants observe different metas above and below roughly 1000 Elo and describe difficulty escaping lower-rating matchup pools after a bad start.

**Implication for us:** Evaluate separately against lower-ladder exploit decks and upper-ladder meta decks; one aggregate win rate can hide the transition failure.

- **[msg 776] Orion** (measured self report, Tuesday, 21 July 2026 at 11:31 AM): “also the meta above 1000 elo is difference than the below one, i submitted my agent twice, one can get over 1080 elo easily, the others just stuck around 800” Metrics: score_or_elo: 1000 elo, 1080 elo.
- **[msg 352] Joey Kerper** (self report, Saturday, 20 June 2026 at 11:19 AM): “yeah definitely. I found there also becomes weird moments where you get “innovation locked”. Particularly during the second/third day, the lower leaderboard and upper leaderboard were using 2 different meta decks. I could beat one but not the other so (since you could only matchmake people close to you on the leaderboard) it was RNG of who i was facing to g…”
- **[msg 738] Julian** (hypothesis, Thursday, 16 July 2026 at 2:49 AM): “i submitted the exact same agent twice, and one hit 1100 and the other is stuck at around 900. i think it depends on your luck in the early matchups below 800”

### The competition meta differs from the historical human meta

Reported ladder leaders favored archetypes such as Grimmsnarl, Alakazam, Archaludon, and at times Crustle, rather than simply reproducing the expected human Dragapult meta.

**Implication for us:** Derive the opponent distribution from current replays, not human tournament intuition alone.

- **[msg 615] Taichi Akiyama** (self report, Monday, 13 July 2026 at 4:08 AM): “I talked with someone who has done really well at the PTCG world championships about this particular competition + the leaderboard, and he hasn't gotten around to inspecting the actual gameplay of the top agents to see if they're all playing optimally or not, but has indicated that he was surprised by the leaderboard archetypes that dominate the ladder (Mar…”
- **[msg 766] Ryan Rumble** (self report, Monday, 20 July 2026 at 8:28 PM): “IDK much, assuming your BC training was with a popular deck like Alakazam or Crustle. I've tried BC training to train a 'generalist' but it's not working very well with my deck that isn't sharing many cards with the decks in the replays. Have you tried changing your reward structure or switching to self-play? In a handful of Orbit Wars and other 'game' Kagg…”
- **[msg 774] Orion** (measured self report, Tuesday, 21 July 2026 at 11:27 AM): “i tried bc before during alakazam meta (7/10 player in top 10 play that spoon-creature) and can reach to top 10 but regressive to top 50 after 3-4 days after new meta arrives” Metrics: rank: top 10, top 50.
- **[msg 810] Ryan Rumble** (self report, Wednesday, 22 July 2026 at 10:11 PM): “Haven't tried a transformer yet, mostly because I haven't learned about them. Feels like I don't have enough [good] replay data yet to use one, yet..? For tokenizing, there's 1268 cards so I convert it to a 16-dim vector cause that's what everyone online seemed to pick for ~1000 item lists. I slap that on the end of the 64-dim for playable moves. I am doing…”

### Replay availability enables BC, telemetry, and opponent-suite construction

Participants note downloadable leaderboard replays and daily top-episode exports, while also encountering rate limits when collecting too aggressively.

**Implication for us:** Build a cached, rate-limited replay ingestion pipeline with provenance, deck labels, and temporal splits.

- **[msg 141] thekaggleator** (self report, Wednesday, 17 June 2026 at 2:32 AM): “You can download replay files from other teams from the Leaderboard, and we will enable a daily episode export of the top rated episodes (to help BC/RL/IL). This will be posted in the competition forums.”
- **[msg 522] Chris K** (community observation, Wednesday, 1 July 2026 at 7:42 PM): “ill share when done if interested but making a data curation script today, it parses, cleans, organizes the replay logs for several telemetry points into a clean csv. in regards to the matches ingested. aimed to help refine both deck and agent strategy The Energy Velocity Index (EVI), 2. The Prize Map Correlation, 3. The Bench-Lock Congestion Factor, 4. The…”
- **[msg 510] Chris K** (self report, Tuesday, 30 June 2026 at 4:38 PM): “i started doing something similar myself i also download the replays and curate the logs for benchmarking and reviews. been useful. watching replays is super helpful. Thank you for the tips”
- **[msg 523] Evan Kim** (self report, Wednesday, 1 July 2026 at 10:06 PM): “ack. I got rate limited after trying to downwload too many historical replays from the leaderboard arena games”

### The execution environment makes unbounded search unattractive

The ladder runs on CPU and shares a finite game-time budget; one participant reported depth-100 MCTS consuming about 20% of a long game's allowance.

**Implication for us:** Profile per-decision latency and enforce adaptive search budgets based on tactical importance and remaining game time.

- **[msg 490] Gregory Poist** (self report, Friday, 26 June 2026 at 2:08 AM): “I've done exactly one ladder submission so far - learned that the pytorch device is "cpu", and that my 100 deep MCTS consumed ~20% of the 600 "seconds" allotted in a 216 turn (long) game.”
- **[msg 500] Tommy Mancino** (hypothesis, Monday, 29 June 2026 at 2:47 AM): “Lead players are most likely very tuned to deck construction and heuristic pairing with that, there is in my opinion still insufficient game play data for much more (yet) and the reality is the search time compute is very limited within the game simulator.....”
- **[msg 329] Shirag Maharaj** (question, Friday, 19 June 2026 at 5:54 PM): “what's the game action time limit”
- **[msg 338] Sebastian Lashmet** (question, Saturday, 20 June 2026 at 1:25 AM): “Hey, what is the time limit per agent?”

## 4. Architecture and better-direction insights

### A concrete learned design uses an MLP, LSTM, policy head, and value head

One participant described 776 observations compressed through a 256×256×128 MLP, then a one-layer LSTM feeding policy and value heads.

**Implication for us:** Treat this as an existence proof, not a recipe: recurrent memory fits hidden/history-dependent state, while separate policy/value heads support PPO and search.

- **[msg 804] Ryan Rumble** (measured self report, Wednesday, 22 July 2026 at 12:48 PM): “800k params. (Don’t remember if/how I picked that) Architecture is.. 776 observation numbers, then compressed to 256x256x128 MLP.. and again into a 1 layer LSTM, then the LSTM goes to 2 outputs: a policy head that scores every possible move, a value head that predicts how good the current game state is. Then a decision is returned.” Metrics: compute: 800k params.
- **[msg 810] Ryan Rumble** (self report, Wednesday, 22 July 2026 at 10:11 PM): “Haven't tried a transformer yet, mostly because I haven't learned about them. Feels like I don't have enough [good] replay data yet to use one, yet..? For tokenizing, there's 1268 cards so I convert it to a 16-dim vector cause that's what everyone online seemed to pick for ~1000 item lists. I slap that on the end of the 64-dim for playable moves. I am doing…”
- **[msg 807] Jack p** (question, Wednesday, 22 July 2026 at 2:33 PM): “have you tried other architectures such as transformer? I couldn't get my value head to work (it only has a brier of 0.18) . How are you tokenizing the cards?”

### Card identity and semantics need a first-class representation

Discussed designs embed the ~1,268-card vocabulary and add hand-crafted semantic flags such as gust or information effects.

**Implication for us:** Use learned card embeddings plus structured effect features; do not represent a hand slot without the identity/effect of the occupying card.

- **[msg 810] Ryan Rumble** (self report, Wednesday, 22 July 2026 at 10:11 PM): “Haven't tried a transformer yet, mostly because I haven't learned about them. Feels like I don't have enough [good] replay data yet to use one, yet..? For tokenizing, there's 1268 cards so I convert it to a 16-dim vector cause that's what everyone online seemed to pick for ~1000 item lists. I slap that on the end of the 64-dim for playable moves. I am doing…”
- **[msg 498] Tommy Mancino** (self report, Sunday, 28 June 2026 at 10:48 PM): “The RLVR is a tough angle here, as is using AlphaGo-style MCTS-type plays, given the massive trees available. I have a network implementation that can do OK, but not great. I am more interested in the strategy contest than in doing well in the arena game, but both are interesting. Starting at the beginning, I am crafting a value function around the win cond…”

### Partial observability calls for memory and opponent belief features

Participants discuss retaining information across observations, estimating opponent deck contents, and acting more aggressively when hidden-card evidence permits it.

**Implication for us:** Maintain a recurrent/belief state containing revealed cards, inferred archetype, remaining threats, prize information, and action history.

- **[msg 810] Ryan Rumble** (self report, Wednesday, 22 July 2026 at 10:11 PM): “Haven't tried a transformer yet, mostly because I haven't learned about them. Feels like I don't have enough [good] replay data yet to use one, yet..? For tokenizing, there's 1268 cards so I convert it to a 16-dim vector cause that's what everyone online seemed to pick for ~1000 item lists. I slap that on the end of the 64-dim for playable moves. I am doing…”
- **[msg 804] Ryan Rumble** (measured self report, Wednesday, 22 July 2026 at 12:48 PM): “800k params. (Don’t remember if/how I picked that) Architecture is.. 776 observation numbers, then compressed to 256x256x128 MLP.. and again into a 1 layer LSTM, then the LSTM goes to 2 outputs: a policy head that scores every possible move, a value head that predicts how good the current game state is. Then a decision is returned.” Metrics: compute: 800k params.
- **[msg 148] thekaggleator** (community observation, Wednesday, 17 June 2026 at 2:44 AM): “https://arxiv.org/pdf/2303.04096 is prob the best paper on training models to be good at TCGs (wide game tree, imperfect information, etc.) via RL with limited data. there was a game called Legends of Code and Magic that had a similar competition a few years back that spawned a good amt of research AlphaGo Zero was the big push in this genre of research abo…”
- **[msg 570] Patrick Graham** (hypothesis, Monday, 6 July 2026 at 11:49 PM): “I think this explains it well, your init function sets up the variables that can be used later: https://www.kaggle.com/code/masamikobayashi/prize-card-tracking-1300-starmie I was about to make my own example using Ethan's Typhlosion, remembering the prizes and choosing whether to use redeemable ticket but I think there are already several examples others ha…”

### Separate reusable game skills from deck-specific policy

A participant explicitly focused on deck-agnostic skills/parameters so training and blunder corrections could transfer from simple to complex decks.

**Implication for us:** Use a shared encoder and reusable tactical modules, with deck/archetype conditioning or lightweight deck-specific heads.

- **[msg 547] Richard McCrae** (measured self report, Friday, 3 July 2026 at 7:22 AM): “Yes, exactly what i am doing. Ive focused this week mostly on my system's architecture, less on improving my agent. i want as many skills/parameters to be deck agnostic. in that way i can step from my simple starmie/cinderace deck into more complicated decks, building upon previous training and blunder corrections. Using a scoring for just the immediate dec…” Metrics: score_range: 800-900.
- **[msg 474] djschmit** (self report, Wednesday, 24 June 2026 at 8:06 AM): “I've been able to get two different decks to 900+ with somewhat simple rules-based decision making, but I'm also having trouble getting an RL approach that matches (and hopefully exceeds) their performance.”
- **[msg 371] Anthony Ellis** (community observation, Sunday, 21 June 2026 at 7:45 AM): “Instead best measure of your progress is being able to consistently improve win rates in sets of like 100 against different decks locally”
- **[msg 771] Orion** (community observation, Tuesday, 21 July 2026 at 11:18 AM): “just wondering, how do people learn the strategies for different decks? like through competition or guide to play that on youtube.”

### Value calibration should be measured by game phase and matchup

Participants discuss Brier score and checking value predictions near the final three or five turns, where outcomes should be easier to predict.

**Implication for us:** Track value calibration by horizon, matchup, and prize differential; poor late-game calibration is a clearer bug signal than Elo.

- **[msg 810] Ryan Rumble** (self report, Wednesday, 22 July 2026 at 10:11 PM): “Haven't tried a transformer yet, mostly because I haven't learned about them. Feels like I don't have enough [good] replay data yet to use one, yet..? For tokenizing, there's 1268 cards so I convert it to a 16-dim vector cause that's what everyone online seemed to pick for ~1000 item lists. I slap that on the end of the 64-dim for playable moves. I am doing…”
- **[msg 804] Ryan Rumble** (measured self report, Wednesday, 22 July 2026 at 12:48 PM): “800k params. (Don’t remember if/how I picked that) Architecture is.. 776 observation numbers, then compressed to 256x256x128 MLP.. and again into a 1 layer LSTM, then the LSTM goes to 2 outputs: a policy head that scores every possible move, a value head that predicts how good the current game state is. Then a decision is returned.” Metrics: compute: 800k params.
- **[msg 807] Jack p** (question, Wednesday, 22 July 2026 at 2:33 PM): “have you tried other architectures such as transformer? I couldn't get my value head to work (it only has a brier of 0.18) . How are you tokenizing the cards?”
- **[msg 688] CodeAMANSA** (self report, Tuesday, 14 July 2026 at 6:07 PM): “Hey! Has anyone had any success trying to learn a value function? Is it even possible to get ~90%+ accuracy at predicting game outcomes? Don't need to know how, just a confirmation its possible would be great (before I go insane 😂 ). 😀”

## What higher-performing participants report

This section requires a self-attributed top-50 rank or 900+ score and excludes scores that only appeared while comparing identical submission copies. Claims remain unverified.

| Participant | Best reported result | Strategy topics in their messages |
|---|---:|---|
| Anthony Ellis | top/rank 7 | deck meta matchups, evaluation variance, heuristics rules, reinforcement learning |
| lilishyxf | top/rank 8, score/Elo 940 | deck meta matchups |
| Orion | top/rank 10 | deck meta matchups, evaluation variance |
| MagicTrashBag | top/rank 12 | not classified |
| peeta pit | top/rank 19 | heuristics rules |
| Taichi Akiyama | score/Elo 1050 | reinforcement learning, heuristics rules, deck meta matchups |
| Joey Kerper | score/Elo 1011 | reinforcement learning, deck meta matchups, evaluation variance |

Notable messages from these participants:

- **[msg 290] Anthony Ellis** (measured self report, Thursday, 18 June 2026 at 11:45 PM): “i've given up my 7th spot twice on the leaderboard now so I can test a new model” Metrics: rank: 7th spot.
- **[msg 356] Anthony Ellis** (self report, Saturday, 20 June 2026 at 10:25 PM): “Not only do we have to deal with complex non-linear mechanics but also large luck and deck based variance that could cause RL to over fit quite easily”
- **[msg 305] Anthony Ellis** (self report, Friday, 19 June 2026 at 2:05 AM): “my naive attempts can't beat my heuristic attempts”
- **[msg 556] lilishyxf** (measured self report, Sunday, 5 July 2026 at 1:24 AM): “I still want to know exactly what the game's matching mechanism is. I won all the way to the eighth place and then deliberately got matched with a deck that was strong against mine. As a result, my score dropped to around 940 points. It seems that every time after that, I was always matched with decks that were strong against mine. Every time.” Metrics: score_or_elo: 940 points.
- **[msg 774] Orion** (measured self report, Tuesday, 21 July 2026 at 11:27 AM): “i tried bc before during alakazam meta (7/10 player in top 10 play that spoon-creature) and can reach to top 10 but regressive to top 50 after 3-4 days after new meta arrives” Metrics: rank: top 10, top 50.
- **[msg 776] Orion** (measured self report, Tuesday, 21 July 2026 at 11:31 AM): “also the meta above 1000 elo is difference than the below one, i submitted my agent twice, one can get over 1080 elo easily, the others just stuck around 800” Metrics: score_or_elo: 1000 elo, 1080 elo.
- **[msg 286] MagicTrashBag** (measured self report, Thursday, 18 June 2026 at 11:31 PM): “I managed to reach top 12 without any visual aid” Metrics: rank: top 12.
- **[msg 704] peeta pit** (measured self report, Wednesday, 15 July 2026 at 7:29 PM): “my best submission got me #19/4.9k people” Metrics: rank: #19.
- **[msg 746] peeta pit** (community observation, Thursday, 16 July 2026 at 5:05 PM): “to produce one yourself or by making a very advanced rule based agent”
- **[msg 584] Taichi Akiyama** (measured self report, Wednesday, 8 July 2026 at 7:44 AM): “I am curious to know how many people participating are actually using a RL-based model vs heuristic AI as well. I've gotten a RL based model up to ~900 +/- 100 points per submission, but I have no idea how that stacks up against heuristic vs RL-based models.” Metrics: score_or_elo: 900 +/- 100 points.
- **[msg 586] Taichi Akiyama** (self report, Wednesday, 8 July 2026 at 7:54 AM): “To go back to your original question, it'll be very obvious after the first few iterations that an RL-based approach is not straight-forward, at least it sure as heck wasn't for me as someone who hadn't touched anything ML related in a decade+, so if you want to build one, I would start asap so you hit the pitfalls early. The good thing is that you can cont…”
- **[msg 360] Joey Kerper** (measured self report, Sunday, 21 June 2026 at 6:16 AM): “early in thats what it felt like for me. my first model reached 1011 points then the 2nd, 3rd, and 4th iteration couldn't even break 850 points” Metrics: score_or_elo: 1011 points, 850 points.
- **[msg 352] Joey Kerper** (self report, Saturday, 20 June 2026 at 11:19 AM): “yeah definitely. I found there also becomes weird moments where you get “innovation locked”. Particularly during the second/third day, the lower leaderboard and upper leaderboard were using 2 different meta decks. I could beat one but not the other so (since you could only matchmake people close to you on the leaderboard) it was RNG of who i was facing to g…”
- **[msg 348] Joey Kerper** (self report, Saturday, 20 June 2026 at 11:00 AM): “RL was a dead end for me. Couldn’t get any meaningful improvements in my testing”

## Comparison with our snapshot-era approaches

### lexicographic action keys

**No direct participant mention found.** The closest evidence concerns manual priorities, immediate-decision scoring, one-turn lookahead, and decision matrices.
- **[msg 547] Richard McCrae** (measured self report, Friday, 3 July 2026 at 7:22 AM): “Yes, exactly what i am doing. Ive focused this week mostly on my system's architecture, less on improving my agent. i want as many skills/parameters to be deck agnostic. in that way i can step from my simple starmie/cinderace deck into more complicated decks, building upon previous training and blunder corrections. Using a scoring for just the immediate dec…” Metrics: score_range: 800-900.
- **[msg 548] Chris K** (self report, Friday, 3 July 2026 at 7:23 AM): “Running a similar way just opposite direction 😂 . First week I spent on a 1 turn look ahead heuristic model to lock in the deck and base tactics for the agent. Reducing the variance in scoring to ensure the structure was solid. Then going to implement a decision matrix based off the replay logs curated over the week. Hoping to see some major gains”
- **[msg 347] Philip Wallis** (question, Saturday, 20 June 2026 at 10:59 AM): “Are y'all implementing any kind of RL/mcts on this? I can't seem to improve my performance compared to a regular agent with manual priorities”
- **[msg 592] Gregory Poist** (community observation, Wednesday, 8 July 2026 at 9:27 PM): “take a look at the sample rule-based agents pinned at https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/code”
- **[msg 746] peeta pit** (community observation, Thursday, 16 July 2026 at 5:05 PM): “to produce one yourself or by making a very advanced rule based agent”

### priority tuples

**No direct participant mention found.** The closest evidence concerns manual priorities, immediate-decision scoring, one-turn lookahead, and decision matrices.
- **[msg 547] Richard McCrae** (measured self report, Friday, 3 July 2026 at 7:22 AM): “Yes, exactly what i am doing. Ive focused this week mostly on my system's architecture, less on improving my agent. i want as many skills/parameters to be deck agnostic. in that way i can step from my simple starmie/cinderace deck into more complicated decks, building upon previous training and blunder corrections. Using a scoring for just the immediate dec…” Metrics: score_range: 800-900.
- **[msg 548] Chris K** (self report, Friday, 3 July 2026 at 7:23 AM): “Running a similar way just opposite direction 😂 . First week I spent on a 1 turn look ahead heuristic model to lock in the deck and base tactics for the agent. Reducing the variance in scoring to ensure the structure was solid. Then going to implement a decision matrix based off the replay logs curated over the week. Hoping to see some major gains”
- **[msg 347] Philip Wallis** (question, Saturday, 20 June 2026 at 10:59 AM): “Are y'all implementing any kind of RL/mcts on this? I can't seem to improve my performance compared to a regular agent with manual priorities”
- **[msg 592] Gregory Poist** (community observation, Wednesday, 8 July 2026 at 9:27 PM): “take a look at the sample rule-based agents pinned at https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/code”
- **[msg 746] peeta pit** (community observation, Thursday, 16 July 2026 at 5:05 PM): “to produce one yourself or by making a very advanced rule based agent”

## Recommended experiment backlog

### P0 — Build a deterministic local evaluation league

Run every candidate against a fixed panel of popular archetypes, hard counters, and prior champions. Report confidence intervals and per-matchup win rates; never promote an agent from one leaderboard score.

Evidence: msg 367, msg 548, msg 776, msg 352, msg 543, msg 510.

### P0 — Turn the snapshot-era priority tuples into features, not the final decision rule

Enumerate candidate turn plans, apply hard constraints, then score plans with state-conditioned features. This preserves the useful rules while allowing interactions that a lexicographic key cannot express.

Evidence: msg 547, msg 347, msg 548.

### P1 — Create a hybrid training curriculum

Bootstrap from rules and deck-matched BC, then self-play/PPO against a rolling mixture of top archetypes, counters, and older champions.

Evidence: msg 811, msg 766, msg 774, msg 776.

### P1 — Audit the observation representation before reward tuning

Verify that the model can distinguish exact cards, effects, zones, ownership, revealed history, and opponent-deck evidence. Add learned card embeddings and structured effect flags.

Evidence: msg 783, msg 810, msg 498, msg 804.

### P1 — Use recurrent policy/value learning with calibration diagnostics

A shared encoder plus memory, policy head, and value head is a sensible baseline. Track value calibration by game phase and matchup before trusting the critic for search.

Evidence: msg 804, msg 810.

### P2 — Add bounded tactical search only where it pays

Use heuristics or the policy to prune actions, a value estimate at leaves, caching, and an adaptive time budget. Avoid deep generic MCTS on every move.

Evidence: msg 490, msg 498, msg 500.

### P2 — Continuously ingest and label replays

Cache downloads, label archetype and patch/date, compute matchup telemetry, and preserve temporal splits so training does not silently overfit a stale meta.

Evidence: msg 141, msg 522, msg 615, msg 766.

## Theme coverage

| Theme | Messages | Authors | Positive | Negative | Measured self-reports |
|---|---:|---:|---:|---:|---:|
| deck meta matchups | 123 | 48 | 5 | 7 | 9 |
| reinforcement learning | 51 | 28 | 3 | 7 | 5 |
| replay data | 45 | 29 | 6 | 3 | 0 |
| heuristics rules | 24 | 18 | 2 | 6 | 3 |
| evaluation variance | 21 | 13 | 4 | 1 | 2 |
| mcts search | 13 | 10 | 1 | 2 | 0 |
| representation architecture | 9 | 5 | 2 | 2 | 2 |
| reward value | 9 | 7 | 1 | 2 | 1 |
| self play | 8 | 6 | 2 | 1 | 0 |
| iteration engineering | 7 | 7 | 0 | 1 | 1 |
| behavior cloning | 5 | 2 | 0 | 1 | 0 |
| card identity effects | 5 | 4 | 1 | 1 | 0 |
| opponent belief | 5 | 4 | 1 | 0 | 0 |
| turn planning | 2 | 2 | 1 | 0 | 1 |

## Method

The script deduplicates messages, tags strategy topics with transparent regular-expression lexicons, extracts numeric rank/Elo/compute claims, distinguishes questions and speculation from self-reports, and ranks evidence for predefined decision-relevant hypotheses. The JSON and CSV outputs contain the full ledger so any conclusion can be rechecked or reweighted.
