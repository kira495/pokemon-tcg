# Extracted from makimakiai__ptcg-public-28-plus-sample-4-roster-update.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
from pathlib import Path
from IPython.display import Image, display
image_matches = sorted(Path('/kaggle/input').glob('**/ptcg-public11-sample4-matchup-matrix-v1.png'))
if not image_matches:
    raise FileNotFoundError('matrix image dataset file was not mounted under /kaggle/input')
display(Image(filename=str(image_matches[0])))

# %% [notebook cell 5]
AGENT_SOURCES = [
  {
    "key": "roman_v7_crustle_lucario",
    "label": "RomanRozen Crustle+Lucario V7 LB960+",
    "source_ref": "romanrozen/strong-start-crustle-lucario-agent-v7-lb-960",
    "url": "https://www.kaggle.com/code/romanrozen/strong-start-crustle-lucario-agent-v7-lb-960"
  },
  {
    "key": "kokinn_lucario_search_915",
    "label": "Kokinnwakashuu public 915+ Lucario search",
    "source_ref": "kokinnwakashuu/ptcg-public-915-lucario-search-baseline",
    "url": "https://www.kaggle.com/code/kokinnwakashuu/ptcg-public-915-lucario-search-baseline"
  },
  {
    "key": "penguin_public_scores_915",
    "label": "Penguin public scores 915+",
    "source_ref": "penguin069/public-scores-915",
    "url": "https://www.kaggle.com/code/penguin069/public-scores-915"
  },
  {
    "key": "alyce_lucario_v2_bot",
    "label": "Alyce Lucario Deck V2 bot",
    "source_ref": "alycemiki/lucario-deck-v2-play-like-a-bot",
    "url": "https://www.kaggle.com/code/alycemiki/lucario-deck-v2-play-like-a-bot"
  },
  {
    "key": "yaroslav_lucario_v2_crustle_aware",
    "label": "Yaroslav Mega Lucario V2 crustle-aware",
    "source_ref": "yaroslavkholmirzayev/mega-lucario-v2-crustle-aware-best-submit",
    "url": "https://www.kaggle.com/code/yaroslavkholmirzayev/mega-lucario-v2-crustle-aware-best-submit"
  },
  {
    "key": "kacchan_lucario_anti_wall",
    "label": "Kacchan Crustle-aware Mega Lucario anti-wall",
    "source_ref": "kacchanwriting/crustle-aware-mega-lucario-ex-anti-wall",
    "url": "https://www.kaggle.com/code/kacchanwriting/crustle-aware-mega-lucario-ex-anti-wall"
  },
  {
    "key": "biohack_day2_new",
    "label": "Biohack44 Beating the Day-2 new",
    "source_ref": "biohack44/beating-the-day-2-new",
    "url": "https://www.kaggle.com/code/biohack44/beating-the-day-2-new"
  },
  {
    "key": "makthanithin_1084_5_baseline",
    "label": "Makthanithin 1084.5 baseline",
    "source_ref": "makthanithin/pokemon-tcg-ai-battle-1084-5-baseline",
    "url": "https://www.kaggle.com/code/makthanithin/pokemon-tcg-ai-battle-1084-5-baseline"
  },
  {
    "key": "seokjeongeum_strong_start_psychic_v8",
    "label": "Seokjeongeum Strong Start Psychic Anti-Meta V8",
    "source_ref": "seokjeongeum/strong-start-psychic-anti-meta-v8-lb-1100",
    "url": "https://www.kaggle.com/code/seokjeongeum/strong-start-psychic-anti-meta-v8-lb-1100"
  },
  {
    "key": "seokjeongeum_strong_start_baseline_v10",
    "label": "Seokjeongeum Strong Start Baseline Agent V10",
    "source_ref": "seokjeongeum/strong-start-baseline-agent-v10-lb-950",
    "url": "https://www.kaggle.com/code/seokjeongeum/strong-start-baseline-agent-v10-lb-950"
  },
  {
    "key": "pixiux_mega_lucario_ex_v63",
    "label": "Pixiux Mega Lucario ex v63",
    "source_ref": "pixiux/ptcg-mega-lucario-ex-v63",
    "url": "https://www.kaggle.com/code/pixiux/ptcg-mega-lucario-ex-v63"
  },
  {
    "key": "seokjeongeum_crustle_tusk_lo_1208",
    "label": "Seokjeongeum Crustle/Tusk LibraryOut 1208",
    "source_ref": "seokjeongeum/max-elo-1208-libraryout-w-crustle-great-tusk",
    "url": "https://www.kaggle.com/code/seokjeongeum/max-elo-1208-libraryout-w-crustle-great-tusk"
  },
  {
    "key": "makthanithin_mega_lucario_v62",
    "label": "Makthanithin Mega Lucario ex v62",
    "source_ref": "makthanithin/ptcg-mega-lucario-ex-v62",
    "url": "https://www.kaggle.com/code/makthanithin/ptcg-mega-lucario-ex-v62"
  },
  {
    "key": "pilkwang_lucario_alakazam",
    "label": "Pilkwang Lucario & Alakazam",
    "source_ref": "pilkwang/pokemon-tcg-lucario-alakazam",
    "url": "https://www.kaggle.com/code/pilkwang/pokemon-tcg-lucario-alakazam"
  },
  {
    "key": "rauffauzanrambe_ptcg_advanced",
    "label": "Rauffauzanrambe PTCG Advanced",
    "source_ref": "rauffauzanrambe/pokemon-ai-battle-best-ptcg-advanced",
    "url": "https://www.kaggle.com/code/rauffauzanrambe/pokemon-ai-battle-best-ptcg-advanced"
  },
  {
    "key": "rv1922_ai_battle_challenge",
    "label": "RV1922 AI Battle Challenge",
    "source_ref": "rv1922/ai-battle-challenge",
    "url": "https://www.kaggle.com/code/rv1922/ai-battle-challenge"
  },
  {
    "key": "plamen06_pokemon_steel",
    "label": "Plamen06 Pokemon Steel",
    "source_ref": "plamen06/pokemon-steel",
    "url": "https://www.kaggle.com/code/plamen06/pokemon-steel"
  },
  {
    "key": "seokjeongeum_pure_dragapult_ex",
    "label": "Seokjeongeum Pure Dragapult ex",
    "source_ref": "seokjeongeum/pure-dragapult-ex-deck",
    "url": "https://www.kaggle.com/code/seokjeongeum/pure-dragapult-ex-deck"
  },
  {
    "key": "seokjeongeum_mega_reinforcement",
    "label": "Seokjeongeum Mega Reinforcement",
    "source_ref": "seokjeongeum/mega-pokemon-reinforcement-ai-battle",
    "url": "https://www.kaggle.com/code/seokjeongeum/mega-pokemon-reinforcement-ai-battle"
  },
  {
    "key": "aman5153684_crustle_aware_fighting",
    "label": "Aman5153684 Crustle-aware Fighting",
    "source_ref": "aman5153684/a-crustle-aware-fighting-agent",
    "url": "https://www.kaggle.com/code/aman5153684/a-crustle-aware-fighting-agent"
  },
  {
    "key": "ryotasueyoshi_alakazam_best5",
    "label": "Ryotasueyoshi Alakazam Best 5th",
    "source_ref": "ryotasueyoshi/rule-based-not-psychic-alakazam-best-5th",
    "url": "https://www.kaggle.com/code/ryotasueyoshi/rule-based-not-psychic-alakazam-best-5th"
  },
  {
    "key": "yaminh_ai_challenge",
    "label": "Yaminh Pokemon Company AI Challenge",
    "source_ref": "yaminh/the-pokemon-company-ai-challenge",
    "url": "https://www.kaggle.com/code/yaminh/the-pokemon-company-ai-challenge"
  },
  {
    "key": "biohack44_meta_snapshot_20260707",
    "label": "Biohack44 Meta Snapshot 2026-07-07",
    "source_ref": "biohack44/pok-mon-tcg-ai-battle-meta-snapshot-07-july",
    "url": "https://www.kaggle.com/code/biohack44/pok-mon-tcg-ai-battle-meta-snapshot-07-july"
  },
  {
    "key": "lucifer19_battlecore_compact",
    "label": "Lucifer19 BattleCore Compact Agent",
    "source_ref": "lucifer19/battlecore-compact-agent",
    "url": "https://www.kaggle.com/code/lucifer19/battlecore-compact-agent"
  },
  {
    "key": "pilkwang_meta_snapshot_20260708",
    "label": "Pilkwang Meta Snapshot 2026-07-08",
    "source_ref": "pilkwang/pok-mon-tcg-ai-battle-meta-snapshot-08-july",
    "url": "https://www.kaggle.com/code/pilkwang/pok-mon-tcg-ai-battle-meta-snapshot-08-july"
  },
  {
    "key": "llccqq624_crustle_attackfix_v1",
    "label": "LLCCQQ624 Meta A Crustle AttackFix V1",
    "source_ref": "llccqq624/ptcg-meta-a-crustle-attackfix-v1",
    "url": "https://www.kaggle.com/code/llccqq624/ptcg-meta-a-crustle-attackfix-v1"
  },
  {
    "key": "romanrozen_strong_start_baseline_v10_20260709",
    "label": "RomanRozen Strong Start Baseline V10 2026-07-09",
    "source_ref": "romanrozen/strong-start-baseline-agent-v10-lb-950",
    "url": "https://www.kaggle.com/code/romanrozen/strong-start-baseline-agent-v10-lb-950"
  },
  {
    "key": "dedquoc_rule_based_engine",
    "label": "Dedquoc Rule-Based Engine",
    "source_ref": "dedquoc/the-pok-mon-rule-based-engine",
    "url": "https://www.kaggle.com/code/dedquoc/the-pok-mon-rule-based-engine"
  },
  {
    "key": "makthanithin_improved_probabilistic_20260714",
    "label": "Makthanithin Improved Probabilistic Agent 2026-07-14",
    "source_ref": "makthanithin/improved-probabilistic-agent",
    "url": "https://www.kaggle.com/code/makthanithin/improved-probabilistic-agent"
  },
  {
    "key": "ferozahmedds_competition_solution_20260716",
    "label": "FerozAhmedDS Competition Solution 2026-07-16",
    "source_ref": "ferozahmedds/pokemon-tcg-ai-competition-solution",
    "url": "https://www.kaggle.com/code/ferozahmedds/pokemon-tcg-ai-competition-solution"
  },
  {
    "key": "fishcat37_v9_attention_all3d_20260720",
    "label": "Fishcat37 V9 Attention All3D 2026-07-20",
    "source_ref": "fishcat37/ptcg-v9-attention-all3d-end-to-end",
    "url": "https://www.kaggle.com/code/fishcat37/ptcg-v9-attention-all3d-end-to-end"
  },
  {
    "key": "romanrozen_strong_start_baseline_v10_20260721",
    "label": "RomanRozen Strong Start Baseline V10 2026-07-21",
    "source_ref": "romanrozen/strong-start-baseline-agent-v10-lb-950",
    "url": "https://www.kaggle.com/code/romanrozen/strong-start-baseline-agent-v10-lb-950"
  },
  {
    "key": "prvsiyan_field_audited_alakazam_v8_20260722",
    "label": "Prvsiyan Field-Audited Alakazam V8 2026-07-22",
    "source_ref": "prvsiyan/ptcg-ai-battle-field-audited-alakazam-v8",
    "url": "https://www.kaggle.com/code/prvsiyan/ptcg-ai-battle-field-audited-alakazam-v8"
  },
  {
    "key": "maulikgajera_ptcg_agent_20260722",
    "label": "Maulik Gajera PTCG Agent 2026-07-22",
    "source_ref": "maulikgajera/the-pok-mon-ptcg-ai-battle-agent",
    "url": "https://www.kaggle.com/code/maulikgajera/the-pok-mon-ptcg-ai-battle-agent"
  },
  {
    "key": "rahuljiwane_agent_v7_20260722",
    "label": "Rahul Jiwane Agent V7 2026-07-22",
    "source_ref": "rahuljiwane/pokemon-tcg-rahul-jiwane7",
    "url": "https://www.kaggle.com/code/rahuljiwane/pokemon-tcg-rahul-jiwane7"
  },
  {
    "key": "daniilkrasnovvv_conservative_probabilistic_20260722",
    "label": "Daniil Krasnov Conservative Probabilistic Agent 2026-07-22",
    "source_ref": "daniilkrasnovvv/pokemon-conservative-probabilistic-agent",
    "url": "https://www.kaggle.com/code/daniilkrasnovvv/pokemon-conservative-probabilistic-agent"
  },
  {
    "key": "sample_lucario",
    "label": "Official sample Mega Lucario ex",
    "source_ref": "kiyotah/a-sample-rule-based-agent-mega-lucario-ex-deck",
    "url": "https://www.kaggle.com/code/kiyotah/a-sample-rule-based-agent-mega-lucario-ex-deck"
  },
  {
    "key": "sample_dragapult",
    "label": "Official sample Dragapult ex",
    "source_ref": "kiyotah/a-sample-rule-based-agent-dragapult-ex-deck",
    "url": "https://www.kaggle.com/code/kiyotah/a-sample-rule-based-agent-dragapult-ex-deck"
  },
  {
    "key": "sample_iono",
    "label": "Official sample Iono",
    "source_ref": "kiyotah/a-sample-rule-based-agent-iono-s-deck",
    "url": "https://www.kaggle.com/code/kiyotah/a-sample-rule-based-agent-iono-s-deck"
  },
  {
    "key": "sample_abomasnow",
    "label": "Official sample Mega Abomasnow ex",
    "source_ref": "kiyotah/a-sample-rule-based-agent-mega-abomasnow-ex-deck",
    "url": "https://www.kaggle.com/code/kiyotah/a-sample-rule-based-agent-mega-abomasnow-ex-deck"
  },
  {
    "key": "nursrijan_advanced_heuristic_planning_20260723",
    "label": "Nur Srijan Advanced Heuristic Planning 2026-07-23",
    "source_ref": "nursrijan/pok-mon-tcg-advanced-heuristic-planning-agent",
    "url": "https://www.kaggle.com/code/nursrijan/pok-mon-tcg-advanced-heuristic-planning-agent"
  },
  {
    "key": "prvsiyan_control_v11_meta_portfolio_20260723",
    "label": "Prvsiyan Control V11 Meta Portfolio 2026-07-23",
    "source_ref": "prvsiyan/ptcg-ai-battle-control-v11-meta-portfolio",
    "url": "https://www.kaggle.com/code/prvsiyan/ptcg-ai-battle-control-v11-meta-portfolio"
  },
  {
    "key": "prvsiyan_search_audited_alakazam_v9_20260723",
    "label": "Prvsiyan Search-Audited Alakazam V9 2026-07-23",
    "source_ref": "prvsiyan/ptcg-ai-battle-search-audited-alakazam-v9",
    "url": "https://www.kaggle.com/code/prvsiyan/ptcg-ai-battle-search-audited-alakazam-v9"
  },
  {
    "key": "prvsiyan_search_audited_alakazam_v10_20260723",
    "label": "Prvsiyan Search-Audited Alakazam V10 2026-07-23",
    "source_ref": "prvsiyan/ptcg-ai-battle-search-audited-alakazam-v10",
    "url": "https://www.kaggle.com/code/prvsiyan/ptcg-ai-battle-search-audited-alakazam-v10"
  },
  {
    "key": "prvsiyan_search_audited_alakazam_v12_20260723",
    "label": "Prvsiyan Search-Audited Alakazam V12 2026-07-23",
    "source_ref": "prvsiyan/ptcg-ai-battle-search-audited-alakazam-v12",
    "url": "https://www.kaggle.com/code/prvsiyan/ptcg-ai-battle-search-audited-alakazam-v12"
  },
  {
    "key": "prvsiyan_rmy_grimmsnarl_replay_hybrid_v1_20260723",
    "label": "Prvsiyan Rmy Grimmsnarl Replay Hybrid V1 2026-07-23",
    "source_ref": "prvsiyan/ptcg-rmy-grimmsnarl-replay-hybrid-v1",
    "url": "https://www.kaggle.com/code/prvsiyan/ptcg-rmy-grimmsnarl-replay-hybrid-v1"
  },
  {
    "key": "prvsiyan_rocket_replay_clone_20260723",
    "label": "Prvsiyan Rocket Replay Clone 2026-07-23",
    "source_ref": "prvsiyan/ptcg-rocket-replay-clone-public-0722",
    "url": "https://www.kaggle.com/code/prvsiyan/ptcg-rocket-replay-clone-public-0722"
  },
  {
    "key": "prvsiyan_tusk_crustle_terrakion_v1_20260723",
    "label": "Prvsiyan Tusk Crustle Terrakion V1 2026-07-23",
    "source_ref": "prvsiyan/ptcg-tusk-crustle-terrakion-v1-public",
    "url": "https://www.kaggle.com/code/prvsiyan/ptcg-tusk-crustle-terrakion-v1-public"
  },
  {
    "key": "raunakdey07_advanced_heuristic_20260723",
    "label": "Raunak Dey Advanced Heuristic 2026-07-23",
    "source_ref": "raunakdey07/pok-mon-tcg-advanced-heuristic-agent",
    "url": "https://www.kaggle.com/code/raunakdey07/pok-mon-tcg-advanced-heuristic-agent"
  }
]

# %% [notebook cell 6]
import pandas as pd

agent_sources = pd.DataFrame(AGENT_SOURCES)
agent_sources
