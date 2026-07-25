# Extracted from grifth__ptcg-ai-battle-visualizer.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 1]
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>PTCG AI Battle - 可视化对战界面</title>
<style>
:root {
  --grass: #78c850; --fire: #f08030; --water: #6890f0; --lightning: #f8d030;
  --psychic: #f85888; --fighting: #c03028; --darkness: #705848; --metal: #b8b8d0;
  --dragon: #7038f8; --fairy: #ee99ac; --colorless: #a8a878;
  --bg-dark: #0f1923; --bg-mid: #1a2735; --bg-card: #232f3e;
  --accent: #4fc3f7; --accent2: #ff6b6b; --gold: #ffd700;
  --text: #e8eef3; --text-dim: #8a9ba8; --border: #2d3e50;
}
* { margin: 0; padding: 0; box-sizing: border-box; }
body {
  font-family: 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif;
  background: linear-gradient(135deg, #0a0e14 0%, #0f1923 50%, #14202e 100%);
  color: var(--text); min-height: 100vh; overflow-x: hidden;
}
.header {
  background: linear-gradient(90deg, rgba(15,25,35,0.95), rgba(26,39,53,0.95));
  border-bottom: 2px solid var(--accent); padding: 12px 24px;
  display: flex; align-items: center; justify-content: space-between;
  position: sticky; top: 0; z-index: 100; backdrop-filter: blur(10px);
  box-shadow: 0 4px 20px rgba(0,0,0,0.5);
}
.header-left { display: flex; align-items: center; gap: 16px; }
.logo {
  font-size: 22px; font-weight: 800;
  background: linear-gradient(90deg, var(--accent), var(--gold));
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; letter-spacing: 1px;
}
.turn-badge {
  background: rgba(79,195,247,0.15); border: 1px solid var(--accent);
  border-radius: 20px; padding: 4px 16px; font-size: 13px; font-weight: 600;
}
.turn-badge.active { background: rgba(255,107,107,0.15); border-color: var(--accent2); }
.header-right { display: flex; gap: 10px; align-items: center; }
.btn {
  background: var(--bg-card); border: 1px solid var(--border); color: var(--text);
  padding: 8px 16px; border-radius: 8px; cursor: pointer; font-size: 13px;
  font-weight: 600; transition: all 0.2s; display: inline-flex; align-items: center; gap: 6px;
}
.btn:hover { background: var(--accent); color: #000; border-color: var(--accent); transform: translateY(-1px); }
.btn:active { transform: translateY(0); }
.btn:disabled { opacity: 0.4; cursor: not-allowed; }
.btn-primary { background: var(--accent); color: #000; border-color: var(--accent); }
.btn-primary:hover { background: #66d4ff; }
.board { display: flex; flex-direction: column; min-height: calc(100vh - 60px); padding: 16px; gap: 8px; padding-bottom: 80px; }
.player-zone {
  background: linear-gradient(180deg, rgba(26,39,53,0.6), rgba(35,47,62,0.4));
  border-radius: 16px; padding: 16px; border: 1px solid var(--border); transition: all 0.3s;
}
.player-zone.active-turn { border-color: var(--accent2); box-shadow: 0 0 30px rgba(255,107,107,0.15); }
.player-zone.opponent { border-top: 3px solid rgba(240,128,48,0.3); }
.player-zone.me { border-bottom: 3px solid rgba(79,195,247,0.3); }
.player-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 12px; }
.player-name { font-size: 16px; font-weight: 700; display: flex; align-items: center; gap: 8px; }
.player-name .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--accent); }
.player-zone.opponent .player-name .dot { background: var(--fire); }
.player-name .turn-indicator { font-size: 11px; background: var(--accent2); color: #fff; padding: 2px 8px; border-radius: 10px; display: none; }
.player-zone.active-turn .turn-indicator { display: inline-block; }
.zone-stats { display: flex; gap: 12px; font-size: 12px; color: var(--text-dim); flex-wrap: wrap; }
.zone-stat { display: flex; align-items: center; gap: 4px; background: rgba(0,0,0,0.3); padding: 4px 10px; border-radius: 6px; }
.zone-stat .icon { font-size: 14px; }
.zone-stat .val { font-weight: 700; color: var(--text); }
.field-row { display: flex; gap: 16px; align-items: flex-start; }
.active-area { flex: 0 0 200px; display: flex; flex-direction: column; align-items: center; gap: 6px; }
.bench-area { flex: 1; display: flex; flex-direction: column; gap: 6px; }
.area-label { font-size: 11px; color: var(--text-dim); text-transform: uppercase; letter-spacing: 1px; font-weight: 600; }
.bench-slots { display: flex; gap: 8px; flex-wrap: wrap; }
.card {
  width: 130px; border-radius: 10px; overflow: hidden; position: relative;
  cursor: pointer; transition: transform 0.2s, box-shadow 0.2s;
  background: var(--bg-card); border: 2px solid var(--border);
}
.card:hover { transform: translateY(-4px) scale(1.03); box-shadow: 0 8px 25px rgba(0,0,0,0.5); z-index: 10; }
.card.small { width: 90px; }
.card-type-bar { height: 6px; width: 100%; }
.card-body { padding: 6px 8px; }
.card-name { font-size: 12px; font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.card.small .card-name { font-size: 10px; }
.pokemon-card .card-top { display: flex; justify-content: space-between; align-items: center; padding: 4px 8px; }
.pokemon-card .type-badge { font-size: 14px; }
.pokemon-card .hp-text { font-size: 11px; font-weight: 700; color: var(--text); }
.pokemon-card .hp-text .max { color: var(--text-dim); font-weight: 400; }
.hp-bar { height: 5px; background: rgba(0,0,0,0.4); border-radius: 3px; overflow: hidden; margin: 2px 8px; }
.hp-bar-fill { height: 100%; border-radius: 3px; transition: width 0.5s ease; }
.hp-bar-fill.high { background: linear-gradient(90deg, #4caf50, #66bb6a); }
.hp-bar-fill.mid { background: linear-gradient(90deg, #ff9800, #ffa726); }
.hp-bar-fill.low { background: linear-gradient(90deg, #f44336, #ef5350); }
.card-attacks { padding: 4px 8px; font-size: 9px; }
.attack-row { display: flex; justify-content: space-between; padding: 1px 0; border-top: 1px solid rgba(255,255,255,0.05); }
.attack-name { color: var(--text-dim); }
.attack-dmg { font-weight: 700; color: var(--gold); }
.field-card-wrapper { position: relative; display: inline-block; }
.energy-row { display: flex; gap: 2px; margin-top: 2px; flex-wrap: wrap; justify-content: center; max-width: 130px; }
.energy-icon { width: 16px; height: 16px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 9px; font-weight: 700; border: 1px solid rgba(255,255,255,0.3); }
.tool-badge { position: absolute; top: -6px; right: -6px; background: var(--gold); color: #000; font-size: 8px; font-weight: 700; padding: 2px 5px; border-radius: 8px; z-index: 5; }
.damage-counter { position: absolute; top: -8px; left: -8px; background: var(--accent2); color: #fff; font-size: 11px; font-weight: 800; width: 24px; height: 24px; border-radius: 50%; display: flex; align-items: center; justify-content: center; border: 2px solid #fff; z-index: 5; box-shadow: 0 2px 6px rgba(0,0,0,0.4); }
.empty-slot { width: 130px; height: 170px; border: 2px dashed var(--border); border-radius: 10px; display: flex; align-items: center; justify-content: center; color: var(--text-dim); font-size: 11px; opacity: 0.4; }
.empty-slot.small { width: 90px; height: 120px; }
.prize-row { display: flex; gap: 4px; flex-wrap: wrap; }
.prize-card { width: 32px; height: 44px; border-radius: 5px; background: linear-gradient(135deg, #1a3a5c, #0d1f30); border: 1px solid var(--accent); display: flex; align-items: center; justify-content: center; font-size: 10px; color: var(--accent); font-weight: 700; }
.prize-card.taken { background: rgba(0,0,0,0.3); border-color: var(--border); color: var(--text-dim); text-decoration: line-through; }
.card-back { width: 45px; height: 63px; border-radius: 6px; background: linear-gradient(135deg, #1a3a5c 0%, #0d1f30 100%); border: 1px solid var(--accent); display: flex; align-items: center; justify-content: center; position: relative; }
.card-back::after { content: 'PTCG'; font-size: 8px; font-weight: 800; color: rgba(79,195,247,0.4); letter-spacing: 1px; }
.center-area { background: linear-gradient(180deg, rgba(0,0,0,0.2), rgba(0,0,0,0.1)); border-radius: 12px; padding: 12px 16px; border: 1px solid var(--border); min-height: 80px; display: flex; align-items: center; gap: 16px; }
.stadium-slot { flex: 0 0 auto; text-align: center; }
.stadium-card { width: 80px; height: 110px; border-radius: 8px; background: linear-gradient(135deg, #3e2723, #1b5e20); border: 2px solid var(--gold); display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 6px; font-size: 9px; text-align: center; cursor: pointer; }
.stadium-card.empty { background: rgba(0,0,0,0.2); border: 2px dashed var(--border); color: var(--text-dim); }
.stadium-label { font-size: 10px; color: var(--text-dim); margin-top: 4px; text-transform: uppercase; letter-spacing: 1px; }
.log-area { flex: 1; max-height: 110px; overflow-y: auto; font-size: 12px; line-height: 1.6; }
.log-entry { padding: 2px 0; border-bottom: 1px solid rgba(255,255,255,0.03); }
.log-entry .turn-tag { font-size: 10px; color: var(--accent); font-weight: 700; margin-right: 6px; }
.log-entry.highlight { color: var(--gold); }
.log-entry.damage { color: var(--accent2); }
.log-entry.system { color: var(--text-dim); font-style: italic; }
.replay-bar { position: fixed; bottom: 0; left: 0; right: 0; background: linear-gradient(180deg, rgba(15,25,35,0.9), rgba(10,14,20,0.98)); border-top: 2px solid var(--accent); padding: 10px 24px; display: flex; align-items: center; justify-content: center; gap: 12px; z-index: 100; backdrop-filter: blur(10px); flex-wrap: wrap; }
.replay-bar .btn { min-width: 44px; justify-content: center; }
.step-info { font-size: 13px; color: var(--text-dim); min-width: 100px; text-align: center; }
.step-info .current { color: var(--accent); font-weight: 700; font-size: 16px; }
.speed-select { background: var(--bg-card); border: 1px solid var(--border); color: var(--text); padding: 6px 10px; border-radius: 8px; font-size: 12px; }
.modal-overlay { position: fixed; inset: 0; background: rgba(0,0,0,0.7); display: none; align-items: center; justify-content: center; z-index: 200; backdrop-filter: blur(4px); }
.modal-overlay.show { display: flex; }
.modal { background: var(--bg-mid); border: 1px solid var(--border); border-radius: 16px; padding: 24px; max-width: 500px; width: 90%; box-shadow: 0 20px 60px rgba(0,0,0,0.6); }
.modal h2 { margin-bottom: 12px; font-size: 18px; }
.modal p { color: var(--text-dim); font-size: 13px; line-height: 1.6; margin-bottom: 8px; }
.modal textarea { width: 100%; height: 120px; background: var(--bg-dark); border: 1px solid var(--border); border-radius: 8px; color: var(--text); padding: 10px; font-family: monospace; font-size: 11px; resize: vertical; }
.modal-actions { display: flex; gap: 10px; justify-content: flex-end; margin-top: 16px; }
.card-detail { background: var(--bg-mid); border: 1px solid var(--border); border-radius: 16px; max-width: 380px; width: 90%; overflow: hidden; }
.card-detail-header { padding: 16px 20px; display: flex; justify-content: space-between; align-items: center; }
.card-detail-close { background: none; border: none; color: var(--text-dim); font-size: 24px; cursor: pointer; }
.card-detail-body { padding: 0 20px 20px; }
.detail-row { display: flex; justify-content: space-between; padding: 6px 0; border-bottom: 1px solid rgba(255,255,255,0.05); font-size: 13px; }
.detail-row .label { color: var(--text-dim); }
.detail-row .value { font-weight: 600; }
.type-GRASS { background: var(--grass); } .type-FIRE { background: var(--fire); } .type-WATER { background: var(--water); }
.type-LIGHTNING { background: var(--lightning); } .type-PSYCHIC { background: var(--psychic); } .type-FIGHTING { background: var(--fighting); }
.type-DARKNESS { background: var(--darkness); } .type-METAL { background: var(--metal); } .type-DRAGON { background: var(--dragon); }
.type-FAIRY { background: var(--fairy); } .type-COLORLESS { background: var(--colorless); }
.energy-GRASS { background: var(--grass); color: #fff; } .energy-FIRE { background: var(--fire); color: #fff; }
.energy-WATER { background: var(--water); color: #fff; } .energy-LIGHTNING { background: var(--lightning); color: #000; }
.energy-PSYCHIC { background: var(--psychic); color: #fff; } .energy-FIGHTING { background: var(--fighting); color: #fff; }
.energy-DARKNESS { background: var(--darkness); color: #fff; } .energy-METAL { background: var(--metal); color: #000; }
.energy-DRAGON { background: var(--dragon); color: #fff; } .energy-FAIRY { background: var(--fairy); color: #fff; }
.energy-COLORLESS { background: var(--colorless); color: #fff; }
.ex-badge { display: inline-block; background: linear-gradient(90deg, var(--gold), #ff9800); color: #000; font-size: 8px; font-weight: 800; padding: 1px 4px; border-radius: 3px; margin-left: 4px; }
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: rgba(0,0,0,0.2); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }
#fileInput { display: none; }
@media (max-width: 900px) {
  .card { width: 100px; } .card.small { width: 70px; }
  .empty-slot { width: 100px; height: 140px; }
  .field-row { flex-direction: column; } .active-area { flex: 1; }
}
</style>
</head>
<body>

<div class="header">
  <div class="header-left">
    <div class="logo">⚔️ PTCG AI Battle Visualizer</div>
    <div class="turn-badge" id="turnBadge">回合 1</div>
  </div>
  <div class="header-right">
    <button class="btn" onclick="document.getElementById('fileInput').click()">📁 加载对战</button>
    <input type="file" id="fileInput" accept=".json" onchange="loadBattleFile(event)">
    <button class="btn" onclick="showHelpModal()">❓ 帮助</button>
    <button class="btn btn-primary" onclick="loadDemo()">🎮 演示</button>
  </div>
</div>

<div class="board" id="board">
  <div class="player-zone opponent" id="opponentZone">
    <div class="player-header">
      <div class="player-name"><span class="dot"></span><span id="opponentName">对手</span><span class="turn-indicator">行动中</span></div>
      <div class="zone-stats" id="opponentStats"></div>
    </div>
    <div class="field-row" id="opponentField"></div>
  </div>
  <div class="center-area" id="centerArea">
    <div class="stadium-slot">
      <div class="stadium-card empty" id="stadiumCard">无场地</div>
      <div class="stadium-label">场地</div>
    </div>
    <div class="log-area" id="logArea">
      <div class="log-entry system">点击「演示」按钮查看示例对战，或「加载对战」导入 JSON 回放文件。</div>
    </div>
  </div>
  <div class="player-zone me" id="meZone">
    <div class="player-header">
      <div class="player-name"><span class="dot"></span><span id="meName">我方</span><span class="turn-indicator">行动中</span></div>
      <div class="zone-stats" id="meStats"></div>
    </div>
    <div class="field-row" id="meField"></div>
  </div>
</div>

<div class="replay-bar">
  <button class="btn" onclick="firstStep()" title="第一步">⏮</button>
  <button class="btn" onclick="prevStep()" title="上一步">◀</button>
  <button class="btn btn-primary" onclick="togglePlay()" id="playBtn" title="播放/暂停">▶</button>
  <button class="btn" onclick="nextStep()" title="下一步">▶</button>
  <button class="btn" onclick="lastStep()" title="最后一步">⏭</button>
  <div class="step-info"><span class="current" id="stepCurrent">0</span> / <span id="stepTotal">0</span></div>
  <select class="speed-select" id="speedSelect">
    <option value="2000">0.5x</option>
    <option value="1000" selected>1x</option>
    <option value="500">2x</option>
    <option value="250">4x</option>
  </select>
</div>

<div class="modal-overlay" id="helpModal">
  <div class="modal">
    <h2>📖 使用说明</h2>
    <p><b>演示模式：</b>点击「演示」加载示例对战回放。</p>
    <p><b>加载对战：</b>导入从 Kaggle 导出的对战 JSON 文件。文件为包含 <code>states</code> 数组的 JSON，每个元素为一回合的完整游戏状态。</p>
    <p><b>回放控制：</b>使用底部控制栏逐步浏览，或自动播放。键盘 ← → 也可切换。</p>
    <p><b>卡牌详情：</b>点击任意卡牌查看详细信息。</p>
    <p style="margin-top:12px;color:var(--accent)"><b>JSON 格式示例：</b></p>
    <textarea readonly id="formatExample"></textarea>
    <div class="modal-actions"><button class="btn btn-primary" onclick="closeModal('helpModal')">关闭</button></div>
  </div>
</div>

<div class="modal-overlay" id="cardDetailModal">
  <div class="card-detail" id="cardDetailContent"></div>
</div>

<script>
const CARD_DB = {
  344: {name:"石居蟹",type:"GRASS",hp:60,stage:0,ex:false,retreat:1,attacks:[{name:"抓",cost:["GRASS"],dmg:20}],weakness:"FIRE",resistance:null},
  345: {name:"岩石堡垒",type:"GRASS",hp:110,stage:1,ex:false,retreat:2,attacks:[{name:"升空剪",cost:["GRASS","COLORLESS","COLORLESS"],dmg:0},{name:"超级剪刀",cost:["GRASS","COLORLESS","COLORLESS"],dmg:120}],weakness:"FIRE",resistance:null,ability:"神秘石宿：不受对手宝可梦ex招式伤害"},
  1147:{name:"巨无霸冰淇淋",cardType:"ITEM",desc:"回复60HP"},
  1159:{name:"英雄披风",cardType:"TOOL",desc:"HP+60"},
  1264:{name:"战斗笼",cardType:"STADIUM",desc:"双方宝可梦撤退费用-1"},
  1212:{name:"厨师",cardType:"SUPPORTER",desc:"回复80HP"},
  1224:{name:"黑连",cardType:"SUPPORTER",desc:"抽2张牌"},
  1086:{name:"伙伴宝芙",cardType:"ITEM",desc:"从牌组放1只基础宝可梦到备战区"},
  1:{name:"草系能量",cardType:"ENERGY",energyType:"GRASS"},
  18:{name:"生长草能量",cardType:"ENERGY",energyType:"GRASS"},
  11:{name:"薄雾能量",cardType:"ENERGY",energyType:"COLORLESS"},
  14:{name:"尖刺能量",cardType:"ENERGY",energyType:"COLORLESS"},
  999:{name:"路卡利欧ex",type:"FIGHTING",hp:210,stage:1,ex:true,retreat:2,attacks:[{name:"格斗冲击",cost:["FIGHTING","FIGHTING","COLORLESS"],dmg:130}],weakness:"PSYCHIC",resistance:null},
  998:{name:"利欧路",type:"FIGHTING",hp:70,stage:0,ex:false,retreat:1,attacks:[{name:"撞击",cost:["FIGHTING"],dmg:20}],weakness:"PSYCHIC",resistance:null},
};
const TYPE_EMOJI={GRASS:"🌿",FIRE:"🔥",WATER:"💧",LIGHTNING:"⚡",PSYCHIC:"🔮",FIGHTING:"👊",DARKNESS:"🌑",METAL:"⚙️",DRAGON:"🐉",FAIRY:"✨",COLORLESS:"⭐"};
const TYPE_LABEL={GRASS:"草",FIRE:"火",WATER:"水",LIGHTNING:"电",PSYCHIC:"超",FIGHTING:"斗",DARKNESS:"恶",METAL:"钢",DRAGON:"龙",FAIRY:"妖",COLORLESS:"无"};

let battleStates=[], currentStep=0, isPlaying=false, playTimer=null;

function generateDemoBattle(){
  function mk(id,hp,en,tools,dmg,pre){const d=CARD_DB[id]||{name:"未知",type:"COLORLESS",hp:hp};return{id,name:d.name,type:d.type,hp:hp-(dmg||0),maxHp:hp,ex:d.ex||false,stage:d.stage||0,energies:en||[],tools:tools||[],preEvolution:pre||[],weakness:d.weakness,resistance:d.resistance,retreatCost:d.retreat||1,attacks:d.attacks||[]};}
  return [
    {turn:1,currentPlayerIndex:0,myIndex:0,supporterPlayed:false,stadium:null,
     players:[
       {name:"我方 (Crustle AI)",deckCount:48,benchMax:5,hand:[344,344,1147,1264,1224,1,1],discard:[],active:[mk(344,60,[],[],0)],bench:[],prize:[1,1,1,1,1,1],prizeTaken:0},
       {name:"对手 (Lucario ex AI)",deckCount:48,benchMax:5,hand:[998,999,998,1,1,1,1],discard:[],active:[mk(998,70,[],[],0)],bench:[],prize:[1,1,1,1,1,1],prizeTaken:0}
     ],
     log:[{turn:1,text:"对战开始！双方各放置1只基础宝可梦。",type:"system"}]},
    {turn:2,currentPlayerIndex:0,myIndex:0,supporterPlayed:false,stadium:null,
     players:[
       {name:"我方 (Crustle AI)",deckCount:47,benchMax:5,hand:[344,1147,1264,1224,1,1086],discard:[],active:[mk(344,60,["GRASS"],[],0)],bench:[mk(344,60,[],[],0)],prize:[1,1,1,1,1,1],prizeTaken:0},
       {name:"对手 (Lucario ex AI)",deckCount:47,benchMax:5,hand:[999,998,1,1,1,1],discard:[],active:[mk(998,70,["FIGHTING"],[],0)],bench:[],prize:[1,1,1,1,1,1],prizeTaken:0}
     ],
     log:[{turn:1,text:"对战开始！",type:"system"},{turn:2,text:"我方：将草系能量附着到石居蟹",type:"normal"},{turn:2,text:"我方：将石居蟹放置到备战区",type:"normal"},{turn:2,text:"对手：将格斗能量附着到利欧路",type:"normal"}]},
    {turn:3,currentPlayerIndex:0,myIndex:0,supporterPlayed:false,stadium:1264,
     players:[
       {name:"我方 (Crustle AI)",deckCount:46,benchMax:5,hand:[1147,1224,1,1086,345],discard:[],active:[mk(345,110,["GRASS","COLORLESS"],[],0,[{id:344,name:"石居蟹"}])],bench:[mk(344,60,[],[],0)],prize:[1,1,1,1,1,1],prizeTaken:0},
       {name:"对手 (Lucario ex AI)",deckCount:46,benchMax:5,hand:[999,998,1,1,1],discard:[],active:[mk(998,70,["FIGHTING","FIGHTING"],[],0)],bench:[mk(998,70,[],[],0)],prize:[1,1,1,1,1,1],prizeTaken:0}
     ],
     log:[{turn:1,text:"对战开始！",type:"system"},{turn:2,text:"我方：附着草系能量到石居蟹",type:"normal"},{turn:3,text:"我方：石居蟹进化为岩石堡垒！",type:"highlight"},{turn:3,text:"我方：放置场地卡「战斗笼」",type:"highlight"},{turn:3,text:"对手：利欧路使用撞击 → 石居蟹 -20HP",type:"damage"}]},
    {turn:4,currentPlayerIndex:0,myIndex:0,supporterPlayed:true,stadium:1264,
     players:[
       {name:"我方 (Crustle AI)",deckCount:44,benchMax:5,hand:[1147,1086,1,1212],discard:[1224],active:[mk(345,110,["GRASS","COLORLESS","COLORLESS"],[1159],20,[{id:344,name:"石居蟹"}])],bench:[mk(344,60,["GRASS"],[],0),mk(344,60,[],[],0)],prize:[1,1,1,1,1,1],prizeTaken:0},
       {name:"对手 (Lucario ex AI)",deckCount:44,benchMax:5,hand:[999,998,1,1],discard:[],active:[mk(998,70,["FIGHTING","FIGHTING"],[],0)],bench:[mk(998,70,[],[],0)],prize:[1,1,1,1,1,1],prizeTaken:0}
     ],
     log:[{turn:1,text:"对战开始！",type:"system"},{turn:3,text:"我方：石居蟹进化为岩石堡垒！",type:"highlight"},{turn:4,text:"我方：使用黑连抽2张牌",type:"normal"},{turn:4,text:"我方：附着英雄披风到岩石堡垒 (HP+60)",type:"highlight"},{turn:4,text:"我方：岩石堡垒使用「超级剪刀」→ 利欧路 -120HP",type:"damage"},{turn:4,text:"💥 利欧路被击倒！我方获得1张奖励卡",type:"damage"}]},
    {turn:5,currentPlayerIndex:1,myIndex:0,supporterPlayed:false,stadium:1264,
     players:[
       {name:"我方 (Crustle AI)",deckCount:43,benchMax:5,hand:[1147,1086,1,1212,345],discard:[1224],active:[mk(345,170,["GRASS","COLORLESS","COLORLESS"],[1159],20,[{id:344,name:"石居蟹"}])],bench:[mk(344,60,["GRASS"],[],0),mk(344,60,[],[],0)],prize:[1,1,1,1,1],prizeTaken:1},
       {name:"对手 (Lucario ex AI)",deckCount:43,benchMax:5,hand:[998,1,1,1],discard:[998],active:[mk(999,210,["FIGHTING","FIGHTING","COLORLESS"],[],0)],bench:[mk(998,70,[],[],0)],prize:[1,1,1,1,1,1],prizeTaken:0}
     ],
     log:[{turn:4,text:"💥 利欧路被击倒！我方获得1张奖励卡",type:"damage"},{turn:5,text:"对手：派出路卡利欧ex上场",type:"highlight"},{turn:5,text:"对手：路卡利欧ex使用「格斗冲击」→ 岩石堡垒",type:"damage"},{turn:5,text:"🛡️ 神秘石宿生效！ex宝可梦无法对岩石堡垒造成伤害！",type:"highlight"}]},
    {turn:6,currentPlayerIndex:0,myIndex:0,supporterPlayed:true,stadium:1264,
     players:[
       {name:"我方 (Crustle AI)",deckCount:41,benchMax:5,hand:[1147,1,1212,345,1264],discard:[1224,1086],active:[mk(345,170,["GRASS","COLORLESS","COLORLESS"],[1159],20,[{id:344,name:"石居蟹"}])],bench:[mk(345,110,["GRASS","COLORLESS"],[],0,[{id:344,name:"石居蟹"}]),mk(344,60,[],[],0)],prize:[1,1,1,1],prizeTaken:2},
       {name:"对手 (Lucario ex AI)",deckCount:41,benchMax:5,hand:[1,1],discard:[998,999],active:[mk(998,70,[],[],0)],bench:[],prize:[1,1,1,1,1,1],prizeTaken:0}
     ],
     log:[{turn:5,text:"🛡️ 神秘石宿生效！ex宝可梦无法伤害岩石堡垒！",type:"highlight"},{turn:6,text:"我方：使用伙伴宝芙搜索石居蟹到备战区",type:"normal"},{turn:6,text:"我方：备战区石居蟹进化为岩石堡垒",type:"highlight"},{turn:6,text:"我方：岩石堡垒使用「超级剪刀」→ 路卡利欧ex -120HP",type:"damage"},{turn:6,text:"💥 路卡利欧ex被击倒！我方获得2张奖励卡！",type:"damage"}]},
    {turn:7,currentPlayerIndex:0,myIndex:0,supporterPlayed:false,stadium:1264,
     players:[
       {name:"我方 (Crustle AI)",deckCount:40,benchMax:5,hand:[1147,1,1212,345,1264],discard:[1224,1086],active:[mk(345,170,["GRASS","COLORLESS","COLORLESS"],[1159],20,[{id:344,name:"石居蟹"}])],bench:[mk(345,110,["GRASS","COLORLESS"],[],0,[{id:344,name:"石居蟹"}]),mk(344,60,[],[],0)],prize:[1,1],prizeTaken:4},
       {name:"对手 (Lucario ex AI)",deckCount:40,benchMax:5,hand:[1,1],discard:[998,999,998],active:[mk(998,70,[],[],50)],bench:[],prize:[1,1,1,1,1,1],prizeTaken:0}
     ],
     log:[{turn:6,text:"💥 路卡利欧ex被击倒！获得2张奖励卡！",type:"damage"},{turn:7,text:"我方：岩石堡垒使用「超级剪刀」→ 利欧路 -120HP",type:"damage"},{turn:7,text:"💥 利欧路被击倒！获得1张奖励卡！",type:"damage"},{turn:7,text:"🏆 我方收集全部6张奖励卡，获得胜利！",type:"highlight"}]}
  ];
}

function getCardInfo(id){return CARD_DB[id]||{name:"卡牌#"+id,type:"COLORLESS",cardType:"UNKNOWN"};}
function typeClass(t){return"type-"+(t||"COLORLESS");}
function energyClass(t){return"energy-"+(t||"COLORLESS");}
function hpPct(hp,max){return Math.max(0,Math.min(100,(hp/max)*100));}
function hpBarCls(p){return p>60?"high":p>30?"mid":"low";}

function renderEnergyRow(en){
  if(!en||en.length===0)return"";
  return'<div class="energy-row">'+en.map(e=>'<div class="energy-icon '+energyClass(e)+'">'+(TYPE_EMOJI[e]||"⭐")+'</div>').join("")+'</div>';
}

function escCard(card){return JSON.stringify(card).replace(/"/g,'&quot;');}

function renderPokemonCard(p,isSmall){
  if(!p)return"";
  const info=getCardInfo(p.id),type=p.type||info.type||"COLORLESS";
  const hp=p.hp,maxHp=p.maxHp||info.hp||1,pct=hpPct(hp,maxHp),dmg=maxHp-hp;
  const sc=isSmall?"small":"";
  let atk="";
  if(info.attacks&&!isSmall){atk='<div class="card-attacks">';info.attacks.forEach(a=>{const c=(a.cost||[]).map(x=>TYPE_EMOJI[x]||"⭐").join("");atk+='<div class="attack-row"><span class="attack-name">'+c+" "+a.name+'</span><span class="attack-dmg">'+(a.dmg||"")+'</span></div>';});atk+='</div>';}
  const ex=(p.ex||info.ex)?'<span class="ex-badge">EX</span>':"";
  const tools=(p.tools||[]).map(t=>'<div class="tool-badge" title="'+(getCardInfo(t.id).name)+'">🔧</div>').join("");
  const dc=dmg>0?'<div class="damage-counter">'+dmg+'</div>':"";
  const pre=(p.preEvolution&&p.preEvolution.length>0)?'<div style="font-size:8px;color:var(--text-dim);padding:0 8px;">← '+p.preEvolution.map(x=>x.name||getCardInfo(x.id).name).join(", ")+'</div>':"";
  return'<div class="field-card-wrapper" onclick="showCardDetail(\''+escCard(p)+'\')">'+tools+dc+
    '<div class="card pokemon-card '+sc+'"><div class="card-type-bar '+typeClass(type)+'"></div>'+
    '<div class="card-top"><span class="type-badge">'+(TYPE_EMOJI[type]||"⭐")+'</span><span class="hp-text">'+hp+'<span class="max">/'+maxHp+'</span></span></div>'+
    '<div class="card-body"><div class="card-name">'+info.name+ex+'</div></div>'+
    '<div class="hp-bar"><div class="hp-bar-fill '+hpBarCls(pct)+'" style="width:'+pct+'%"></div></div>'+pre+atk+'</div>'+
    renderEnergyRow(p.energies)+'</div>';
}

function renderTrainerCard(card,isSmall){
  const info=getCardInfo(card.id),sc=isSmall?"small":"";
  const tc={ITEM:"var(--accent)",SUPPORTER:"var(--psychic)",STADIUM:"var(--gold)",TOOL:"var(--metal)",ENERGY:"var(--colorless)"};
  const tl={ITEM:"道具",SUPPORTER:"支援者",STADIUM:"场地",TOOL:"道具",ENERGY:"能量"};
  const ct=info.cardType||"TRAINER",color=tc[ct]||"var(--accent)",label=tl[ct]||ct;
  return'<div class="card '+sc+'" onclick="showCardDetail(\''+escCard(card)+'\')"><div class="card-type-bar" style="background:'+color+'"></div>'+
    '<div class="card-body"><div style="font-size:8px;color:'+color+';font-weight:700;text-transform:uppercase;margin-bottom:2px;">'+label+'</div>'+
    '<div class="card-name">'+info.name+'</div>'+(info.desc?'<div style="font-size:8px;color:var(--text-dim);margin-top:2px;line-height:1.3;">'+info.desc+'</div>':"")+'</div></div>';
}

function renderCardBack(){return'<div class="card-back"></div>';}

function renderHand(hand,isMe){
  if(!hand||hand.length===0)return'<span style="color:var(--text-dim);font-size:11px;">无手牌</span>';
  if(!isMe)return hand.map(()=>renderCardBack()).join("");
  return hand.map(id=>{
    const cid=typeof id==="object"?id.id:id;
    const info=getCardInfo(cid);
    const card=typeof id==="object"?id:{id};
    if(["ENERGY","ITEM","SUPPORTER","STADIUM","TOOL","TRAINER"].includes(info.cardType))return renderTrainerCard(card,true);
    return renderPokemonCard({id:card.id,hp:info.hp,maxHp:info.hp,type:info.type,ex:info.ex,energies:[],tools:[],attacks:info.attacks},true);
  }).join("");
}

function renderBench(bench){
  if(!bench||bench.length===0)return'<div class="empty-slot small">备战区空</div>';
  return bench.map(p=>p?renderPokemonCard(p,true):'<div class="empty-slot small"></div>').join("");
}

function renderActive(active){
  if(!active||active.length===0||!active[0])return'<div class="empty-slot">无战斗宝可梦</div>';
  return renderPokemonCard(active[0],false);
}

function renderPrizes(prizes,taken){
  if(!prizes)return"";
  const total=prizes.length+(taken||0);let h="";
  for(let i=0;i<total;i++)h+=i<(taken||0)?'<div class="prize-card taken">✓</div>':'<div class="prize-card">?</div>';
  return h;
}

function renderStats(p){
  return'<div class="zone-stat"><span class="icon">🎴</span>牌组 <span class="val">'+(p.deckCount||0)+'</span></div>'+
    '<div class="zone-stat"><span class="icon">✋</span>手牌 <span class="val">'+(p.hand||[]).length+'</span></div>'+
    '<div class="zone-stat"><span class="icon">🗑️</span>弃牌 <span class="val">'+(p.discard||[]).length+'</span></div>'+
    '<div class="zone-stat"><span class="icon">🏆</span>奖励 <span class="val">'+(p.prizeTaken||0)+'/'+((p.prize||[]).length+(p.prizeTaken||0))+'</span></div>';
}

function renderState(state){
  if(!state)return;
  const badge=document.getElementById("turnBadge");
  badge.textContent="回合 "+state.turn;
  const isMy=state.currentPlayerIndex===state.myIndex;
  badge.classList.toggle("active",!isMy);
  const my=state.players[state.myIndex],opp=state.players[1-state.myIndex];
  document.getElementById("opponentZone").classList.toggle("active-turn",state.currentPlayerIndex!==state.myIndex);
  document.getElementById("meZone").classList.toggle("active-turn",state.currentPlayerIndex===state.myIndex);
  document.getElementById("meName").textContent=my.name||"我方";
  document.getElementById("opponentName").textContent=opp.name||"对手";
  document.getElementById("meStats").innerHTML=renderStats(my);
  document.getElementById("opponentStats").innerHTML=renderStats(opp);
  document.getElementById("opponentField").innerHTML='<div class="active-area"><div class="area-label">战斗位</div>'+renderActive(opp.active)+'</div>'+
    '<div class="bench-area"><div class="area-label">备战区</div><div class="bench-slots">'+renderBench(opp.bench)+'</div>'+
    '<div class="area-label" style="margin-top:8px;">手牌（隐藏）</div><div style="display:flex;gap:3px;flex-wrap:wrap;">'+renderHand(opp.hand,false)+'</div>'+
    '<div class="area-label" style="margin-top:8px;">奖励卡</div><div class="prize-row">'+renderPrizes(opp.prize,opp.prizeTaken)+'</div></div>';
  document.getElementById("meField").innerHTML='<div class="active-area"><div class="area-label">战斗位</div>'+renderActive(my.active)+'</div>'+
    '<div class="bench-area"><div class="area-label">备战区</div><div class="bench-slots">'+renderBench(my.bench)+'</div>'+
    '<div class="area-label" style="margin-top:8px;">手牌</div><div style="display:flex;gap:4px;flex-wrap:wrap;">'+renderHand(my.hand,true)+'</div>'+
    '<div class="area-label" style="margin-top:8px;">奖励卡</div><div class="prize-row">'+renderPrizes(my.prize,my.prizeTaken)+'</div></div>';
  const se=document.getElementById("stadiumCard");
  if(state.stadium){const si=getCardInfo(state.stadium);se.className="stadium-card";se.innerHTML='<div style="font-size:18px;">🏟️</div><div style="font-weight:700;margin-top:4px;">'+si.name+'</div><div style="font-size:8px;color:var(--text-dim);margin-top:2px;">'+(si.desc||"")+'</div>';}
  else{se.className="stadium-card empty";se.innerHTML="无场地";}
  const la=document.getElementById("logArea");
  if(state.log&&state.log.length>0){la.innerHTML=state.log.map(l=>'<div class="log-entry '+(l.type||"normal")+'"><span class="turn-tag">T'+l.turn+'</span>'+l.text+'</div>').join("");la.scrollTop=la.scrollHeight;}
}

function updateStepInfo(){document.getElementById("stepCurrent").textContent=currentStep+1;document.getElementById("stepTotal").textContent=battleStates.length;}
function goToStep(i){if(battleStates.length===0)return;currentStep=Math.max(0,Math.min(battleStates.length-1,i));renderState(battleStates[currentStep]);updateStepInfo();}
function nextStep(){goToStep(currentStep+1);}
function prevStep(){goToStep(currentStep-1);}
function firstStep(){goToStep(0);}
function lastStep(){goToStep(battleStates.length-1);}
function togglePlay(){isPlaying=!isPlaying;const b=document.getElementById("playBtn");if(isPlaying){b.textContent="⏸";playLoop();}else{b.textContent="▶";if(playTimer)clearTimeout(playTimer);}}
function playLoop(){if(!isPlaying)return;if(currentStep>=battleStates.length-1){isPlaying=false;document.getElementById("playBtn").textContent="▶";return;}nextStep();playTimer=setTimeout(playLoop,parseInt(document.getElementById("speedSelect").value));}

function loadBattleFile(event){
  const f=event.target.files[0];if(!f)return;
  const r=new FileReader();
  r.onload=function(e){try{const d=JSON.parse(e.target.result);battleStates=Array.isArray(d)?d:(d.states||[d]);currentStep=0;if(battleStates.length>0)renderState(battleStates[0]);updateStepInfo();}catch(err){alert("加载失败: "+err.message);}};
  r.readAsText(f);event.target.value="";
}

function loadDemo(){battleStates=generateDemoBattle();currentStep=0;renderState(battleStates[0]);updateStepInfo();}

function showHelpModal(){
  document.getElementById("formatExample").value=JSON.stringify({turn:1,currentPlayerIndex:0,myIndex:0,supporterPlayed:false,stadium:null,players:[{name:"我方",deckCount:50,benchMax:5,hand:[344,345,1147],discard:[],active:[{id:344,hp:60,maxHp:60,type:"GRASS",energies:[],tools:[]}],bench:[],prize:[1,1,1,1,1,1],prizeTaken:0}],log:[{turn:1,text:"对战开始",type:"system"}]},null,2);
  document.getElementById("helpModal").classList.add("show");
}
function closeModal(id){document.getElementById(id).classList.remove("show");}

function getTypeBg(t){const c={GRASS:"linear-gradient(90deg,#78c850,#5a9c3c)",FIRE:"linear-gradient(90deg,#f08030,#d06020)",WATER:"linear-gradient(90deg,#6890f0,#5070d0)",LIGHTNING:"linear-gradient(90deg,#f8d030,#e0c020)",PSYCHIC:"linear-gradient(90deg,#f85888,#d04070)",FIGHTING:"linear-gradient(90deg,#c03028,#a02018)",DARKNESS:"linear-gradient(90deg,#705848,#503828)",METAL:"linear-gradient(90deg,#b8b8d0,#9898b0)",DRAGON:"linear-gradient(90deg,#7038f8,#5028d8)",FAIRY:"linear-gradient(90deg,#ee99ac,#d07890)",COLORLESS:"linear-gradient(90deg,#a8a878,#888858)"};return c[t]||c.COLORLESS;}

function showCardDetail(card){
  if(!card){document.getElementById("cardDetailModal").classList.remove("show");return;}
  if(typeof card==="string")card=JSON.parse(card.replace(/&quot;/g,'"'));
  const info=getCardInfo(card.id),type=card.type||info.type||"COLORLESS";
  let h='<div class="card-detail"><div class="card-detail-header" style="background:'+getTypeBg(type)+'"><div><span style="font-size:20px;">'+(TYPE_EMOJI[type]||"⭐")+'</span><span style="font-size:16px;font-weight:700;margin-left:8px;">'+info.name+'</span>'+(card.ex||info.ex?'<span class="ex-badge">EX</span>':"")+'</div><button class="card-detail-close" onclick="closeModal(\'cardDetailModal\')">×</button></div><div class="card-detail-body">';
  if(info.cardType==="ENERGY"){h+='<div class="detail-row"><span class="label">类型</span><span class="value">能量卡</span></div><div class="detail-row"><span class="label">能量属性</span><span class="value">'+(TYPE_LABEL[info.energyType]||info.energyType)+'</span></div>';}
  else if(info.cardType&&info.cardType!=="POKEMON"&&info.cardType!=="UNKNOWN"){const tl={ITEM:"道具",SUPPORTER:"支援者",STADIUM:"场地",TOOL:"宝可梦道具"};h+='<div class="detail-row"><span class="label">类型</span><span class="value">'+(tl[info.cardType]||info.cardType)+'</span></div>';if(info.desc)h+='<div class="detail-row"><span class="label">效果</span><span class="value">'+info.desc+'</span></div>';}
  else{
    h+='<div class="detail-row"><span class="label">属性</span><span class="value">'+(TYPE_EMOJI[type]||"⭐")+" "+(TYPE_LABEL[type]||type)+'</span></div>';
    h+='<div class="detail-row"><span class="label">HP</span><span class="value">'+(card.hp||info.hp)+" / "+(card.maxHp||info.hp)+'</span></div>';
    if(info.stage!==undefined)h+='<div class="detail-row"><span class="label">阶段</span><span class="value">'+(["基础","1阶","2阶"][info.stage]||info.stage)+'</span></div>';
    if(info.weakness)h+='<div class="detail-row"><span class="label">弱点</span><span class="value">'+(TYPE_EMOJI[info.weakness]||"")+" "+(TYPE_LABEL[info.weakness]||info.weakness)+'</span></div>';
    if(info.resistance)h+='<div class="detail-row"><span class="label">抗性</span><span class="value">'+(TYPE_EMOJI[info.resistance]||"")+" "+(TYPE_LABEL[info.resistance]||info.resistance)+'</span></div>';
    h+='<div class="detail-row"><span class="label">撤退费用</span><span class="value">'+(info.retreat||card.retreatCost||1)+'</span></div>';
    if(info.ability)h+='<div class="detail-row"><span class="label">特性</span><span class="value" style="color:var(--gold)">'+info.ability+'</span></div>';
    if(info.attacks&&info.attacks.length>0){h+='<div style="margin-top:8px;font-size:12px;font-weight:700;color:var(--accent);">招式</div>';info.attacks.forEach(a=>{const c=(a.cost||[]).map(x=>TYPE_EMOJI[x]||"⭐").join(" ");h+='<div class="detail-row"><span class="label">'+c+" "+a.name+'</span><span class="value" style="color:var(--gold)">'+(a.dmg||0)+'</span></div>';});}
    if(card.energies&&card.energies.length>0)h+='<div class="detail-row"><span class="label">已附能量</span><span class="value">'+card.energies.map(e=>TYPE_EMOJI[e]||"⭐").join(" ")+'</span></div>';
    if(card.tools&&card.tools.length>0)h+='<div class="detail-row"><span class="label">携带道具</span><span class="value">'+card.tools.map(t=>getCardInfo(t.id).name).join(", ")+'</span></div>';
  }
  h+='</div></div>';
  document.getElementById("cardDetailContent").innerHTML=h;
  document.getElementById("cardDetailModal").classList.add("show");
}

document.querySelectorAll(".modal-overlay").forEach(el=>el.addEventListener("click",function(e){if(e.target===this)this.classList.remove("show");}));
document.addEventListener("keydown",function(e){if(e.target.tagName==="TEXTAREA"||e.target.tagName==="INPUT")return;if(e.key==="ArrowLeft")prevStep();if(e.key==="ArrowRight")nextStep();if(e.key===" "){e.preventDefault();togglePlay();}});

loadDemo();
</script>
</body>
</html>
