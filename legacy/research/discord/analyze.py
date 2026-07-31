#!/usr/bin/env python3
"""Mine evidence-backed strategy insights from Pokémon TCG AI Discord dumps.

The analyzer is intentionally deterministic and dependency-free. It does not
pretend that Discord anecdotes prove causality: it labels questions,
self-reports, measured self-reports, community observations, and hypotheses,
then builds a report whose conclusions link back to source messages.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import textwrap
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence


TOPIC_PATTERNS: dict[str, tuple[str, ...]] = {
    "heuristics_rules": (
        r"\bheuristic",
        r"\brule[- ]?based",
        r"\bmanual priorit",
        r"\bpriority (?:key|tuple|list|order)",
        r"\bdecision matrix",
    ),
    "reinforcement_learning": (
        r"\breinforcement learning\b",
        r"\bRL(?:VR)?\b",
        r"\bPPO\b",
        r"\bactor.?critic\b",
        r"\bpolicy head\b",
        r"\bvalue head\b",
    ),
    "behavior_cloning": (
        r"\bbehaviou?r cloning\b",
        r"\bBC training\b",
        r"\bBC-trained\b",
        r"\bimitation learning\b",
    ),
    "self_play": (
        r"\bself[- ]?play\b",
        r"\bself learning\b",
        r"\blocal agents playing each[- ]other\b",
    ),
    "mcts_search": (
        r"\bMCTS\b",
        r"\bmonte carlo\b",
        r"\bsearch tree",
        r"\blookahead\b",
        r"\blook[- ]ahead\b",
        r"\bforward[- ]based\b",
    ),
    "turn_planning": (
        r"\bfull turn matrix\b",
        r"\bplan out a single turn\b",
        r"\bimmediate decision\b",
        r"\bturn cohesively\b",
        r"\b1 turn look",
    ),
    "reward_value": (
        r"\breward (?:function|structure|design|set)",
        r"\bvalue function\b",
        r"\boptimization metric\b",
        r"\bBrier\b",
        r"\bexplained variance\b",
    ),
    "representation_architecture": (
        r"\barchitecture\b",
        r"\bparameters?\b",
        r"\bMLP\b",
        r"\bLSTM\b",
        r"\btransformer\b",
        r"\bembed(?:ding)?\b",
        r"\btokeniz",
        r"\bpolicy head\b",
        r"\bvalue head\b",
        r"\bobservation numbers\b",
    ),
    "card_identity_effects": (
        r"\bcard identity\b",
        r"\bcard (?:id|serial|type|content|text)\b",
        r"\bSupporter card\b",
        r"\bBoss'?s Orders\b",
        r"\bLillie",
        r"\bgust\b",
        r"\bwhat (?:the )?card (?:is|does)\b",
    ),
    "replay_data": (
        r"\breplay",
        r"\btraining data",
        r"\bdataset\b",
        r"\bdata curat",
        r"\btelemetry\b",
        r"\bepisode export\b",
        r"\bdownload.*leaderboard\b",
    ),
    "deck_meta_matchups": (
        r"\bdeck(?:list| building| choice| selector| archetype)?\b",
        r"\bmeta\b",
        r"\bmatchup",
        r"\bhard[- ]counter",
        r"\bAlakazam\b",
        r"\bCrustle\b",
        r"\bDragapult\b",
        r"\bArchaludon\b",
        r"\bGrimmsnarl\b",
        r"\bStarmie\b",
    ),
    "opponent_belief": (
        r"\bopponent'?s deck\b",
        r"\bestimate.*cards\b",
        r"\bimperfect[- ]information\b",
        r"\bhidden information\b",
        r"\bremember.*prize\b",
        r"\bbelief\b",
    ),
    "evaluation_variance": (
        r"\bvariance\b",
        r"\binconsistent\b",
        r"\bidentical agents?\b",
        r"\bexact same agent\b",
        r"\bsame agent twice\b",
        r"\bstabiliz",
        r"\bearly games\b",
        r"\brandom opponent\b",
        r"\bleaderboard.*(?:useless|luck|RNG)\b",
    ),
    "iteration_engineering": (
        r"\blocal simulation",
        r"\biterate faster\b",
        r"\b100x\b",
        r"\bsteps a second\b",
        r"\bCPU\b",
        r"\bcores?\b",
        r"\btime limit\b",
        r"\bseconds allotted\b",
        r"\bsimulation times?\b",
    ),
}

POSITIVE_PATTERNS = (
    r"\b(?:reach|reached|made|get|got|into|hit|peaked?|peeked?)\b.{0,30}\btop\s*#?\d+",
    r"\btop\s*(?:8|10|12|20|25|50|100|400)\b",
    r"\bscore(?:d| of)?\s*(?:around|over|above|~)?\s*(?:9\d\d|1\d{3})\b",
    r"\b(?:elo|points?)\s*(?:of|around|over|above|~|\+/-)?\s*(?:9\d\d|1\d{3})\b",
    r"\b(?:9\d\d|1\d{3})\s*(?:\+/-\s*\d+\s*)?(?:elo|points?|score)\b",
    r"\bseems? to be working\b",
    r"\bimprov(?:e|ed|ement|ing)\b",
    r"\benabled me to get\b",
    r"\bmajor gains?\b",
    r"\bworking well\b",
)

NEGATIVE_PATTERNS = (
    r"\bcan'?t (?:seem to )?(?:improve|crack|beat|get|break)\b",
    r"\bway worse\b",
    r"\bnot working\b",
    r"\bdoesn'?t work\b",
    r"\bfailed\b",
    r"\bhard stuck\b",
    r"\bstuck\b",
    r"\bplateau(?:ed)?\b",
    r"\bdrop(?:s|ped| off)?\b",
    r"\btank(?:ed| hard)?\b",
    r"\bregress(?:ive|ed)?\b",
    r"\bpoor(?:ly)? perform",
    r"\btough angle\b",
    r"\bmassive trees?\b",
    r"\bconsumed\b.{0,30}\b(?:time|seconds|%)\b",
    r"\bhaven'?t broke above\b",
    r"\bno gains?\b",
    r"\bceiling\b",
)

SPECULATION_PATTERNS = (
    r"\bi (?:think|guess|bet|suspect|assume)\b",
    r"\bprobably\b",
    r"\bmost likely\b",
    r"\bseems? like\b",
    r"\bafaik\b",
    r"\bwonder\b",
)

FIRST_PERSON_PATTERNS = (
    r"\bI\b",
    r"\bI'?m\b",
    r"\bI'?ve\b",
    r"\bmy\b",
    r"\bwe\b",
    r"\bour\b",
    r"\bteam is\b",
)

QUESTION_START = re.compile(
    r"^\s*(?:has|have|does|do|did|is|are|can|could|would|what|why|how|anyone)\b",
    re.IGNORECASE,
)

METRIC_PATTERNS: dict[str, str] = {
    "rank": r"(?:#\s*\d+|\btop\s*#?\s*\d+(?!\d)(?!\s*%)|\b\d+(?:st|nd|rd|th)\s+(?:place|spot)|\bsecond place\b)",
    "score_or_elo": (
        r"(?:\b(?:score|elo|rating)\s*(?:of|around|over|above|at|~|is|was)?\s*\d{3,4}(?:\.\d+)?"
        r"|\b\d{3,4}(?:\.\d+)?\s*(?:\+/-\s*\d+\s*)?(?:elo|points?|score|rating)\b)"
    ),
    "win_rate": r"\b\d+(?:\.\d+)?\s*%\b",
    "score_range": r"\b[3-9]\d{2}\s*-\s*[3-9]\d{2}\b",
    "speed": r"\b\d+(?:\.\d+)?\s*x\b|\b\d+\s*steps? a second\b",
    "compute": r"\b\d+\s*(?:seconds?|cores?|params?|parameters?)\b|\b\d+(?:\.\d+)?[kKmM]\s*params?\b",
}


@dataclass
class Message:
    uid: str
    source_file: str
    source_index: int | None
    author: str
    timestamp: str
    content: str
    reply_to_author: str | None = None
    reply_to_index: int | None = None
    topics: list[str] = field(default_factory=list)
    outcome: str = "neutral"
    evidence_type: str = "community_observation"
    metrics: dict[str, list[str]] = field(default_factory=dict)
    score: float = 0.0


@dataclass(frozen=True)
class InsightRule:
    key: str
    section: str
    title: str
    finding: str
    implication: str
    patterns: tuple[str, ...]
    preferred_topics: tuple[str, ...] = ()
    preferred_outcomes: tuple[str, ...] = ()
    max_evidence: int = 4


INSIGHT_RULES: tuple[InsightRule, ...] = (
    InsightRule(
        "specialized_heuristics",
        "working",
        "Specialized heuristics plus deck selection were the strongest early baseline",
        "Multiple participants attributed the early top leaderboard to deck-tuned, rule-based agents. "
        "This is partly consensus/speculation, but it is supported by several self-reported 900–1000+ heuristic results.",
        "Keep a strong deterministic baseline and treat deck/policy pairing as one optimization problem, not two independent choices.",
        (
            r"heuristic",
            r"rule[- ]?based",
            r"manual priorit",
            r"top of the leaderboard",
            r"top decks",
            r"heuristic.{0,100}(?:900|1000|top)",
            r"(?:900|1000).{0,100}(?:heuristic|rule[- ]?based)",
        ),
        ("heuristics_rules", "deck_meta_matchups"),
        ("positive", "mixed"),
        5,
    ),
    InsightRule(
        "hybrid_pipeline",
        "working",
        "The most credible direction is staged: rules or BC bootstrap, then self-play/PPO",
        "Participants repeatedly propose rules-first or BC-first systems that transition into self-play or reinforcement learning, "
        "rather than expecting an uninitialized learner to discover competent play immediately. This is a recurring design pattern, "
        "not yet a demonstrated winning recipe in the dump.",
        "Use rules/BC to create competent initial trajectories, then optimize context-dependent decisions with self-play against a matchup curriculum.",
        (r"start with rules", r"BC.*self[- ]?play", r"self[- ]?play", r"later add RL", r"mix.*RL.*heuristic", r"PPO"),
        ("behavior_cloning", "self_play", "reinforcement_learning", "heuristics_rules"),
    ),
    InsightRule(
        "local_iteration",
        "working",
        "Fast local evaluation is a competitive capability, not just infrastructure",
        "Successful iteration stories emphasize local battles, replay review, simulation speedups, and repeated controlled comparisons.",
        "Prioritize throughput and reproducibility before adding a more complex policy; every model change needs enough games to beat variance.",
        (
            r"local (?:simulation|battle|testing|evaluation)",
            r"100x",
            r"iterate faster",
            r"steps a second",
            r"sets of like 100",
            r"benchmark",
            r"watching replays",
        ),
        ("iteration_engineering", "replay_data"),
        ("positive", "mixed"),
    ),
    InsightRule(
        "turn_level_planning",
        "working",
        "Contextual turn-level planning is a promising upgrade over isolated action priorities",
        "Participants report ceilings from scoring only the immediate choice and move toward a full-turn matrix, one-turn lookahead, or decision matrix.",
        "Replace a rigid lexicographic action key with a scorer over candidate turn plans, while retaining hard legality/safety constraints.",
        (r"immediate decision", r"full turn matrix", r"1 turn look", r"decision matrix", r"single turn cohesively"),
        ("turn_planning", "heuristics_rules"),
    ),
    InsightRule(
        "meta_curriculum",
        "working",
        "Training and evaluation against the actual ladder archetypes matters",
        "Agents that learn one deck or one replay distribution can regress when the meta changes; stronger proposals use popular decks and hard matchups as a curriculum.",
        "Maintain a rolling opponent suite weighted by current top archetypes, plus adversarial counters and older metas to prevent forgetting.",
        (r"popular decks", r"top10%", r"top 10", r"meta", r"matchup", r"hard[- ]counter", r"archetype"),
        ("deck_meta_matchups", "self_play", "behavior_cloning"),
    ),
    InsightRule(
        "naive_rl",
        "underperforming",
        "Naive RL commonly underperformed competent heuristics",
        "Several participants report RL being substantially worse than simple heuristics, especially before representation, reward, and data issues were solved.",
        "Do not use leaderboard score as the first RL debugging signal; first prove learning on small decks, fixed opponent suites, and targeted tactical tests.",
        (r"RL.*worse", r"naive.*beat", r"RL.*poor", r"reinforcement.*tough", r"no idea.*RL", r"RL based model"),
        ("reinforcement_learning",),
        ("negative", "mixed"),
    ),
    InsightRule(
        "immediate_priority_ceiling",
        "underperforming",
        "Immediate scoring and manual priority systems show a ceiling",
        "Manual priorities can produce a useful baseline, but reports describe difficulty improving them and a plateau around 800–900 when scoring only the current choice.",
        "Keep priority tuples as features or fallback rules, not the final policy. Add state-conditioned interactions and plan-level evaluation.",
        (r"manual priorities", r"immediate decision", r"plateaued around 800-900", r"priority", r"heuristic.*hard stuck"),
        ("heuristics_rules", "turn_planning"),
        ("negative", "mixed"),
    ),
    InsightRule(
        "mcts_compute",
        "underperforming",
        "Deep MCTS is constrained by branching, stochasticity, and CPU budget",
        "Reports cite massive trees, changing random worlds, CPU-only execution, and significant time consumption even at modest depth.",
        "Prefer bounded tactical search with learned/heuristic pruning and caching over generic deep MCTS at every decision.",
        (r"MCTS", r"massive trees", r"search.*random", r"100 deep", r"CPU", r"seconds allotted"),
        ("mcts_search", "iteration_engineering"),
        ("negative", "mixed"),
    ),
    InsightRule(
        "bc_mismatch",
        "underperforming",
        "Behavior cloning fails when deck/card distributions do not match",
        "A generalist cloned from popular replay decks may not transfer to a deck sharing few cards, and BC-only agents can regress as the ladder meta changes.",
        "BC data must be conditioned on deck/archetype and followed by on-policy self-play; track out-of-distribution cards and matchups explicitly.",
        (r"BC.*not working", r"BC training.*not", r"doesn'?t.*share", r"regressive", r"copy a good bot", r"never surpass"),
        ("behavior_cloning", "deck_meta_matchups"),
        ("negative", "mixed"),
    ),
    InsightRule(
        "representation_failure",
        "underperforming",
        "A policy cannot learn distinctions that its observation encoding erases",
        "One concrete failure rewarded the correct supporter choice while the network only saw a generic 'Supporter card', not which supporter it selected.",
        "Audit observability before reward tuning: encode card identity, effect semantics, ownership, zones, and relevant history.",
        (r"Supporter card", r"correct supporter", r"actually know", r"card identity", r"what the card is or does"),
        ("card_identity_effects", "representation_architecture"),
        ("negative", "mixed"),
    ),
    InsightRule(
        "leaderboard_noise",
        "facts",
        "Leaderboard score is extremely noisy for model selection",
        "Identical submissions were reported hundreds of Elo apart, sometimes spanning roughly 670–1100 or much more. Early matchmaking can lock copies into different rating regions.",
        "Use paired duplicate submissions only as a noise diagnostic. Select agents from local confidence intervals across a fixed opponent panel.",
        (r"identical", r"exact same agent", r"same agent twice", r"different results", r"670 to 1100", r"variance", r"early games"),
        ("evaluation_variance",),
    ),
    InsightRule(
        "rating_strata",
        "facts",
        "The ladder behaves like multiple matchup strata",
        "Participants observe different metas above and below roughly 1000 Elo and describe difficulty escaping lower-rating matchup pools after a bad start.",
        "Evaluate separately against lower-ladder exploit decks and upper-ladder meta decks; one aggregate win rate can hide the transition failure.",
        (r"above 1000", r"below", r"upper leaderboard", r"lower leaderboard", r"different meta", r"innovation locked"),
        ("evaluation_variance", "deck_meta_matchups"),
    ),
    InsightRule(
        "competition_meta",
        "facts",
        "The competition meta differs from the historical human meta",
        "Reported ladder leaders favored archetypes such as Grimmsnarl, Alakazam, Archaludon, and at times Crustle, rather than simply reproducing the expected human Dragapult meta.",
        "Derive the opponent distribution from current replays, not human tournament intuition alone.",
        (r"Grimmsnarl", r"Alakazam", r"Archaludon", r"Crustle", r"Dragapult", r"human", r"real life"),
        ("deck_meta_matchups",),
    ),
    InsightRule(
        "public_replays",
        "facts",
        "Replay availability enables BC, telemetry, and opponent-suite construction",
        "Participants note downloadable leaderboard replays and daily top-episode exports, while also encountering rate limits when collecting too aggressively.",
        "Build a cached, rate-limited replay ingestion pipeline with provenance, deck labels, and temporal splits.",
        (r"replay files", r"daily episode export", r"download.*replay", r"rate limited", r"data curat", r"telemetry"),
        ("replay_data",),
    ),
    InsightRule(
        "compute_budget",
        "facts",
        "The execution environment makes unbounded search unattractive",
        "The ladder runs on CPU and shares a finite game-time budget; one participant reported depth-100 MCTS consuming about 20% of a long game's allowance.",
        "Profile per-decision latency and enforce adaptive search budgets based on tactical importance and remaining game time.",
        (r"pytorch device.*cpu", r"100 deep MCTS", r"600.*seconds", r"time limit", r"compute.*limited"),
        ("iteration_engineering", "mcts_search"),
    ),
    InsightRule(
        "policy_value_memory",
        "architecture",
        "A concrete learned design uses an MLP, LSTM, policy head, and value head",
        "One participant described 776 observations compressed through a 256×256×128 MLP, then a one-layer LSTM feeding policy and value heads.",
        "Treat this as an existence proof, not a recipe: recurrent memory fits hidden/history-dependent state, while separate policy/value heads support PPO and search.",
        (r"776 observation", r"256x256x128", r"LSTM", r"policy head", r"value head"),
        ("representation_architecture", "reinforcement_learning"),
    ),
    InsightRule(
        "card_embeddings",
        "architecture",
        "Card identity and semantics need a first-class representation",
        "Discussed designs embed the ~1,268-card vocabulary and add hand-crafted semantic flags such as gust or information effects.",
        "Use learned card embeddings plus structured effect features; do not represent a hand slot without the identity/effect of the occupying card.",
        (r"1268 cards", r"16-dim", r"embed", r"card content", r"what the card is or does", r"gust"),
        ("representation_architecture", "card_identity_effects"),
    ),
    InsightRule(
        "belief_history",
        "architecture",
        "Partial observability calls for memory and opponent belief features",
        "Participants discuss retaining information across observations, estimating opponent deck contents, and acting more aggressively when hidden-card evidence permits it.",
        "Maintain a recurrent/belief state containing revealed cards, inferred archetype, remaining threats, prize information, and action history.",
        (r"remember", r"opponent'?s deck", r"estimate.*cards", r"imperfect[- ]information", r"LSTM", r"prize"),
        ("opponent_belief", "representation_architecture"),
    ),
    InsightRule(
        "deck_agnostic_skills",
        "architecture",
        "Separate reusable game skills from deck-specific policy",
        "A participant explicitly focused on deck-agnostic skills/parameters so training and blunder corrections could transfer from simple to complex decks.",
        "Use a shared encoder and reusable tactical modules, with deck/archetype conditioning or lightweight deck-specific heads.",
        (r"deck agnostic", r"building upon previous training", r"skills/parameters", r"different decks"),
        ("representation_architecture", "deck_meta_matchups"),
    ),
    InsightRule(
        "value_calibration",
        "architecture",
        "Value calibration should be measured by game phase and matchup",
        "Participants discuss Brier score and checking value predictions near the final three or five turns, where outcomes should be easier to predict.",
        "Track value calibration by horizon, matchup, and prize differential; poor late-game calibration is a clearer bug signal than Elo.",
        (r"Brier", r"final 3 turns", r"final 5 turns", r"value head", r"predict.*game"),
        ("reward_value", "representation_architecture"),
    ),
)


SECTION_TITLES = {
    "working": "1. What appears to work and produce results",
    "underperforming": "2. What appears to underperform",
    "facts": "3. Repeated facts and learned truths",
    "architecture": "4. Architecture and better-direction insights",
}


def compile_patterns(patterns: Iterable[str]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(pattern, re.IGNORECASE | re.DOTALL) for pattern in patterns)


COMPILED_TOPICS = {
    topic: compile_patterns(patterns) for topic, patterns in TOPIC_PATTERNS.items()
}
COMPILED_POSITIVE = compile_patterns(POSITIVE_PATTERNS)
COMPILED_NEGATIVE = compile_patterns(NEGATIVE_PATTERNS)
COMPILED_SPECULATION = compile_patterns(SPECULATION_PATTERNS)
COMPILED_FIRST_PERSON = compile_patterns(FIRST_PERSON_PATTERNS)
COMPILED_METRICS = {
    name: re.compile(pattern, re.IGNORECASE) for name, pattern in METRIC_PATTERNS.items()
}


def squish(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def quote(text: str, limit: int = 360) -> str:
    clean = squish(text)
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "…"


def matches_any(text: str, patterns: Sequence[re.Pattern[str]]) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def resolve_input_files(paths: Sequence[str]) -> list[Path]:
    files: list[Path] = []
    for value in paths:
        path = Path(value).expanduser()
        if path.is_dir():
            files.extend(sorted(path.rglob("*.json")))
            files.extend(sorted(path.rglob("*.jsonl")))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"Input does not exist: {path}")
    return list(dict.fromkeys(file.resolve() for file in files))


def records_from_file(path: Path) -> list[dict]:
    if path.suffix.lower() == ".jsonl":
        records: list[dict] = []
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if isinstance(value, dict) and "content" in value:
                    records.append(value)
        return records

    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, dict) and isinstance(value.get("messages"), list):
        return [record for record in value["messages"] if isinstance(record, dict)]
    if isinstance(value, list):
        return [record for record in value if isinstance(record, dict)]
    return []


def load_messages(files: Sequence[Path]) -> list[Message]:
    messages: list[Message] = []
    seen: set[tuple[str, str, str]] = set()
    for path in files:
        for fallback_index, record in enumerate(records_from_file(path), 1):
            content = str(record.get("content") or "").strip()
            author = str(record.get("author") or record.get("username") or "Unknown")
            timestamp = str(
                record.get("timestamp_full")
                or record.get("timestamp")
                or record.get("created_at")
                or ""
            )
            if not content:
                continue
            dedupe_key = (author, timestamp, content)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            source_index = record.get("message_index")
            if not isinstance(source_index, int):
                source_index = fallback_index
            reply = record.get("reply_to") if isinstance(record.get("reply_to"), dict) else {}
            uid = f"{path.name}:{source_index}"
            messages.append(
                Message(
                    uid=uid,
                    source_file=str(path),
                    source_index=source_index,
                    author=author,
                    timestamp=timestamp,
                    content=content,
                    reply_to_author=reply.get("author"),
                    reply_to_index=reply.get("message_index"),
                )
            )
    messages.sort(key=lambda message: (message.source_index or 10**12, message.timestamp, message.uid))
    return messages


def classify_message(message: Message) -> None:
    text = message.content
    message.topics = [
        topic
        for topic, patterns in COMPILED_TOPICS.items()
        if matches_any(text, patterns)
    ]

    positive = matches_any(text, COMPILED_POSITIVE)
    negative = matches_any(text, COMPILED_NEGATIVE)
    question = bool(QUESTION_START.search(text)) or (
        text.rstrip().endswith("?") and len(text) < 300
    )
    first_person = matches_any(text, COMPILED_FIRST_PERSON)
    speculation = matches_any(text, COMPILED_SPECULATION)

    message.metrics = {}
    for name, pattern in COMPILED_METRICS.items():
        matches = list(dict.fromkeys(match.group(0) for match in pattern.finditer(text)))
        if matches:
            message.metrics[name] = matches

    if positive and negative:
        message.outcome = "mixed"
    elif positive:
        message.outcome = "positive"
    elif negative:
        message.outcome = "negative"
    elif question and not (first_person and message.metrics):
        message.outcome = "question"
    else:
        message.outcome = "neutral"

    third_party_metric = metric_is_third_party_context(text)

    if question and not (first_person and message.metrics and not third_party_metric):
        message.evidence_type = "question"
    elif speculation:
        message.evidence_type = "hypothesis"
    elif first_person and message.metrics and not third_party_metric:
        message.evidence_type = "measured_self_report"
    elif first_person:
        message.evidence_type = "self_report"
    else:
        message.evidence_type = "community_observation"

    score = 0.5 + 0.55 * len(message.topics)
    score += 1.2 * sum(len(values) for values in message.metrics.values())
    if message.outcome in {"positive", "negative", "mixed"}:
        score += 1.0
    if message.evidence_type == "measured_self_report":
        score += 2.0
    elif message.evidence_type == "self_report":
        score += 0.8
    elif message.evidence_type == "hypothesis":
        score -= 0.5
    elif message.evidence_type == "question":
        score -= 1.5
    if message.reply_to_author:
        score += 0.15
    message.score = round(score, 3)


def classify_messages(messages: Sequence[Message]) -> None:
    for message in messages:
        classify_message(message)


def evidence_for_rule(rule: InsightRule, messages: Sequence[Message]) -> list[Message]:
    patterns = compile_patterns(rule.patterns)
    candidates: list[tuple[float, Message]] = []
    for message in messages:
        pattern_hits = sum(bool(pattern.search(message.content)) for pattern in patterns)
        topic_hits = len(set(message.topics) & set(rule.preferred_topics))
        outcome_hit = message.outcome in rule.preferred_outcomes if rule.preferred_outcomes else True
        # Topic tags improve ranking, but every conclusion must match one of the
        # rule's own evidence patterns to avoid generic topical messages leaking
        # into a more specific claim.
        if not pattern_hits:
            continue
        if rule.preferred_outcomes and not outcome_hit and pattern_hits < 2:
            continue
        local_score = message.score + 1.4 * pattern_hits + 0.8 * topic_hits
        if outcome_hit:
            local_score += 0.7
        candidates.append((local_score, message))

    candidates.sort(key=lambda item: (-item[0], item[1].source_index or 0))
    selected: list[Message] = []
    authors: Counter[str] = Counter()
    for _, message in candidates:
        if authors[message.author] >= 2:
            continue
        selected.append(message)
        authors[message.author] += 1
        if len(selected) >= rule.max_evidence:
            break
    return selected


def metric_is_third_party_context(text: str) -> bool:
    """Return true when a rank-like number describes someone/something else."""
    return bool(
        re.search(
            r"(?:#\s*1\s+deck"
            r"|top\s*#?\s*\d+\s*%"
            r"|top\s*#?\s*\d+\s+(?:users?|teams?|players?|agents?|decks?)"
            r"|(?:look(?:ing)? at|against|copy(?:ing)?|imitat(?:e|ing)|from)"
            r".{0,80}(?:#\s*\d+|top\s*#?\s*\d+)"
            r"|(?:some|other|these|those|all)\s+(?:teams?|users?|players?|approaches?)"
            r".{0,100}(?:#\s*\d+|top\s*#?\s*\d+)"
            r"|all\s+these.{0,100}(?:#\s*\d+|top\s*#?\s*\d+)"
            r"|you(?:'re| are).{0,50}(?:#\s*\d+|top\s*#?\s*\d+))",
            text,
            re.IGNORECASE | re.DOTALL,
        )
    )


def parse_rank_number(text: str) -> int | None:
    candidates: list[int] = []
    for match in re.finditer(
        r"#\s*(\d+)|\btop\s*#?\s*(\d+)(?!\d)(?!\s*%)",
        text,
        re.IGNORECASE,
    ):
        value = int(match.group(1) or match.group(2))
        if 1 <= value <= 10000:
            candidates.append(value)
    ordinals = {
        "first": 1,
        "second": 2,
        "third": 3,
        "fourth": 4,
        "fifth": 5,
        "sixth": 6,
        "seventh": 7,
        "eighth": 8,
        "ninth": 9,
        "tenth": 10,
    }
    for word, value in ordinals.items():
        if re.search(rf"\b{word} place\b", text, re.IGNORECASE):
            candidates.append(value)
    for match in re.finditer(r"\b(\d+)(?:st|nd|rd|th)\s+(?:place|spot)", text, re.IGNORECASE):
        candidates.append(int(match.group(1)))
    for match in re.finditer(
        r"(?:\b(?:averag(?:e|ing)|around|at)\s*|~\s*)(\d+)\s*(?:rank|ranking)\b",
        text,
        re.IGNORECASE,
    ):
        candidates.append(int(match.group(1)))
    return min(candidates) if candidates else None


def parse_score_numbers(text: str) -> list[int]:
    numbers: list[int] = []
    patterns = (
        r"\b(?:score|elo|rating)\s*(?:of|around|over|above|at|~|is|was)?\s*(\d{3,4})",
        r"\b(\d{3,4})\s*(?:\+/-\s*\d+\s*)?(?:elo|points?|score|rating)\b",
        r"\b(?:float(?:ing)?|hover(?:ing)?|stuck|settle(?:d)?|stabiliz(?:e|ed|ing)?)"
        r"(?:\s+\w+){0,3}\s*(?:around|at|~)?\s*(\d{3,4})\b",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            value = int(match.group(1))
            if 200 <= value <= 3000:
                numbers.append(value)
    return numbers


def performance_profiles(messages: Sequence[Message]) -> list[dict]:
    claims_by_author: dict[str, list[tuple[Message, int | None, list[int]]]] = defaultdict(list)
    for message in messages:
        if message.evidence_type not in {"measured_self_report", "self_report"}:
            continue
        if message.outcome == "question":
            continue
        text = message.content
        # Require language that attributes the result to the speaker or their
        # own agent/team. This excludes messages such as "I'm looking at the #1
        # deck" and "train against top10% of the leaderboard."
        self_result = re.search(
            r"\b(?:i|i'm|i've|my|me|we|our|team)\b.{0,140}"
            r"\b(?:reach(?:ed)?|get|got|hit|made|rank(?:ed|ing)?|place|spot|"
            r"stuck|float(?:ing)?|hover(?:ing)?|averag(?:e|ing)|score(?:d)?|elo|"
            r"submission|climb(?:ed)?)\b",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        enabled_me = re.search(
            r"\benabled me to get\b|\bmanaged to (?:reach|get|hit)\b",
            text,
            re.IGNORECASE,
        )
        if not (self_result or enabled_me) or metric_is_third_party_context(text):
            continue
        rank = parse_rank_number(text)
        scores = parse_score_numbers(text)
        if rank is not None or scores:
            claims_by_author[message.author].append((message, rank, scores))

    profiles: list[dict] = []
    for author, claims in claims_by_author.items():
        # Copies of the same submission can produce spectacular but meaningless
        # one-off scores. Keep those claims in the evidence ledger, but do not
        # use them to qualify somebody as a high performer.
        stable_claims = [
            claim
            for claim in claims
            if not re.search(
                r"\b(?:identical agents?|exact same agent|same agent twice|"
                r"submitted two identical|uploaded the original version.{0,80}five times|"
                r"submitted my agent twice)\b",
                claim[0].content,
                re.IGNORECASE | re.DOTALL,
            )
        ]
        if not stable_claims:
            continue
        best_rank = min(
            (rank for _, rank, _ in stable_claims if rank is not None),
            default=None,
        )
        best_score = max(
            (score for _, _, values in stable_claims for score in values),
            default=None,
        )
        if (best_rank is None or best_rank > 50) and (best_score is None or best_score < 900):
            continue
        author_messages = [message for message in messages if message.author == author]
        topic_counts = Counter(topic for message in author_messages for topic in message.topics)
        strategy_topics = [
            topic
            for topic, _ in topic_counts.most_common()
            if topic
            in {
                "heuristics_rules",
                "reinforcement_learning",
                "behavior_cloning",
                "self_play",
                "mcts_search",
                "turn_planning",
                "representation_architecture",
                "deck_meta_matchups",
                "evaluation_variance",
            }
        ][:5]
        notable = sorted(
            (
                message
                for message in author_messages
                if set(message.topics) & set(strategy_topics)
            ),
            key=lambda message: -message.score,
        )[:3]
        profiles.append(
            {
                "author": author,
                "best_rank_claim": best_rank,
                "best_score_claim": best_score,
                "strategy_topics": strategy_topics,
                "claim_messages": [message.uid for message, _, _ in stable_claims[:3]],
                "notable_messages": [message.uid for message in notable],
            }
        )
    profiles.sort(
        key=lambda profile: (
            profile["best_rank_claim"] if profile["best_rank_claim"] is not None else 99999,
            -(profile["best_score_claim"] or 0),
            profile["author"].lower(),
        )
    )
    return profiles


def message_map(messages: Sequence[Message]) -> dict[str, Message]:
    return {message.uid: message for message in messages}


def technique_comparison(
    techniques: Sequence[str], messages: Sequence[Message]
) -> list[dict]:
    results: list[dict] = []
    adjacent_patterns = compile_patterns(
        (
            r"manual priorities",
            r"immediate decision",
            r"priority",
            r"full turn matrix",
            r"decision matrix",
            r"1 turn look",
            r"rule[- ]?based",
        )
    )
    adjacent = sorted(
        (
            message
            for message in messages
            if matches_any(message.content, adjacent_patterns)
        ),
        key=lambda message: -message.score,
    )[:8]

    for technique in techniques:
        words = [
            re.escape(word)
            for word in re.findall(r"[A-Za-z0-9]+", technique.lower())
            if len(word) > 2
        ]
        exact_pattern = re.compile(r".*".join(words), re.IGNORECASE) if words else None
        direct = [
            message
            for message in messages
            if exact_pattern and exact_pattern.search(message.content)
        ]
        results.append(
            {
                "technique": technique,
                "direct_mentions": [message.uid for message in direct],
                "adjacent_evidence": [message.uid for message in adjacent[:5]],
            }
        )
    return results


def theme_stats(messages: Sequence[Message]) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for topic in TOPIC_PATTERNS:
        topic_messages = [message for message in messages if topic in message.topics]
        result[topic] = {
            "messages": len(topic_messages),
            "authors": len({message.author for message in topic_messages}),
            "positive": sum(message.outcome == "positive" for message in topic_messages),
            "negative": sum(message.outcome == "negative" for message in topic_messages),
            "mixed": sum(message.outcome == "mixed" for message in topic_messages),
            "measured_self_reports": sum(
                message.evidence_type == "measured_self_report"
                for message in topic_messages
            ),
        }
    return result


def source_label(message: Message) -> str:
    if message.source_index is not None:
        return f"msg {message.source_index}"
    return message.uid


def markdown_evidence(message: Message) -> str:
    metrics = "; ".join(
        f"{name}: {', '.join(values)}" for name, values in message.metrics.items()
    )
    suffix = f" Metrics: {metrics}." if metrics else ""
    return (
        f"- **[{source_label(message)}] {message.author}** "
        f"({message.evidence_type.replace('_', ' ')}, {message.timestamp}): "
        f"“{quote(message.content)}”{suffix}"
    )


def build_recommendations(rule_results: dict[str, list[Message]]) -> list[dict]:
    def refs(*keys: str) -> list[str]:
        values: list[str] = []
        for key in keys:
            values.extend(message.uid for message in rule_results.get(key, [])[:2])
        return list(dict.fromkeys(values))

    return [
        {
            "priority": "P0",
            "action": "Build a deterministic local evaluation league",
            "details": (
                "Run every candidate against a fixed panel of popular archetypes, hard counters, "
                "and prior champions. Report confidence intervals and per-matchup win rates; never "
                "promote an agent from one leaderboard score."
            ),
            "evidence": refs("leaderboard_noise", "rating_strata", "local_iteration"),
        },
        {
            "priority": "P0",
            "action": "Turn the current priority tuples into features, not the final decision rule",
            "details": (
                "Enumerate candidate turn plans, apply hard constraints, then score plans with "
                "state-conditioned features. This preserves the useful rules while allowing interactions "
                "that a lexicographic key cannot express."
            ),
            "evidence": refs("immediate_priority_ceiling", "turn_level_planning"),
        },
        {
            "priority": "P1",
            "action": "Create a hybrid training curriculum",
            "details": (
                "Bootstrap from rules and deck-matched BC, then self-play/PPO against a rolling mixture "
                "of top archetypes, counters, and older champions."
            ),
            "evidence": refs("hybrid_pipeline", "bc_mismatch", "meta_curriculum"),
        },
        {
            "priority": "P1",
            "action": "Audit the observation representation before reward tuning",
            "details": (
                "Verify that the model can distinguish exact cards, effects, zones, ownership, revealed "
                "history, and opponent-deck evidence. Add learned card embeddings and structured effect flags."
            ),
            "evidence": refs("representation_failure", "card_embeddings", "belief_history"),
        },
        {
            "priority": "P1",
            "action": "Use recurrent policy/value learning with calibration diagnostics",
            "details": (
                "A shared encoder plus memory, policy head, and value head is a sensible baseline. Track "
                "value calibration by game phase and matchup before trusting the critic for search."
            ),
            "evidence": refs("policy_value_memory", "value_calibration"),
        },
        {
            "priority": "P2",
            "action": "Add bounded tactical search only where it pays",
            "details": (
                "Use heuristics or the policy to prune actions, a value estimate at leaves, caching, and an "
                "adaptive time budget. Avoid deep generic MCTS on every move."
            ),
            "evidence": refs("mcts_compute", "compute_budget"),
        },
        {
            "priority": "P2",
            "action": "Continuously ingest and label replays",
            "details": (
                "Cache downloads, label archetype and patch/date, compute matchup telemetry, and preserve "
                "temporal splits so training does not silently overfit a stale meta."
            ),
            "evidence": refs("public_replays", "competition_meta"),
        },
    ]


def render_report(
    messages: Sequence[Message],
    files: Sequence[Path],
    rule_results: dict[str, list[Message]],
    profiles: Sequence[dict],
    comparisons: Sequence[dict],
    stats: dict[str, dict[str, int]],
    recommendations: Sequence[dict],
) -> str:
    by_uid = message_map(messages)
    lines: list[str] = [
        "# Pokémon TCG AI Battle — Discord strategy intelligence",
        "",
        "## Scope and reliability",
        "",
        f"- Analyzed **{len(messages):,} unique text messages** from **{len(files)} files scanned**; "
        "duplicate JSON/JSONL copies were removed.",
        f"- Participants represented: **{len({message.author for message in messages}):,}**.",
        "- This is an evidence miner, not proof of causality. Leaderboard results are self-reported and the corpus may be incomplete.",
        "- Evidence labels: **measured self-report** (first-person + numeric metric), **self-report**, "
        "**community observation**, **hypothesis**, and **question**.",
        "",
        "## Bottom line",
        "",
        "The corpus favors a **hybrid, evaluation-heavy direction**: keep a strong deck-specific heuristic baseline; "
        "replace rigid action priorities with state-conditioned turn-plan scoring; bootstrap learning with deck-matched "
        "replays/rules; then use self-play/PPO against a rolling matchup curriculum. The clearest engineering risks are "
        "leaderboard noise, missing card identity/effect information, stale-meta BC, and search cost.",
        "",
    ]

    rules_by_section: dict[str, list[InsightRule]] = defaultdict(list)
    for rule in INSIGHT_RULES:
        rules_by_section[rule.section].append(rule)

    for section in ("working", "underperforming", "facts", "architecture"):
        lines.extend([f"## {SECTION_TITLES[section]}", ""])
        for rule in rules_by_section[section]:
            evidence = rule_results[rule.key]
            lines.extend(
                [
                    f"### {rule.title}",
                    "",
                    rule.finding,
                    "",
                    f"**Implication for us:** {rule.implication}",
                    "",
                ]
            )
            if evidence:
                lines.extend(markdown_evidence(message) for message in evidence)
            else:
                lines.append("- No matching evidence survived the confidence filters.")
            lines.append("")

    lines.extend(["## What higher-performing participants report", ""])
    if profiles:
        lines.extend(
            [
                "This section requires a self-attributed top-50 rank or 900+ score and excludes scores "
                "that only appeared while comparing identical submission copies. Claims remain unverified.",
                "",
                "| Participant | Best reported result | Strategy topics in their messages |",
                "|---|---:|---|",
            ]
        )
        for profile in profiles[:18]:
            result_parts: list[str] = []
            if profile["best_rank_claim"] is not None:
                result_parts.append(f"top/rank {profile['best_rank_claim']}")
            if profile["best_score_claim"] is not None:
                result_parts.append(f"score/Elo {profile['best_score_claim']}")
            topics = ", ".join(topic.replace("_", " ") for topic in profile["strategy_topics"])
            lines.append(
                f"| {profile['author']} | {', '.join(result_parts)} | {topics or 'not classified'} |"
            )
        lines.append("")
        lines.append("Notable messages from these participants:")
        lines.append("")
        shown: set[str] = set()
        for profile in profiles[:12]:
            ordered_uids = list(
                dict.fromkeys(
                    profile["claim_messages"][:1] + profile["notable_messages"][:2]
                )
            )
            for uid in ordered_uids:
                if uid not in shown and uid in by_uid:
                    lines.append(markdown_evidence(by_uid[uid]))
                    shown.add(uid)
        lines.append("")
    else:
        lines.extend(["No high-performance self-reports were detected.", ""])

    lines.extend(["## Comparison with our current approaches", ""])
    for comparison in comparisons:
        direct = [by_uid[uid] for uid in comparison["direct_mentions"] if uid in by_uid]
        lines.append(f"### {comparison['technique']}")
        lines.append("")
        if direct:
            lines.append(f"Direct mentions found: **{len(direct)}**.")
            lines.extend(markdown_evidence(message) for message in direct[:5])
        else:
            lines.append(
                "**No direct participant mention found.** The closest evidence concerns manual priorities, "
                "immediate-decision scoring, one-turn lookahead, and decision matrices."
            )
            for uid in comparison["adjacent_evidence"]:
                if uid in by_uid:
                    lines.append(markdown_evidence(by_uid[uid]))
        lines.append("")

    lines.extend(["## Recommended experiment backlog", ""])
    for recommendation in recommendations:
        lines.extend(
            [
                f"### {recommendation['priority']} — {recommendation['action']}",
                "",
                recommendation["details"],
                "",
            ]
        )
        evidence_labels = [
            source_label(by_uid[uid]) for uid in recommendation["evidence"] if uid in by_uid
        ]
        if evidence_labels:
            lines.append(f"Evidence: {', '.join(evidence_labels)}.")
            lines.append("")

    lines.extend(
        [
            "## Theme coverage",
            "",
            "| Theme | Messages | Authors | Positive | Negative | Measured self-reports |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for topic, values in sorted(
        stats.items(), key=lambda item: (-item[1]["messages"], item[0])
    ):
        lines.append(
            f"| {topic.replace('_', ' ')} | {values['messages']} | {values['authors']} | "
            f"{values['positive']} | {values['negative']} | {values['measured_self_reports']} |"
        )

    lines.extend(
        [
            "",
            "## Method",
            "",
            "The script deduplicates messages, tags strategy topics with transparent regular-expression lexicons, "
            "extracts numeric rank/Elo/compute claims, distinguishes questions and speculation from self-reports, "
            "and ranks evidence for predefined decision-relevant hypotheses. The JSON and CSV outputs contain the "
            "full ledger so any conclusion can be rechecked or reweighted.",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(
    output_dir: Path,
    report_path: Path,
    messages: Sequence[Message],
    files: Sequence[Path],
    techniques: Sequence[str],
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rule_results = {
        rule.key: evidence_for_rule(rule, messages) for rule in INSIGHT_RULES
    }
    profiles = performance_profiles(messages)
    comparisons = technique_comparison(techniques, messages)
    stats = theme_stats(messages)
    recommendations = build_recommendations(rule_results)

    json_path = output_dir / "pokemon_discord_insights.json"
    csv_path = output_dir / "pokemon_discord_evidence.csv"

    report_path.write_text(
        render_report(
            messages,
            files,
            rule_results,
            profiles,
            comparisons,
            stats,
            recommendations,
        ),
        encoding="utf-8",
    )

    payload = {
        "metadata": {
            "messages_analyzed": len(messages),
            "authors": len({message.author for message in messages}),
            "source_files": [str(path) for path in files],
            "warning": (
                "Discord statements are self-reported/community evidence and do not establish causality. "
                "Results are limited by dump completeness."
            ),
        },
        "theme_stats": stats,
        "insights": [
            {
                **asdict(rule),
                "evidence": [asdict(message) for message in rule_results[rule.key]],
            }
            for rule in INSIGHT_RULES
        ],
        "performance_profiles": profiles,
        "technique_comparisons": comparisons,
        "recommendations": recommendations,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "uid",
                "source_file",
                "source_index",
                "author",
                "timestamp",
                "outcome",
                "evidence_type",
                "score",
                "topics",
                "metrics",
                "reply_to_author",
                "reply_to_index",
                "content",
            ),
        )
        writer.writeheader()
        for message in messages:
            writer.writerow(
                {
                    "uid": message.uid,
                    "source_file": message.source_file,
                    "source_index": message.source_index,
                    "author": message.author,
                    "timestamp": message.timestamp,
                    "outcome": message.outcome,
                    "evidence_type": message.evidence_type,
                    "score": message.score,
                    "topics": "|".join(message.topics),
                    "metrics": json.dumps(message.metrics, ensure_ascii=False),
                    "reply_to_author": message.reply_to_author,
                    "reply_to_index": message.reply_to_index,
                    "content": message.content,
                }
            )

    return {"report": report_path, "json": json_path, "csv": csv_path}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate evidence-backed Pokémon TCG AI strategy insights from Discord dumps."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="JSON/JSONL dump files or directories containing dumps.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default="legacy/research/discord/analysis",
        help=(
            "Structured output directory "
            "(default: legacy/research/discord/analysis)."
        ),
    )
    parser.add_argument(
        "--report-path",
        default="docs/insights/discord.md",
        help="Markdown report path (default: docs/insights/discord.md).",
    )
    parser.add_argument(
        "--our-technique",
        action="append",
        default=[],
        help="Technique to compare against participant discussion; repeatable.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    files = resolve_input_files(args.inputs)
    messages = load_messages(files)
    if not messages:
        raise SystemExit("No messages with text were found in the supplied inputs.")
    classify_messages(messages)
    techniques = args.our_technique or [
        "lexicographic action keys",
        "priority tuples",
    ]
    outputs = write_outputs(
        Path(args.output_dir),
        Path(args.report_path),
        messages,
        files,
        techniques,
    )
    print(f"Analyzed {len(messages):,} unique messages from {len(files)} file(s).")
    for name, path in outputs.items():
        print(f"{name}: {path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
