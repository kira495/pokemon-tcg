# Predicting Opponent Decks from Revealed Cards

> Extracted from `hitoshimochizuki__live-opponent-deck-prediction-from-revealed-cards.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Predicting Opponent Decks from Revealed Cards

A card played to the field, attached as Energy, or moved to the discard pile is evidence about the opponent's full 60-card deck. This notebook builds a leakage-safe deck prediction model from public battle replays.

The key idea is to keep uncertainty in a card-count vector:

1. An MLP predicts the **expected card-count vector** from currently revealed cards.
2. Hard constraints are applied only when a concrete 60-card sample is needed.

This preserves gradual belief updates and support for unseen deck variants. Each newly public card can shift expectations for the remaining list without forcing the prediction into one previously observed complete deck.

<!-- notebook cell 2 -->

## Live dataset collection

This notebook collects current public leaderboard episodes when it runs. It takes the latest active submission from the top 100 teams, requests up to five public episodes per submission, de-duplicates episode IDs, and downloads their public replays.

The full 60-card lists are used only as training targets. Inputs contain cards that had actually become public at milestones of 1, 2, 4, 8, 12, and 20 revealed cards. Complete deck identities are split before any synthetic partial reveals are generated.

<!-- notebook cell 6 -->

## Model

The output layer allocates exactly 60 cards between hard lower and upper bounds. Revealed counts are lower bounds; ordinary cards and Special Energy are capped at four; Basic Energy is uncapped; and all ACE SPEC cards share one slot.

Training has two stages. First, singleton, pairwise, and random partial reveals from full train decks teach card co-occurrence. Then real replay snapshots fine-tune the model to the non-random way cards become public during games. Synthetic validation remains separate and uses held-out deck identities.

<!-- notebook cell 9 -->

## A concrete four-card example

Aggregate metrics are useful, but the prediction should also make sense as a deck list. The example below comes from a real replay whose complete deck identity is held out from training. Among validation scenes with four revealed cards, we choose the scene closest to the **median model-vs-prior improvement**, rather than cherry-picking the best result.

The expected-count vector is also projected to one legal 60-card point estimate for an easy side-by-side comparison. The model is still trained and evaluated as an expected-count predictor; the integer list is only a visualization.

<!-- notebook cell 11 -->

## Takeaways

- Split by deck identity. A random snapshot split gives deceptively optimistic validation because the same 60-card list appears repeatedly.
- Keep the expected-count vector as the primary belief. It can interpolate between known archetypes and represent unseen variants.
- Apply hard evidence only when producing concrete samples. A sample cannot contradict an already revealed card count.
- Do not force the prediction onto a catalog of known lists. One new card can define a legitimate unseen hybrid.
- Report accuracy by information level. Performance with one revealed card and performance with twenty revealed cards answer different questions.

This representation is also useful for replay analysis, matchup scouting, and visualizing how quickly an archetype becomes identifiable during a game.
