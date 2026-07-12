# ADR-0006: Supervision hierarchy

Status: Accepted (2026-07)

## Decision
Label sources, in order of trust:
1. v1 distillation — pipeline/capacity DIAGNOSTIC only, never promoted.
   Gate: >=95% tie-aware top-set agreement (the learner is never asked to
   reproduce arbitrary CABT tie order).
2. Teacher imitation — only from teachers that PASS qualification: a
   paired-manifest comparison (teacher vs frozen v1 on the TEACHER'S deck,
   same opponents/seats/seeds/runner) with the stratified delta's CI lower
   bound > 0. Qualified: mega_lucario_ex (+32.3pts, CI [+10.8,+53.8]).
   NOT qualified at n=50/config: dragapult_ex (+3.6pts, CI [-10.6,+17.7]).
3. Controlled stochastic exploration with logged behavior probabilities —
   necessary but NOT sufficient for off-policy evaluation; online battles
   remain the sole promotion authority.
4. Outcome-weighted cloning — a labeled heuristic ablation (biased at any
   scale: winning does not certify each action), never a default.
5. Calibrated value models, then conservative advantage weighting (future).
Not claimed: counterfactual values, rollouts, search targets (ADR-0005).
