# Experiment record: the linear Lucario-specialist prototype (2026-07)

This note states the results in gate language, correcting earlier informal
summaries that read stronger than the evidence.

## What was trained
A context-conditioned pairwise linear ranker (`models/teacher_lucario.policy.json`)
imitating the qualified teacher `mega_lucario_ex` on its own deck.
Status: **experimental**. It is not promoted and not a champion.

## What the evidence says
- Teacher qualification (paired manifest, teacher vs frozen v1 on the
  teacher's deck): mega_lucario_ex admitted, +32.3pts, CI [+10.8, +53.8].
  dragapult_ex was NOT admitted at n=50/config (+3.6pts, CI [-10.6, +17.7]).
- First online run (Iteration 5, before the hybrid existed): aggregate
  +27.4pts, CI [+4.7, +50.1] — but forced-context decisions were resolved by
  a hash tie-breaker (the unsafe path R1 removed), so the run was
  uncontrolled. The legacy IUT gate rejected promotion (thin strata).
- Controlled interim re-run (R3, hybrid: learned head on
  main/promote/setup_active under a labeled experimental routing config,
  frozen v1 everywhere else): aggregate +20.9pts, CI [+0.8, +40.9] —
  unified-gate verdict `continue_positive_signal`. Interim looks can never
  promote. Gains concentrate vs mega_abomasnow_ex; vs mega_lucario_ex the
  deltas are small (+3.6/+5.3pts per seat).
- Null check (hybrid with nothing routed to the learned head vs v1):
  CI [-11.3, +35.4], consistent with equivalence.
- Under the honest routing-eligibility config, NO context qualifies for the
  learned head (best: main at 60.7% val agreement vs a 0.70 CI-low bar), so
  the deployable hybrid is currently pure v1.

## What it would take to promote
A confirmation-phase run against a freshly rerun frozen-v1 baseline with
matching compat_hash_v2, sized by power analysis (opponent crash rates make
clean strata expensive), passing the intersection-union gate with a current
calibration report — then a status event with the gate report as evidence.
Nothing less.
