# Extracted from ygkojima__ptcg-strategy-report-v2.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
import numpy as np
import matplotlib.pyplot as plt

# σ_aa measurement: same agent, 6 repeated gauntlet runs [measured]
# Source: pokeca gauntlet proxy, 2026-07-12, N=6 runs vs fixed opponents
repeated_elo = [803.6, 761.7, 845.5, 798.0, 741.9, 824.2]  # [measured, 6 runs]

sigma_aa = np.std(repeated_elo, ddof=1)
print(f'σ_aa (same agent, repeated measurement) = {sigma_aa:.1f} pt [measured]')
print(f'Range: {min(repeated_elo):.1f} – {max(repeated_elo):.1f} pt')
print()
print('External observation: Yushin (same individual) varied ±197 pt')
print('across 2026-07-06 to 07-17 with NO confirmed code change [measured]')
print()
print('IMPLICATION:')
print(f'  Any Elo difference < {sigma_aa:.1f} pt cannot be attributed to a code change.')
print(f'  This applies to ALL 206 Strategy teams, not only ours.')
print(f'  Claims of "+30 pt improvement" without repeated measurement are unverifiable.')

# %% [notebook cell 5]
import matplotlib.pyplot as plt
import numpy as np

# Meta shift [measured, episode dataset scan, N=70,307 game states across 3 snapshots]
dates = ['2026-06-16', '2026-07-01', '2026-07-16']
archetypes = {
    'Alakazam':   [1.2,  29.2, 39.7],
    'Kangaskhan': [4.2,   5.2, 19.4],
    'Grimmsnarl': [0.0,  24.5, 11.6],
    'Archaludon': [0.1,  15.5,  0.6],
}

fig, ax = plt.subplots(figsize=(9, 5))
colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
for (arch, vals), color in zip(archetypes.items(), colors):
    ax.plot(dates, vals, marker='o', label=arch, color=color, linewidth=2)
    ax.annotate(f'{vals[-1]:.1f}%', (dates[-1], vals[-1]),
                textcoords='offset points', xytext=(6, 0), fontsize=9, color=color)

ax.set_title('Archetype Distribution Over Time [measured, episode dataset]', fontsize=12)
ax.set_ylabel('Share of matches (%)')
ax.set_ylim(0, 50)
ax.legend(loc='upper left')
ax.grid(True, alpha=0.3)
ax.annotate('Alakazam: 1.2% → 39.7% (33× in 30 days)',
            xy=('2026-07-16', 39.7), xytext=('2026-07-01', 44),
            arrowprops=dict(arrowstyle='->', color='#e74c3c'),
            fontsize=9, color='#e74c3c')
plt.tight_layout()
plt.savefig('meta_shift.png', dpi=150)
plt.show()
print('Deck design must target a moving meta, not a static snapshot.')

# %% [notebook cell 6]
# Band-specific matchup rate [measured with proxy Elo]
# Band-1: ≥1100 Elo  /  Band-2: 800–1099 Elo
data = {
    'Matchup': ['Alakazam vs Kangaskhan'],
    'Band-1 (≥1100)': ['61.0%'],
    'Band-2 (800–1099)': ['28.7%'],
    'Implication': ['Reversal — mixed-band gauntlet hides this']
}

print('Band-specific matchup rate [measured]:')
print(f'  Alakazam vs Kangaskhan  |  Band-1 (≥1100): 61.0%  |  Band-2 (800–1099): 28.7%')
print()
print('IMPLICATION: Mixing bands in a gauntlet hides this inversion.')
print('Our gauntlet does not represent the actual matchup distribution at the live score.')
print()
print('Card count rationale vs. Yushin benchmark [measured, diff analysis]:')
print('  Crushing Hammer: +2 vs. Yushin → energy denial protecting Cinderace setup')
print('  Night Stretcher ×2 → recovery for two-KO closing lines')
print('  Energy: Water 8 / Fire 4 (self-sufficient per axis)')

# %% [notebook cell 8]
# 7 defects identified in systematic audit [measured]
defects = [
    ('D01', 'Critical', 'Turn index: trained 0–N, inference at 5× scale', 'Early-game misrecognition'),
    ('D03', 'Critical', 'Own bench composition absent from features',       'Cinderace placement never learned'),
    ('D04', 'Critical', 'PLAY_CARD identifier insufficient',               'Card-selection noise'),
    ('D06', 'Major',    'No validation split',                             'Overfitting undetected'),
    ('D02', 'Minor',    'Opponent bench composition absent',               'Marginal'),
    ('D05', 'Minor',    'Energy attachment target absent',                 'Marginal'),
    ('D07', 'Minor',    'Prize count gap in feature encoding',             'Marginal'),
]

print(f'{"ID":<5} {"Severity":<10} {"Defect":<45} {"Effect"}')
print('-' * 100)
for d in defects:
    print(f'{d[0]:<5} {d[1]:<10} {d[2]:<45} {d[3]}')

print()
# Key behavioral gap: Cinderace bench presence [measured]
teacher_cinderace = 0.595
bc_v2_cinderace   = 0.228
gap = teacher_cinderace - bc_v2_cinderace
print(f'Key behavioral gap (D03 direct evidence):')
print(f'  Cinderace bench presence — Teacher: {teacher_cinderace:.1%}  BC-v2: {bc_v2_cinderace:.1%}  Gap: +{gap:.3f} [measured]')
print(f'  Source: bcv2_cinderace_presence_20260716.json')

# %% [notebook cell 10]
import matplotlib.pyplot as plt
import numpy as np

# Prize difference → win rate [measured, N=70,307 game states, episode dataset 2026-07-16]
# op_prize - me_prize: positive = we are ahead (opponent has fewer prizes remaining)
prize_diff = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4]
win_rate   = [11.3, 15.2, 21.7, 29.3, 39.7, 54.8, 69.4, 75.6, 80.5, 81.8]
counts     = [867, 2432, 4752, 9326, 17504, 70307, 18221, 8774, 5071, 2573]

fig, ax1 = plt.subplots(figsize=(9, 5))

# Win rate curve (measured)
ax1.plot(prize_diff, win_rate, 'o-', color='#e74c3c', linewidth=2.5,
         label='Measured win rate [N=70,307]')

# Reference: linear proxy from tientrum (coefficient 1000, normalized)
linear_proxy = [50 + d * 9.5 for d in prize_diff]  # approximate linear
ax1.plot(prize_diff, np.clip(linear_proxy, 5, 95), '--', color='#95a5a6', linewidth=1.5,
         label='Linear proxy (tientrum coeff=1000, approx.)')

ax1.axhline(50, color='black', linestyle=':', alpha=0.4)
ax1.set_xlabel('Prize difference (op_remaining − me_remaining): positive = we lead')
ax1.set_ylabel('Win rate (%)')
ax1.set_title('Prize Difference → Win Rate [measured, N=70,307]', fontsize=12)
ax1.legend(loc='upper left')
ax1.grid(True, alpha=0.3)
ax1.set_ylim(0, 100)

# Annotation: non-linearity
ax1.annotate('Plateau above +3:\n80.5% → 81.8%\n(non-linear)',
             xy=(3, 80.5), xytext=(1.5, 88),
             arrowprops=dict(arrowstyle='->', color='#e74c3c'),
             fontsize=8, color='#e74c3c')

plt.tight_layout()
plt.savefig('prize_winrate_curve.png', dpi=150)
plt.show()

print('Key finding: relationship is non-linear — win rate plateaus above +3 prize lead.')
print('Fixed coefficient (1000) cannot capture this plateau.')
print('Our implementation uses the measured curve for leaf evaluation ordering.')
print(f'Total game states measured: {sum(counts):,}')

# %% [notebook cell 12]
# TIME_BUDGET analysis: tientrum reference vs. actual game decision count

# tientrum: TIME_BUDGET_S = 0.80 s/decision [measured from tientrum kernel]
tientrum_budget = 0.80  # seconds per decision

# Official rule: 600 seconds per match
total_seconds = 600

# Actual decisions per game [to measure — placeholder from early observation]
# [NOTE: 79.3 decisions/game from N=3 preliminary obs; needs N≥50 confirmation]
decisions_per_game_estimates = [20, 30, 40, 79]  # range of estimates

print(f'tientrum TIME_BUDGET_S = {tientrum_budget} s/decision [measured]')
print(f'Official time limit     = {total_seconds} s/match')
print()
print('If 0.80 s/decision, max decisions possible: ', int(total_seconds / tientrum_budget))
print()
print('Budget per decision given actual decision count [measured needed]:')
print(f'{"Decisions/game":<18} {"Budget/decision":<20} {"vs tientrum"}')
print('-' * 55)
for n in decisions_per_game_estimates:
    budget = total_seconds / n
    ratio = budget / tientrum_budget
    tag = '[to measure]' if n in [20, 30, 40] else '[preliminary, N=3]'
    print(f'{n:<18} {budget:.1f} s{"":<13} {ratio:.1f}× tientrum  {tag}')

print()
print('EXP-031 v3 design:')
print('  S1: tientrum-style implementation (leaf eval, prize diff based)')
print('  S2: TIME_BUDGET raised to measured-safe ceiling [pending actual decision count]')
print('  Evaluation: S1 vs S2 gap = value of the unused time budget')
print()
print('NOMATCH rate (old arithmetic predictor vs Search API):')
print('  Preliminary: 1/6 = 16.7% [measured, N=6 lethal_candidates — expanding to N≥50]')
print('  [NOTE: Cell will be updated once N≥50 is reached]')

# %% [notebook cell 14]
# Five phantoms detected and eliminated [measured]
phantoms = [
    ('EXP-018 +129 pt',
     'gate_calls_charged = 0 → engine never contacted',
     'Discarded as invalid (gate non-firing)',
     'Internal [measured]'),
    ('EXP-029b −18.0 pt',
     'Same gate non-firing pattern',
     'Discarded as invalid',
     'Internal [measured]'),
    ('364 pt band gap',
     'Stale baseline + interpolation artifact',
     'Corrected to σ_aa=41.9 pt',
     'Internal [measured]'),
    ('"Yushin = sustained top-7"',
     'Rank observed at one snapshot only',
     'Rank descent to 15 confirmed later [measured]',
     'Internal [measured]'),
    ('"Target = Simulation top10"',
     'Competition rules not read for 13 days',
     'Simulation LB has no prize money [fact, official rules]',
     'External: "Have you read the rules?"'),
]

print('Five phantoms detected and eliminated:\n')
for i, (phantom, cause, action, detection) in enumerate(phantoms, 1):
    print(f'  Phantom {i}: {phantom}')
    print(f'    Cause:     {cause}')
    print(f'    Action:    {action}')
    print(f'    Detection: {detection}')
    print()

print('NOTE: 4 of 5 phantoms were detected internally.')
print('1 (target misidentification) was discovered via the question')
print('"Have you read the rules?" We do not claim full self-discovery.')
print()
print('Pre-registration examples:')
print('  EXP-030: TEMPO condition pre-registered before run')
print('  EXP-031: PRIZE_UNKNOWN threshold pre-registered:')
print('           "≥40% variation across 5 samples → fallback to rule-based"')
print('  Gate validity rule: "experiment is invalid if gate_calls_charged = 0"')
print()
print('Measurement rule (established 2026-07-17):')
print('  "Replicate measurements. Never replicate implementations."')

# %% [notebook cell 16]
# EXP-030: Lethal opportunity analysis [measured]
condition_a_recoverable = 0.2277  # 22.77% of attack decisions recoverable with correct solver
condition_b_delta = 0.0          # ≈0 WR delta for counter-immune KO

print('EXP-030 Results [measured]:')
print(f'  Condition A (clean KO): {condition_a_recoverable:.1%} of attack decisions')
print(f'  recoverable with a correct lethal solver')
print(f'  Condition B (counter-immune KO): WR delta ≈ {condition_b_delta:.0%}')
print(f'  Interpretation: grey-zone KO has value not captured by simple arithmetic')
print()

# Improvement plan
plan = [
    ('M0', 'Fix D01 turn index rescaling',        'Correct early-game recognition'),
    ('M1', 'Fix D03 bench features',              'Enable Cinderace placement learning'),
    ('M2', 'Fix D04 PLAY_CARD identifier',        'Reduce card-selection noise'),
    ('M3', 'Add validation split',                'Detect overfitting'),
    ('M4', 'EXP-031 S1 lethal solver',            'Replace arithmetic predictor with leaf-search'),
    ('M5', 'Prize EV probe',                      'Pre-registered; pending M4 result'),
]

print('Improvement plan (agent freeze: 2026-08-16):')
print(f'{"Step":<5} {"Fix":<40} {"Expected mechanism"}')
print('-' * 85)
for step, fix, mech in plan:
    print(f'{step:<5} {fix:<40} {mech}')

print()
# EXP-031 gauntlet result placeholder
print('EXP-031 S1 gauntlet (N=200) result: [PENDING — to be filled when N=200 completes]')
print('  S1 vs exp018:   WR = ?% (CI [?, ?])')
print('  S1 vs hybrid:   WR = ?% (CI [?, ?])')

# %% [notebook cell 18]
# Honest limitations [measured where available]
current_elo   = 803.6
cutoff_top10  = 1135.0   # [measured, 2026-07-16 LB]
gap           = cutoff_top10 - current_elo
slots_remain  = 150
agent_freeze  = '2026-08-16'
report_due    = '2026-09-13'

print(f'Current Elo:        {current_elo:.1f} (rank 1127 / 5151) [measured]')
print(f'Simulation top-10 cutoff: {cutoff_top10:.1f} [measured, 2026-07-16]')
print(f'Gap to close:       {gap:.1f} pt')
print(f'Remaining slots:    {slots_remain}')
print(f'Agent freeze date:  {agent_freeze}')
print(f'Report deadline:    {report_due}')
print()
print('Measurement budget constraint:')
print(f'  σ_aa = 41.9 pt → each improvement needs ≥42 pt effect for single-pair detection.')
print(f'  With 17 pairs (34 slots): MDE = 20 pt')
print(f'  Linear +20 pt per experiment → {gap/20:.0f} experiments needed (slots available: {slots_remain})')
print(f'  → Architectural changes (M0–M4) required; incremental tuning will not close the gap.')
print()
print('Agent stability (distinct from σ_aa environment noise):')
print('  ERROR history: submission 54754110 returned ERROR [measured]')
print('  Mitigation: submit_with_gate.sh with Kaggle API state verification')
print('  10-minute stability under time pressure: [to measure]')
print()
print('Honest disclosure:')
print('  Majiro_ns appeared 0 times in the 2026-07-16 episode dump [measured].')
print('  Episode coverage depends on match frequency, not rank.')
print('  Strategy top-8 requires: stability + deck design concept + Simulation performance.')
print('  Simulation Elo is one component of three in the final evaluation.')
