# Machine Learning for Game-Playing Agents — Study Notes

This guide consolidates the main concepts covered in our conversation into one structured reference. It focuses on the strongest first-pass explanations for each topic and omits the follow-up confusion/debugging exchanges.

---

## Table of Contents

1. [Statistics for Agent Evaluation](#1-statistics-for-agent-evaluation)
2. [MDPs and POMDPs](#2-mdps-and-pomdps)
3. [Neural Network Foundations](#3-neural-network-foundations)
4. [Behavioral Cloning and Imitation Learning](#4-behavioral-cloning-and-imitation-learning)
5. [Reinforcement Learning and PPO](#5-reinforcement-learning-and-ppo)
6. [Memory and Partial Observability](#6-memory-and-partial-observability)
7. [Search and Planning](#7-search-and-planning)
8. [Engineering for Expensive Experiments](#8-engineering-for-expensive-experiments)

---

# 1. Statistics for Agent Evaluation

These are the core statistical ideas you need to evaluate a game-playing agent properly.

Running example:

> Agent A plays 1,000 games and wins 550.

Its observed win rate is **55%**.

---

## 1.1 Mean

The **mean** is the arithmetic average.

For numbers \(x_1,\dots,x_n\):

\[
\bar{x}=\frac{x_1+x_2+\cdots+x_n}{n}
\]

Suppose your agent’s win rates across five evaluation runs are:

\[
52\%, 57\%, 54\%, 58\%, 54\%
\]

The mean is:

\[
\frac{52+57+54+58+54}{5}=55\%
\]

For win/loss data, encode:

- Win = 1
- Loss = 0

If the results are:

\[
1,0,1,1,0
\]

then:

\[
\bar{x}=\frac{3}{5}=0.60
\]

So for binary results, the mean is simply the **win rate**.

---

## 1.2 Variance

Variance measures how spread out observations are around the mean.

Conceptually:

\[
\text{Variance}=\text{average squared distance from the mean}
\]

For a population:

\[
\operatorname{Var}(X)
=
\frac{1}{N}\sum_{i=1}^{N}(x_i-\mu)^2
\]

Why square the differences?

- Positive and negative differences do not cancel.
- Large deviations receive more weight.
- It gives useful mathematical properties.

Consider two agents evaluated across five batches:

| Batch | Agent A | Agent B |
|---|---:|---:|
| 1 | 54% | 30% |
| 2 | 55% | 80% |
| 3 | 56% | 40% |
| 4 | 55% | 75% |
| 5 | 55% | 50% |

Both might have a similar average, but Agent B has much greater variance. Its performance is unstable across batches.

Variance is expressed in **squared units**, which makes it difficult to interpret directly.

---

## 1.3 Standard Deviation

Standard deviation is the square root of variance:

\[
\sigma=\sqrt{\operatorname{Var}(X)}
\]

It describes the spread of individual observations in their original units.

Suppose your agent’s win rate across many evaluation runs is:

\[
55\%\pm 4\%\text{ standard deviation}
\]

That means individual evaluation runs commonly vary by roughly four percentage points around the average.

For a Bernoulli variable with win probability \(p\):

\[
\operatorname{Var}(X)=p(1-p)
\]

and:

\[
\operatorname{SD}(X)=\sqrt{p(1-p)}
\]

At \(p=0.55\):

\[
\sqrt{0.55\cdot0.45}\approx0.497
\]

That large value is normal because each individual result is either 0 or 1.

---

## 1.4 Standard Error

The **standard error** measures the uncertainty in an estimated quantity, such as your estimated win rate.

For an estimated win rate:

\[
SE(\hat p)
=
\sqrt{\frac{\hat p(1-\hat p)}{n}}
\]

For 550 wins in 1,000 games:

\[
\hat p=0.55
\]

\[
SE
=
\sqrt{\frac{0.55\cdot0.45}{1000}}
\approx0.0157
\]

So the standard error is about **1.57 percentage points**.

The distinction is:

- **Standard deviation:** How variable are individual results?
- **Standard error:** How uncertain is my estimated average or win rate?

As the number of games increases:

\[
SE\propto\frac{1}{\sqrt n}
\]

Reducing uncertainty by half therefore requires approximately **four times as many games**.

---

## 1.5 Bernoulli Distribution

A Bernoulli random variable has exactly two possible outcomes:

\[
X=
\begin{cases}
1 & \text{win}\\
0 & \text{loss}
\end{cases}
\]

with:

\[
P(X=1)=p
\]

\[
P(X=0)=1-p
\]

Its mean is:

\[
E[X]=p
\]

A game is only approximately Bernoulli because real matches may violate the assumptions:

- Going first versus second changes the probability.
- Different opponents have different strengths.
- Deck matchups differ.
- Games using the same random seed may be related.
- Your agent may change during testing.
- Draws may exist.

Under controlled conditions, treating each game as a Bernoulli trial is often useful.

---

## 1.6 Binomial Distribution

A binomial variable counts how many wins occur across \(n\) Bernoulli trials.

\[
W\sim\operatorname{Binomial}(n,p)
\]

If the true win probability is 55% across 1,000 games:

\[
E[W]=np=1000(0.55)=550
\]

Its variance is:

\[
\operatorname{Var}(W)=np(1-p)
\]

and its standard deviation is:

\[
\sqrt{np(1-p)}
\]

Here:

\[
\sqrt{1000(0.55)(0.45)}\approx15.7
\]

So even when the true win rate is exactly 55%, the observed number of wins naturally fluctuates by roughly 16 games.

---

## 1.7 Confidence Intervals for Win Rates

A confidence interval gives a plausible range for the true win probability.

A rough 95% confidence interval is:

\[
\hat p\pm1.96SE
\]

For 550 wins out of 1,000:

\[
0.55\pm1.96(0.0157)
\]

\[
0.55\pm0.0308
\]

So the approximate interval is:

\[
51.9\%\text{ to }58.1\%
\]

A frequentist interpretation is:

> If we repeated this entire experiment many times, approximately 95% of intervals produced by this procedure would contain the true rate.

For small samples or probabilities near 0% or 100%, a **Wilson interval** is usually preferable to the basic normal approximation.

---

## 1.8 Confidence Interval for a Difference in Win Rates

Suppose:

- Agent A wins 550 of 1,000: 55%
- Agent B wins 520 of 1,000: 52%

The estimated improvement is:

\[
55\%-52\%=3\text{ percentage points}
\]

For independent experiments:

\[
SE_{\text{diff}}
=
\sqrt{
\frac{p_A(1-p_A)}{n_A}
+
\frac{p_B(1-p_B)}{n_B}
}
\]

Here:

\[
SE_{\text{diff}}\approx2.23\%
\]

The approximate 95% interval is:

\[
3\%\pm1.96(2.23\%)
\]

\[
-1.4\%\text{ to }7.4\%
\]

Because the interval includes zero, the experiment does not provide strong evidence that A is genuinely better.

---

## 1.9 Statistical Significance

A result is statistically significant when the observed difference would be sufficiently unusual under a null hypothesis such as:

\[
H_0:p_A=p_B
\]

A conventional threshold is:

\[
p<0.05
\]

This means:

> Assuming there really is no underlying difference, results at least this extreme would occur less than 5% of the time under the test’s assumptions.

It does **not** mean:

- There is a 95% chance A is better.
- There is only a 5% chance the result occurred by luck.
- The improvement is important.
- The assumptions are correct.

---

## 1.10 Practical Significance

Practical significance asks:

> Is the improvement large enough to matter?

An improvement from:

\[
55.00\%\rightarrow55.15\%
\]

may become statistically significant with millions of games while remaining practically irrelevant.

It may not justify:

- More computation
- More code complexity
- Slower decisions
- Increased failure risk
- Harder debugging

Conversely, a 4-point gain may matter greatly but fail to reach statistical significance if the experiment is too small.

A useful report includes:

1. Estimated effect size
2. Confidence interval
3. Statistical evidence
4. Engineering or gameplay importance

---

## 1.11 Paired Experiments

A paired experiment evaluates two agents under matching conditions.

For each case, run both agents with the same:

- Opponent
- Deck matchup
- Starting player
- Initial shuffle or seed
- Environment version
- Relevant stochastic conditions

Example:

| Seed | Old agent | New agent |
|---|---|---|
| 101 | Loss | Win |
| 102 | Win | Win |
| 103 | Loss | Loss |
| 104 | Win | Loss |
| 105 | Loss | Win |

The most informative cases are where they differ:

- Old loses, new wins
- Old wins, new loses

Pairing removes much of the environmental noise.

For binary paired outcomes, **McNemar’s test** is a common test.

---

## 1.12 Random Seeds and Common Random Numbers

A random seed initializes a pseudorandom number generator.

It may determine:

- Deck shuffle
- Starting hand
- Coin flips
- Opponent stochastic actions
- Tie-breaking
- Simulation rollouts

Using the same seed helps reproduce bugs and compare policies.

**Common random numbers** means evaluating both systems with the same randomness:

```text
Agent A: seeds 1–1000
Agent B: seeds 1–1000
```

This is generally better than:

```text
Agent A: seeds 1–1000
Agent B: seeds 1001–2000
```

Shared randomness causes environmental noise to cancel when measuring the difference.

---

## 1.13 Train, Validation, Test, and Held-Out Opponents

### Training set

Used to modify the agent:

- Match traces
- Opponents used during optimization
- Seeds used by Optuna
- Positions used to train a model
- Games inspected by an LLM patch proposer

### Validation set

Used to choose:

- Features
- Checkpoints
- Promotion gates
- Hyperparameters
- Early stopping

Repeatedly optimizing against validation results makes them optimistic over time.

### Test set

Used relatively infrequently for final evaluation.

If you inspect it after every change, it becomes another validation set.

### Held-out opponent set

Hold out entire opponents, not just states or seeds.

This tests whether the agent learned general strategy rather than exploits against known opponents.

Useful holdouts include:

- Unseen seeds
- Unseen decks
- Unseen matchups
- Unseen opponent policies
- Unseen versions of known opponents

---

## 1.14 Data Leakage

Data leakage occurs when evaluation information improperly influences training or model selection.

Examples:

- Training directly on test matches
- Looking at test failures and modifying the policy
- Selecting the best checkpoint using test win rate
- Duplicated states across train and test
- Future information included in current-state features
- Hidden opponent cards accidentally exposed
- Normalization statistics computed using the entire dataset
- Repeatedly tuning against a supposedly held-out benchmark

A subtle principle:

> Even if the neural network did not train directly on the test set, the developer can still overfit the system to it through repeated inspection.

---

## 1.15 Probability Calibration

A model is calibrated when:

- Among predictions near 60%, it wins about 60%.
- Among predictions near 80%, it wins about 80%.
- Among predictions near 20%, it wins about 20%.

Calibration differs from accuracy.

A model can rank positions correctly while being overconfident.

Calibration matters when probabilities influence:

- Search
- Risk management
- Resignation
- Exploration
- Time allocation
- Choosing safe versus volatile lines

---

## 1.16 Brier Score

For binary outcomes:

\[
\text{Brier}
=
\frac{1}{n}
\sum_{i=1}^{n}(q_i-y_i)^2
\]

where:

- \(q_i\) is predicted win probability
- \(y_i\) is the actual result, 0 or 1

Lower is better.

If the model predicts 70%:

- Win: \((0.7-1)^2=0.09\)
- Loss: \((0.7-0)^2=0.49\)

Confident wrong predictions are penalized strongly.

For binary events:

- Perfect score: 0
- Worst possible score: 1
- Constant 50% prediction: 0.25

---

## 1.17 Per-Matchup Results Versus Aggregate Win Rate

One aggregate win rate can hide major weaknesses.

Suppose:

| Opponent | Games | Win rate |
|---|---:|---:|
| RandomAgent | 700 | 80% |
| GreedyAgent | 200 | 35% |
| SearchAgent | 100 | 10% |

The aggregate may look strong because easy opponents dominate the sample.

### Micro-average

Combine every game:

\[
\frac{\text{total wins}}{\text{total games}}
\]

### Macro-average

Average the matchup win rates equally:

\[
\frac{p_1+p_2+\cdots+p_k}{k}
\]

Use micro-averaging when the evaluation mixture matches the real environment.

Use macro-averaging when every matchup should count equally.

Ideally, report both alongside the full matchup table.

---

# 2. MDPs and POMDPs

An MDP and a POMDP are mathematical frameworks for decision-making over time.

The repeated loop is:

1. Observe a situation.
2. Choose an action.
3. The world changes.
4. Receive a reward.
5. Choose again.

---

## 2.1 MDP

MDP means:

\[
\boxed{\text{Markov Decision Process}}
\]

It is commonly written as:

\[
(S,A,P,R,\gamma)
\]

where:

- \(S\): possible states
- \(A\): possible actions
- \(P\): transition probabilities
- \(R\): rewards
- \(\gamma\): discount factor

---

## 2.2 State

A state contains everything relevant about the current situation.

For Pokémon TCG, that might include:

- Active Pokémon
- Current HP
- Cards in discard piles
- Hand
- Energy attachments
- Prize cards remaining
- Turn
- Actions already used this turn

The state at time \(t\) is:

\[
s_t
\]

A good state is a sufficient summary of the past.

---

## 2.3 Action

An action is a choice the agent can make:

\[
a_t
\]

Examples:

- Attack
- Retreat
- Attach energy
- Play a supporter
- Pass

Some actions are illegal in particular states.

---

## 2.4 Transition Probability

After taking an action, the world moves to a new state.

\[
P(s_{t+1}\mid s_t,a_t)
\]

Read this as:

> The probability of next state \(s_{t+1}\), given current state \(s_t\) and action \(a_t\).

This allows stochastic outcomes such as coin flips or random draws.

---

## 2.5 Reward

Reward tells the agent how desirable an immediate outcome is:

\[
r_t=R(s_t,a_t,s_{t+1})
\]

Examples:

- Win: \(+1\)
- Loss: \(-1\)
- Take a prize: \(+0.1\)
- Lose a Pokémon: \(-0.2\)

---

## 2.6 Discount Factor

The discount factor is:

\[
0\le\gamma\le1
\]

Return can be written:

\[
G_t=r_t+\gamma r_{t+1}+\gamma^2r_{t+2}+\cdots
\]

If \(\gamma=0\), the agent cares only about immediate reward.

If \(\gamma\approx1\), it cares strongly about the future.

---

## 2.7 The Markov Property

The Markov property says:

> Once the current state is known, earlier history provides no additional information needed to predict the future.

Formally:

\[
P(s_{t+1}\mid s_t,a_t,s_{t-1},\ldots)
=
P(s_{t+1}\mid s_t,a_t)
\]

History can still matter, but all relevant historical information must already be encoded in the state.

---

## 2.8 Policy

A policy is the agent’s decision rule:

\[
\pi(a\mid s)
\]

It gives the probability of choosing action \(a\) in state \(s\).

A deterministic policy chooses one action.

A stochastic policy assigns probabilities across actions.

---

## 2.9 Value Functions

### State value

\[
V^\pi(s)
\]

Expected future return from state \(s\), following policy \(\pi\).

### Action value

\[
Q^\pi(s,a)
\]

Expected future return after taking action \(a\) in state \(s\), then following \(\pi\).

---

## 2.10 POMDP

POMDP means:

\[
\boxed{\text{Partially Observable Markov Decision Process}}
\]

It is like an MDP, except the agent cannot directly observe the complete true state.

In card games, hidden information may include:

- Opponent’s hand
- Deck order
- Prize cards
- Opponent’s exact deck list
- Hidden strategy

---

## 2.11 State Versus Observation

In a POMDP:

\[
s_t=\text{true hidden state}
\]

\[
o_t=\text{observation available to the agent}
\]

The true state may include the exact opponent hand, while the observation only includes hand size.

Different true states can therefore produce the same observation.

---

## 2.12 Belief State

A belief state is a probability distribution over possible true states:

\[
b_t(s)=P(s_t=s\mid\text{history})
\]

Example:

- 50% chance opponent holds an attack card
- 30% chance of a draw card
- 20% chance of energy

The belief updates after each observation.

---

## 2.13 POMDP Components

A POMDP includes:

\[
(S,A,P,R,\Omega,O,\gamma)
\]

It adds:

- \(\Omega\): possible observations
- \(O\): observation probabilities

For example:

\[
O(o\mid s)
\]

means:

> If the real state is \(s\), how likely is observation \(o\)?

---

## 2.14 MDP Versus POMDP

| Question | MDP | POMDP |
|---|---|---|
| Is the true state visible? | Yes | Partially |
| What does the agent act on? | State | Observation or belief |
| Is memory theoretically needed? | No, if state is complete | Usually yes |
| Example | Chess | Poker |
| Pokémon TCG | Full-information simulator | Realistic player view |

---

## 2.15 Value of Information

In a POMDP, an action may be valuable because it reveals information.

A scouting move may have low immediate payoff but improve future decisions.

Thus the agent plans over:

1. Future physical states
2. Future observations
3. Future beliefs
4. Information gained through actions

---

## 2.16 Simulator State Versus Agent Observation

The simulator may contain:

```text
Full state:
- both hands
- both decks in exact order
- prize cards
- future random outcomes
```

The agent should receive only:

```text
Observation:
- its own hand
- visible board
- public discard piles
- opponent hand size
- revealed cards
```

If the agent sees the full simulator state, it is cheating or suffering from data leakage.

---

# 3. Neural Network Foundations

Running example:

> Give a model a Pokémon TCG game state and ask it to predict the chance of winning or the best action.

---

## 3.1 Tensors

A tensor is an array of numbers.

### Scalar

\[
5
\]

### Vector

\[
[0.8,3,0,1]
\]

### Matrix

\[
\begin{bmatrix}
0.8 & 3 & 0 & 1\\
0.4 & 1 & 1 & 0\\
0.9 & 5 & 0 & 1
\end{bmatrix}
\]

Higher-dimensional tensors represent images, sequences, batches, and more.

A state vector might be:

\[
x=[0.75,2,4,3,1]
\]

---

## 3.2 Batches

A batch is a group of examples processed together.

If there are 32 states and 5 features, the tensor shape is:

\[
(32,5)
\]

Batches improve computational efficiency and produce less noisy gradient estimates than using one example at a time.

---

## 3.3 Features and Labels

### Features

Inputs given to the model:

- HP
- Energy count
- Prize cards
- Hand size
- Bench size
- Whether an attack is available
- Turn number

Represented as:

\[
x=[x_1,x_2,\dots,x_d]
\]

### Labels

The correct target the model should learn.

For win prediction:

\[
y=
\begin{cases}
1 & \text{win}\\
0 & \text{loss}
\end{cases}
\]

For action prediction, the label may be the teacher’s selected action.

---

## 3.4 MLPs and Feed-Forward Networks

MLP means:

\[
\boxed{\text{Multilayer Perceptron}}
\]

Information moves in one direction:

\[
\text{input}\rightarrow\text{hidden layers}\rightarrow\text{output}
\]

Example architecture:

\[
5\rightarrow64\rightarrow32\rightarrow1
\]

A neuron computes:

\[
z=w_1x_1+\cdots+w_dx_d+b
\]

then applies an activation such as:

\[
\operatorname{ReLU}(z)=\max(0,z)
\]

Nonlinearity allows the network to learn interactions between features.

---

## 3.5 Parameters and Weights

Parameters are the adjustable numbers learned by the model:

- Weights
- Biases
- Embedding values
- Normalization parameters

Example:

\[
z=0.8x_1-0.3x_2+1.2x_3+0.1
\]

The first three numbers are weights; the last is a bias.

For a layer mapping 5 inputs to 64 hidden units:

\[
5\times64=320
\]

weights plus:

\[
64
\]

biases gives 384 parameters.

---

## 3.6 Forward Pass

A forward pass runs inputs through the model to obtain predictions.

\[
h_1=f(W_1x+b_1)
\]

\[
h_2=f(W_2h_1+b_2)
\]

\[
z=W_3h_2+b_3
\]

The forward pass makes a prediction using the current parameters.

---

## 3.7 Loss Functions

A loss function measures prediction error.

### Mean squared error

\[
L=(\hat y-y)^2
\]

### Batch loss

\[
L=
\frac{1}{n}\sum_{i=1}^{n}L_i
\]

The model minimizes average loss across examples.

Loss is not necessarily the final metric. You may train with cross-entropy but evaluate with accuracy, win rate, calibration, or Brier score.

---

## 3.8 Gradients

A gradient tells you:

> If I change each parameter slightly, which direction will increase or decrease the loss?

For one parameter:

\[
\frac{\partial L}{\partial w}
\]

A positive gradient means increasing the parameter tends to increase loss.

A negative gradient means increasing it tends to reduce loss.

---

## 3.9 Backpropagation

Backpropagation efficiently computes gradients for every parameter.

It works backward:

\[
\text{loss}
\rightarrow
\text{output layer}
\rightarrow
\text{hidden layers}
\]

It uses the chain rule:

\[
\frac{\partial L}{\partial w}
=
\frac{\partial L}{\partial \hat y}
\cdot
\frac{\partial \hat y}{\partial h}
\cdot
\frac{\partial h}{\partial w}
\]

Frameworks such as PyTorch compute this automatically.

---

## 3.10 Optimizers and Learning Rate

The optimizer updates parameters using gradients.

Basic gradient descent:

\[
w_{\text{new}}
=
w_{\text{old}}
-
\eta\frac{\partial L}{\partial w}
\]

where \(\eta\) is the learning rate.

### Learning rate too high

- Training may bounce or explode
- Model can miss useful solutions
- Parameters become unstable

### Learning rate too low

- Training is very slow
- The model may barely improve

Common optimizers:

- SGD
- Momentum
- Adam

---

## 3.11 Training Loss Versus Validation Loss

### Training loss

Measured on examples used for weight updates.

### Validation loss

Measured on separate examples not used for gradient updates.

A common overfitting pattern:

| Epoch | Training loss | Validation loss |
|---:|---:|---:|
| 1 | 0.69 | 0.70 |
| 5 | 0.58 | 0.60 |
| 10 | 0.45 | 0.49 |
| 20 | 0.30 | 0.46 |
| 30 | 0.18 | 0.55 |

Training loss keeps improving while validation performance worsens.

---

## 3.12 Overfitting and Regularization

Overfitting means learning training-specific details that do not generalize.

Regularization techniques include:

### Weight decay

\[
L_{\text{total}}
=
L_{\text{data}}
+
\lambda\sum_jw_j^2
\]

### Dropout

Randomly disables hidden units during training.

### Early stopping

Stop when validation loss stops improving.

### More data

Often the best regularizer.

### Smaller model

Reduces capacity to memorize.

### Better splits

Hold out complete opponents, decks, or games rather than random nearby states.

---

## 3.13 Logits

Logits are raw class scores before conversion to probabilities.

Example:

\[
[2.0,0.5,-1.0]
\]

They can be negative and do not sum to one.

Higher logits indicate greater preference.

---

## 3.14 Softmax

Softmax converts multiclass logits into probabilities:

\[
P_i=
\frac{e^{z_i}}
{\sum_j e^{z_j}}
\]

For:

\[
[2.0,0.5,-1.0]
\]

softmax gives approximately:

\[
[0.79,0.18,0.04]
\]

---

## 3.15 Sigmoid

For binary classification:

\[
\sigma(z)=\frac{1}{1+e^{-z}}
\]

Examples:

\[
z=0\rightarrow0.5
\]

\[
z=2\rightarrow0.881
\]

\[
z=-2\rightarrow0.119
\]

---

## 3.16 Cross-Entropy

Cross-entropy penalizes the probability assigned to the correct class:

\[
L=-\log P(\text{correct class})
\]

If the correct class gets 90% probability:

\[
L\approx0.105
\]

If it gets 10%:

\[
L\approx2.303
\]

For binary classification:

\[
L=
-\left[
y\log(\hat y)
+
(1-y)\log(1-\hat y)
\right]
\]

In PyTorch:

- `CrossEntropyLoss` expects raw multiclass logits
- `BCEWithLogitsLoss` expects raw binary logits

Do not manually apply softmax before `CrossEntropyLoss`.

---

## 3.17 Embeddings

An embedding maps a discrete category to a learned vector.

Example:

\[
\text{Charizard}
\rightarrow
[0.8,-0.2,1.1,0.4]
\]

\[
\text{Pikachu}
\rightarrow
[0.1,0.7,-0.3,0.9]
\]

Embeddings can represent:

- Cards
- Words
- Users
- Decks
- Opponents
- Actions

They are learned because useful vectors reduce the training loss.

---

## 3.18 Ablation Experiments

An ablation removes one component to measure whether it helps.

Example:

| Model | Validation win rate |
|---|---:|
| Full model | 58.2% |
| Without card embeddings | 54.8% |
| Without opponent history | 57.9% |
| Without HP features | 49.5% |
| One hidden layer only | 58.0% |

Keep everything else fixed:

- Data
- Seeds
- Optimizer
- Training budget
- Evaluation set

Ideally, repeat each ablation across several random seeds.

---

# 4. Behavioral Cloning and Imitation Learning

Behavioral cloning is supervised learning applied to actions:

> Given an observation, predict what the teacher selected.

---

## 4.1 Behavioral Cloning

For each teacher decision, store:

\[
(\text{observation},\text{teacher action})
\]

Example:

```text
Observation:
- Active Pokémon has 70 HP
- Opponent has 40 HP
- Enough energy to attack

Teacher action:
- Attack
```

The model learns:

\[
x=\text{observation}
\]

\[
y=\text{teacher action}
\]

A common loss is:

\[
L=-\log\pi_\theta(a_{\text{teacher}}\mid o)
\]

The student is penalized when it gives low probability to the teacher’s action.

---

## 4.2 Teacher and Student Policies

### Teacher policy

\[
\pi_T(a\mid o)
\]

Possible teachers:

- Human expert
- Search agent
- Expensive planner
- Strong model
- Rule-based system

### Student policy

\[
\pi_\theta(a\mid o)
\]

The student may be smaller, faster, cheaper, and easier to deploy.

Behavioral cloning can compress an expensive teacher into a fast student.

---

## 4.3 Demonstrations

A demonstration is a trajectory:

\[
\tau=(o_1,a_1,o_2,a_2,\ldots,o_T,a_T)
\]

One game produces many supervised examples:

\[
(o_1,a_1), (o_2,a_2), \ldots
\]

Demonstration quality matters because the student copies:

- Good decisions
- Teacher mistakes
- Biases
- Narrow matchup experience

---

## 4.4 Distribution Shift

During training, the student sees states produced by the teacher.

During deployment, it sees states partly produced by itself.

Teacher:

```text
Good setup
→ efficient energy
→ strong board
```

Student:

```text
Small mistake
→ awkward board
→ unfamiliar state
```

The deployment distribution can therefore differ from the training distribution.

---

## 4.5 Out-of-Distribution States

An OOD state is unlike those represented in the training data.

Examples:

- Empty bench
- Energy attached to the wrong Pokémon
- Unusual opponent deck
- Strange board caused by an earlier mistake

The model may still output a confident action even when it has little relevant training experience.

---

## 4.6 Compounding Errors

A single mistake changes all later observations.

If per-step accuracy is 99% over 50 decisions:

\[
0.99^{50}\approx0.605
\]

Only about 60.5% of trajectories contain no error.

With 95% per-step accuracy:

\[
0.95^{50}\approx0.077
\]

Only about 7.7% contain no mistakes.

Worse, early errors lead to unfamiliar states, which increase the chance of further errors.

---

## 4.7 Critical-Decision Accuracy

Average action accuracy may be misleading because not all decisions matter equally.

Suppose:

- 90 easy decisions
- 10 game-deciding decisions

A model can score highly overall while failing on the important decisions.

Useful metrics include:

- Overall action accuracy
- Critical-decision accuracy
- Forced-win decision accuracy
- Decision regret
- Actual deployed win rate

A decision is critical when alternatives have very different estimated values.

---

## 4.8 Exact Accuracy Can Be Too Harsh

Several actions may be strategically equivalent.

Example:

| Action | Estimated win probability |
|---|---:|
| A | 72.0% |
| B | 71.8% |
| C | 71.5% |

If the teacher chooses A and the student chooses B, exact-match accuracy says “wrong,” even though B is nearly as good.

Alternative metrics:

- Top-\(k\) accuracy
- Regret
- Agreement on critical states
- Actual win rate

---

## 4.9 Temporal Splits

A random split mixes all time periods across train and validation.

A temporal split uses earlier data for training and later data for validation:

```text
Training: January–April
Validation: May
Test: June
```

This measures whether the model generalizes into the future as:

- Decks change
- Metagames evolve
- Strategies shift
- Teacher versions improve
- New cards appear

---

## 4.10 Deck Conditioning

The policy may depend on the controlled deck:

\[
\pi(a\mid o,d)
\]

A control deck and an aggressive deck may need different actions in similar-looking positions.

Conditioning can use:

- Deck ID
- Archetype
- Card list
- Deck embedding

---

## 4.11 Matchup Conditioning

The optimal strategy may also depend on the opponent:

\[
\pi(a\mid o,d_{\text{self}},d_{\text{opponent}})
\]

Inputs can include:

- Opponent archetype
- Revealed cards
- Matchup identity
- Matchup statistics
- Probability distribution over possible decks

---

## 4.12 Dataset Balance

If one matchup dominates the dataset, the model may optimize for it and neglect rare but important matchups.

Useful responses include:

- Balanced sampling
- Per-matchup weighting
- Oversampling rare states
- Collecting more demonstrations
- Reporting per-matchup metrics

---

## 4.13 DAgger

DAgger means:

\[
\boxed{\text{Dataset Aggregation}}
\]

It addresses the mismatch between teacher-generated and student-generated states.

### Basic loop

1. Train the initial student on teacher demonstrations.
2. Let the student act.
3. Ask the teacher to label states reached by the student.
4. Add these state-action pairs to the dataset.
5. Retrain.
6. Repeat.

The core benefit:

> The student learns what to do after entering states caused by its own mistakes.

A collection policy may mix teacher and student actions:

\[
\pi_{\text{collection}}
=
\beta\pi_T+(1-\beta)\pi_S
\]

Over time, \(\beta\) decreases and the student controls more of the trajectory.

---

# 5. Reinforcement Learning and PPO

Behavioral cloning asks:

> What would the teacher do?

Reinforcement learning asks:

> Which action leads to the best long-term outcome?

PPO is one method for training a policy with reinforcement learning.

---

## 5.1 Basic RL Loop

At time \(t\):

1. Observe \(s_t\)
2. Select \(a_t\)
3. Receive \(r_t\)
4. Move to \(s_{t+1}\)
5. Repeat

\[
s_t\rightarrow a_t\rightarrow r_t,s_{t+1}
\]

---

## 5.2 Policy

\[
\pi(a\mid s)
\]

The probability of selecting action \(a\) in state \(s\).

A policy may output:

\[
[0.70,0.10,0.20]
\]

for attack, retreat, and supporter.

During training, sampling encourages exploration.

---

## 5.3 Return

Return is cumulative future reward:

\[
G_t
=
r_t+\gamma r_{t+1}+\gamma^2r_{t+2}+\cdots
\]

An early action can receive credit for a win many steps later.

---

## 5.4 State Value

\[
V^\pi(s)
=
\mathbb{E}[G_t\mid s_t=s]
\]

Expected return from state \(s\), following the current policy.

---

## 5.5 Action Value

\[
Q^\pi(s,a)
=
\mathbb{E}[G_t\mid s_t=s,a_t=a]
\]

Expected return after taking a particular action, then following the policy.

---

## 5.6 Advantage

\[
A(s,a)=Q(s,a)-V(s)
\]

It measures whether an action is better or worse than the policy’s normal expectation in that state.

- Positive advantage: increase its probability
- Negative advantage: decrease its probability
- Near zero: change little

---

## 5.7 Policy Gradient

A basic policy-gradient idea is:

\[
\nabla_\theta J(\theta)
\approx
\nabla_\theta\log\pi_\theta(a_t\mid s_t)A_t
\]

Interpretation:

- If the sampled action had positive advantage, make it more likely.
- If it had negative advantage, make it less likely.

---

## 5.8 Actor–Critic

### Actor

The policy:

\[
\pi_\theta(a\mid s)
\]

### Critic

The value estimator:

\[
V_\phi(s)
\]

A simple advantage estimate is:

\[
A_t=G_t-V(s_t)
\]

The critic provides a baseline that reduces noise.

---

## 5.9 On-Policy Versus Off-Policy

### On-policy

Learns from trajectories generated by the current or nearly current policy.

PPO is on-policy.

### Off-policy

Learns from data generated by another policy:

- Older agent
- Random policy
- Human demonstrations
- Replay buffer

On-policy methods are often simpler and stable but use data less efficiently.

---

## 5.10 Entropy and Exploration

Entropy measures how spread out the action probabilities are:

\[
H(\pi)
=
-\sum_a\pi(a\mid s)\log\pi(a\mid s)
\]

High entropy:

- More exploration
- More uncertainty

Low entropy:

- More deterministic behavior
- Less exploration

Too little exploration can trap the agent in a mediocre strategy.

---

## 5.11 Credit Assignment

Credit assignment asks:

> Which earlier actions deserve credit or blame for the final outcome?

This is hard when:

- Rewards are delayed
- Games are long
- Many actions interact
- Randomness affects results

The critic and advantage estimation help, but do not eliminate the problem.

---

## 5.12 Reward Shaping

Reward shaping adds intermediate rewards:

- Prize taken
- Pokémon lost
- Board improvement
- Useful resource use

It can accelerate learning, but it creates risk of reward hacking.

The agent optimizes the specified reward, not the intended behavior.

A damage reward may cause the agent to farm damage instead of winning.

---

## 5.13 Self-Play

In self-play, the agent trains against copies or versions of itself.

Benefits:

- No large human dataset required
- Opponent strength grows automatically
- Strategies and counterstrategies emerge

Risks:

- Cycling
- Overfitting to the latest self
- Forgetting old opponents
- Non-stationary training

Useful solutions:

- Historical checkpoints
- Opponent populations
- League systems
- Promotion gates
- Elo-based matchmaking

---

## 5.14 PPO

PPO means:

\[
\boxed{\text{Proximal Policy Optimization}}
\]

Its core idea:

> Improve the policy, but do not let one update move it too far from the policy that generated the data.

---

## 5.15 Policy Ratio

\[
r_t(\theta)
=
\frac{
\pi_\theta(a_t\mid s_t)
}{
\pi_{\text{old}}(a_t\mid s_t)
}
\]

Interpretation:

- \(r_t=1\): no change
- \(r_t>1\): action became more likely
- \(r_t<1\): action became less likely

---

## 5.16 PPO Clipping

A common clip range is:

\[
1-\epsilon
\quad\text{to}\quad
1+\epsilon
\]

with:

\[
\epsilon=0.2
\]

So:

\[
0.8\text{ to }1.2
\]

The clipped objective is:

\[
L^{\text{clip}}
=
\mathbb{E}
\left[
\min
\left(
r_tA_t,
\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)A_t
\right)
\right]
\]

PPO limits the reward for changing action probabilities too aggressively.

Clipping is not a perfect hard constraint, but it strongly discourages extreme movement.

---

## 5.17 Temporal-Difference Error

\[
\delta_t
=
r_t+\gamma V(s_{t+1})-V(s_t)
\]

Interpretation:

> Was the reward plus the next state’s value better or worse than expected?

---

## 5.18 GAE

GAE means:

\[
\boxed{\text{Generalized Advantage Estimation}}
\]

\[
\hat A_t^{\text{GAE}}
=
\delta_t
+
\gamma\lambda\delta_{t+1}
+
(\gamma\lambda)^2\delta_{t+2}
+\cdots
\]

\(\lambda\) controls the bias-variance tradeoff.

- Lower \(\lambda\): more short-term, lower variance
- Higher \(\lambda\): more long-term, higher variance

A common value is:

\[
\lambda=0.95
\]

---

## 5.19 Value Loss

The critic is trained with a value loss such as:

\[
L_V
=
\left(V_\phi(s_t)-V_t^{\text{target}}\right)^2
\]

A poor critic produces poor advantage estimates, which can mislead the policy.

---

## 5.20 Entropy Bonus

A PPO objective often includes an entropy bonus:

\[
\text{objective}
=
\text{policy improvement}
-
c_V\text{value loss}
+
c_H\text{entropy}
\]

The entropy bonus prevents premature loss of exploration.

Too much entropy keeps the policy random.

Too little can cause early collapse.

---

## 5.21 KL Divergence

KL divergence measures how different the old and new policy distributions are:

\[
D_{\mathrm{KL}}
\left(
\pi_{\text{old}}
\parallel
\pi_{\text{new}}
\right)
\]

Small KL means the policy changed slightly.

Large KL means it changed substantially.

PPO implementations often stop training early on a rollout if KL becomes too large.

---

## 5.22 Rollout Length

A rollout contains experience such as:

\[
(s_t,a_t,r_t,s_{t+1},\log\pi_{\text{old}},V(s_t))
\]

Example:

- 32 environments
- 256 steps each

Total transitions:

\[
32\times256=8192
\]

Longer rollouts provide more data but cost more memory and delay updates.

---

## 5.23 Minibatch Size and PPO Epochs

Suppose:

- Rollout size: 8192
- Minibatch size: 256
- PPO epochs: 4

Then:

\[
8192/256=32
\]

updates per epoch and:

\[
32\times4=128
\]

updates from that rollout.

Too many epochs can overfit the rollout and create excessive policy drift.

---

## 5.24 Learning Rate

Too high:

- KL spikes
- Policy changes violently
- Value loss may explode
- Useful behavior may disappear

Too low:

- Learning becomes extremely slow
- Rollout data is underused

PPO stability depends on the interaction of:

- Learning rate
- Epochs
- Minibatch size
- Clip range
- Advantage scale
- Rollout size

---

## 5.25 Illegal-Action Masking

A card game often has a large fixed action space but only a few legal actions in each state.

Mask illegal logits before softmax:

```text
Legal action: normal logit
Illegal action: negative infinity
```

Then:

\[
P(\text{illegal action})=0
\]

Masking must be consistent during:

- Action sampling
- PPO log-probability calculation
- Evaluation

---

## 5.26 Policy Collapse

Policy collapse means the policy becomes narrow, deterministic, and poor.

Possible causes:

- Learning rate too high
- Weak entropy bonus
- Bad reward shaping
- Broken action masks
- Noisy advantages
- Critic instability
- Narrow opponent set
- Too many epochs on one rollout

Symptoms:

- Entropy drops sharply
- KL spikes
- Win rate collapses
- One action dominates everywhere

---

## 5.27 Catastrophic Forgetting

The policy learns new behavior and loses older useful behavior.

Example:

1. Learns to beat aggressive decks
2. Trains heavily against control decks
3. Improves against control
4. Forgets how to handle aggression

Defenses:

- Historical opponent pool
- Fixed regression suite
- Lower learning rate
- Policy movement limits
- Behavioral-cloning anchor loss
- League training
- Promotion gates

A mixed objective may be:

\[
L=L_{\text{PPO}}+\alpha L_{\text{BC}}
\]

---

## 5.28 Why Behavioral Cloning Comes First

PPO introduces many possible failure modes:

- Environment bugs
- Bad rewards
- Broken action masks
- Incorrect returns
- Incorrect advantages
- Critic failure
- Exploration failure
- Self-play cycling
- Unstable optimization

Behavioral cloning first verifies that:

- Observations are useful
- Labels align with legal actions
- The model can learn sensible behavior
- Evaluation works
- Splits are valid
- Inference produces legal moves

---

# 6. Memory and Partial Observability

A basic MLP sees only the current observation:

\[
a_t=\pi(o_t)
\]

It has no built-in memory.

Card games are partially observable, so earlier information can matter.

---

## 6.1 Recurrent Neural Networks

An RNN processes a sequence one step at a time.

\[
h_t=f(o_t,h_{t-1})
\]

Then:

\[
\pi(a_t\mid o_t,h_t)
\]

The hidden state is a learned summary of previous observations.

---

## 6.2 Hidden State

The hidden state may look like:

\[
h_t=[0.4,-0.7,1.2,\ldots]
\]

It can encode:

- Likely opponent deck
- Previously revealed cards
- Resources already used
- Opponent tendencies
- Game phase

Reset it at the beginning of each new game:

\[
h_0=0
\]

Otherwise information can leak between games.

---

## 6.3 Basic RNN Weakness

Ordinary RNNs struggle to preserve information across long sequences because signals can fade during repeated updates.

This is related to vanishing gradients.

---

## 6.4 LSTM

LSTM means:

\[
\boxed{\text{Long Short-Term Memory}}
\]

It uses gates to decide:

- What to store
- What to forget
- What to expose

It maintains:

- Hidden state \(h_t\)
- Cell state \(c_t\)

This helps preserve long-term information.

---

## 6.5 GRU

GRU means:

\[
\boxed{\text{Gated Recurrent Unit}}
\]

It is similar to an LSTM but simpler.

Compared with an LSTM, a GRU often:

- Has fewer parameters
- Trains faster
- Uses less memory
- Performs similarly on many tasks

A practical approach:

- Start with GRU
- Try LSTM if long-term memory seems important
- Compare on validation data

---

## 6.6 Explicit Revealed-Card Tracking

Not all memory needs to be learned.

Track known facts explicitly:

- Copies of Card X revealed
- Energies discarded
- Searched cards
- Once-per-turn actions already used
- Visible copies of key cards

Example features:

```text
opponent_card_x_seen = 2
opponent_energy_seen = 7
opponent_key_supporter_remaining_estimate = 1
```

A strong system may combine:

- Explicit counters for known facts
- Recurrent memory for softer patterns

---

## 6.7 Belief State

A belief state represents probabilities over hidden possibilities.

Example:

\[
P(\text{Boss's Orders in hand})=0.35
\]

\[
P(\text{Professor's Research in hand})=0.25
\]

\[
P(\text{Energy in hand})=0.40
\]

A belief can be represented by:

- Handwritten probabilities
- Samples of possible hands
- Neural embeddings
- Recurrent hidden state
- Deck-archetype classifier

---

## 6.8 Opponent Modeling

Opponent modeling predicts:

- Opponent deck
- Likely hand
- Next action
- Aggression level
- Resource tendencies
- Strategic style

For example:

\[
P(a_{\text{opponent,next}}\mid\text{history})
\]

Opponent models should be tested against held-out opponents to avoid overfitting.

---

## 6.9 Card-Count Inference

Use deck composition and visible cards to estimate hidden cards.

If a deck began with four copies and two are visible, approximately two remain in hidden zones.

If two copies remain in a shuffled 30-card deck:

\[
P(\text{draw next})=\frac{2}{30}
\]

More advanced inference considers:

- Search actions
- Cards declined
- Deck-list priors
- Prize-card uncertainty
- Revealed hand contents

---

# 7. Search and Planning

A learned policy gives an immediate answer:

\[
\pi(a\mid s)
\]

Search asks:

> What happens after each action, and which future looks best?

Search is most useful after you have:

- A reliable simulator
- Legal-action generation
- A competent heuristic or policy
- A way to evaluate states

---

## 7.1 One-Ply Lookahead

For every legal action:

1. Simulate the action.
2. Evaluate the next state.
3. Choose the best result.

\[
a^*=\arg\max_aV(s')
\]

Example:

| Action | Next-state value |
|---|---:|
| Attack | 0.65 |
| Retreat | 0.30 |
| Attach energy | 0.52 |

Choose attack.

---

## 7.2 Depth-Limited Search

Search several actions into the future.

At depth 3:

```text
Your action
→ opponent response
→ your next action
```

Deeper search sees more consequences but becomes expensive quickly.

---

## 7.3 Leaf-State Evaluation

A leaf state is where search stops because:

- Maximum depth reached
- Game ended
- Time expired
- Branch pruned

If terminal:

\[
V(s)=
\begin{cases}
+1 & \text{win}\\
-1 & \text{loss}
\end{cases}
\]

If nonterminal, use:

- Handcrafted heuristic
- Learned value model
- Critic

Search quality depends heavily on leaf evaluation.

---

## 7.4 Branching Factor

The branching factor is the number of legal actions per state.

If there are 20 actions:

\[
20^1=20
\]

\[
20^2=400
\]

\[
20^4=160{,}000
\]

\[
20^6=64{,}000{,}000
\]

This explosive growth motivates pruning and selective search.

---

## 7.5 Move Ordering

Evaluate promising actions first:

1. Forced wins
2. Knockouts
3. High policy-probability actions
4. Strong tactical actions
5. Weak or unusual actions

Good ordering makes pruning and beam search more effective.

---

## 7.6 Pruning

Pruning skips branches unlikely to matter.

Examples:

- Illegal actions
- Obviously losing actions
- Duplicate actions
- Dominated actions
- Very low policy-prior actions
- Branches already provably worse

Pruning improves speed but can discard surprising good lines.

---

## 7.7 Dominated Actions

Action A is dominated by B if B is at least as good in every relevant way and better in some way.

Example:

- A deals 50 damage with one energy
- B deals 70 damage with the same cost and no downside

A may be safely removed.

In real games, dominance is difficult to prove because actions affect future resources and information.

---

## 7.8 Beam Search

Beam search keeps only the best \(K\) partial paths at each depth.

Example with \(K=5\):

```text
Depth 1: 30 branches → keep 5
Depth 2: 5 × 20 = 100 → keep 5
Depth 3: 5 × 18 = 90 → keep 5
```

It controls exponential growth but may discard a branch that looks weak early and becomes strong later.

---

## 7.9 Expectimax

Expectimax handles random events.

At a chance node:

\[
V(s)=\sum_iP(s_i\mid s,a)V(s_i)
\]

If an action has:

- 50% chance of value 1.0
- 50% chance of value 0.2

then:

\[
0.5(1.0)+0.5(0.2)=0.6
\]

Chance nodes may represent:

- Coin flips
- Random draws
- Random damage
- Stochastic opponent behavior

---

## 7.10 MCTS

MCTS means:

\[
\boxed{\text{Monte Carlo Tree Search}}
\]

It selectively builds a tree through repeated simulations.

Each simulation typically has:

1. Selection
2. Expansion
3. Evaluation or rollout
4. Backup

After many simulations, choose the action with the strongest search statistics.

---

## 7.11 UCT

UCT means:

\[
\boxed{\text{Upper Confidence Bound applied to Trees}}
\]

A common score is:

\[
\text{score}
=
\bar Q(s,a)
+
c\sqrt{\frac{\log N(s)}{N(s,a)}}
\]

where:

- \(\bar Q(s,a)\): average value
- \(N(s)\): parent visits
- \(N(s,a)\): action visits
- \(c\): exploration strength

The first term exploits known good actions.

The second explores actions that have not been tried enough.

---

## 7.12 Policy Priors

A learned policy can guide search:

\[
\pi(a\mid s)
\]

If the policy assigns:

\[
[0.70,0.20,0.08,0.02]
\]

search can spend more effort on promising actions while still exploring alternatives.

---

## 7.13 Value-Guided Search

A value network estimates:

\[
V_\phi(s)
\]

When search reaches a leaf, the value network estimates its quality.

The combined system is:

- Policy: where to search
- Value: how good the leaf is
- Search: combine future reasoning

---

## 7.14 Caching

Cache previously computed information:

```text
state hash → value
state hash → legal actions
state hash → search result
```

The cache key must include every variable affecting the future:

- Turn
- Hands
- Board
- Deck state
- Per-turn flags
- Player to act
- Hidden-information representation
- Random state, if needed

Incomplete keys cause incorrect cache hits.

---

## 7.15 Transposition Tables

Different action sequences can reach the same state.

A transposition table recognizes this and shares the result.

Typical stored information:

- State hash
- Evaluation
- Search depth
- Best action
- Visit counts
- Bounds or confidence

This turns parts of the tree into a graph.

---

# 8. Engineering for Expensive Experiments

As experiments grow, engineering quality becomes part of model quality.

---

## 8.1 Profiling

Profiling measures where time and memory are spent.

A possible profile:

- 50% state copying
- 20% legal-action generation
- 15% logging
- 10% neural inference
- 5% elsewhere

Do not optimize by intuition alone.

Measure:

- CPU time
- Wall time
- Memory
- GPU utilization
- Function calls
- I/O
- Serialization

---

## 8.2 Environment Steps per Second

\[
\text{steps/s}
=
\frac{\text{total transitions}}
{\text{elapsed seconds}}
\]

If 1,000,000 steps take 500 seconds:

\[
2000\text{ steps/s}
\]

Track both:

- Raw simulator throughput
- End-to-end training throughput

---

## 8.3 Inference Latency

Inference latency is time per model prediction.

A 2 ms model may seem fast, but 10,000 calls inside search cost:

\[
10{,}000\times2\text{ ms}=20\text{ seconds}
\]

Measure:

- Median
- p95
- p99
- Batched latency
- Throughput

---

## 8.4 CPU Versus GPU

CPUs are often good for:

- Environment simulation
- Branch-heavy logic
- Legal-action generation
- Small inference calls
- Hash tables

GPUs are often good for:

- Large batches
- Matrix multiplication
- Neural training
- Parallel inference

A tiny MLP called one state at a time may be faster on CPU due to GPU overhead.

---

## 8.5 Batching

Instead of:

```text
Model(state 1)
Model(state 2)
...
Model(state 256)
```

use:

```text
Model([state 1, state 2, ..., state 256])
```

Batching improves throughput, especially on GPUs.

In search, batch leaf evaluations across branches or games.

---

## 8.6 Vectorized Environments

Run many games simultaneously:

\[
s_t^{(1)},s_t^{(2)},\ldots,s_t^{(128)}
\]

The policy predicts all actions in one batch.

Benefits:

- Better GPU utilization
- More diverse rollouts
- Higher throughput
- Less correlated experience

Challenges:

- Games end at different times
- Legal actions differ
- Observations may have variable length
- Reset logic is harder

---

## 8.7 Replay Storage

Store transitions and metadata:

```text
game_id
step_index
observation
action
legal_action_mask
reward
next_observation
done
opponent
deck
seed
policy_version
timestamp
```

Uses include:

- Behavioral cloning
- DAgger
- Off-policy RL
- Debugging
- Regression testing
- Value training
- Loss analysis

At scale, use compression, chunked files, and retention policies.

---

## 8.8 Deduplication

Datasets often contain repeated states.

Examples:

- Identical openings
- Common deterministic setup states
- Duplicate traces
- Repeated states from simple bots

Possible techniques:

- Exact state hashes
- Canonical representations
- Near-duplicate matching
- Per-state caps
- Importance weighting

Do not remove all duplicates blindly; frequency can be meaningful.

---

## 8.9 Deterministic Seeds

Use separate seeded generators where possible:

```text
environment_seed = 100
model_seed = 200
data_seed = 300
evaluation_seed = 400
```

Seeds help reproduce:

- Environment randomness
- Model initialization
- Data shuffling
- Action sampling
- Opponent randomness
- Search rollouts

Determinism is important for debugging, but evaluation should still use many seeds.

---

## 8.10 Experiment Tracking

Every experiment should record:

- Code version
- Configuration
- Dataset version
- Architecture
- Hyperparameters
- Seeds
- Training curves
- Validation metrics
- Matchup metrics
- Checkpoint path
- Environment version
- Hardware
- Runtime

A useful experiment links:

```text
config
git commit
dataset
metrics
checkpoint
logs
```

---

## 8.11 Checkpoints

A checkpoint may include:

- Model weights
- Optimizer state
- Scheduler state
- Training step
- RNG states
- Normalization statistics
- Configuration
- Replay-buffer position

Useful checkpoint types:

- Latest
- Best validation
- Periodic
- Promotion
- Emergency recovery

The final checkpoint is not necessarily the best one.

---

## 8.12 Packaging

Packaging makes the agent runnable outside the development environment.

Define:

- Dependencies
- Entry point
- Model files
- Configuration
- Observation preprocessing
- Action decoding
- Legal-action handling
- Runtime requirements

The goal is a clean command such as:

```bash
python run_agent.py
```

without relying on hidden local files.

---

## 8.13 Clean-Runtime Validation

Test in a fresh environment resembling deployment:

1. Create a new container or virtual environment.
2. Install only declared dependencies.
3. Copy only required artifacts.
4. Disable unnecessary internet access.
5. Run the full agent.
6. Check legal actions and outputs.
7. Run smoke tests.
8. Measure latency and memory.

This catches “works on my machine” failures.

---

# 9. Suggested Learning Order

A practical progression is:

1. Statistics and reliable evaluation
2. MDPs and POMDPs
3. Tensors, MLPs, loss, gradients, and optimizers
4. Behavioral cloning
5. Strong train/validation/test discipline
6. Explicit history features
7. GRU or LSTM
8. One-ply search
9. Depth-limited or beam search
10. PPO after behavioral cloning works
11. Self-play and opponent populations
12. MCTS after policy, value, and simulator quality are competent
13. Profiling, vectorization, reproducibility, packaging, and clean validation

The central engineering principle is:

> Build the simplest reliable baseline first, verify it carefully, and add complexity only when experiments show that the added component helps.
