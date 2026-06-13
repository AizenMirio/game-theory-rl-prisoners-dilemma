# Final Results Report

## Executive Summary

This repository explores several applied RL variants in repeated Prisoner's Dilemma:

- a feed-forward DQN with `full_history`,
- a feed-forward DQN with `window_summary`,
- a feed-forward DQN with `strategy_summary`,
- and an opponent-aware GRU with an auxiliary opponent-classification head.

This report should be read as an RL application project in a controlled toy setting, not as a claim of a new RL method.

The strongest current results are:

- among the variants tried in this project, `strategy_summary` has the highest mixed-opponent 5-seed average, with `532.2` versus `511.5` for `window_summary`;
- the opponent-aware GRU is a useful project variant, but not a clean overall replacement for `strategy_summary`;
- fixed-opponent DQN models remain much stronger than a tabular Q-learning baseline in this setup;
- and mixed-opponent learned policies are still weaker than the best simple hand-coded baselines on several opponents.

## 1. Project Configuration

### Game

Actions:

- `0`: cooperate
- `1`: defect

Payoff matrix:

| Agent | Opponent | Agent Payoff | Opponent Payoff |
| --- | --- | ---: | ---: |
| Cooperate | Cooperate | 3 | 3 |
| Cooperate | Defect | 0 | 5 |
| Defect | Cooperate | 5 | 0 |
| Defect | Defect | 1 | 1 |

Reward:

```text
reward = agent_payoff
```

### Models

- feed-forward DQN, `state_size -> 64 -> 64 -> 2`
- opponent-aware GRU over recent action history with:
  - Q-value head
  - auxiliary opponent-classification head

### Training Protocol

- `500` episodes
- `200` rounds per episode
- mixed-opponent training unless otherwise stated
- evaluation with epsilon fixed to `0`

### Opponent Set

- `always_cooperate`
- `always_defect`
- `tit_for_tat`
- `grudger`
- `forgiving_tit_for_tat`
- `random`
- `alternate`

## 2. Observation Encodings

### `full_history`

```text
[agent_action_history, opponent_action_history]
```

### `window_summary`

```text
[recent_agent_actions, recent_opponent_actions, compact_summary_features]
```

### `strategy_summary`

```text
[progress, parity, last_actions, memory_flags, strategy_consistency_flags]
```

This smaller structured state includes:

- round progress and parity,
- the last two agent and opponent actions,
- whether either side has defected,
- opponent cooperation rate so far,
- and consistency flags for the deterministic strategy families.

This is a small handcrafted state design used in the project.

## 3. Mixed-Opponent Results

Single-seed (`seed=42`) comparison:

| Opponent | Full History | Window Summary | Strategy Summary |
| --- | ---: | ---: | ---: |
| Always Cooperate | 926.0 | 970.0 | 600.0 |
| Always Defect | 169.0 | 194.0 | 199.0 |
| Tit for Tat | 277.0 | 525.0 | 600.0 |
| Grudger | 149.0 | 197.0 | 600.0 |
| Forgiving Tit for Tat | 444.0 | 641.0 | 600.0 |
| Random | 493.4 | 435.9 | 533.3 |
| Alternate | 600.0 | 545.0 | 597.0 |
| **Average** | **436.9** | **501.1** | **532.8** |

Observed behavior:

- `full_history` remains the weakest of the three main state encodings.
- `window_summary` is the stronger exploit-oriented single-seed baseline.
- `strategy_summary` gives the highest overall single-seed average by converging faster to simple opponent-conditioned policies.

## 4. Opponent-Aware GRU Benchmark

Single-seed (`seed=42`) evaluation:

| Opponent | Score | Opponent Prediction Accuracy |
| --- | ---: | ---: |
| Always Cooperate | 844.0 | 0.8600 |
| Always Defect | 188.0 | 0.8650 |
| Tit for Tat | 599.0 | 0.9600 |
| Grudger | 205.0 | 0.8300 |
| Forgiving Tit for Tat | 767.0 | 0.3700 |
| Random | 513.7 | 0.8138 |
| Alternate | 593.0 | 0.9900 |
| **Average score** | **530.0** | **0.8127** |

Observed behavior:

- the GRU outperforms the `window_summary` MLP on `tit_for_tat`, `grudger`, `forgiving_tit_for_tat`, `random`, and `alternate`;
- it underperforms on `always_cooperate` and `always_defect`;
- its overall average is slightly below the single-seed `strategy_summary` result;
- and the auxiliary classifier is often accurate, but high prediction accuracy does not automatically translate into the best final policy.

## 5. Fixed-Opponent Results

Fixed-opponent DQN sweep under `window_summary`:

| Train = Evaluate Opponent | Mean Score | Reference Score | Score Ratio |
| --- | ---: | ---: | ---: |
| Always Cooperate | 1000 | 1000 | 1.0000 |
| Always Defect | 200 | 200 | 1.0000 |
| Tit for Tat | 596 | 602 | 0.9900 |
| Grudger | 600 | 602 | 0.9967 |
| Forgiving Tit for Tat | 788 | 800 | 0.9850 |

Fixed-opponent tabular baseline:

| Opponent | Tabular Score | DQN Score |
| --- | ---: | ---: |
| Always Cooperate | 802.0 | 1000.0 |
| Always Defect | 200.0 | 200.0 |
| Tit for Tat | 450.0 | 596.0 |
| Grudger | 157.0 | 600.0 |
| Forgiving Tit for Tat | 655.0 | 788.0 |

The fixed-opponent DQN remains clearly stronger than the tabular baseline on four of the five evaluated strategies and ties it on `always_defect`.

## 6. Cross-Strategy Evaluation

Representative fixed-opponent cross-evaluation score ratios:

| Train \ Eval | Always Coop | Always Defect | Tit for Tat | Grudger | Forgiving TFT | Random | Alternate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Always Cooperate | 100% | 100% | 34% | 34% | 26% | 99% | 100% |
| Always Defect | 100% | 100% | 34% | 34% | 26% | 99% | 100% |
| Tit for Tat | 79% | 3% | 99% | 8% | 76% | 51% | 55% |
| Grudger | 60% | 94% | 100% | 100% | 75% | 78% | 96% |
| Forgiving TFT | 80% | 33% | 85% | 11% | 99% | 73% | 78% |

These models still cluster into a small number of policy types:

- exploit-heavy defectors,
- reciprocal cooperators,
- and mixed selective responders.

## 7. DQN vs Hand-Coded Baselines

Mixed `window_summary` DQN versus best hand-coded rule:

| Opponent | DQN Score | Best Rule Baseline | Baseline Score | Gap |
| --- | ---: | --- | ---: | ---: |
| Always Cooperate | 970.0 | Always Defect | 1000.0 | -30.0 |
| Always Defect | 194.0 | Always Defect | 200.0 | -6.0 |
| Tit for Tat | 525.0 | Always Cooperate | 600.0 | -75.0 |
| Grudger | 197.0 | Always Cooperate | 600.0 | -403.0 |
| Forgiving Tit for Tat | 641.0 | Alternate | 800.0 | -159.0 |
| Random | 435.9 | Always Defect | 597.9 | -162.0 |
| Alternate | 545.0 | Always Defect | 600.0 | -55.0 |

The mixed learned policy is still below the best simple rule baseline on every evaluated opponent.

## 8. Five-Seed Comparison

Completed comparison for `seeds = 0, 1, 2, 3, 4`:

| Opponent | Window Summary Mean +/- Std | Strategy Summary Mean +/- Std | Difference |
| --- | ---: | ---: | ---: |
| Always Cooperate | 930.8 +/- 67.5 | 968.0 +/- 60.0 | +37.2 |
| Always Defect | 172.0 +/- 45.6 | 144.4 +/- 51.5 | -27.6 |
| Tit for Tat | 498.0 +/- 115.2 | 503.8 +/- 151.3 | +5.8 |
| Grudger | 178.4 +/- 45.4 | 174.8 +/- 50.9 | -3.6 |
| Forgiving Tit for Tat | 705.0 +/- 115.7 | 767.2 +/- 24.9 | +62.2 |
| Random | 517.8 +/- 68.5 | 575.6 +/- 32.4 | +57.8 |
| Alternate | 578.4 +/- 22.3 | 591.6 +/- 9.7 | +13.2 |
| **Overall Average** | **511.5** | **532.2** | **+20.7** |

Under this larger sweep:

- `strategy_summary` wins on five of seven opponents;
- `strategy_summary` also improves `always_cooperate`, which was not true in the earlier 3-seed snapshot;
- `window_summary` still holds an edge on `always_defect` and is roughly tied on `grudger`;
- overall, `strategy_summary` is the strongest mixed-opponent project variant in the current runs.

## 9. Adaptation Metrics

Three single-seed adaptation summaries were compared:

- `window_summary` MLP
- `strategy_summary` MLP
- opponent-aware GRU

Representative adaptation metrics:

| Opponent | Window Reward@50 | Strategy Reward@50 | GRU Reward@50 | Window Final | Strategy Final | GRU Final |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Always Cooperate | 220 | 150 | 190 | 970 | 600 | 844 |
| Always Defect | 44 | 49 | 48 | 194 | 199 | 188 |
| Tit for Tat | 146 | 150 | 149 | 525 | 600 | 599 |
| Grudger | 61 | 150 | 73 | 197 | 600 | 205 |
| Forgiving TFT | 153 | 150 | 190 | 641 | 600 | 767 |
| Random | 98.3 | 103.3 | 125.4 | 438.1 | 535.4 | 518.7 |
| Alternate | 114 | 147 | 143 | 545 | 597 | 593 |

Key takeaways:

- `strategy_summary` tends to stabilize almost immediately on the deterministic structured opponents;
- the GRU gives the strongest early and final performance on `forgiving_tit_for_tat`;
- the GRU also improves early reward on `random`;
- `window_summary` remains the best exploit model against `always_cooperate`.

## 10. Visual Summaries

### Five-seed state comparison

![Five-seed state comparison](results/multi_seed_state_comparison_5seed/multi_seed_state_comparison.png)

### Adaptation comparison: reward at 50 rounds

![Adaptation reward at 50](results/adaptation_comparison/adaptation_reward_at_50.png)

### Adaptation comparison: final reward

![Adaptation final reward](results/adaptation_comparison/adaptation_reward_at_200.png)

## 11. Practical Takeaways

- `strategy_summary` is the highest-scoring mixed-opponent state design among the variants tried here.
- The opponent-aware GRU is a real improvement path, but not yet the top overall project variant.
- Fixed-opponent DQN performance is substantially stronger than the fixed-opponent tabular baseline.
- Mixed-opponent learning remains the core challenge.
- The best learned policies still do not beat the strongest simple hand-coded rules across the board.

## 12. Next Steps

The most useful next upgrades are:

1. evaluate held-out-opponent generalization rather than only in-distribution opponents;
2. add classifier diagnostics such as confusion matrices for the GRU model;
3. run a 10-seed comparison that includes the opponent-aware GRU;
4. add a Gymnasium wrapper and config files for standard experiment bundles;
5. test stronger DQN variants such as Double DQN or dueling DQN.
