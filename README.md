# Game-Theory RL: Prisoner's Dilemma

[![Tests](https://github.com/AizenMirio/game-theory-rl-prisoners-dilemma/actions/workflows/tests.yml/badge.svg)](https://github.com/AizenMirio/game-theory-rl-prisoners-dilemma/actions/workflows/tests.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)

A DQN-based reinforcement learning application for repeated Prisoner's Dilemma, comparing state encodings, fixed-opponent baselines, and adaptation behavior.

This repository applies value-based reinforcement learning to repeated Prisoner's Dilemma against classic hand-coded opponent strategies.

It is an RL application project built to explore how different state encodings and model choices behave in a simple repeated-game setting.
Originally developed as IIT Bombay coursework and later expanded into a more reproducible project repo.

The most complete write-up is in [FINAL_RESULTS_REPORT.md](FINAL_RESULTS_REPORT.md).

## Project Contents

This repository includes:

- reproducible training and evaluation scripts,
- tested environment logic,
- exact dependency versions,
- fixed-opponent and mixed-opponent experiments,
- rule-based and tabular baselines,
- an opponent-aware GRU experiment with auxiliary opponent classification,
- adaptation-metric artifacts,
- and 5-seed comparison results for the top two state encodings.

## Problem Setup

In each round, the agent and opponent choose one of two actions:

- `0`: cooperate
- `1`: defect

Payoff matrix:

| Agent | Opponent | Agent Payoff | Opponent Payoff |
| --- | --- | ---: | ---: |
| Cooperate | Cooperate | 3 | 3 |
| Cooperate | Defect | 0 | 5 |
| Defect | Cooperate | 5 | 0 |
| Defect | Defect | 1 | 1 |

The environment returns per-round payoffs from `env.step(...)`. Training and evaluation sum those values across the full episode.

The training reward is:

```text
reward = agent_payoff
```

## Observation Encodings

### `full_history`

```text
[agent_action_history, opponent_action_history]
```

### `window_summary`

```text
[recent_agent_actions, recent_opponent_actions, compact_summary_features]
```

This encoding keeps the last `k` actions for each player and adds:

- episode progress,
- agent and opponent cooperation rates,
- mutual cooperation and mutual defection rates,
- whether either player has defected yet,
- and current defection streaks.

### `strategy_summary`

```text
[progress, parity, last_actions, memory_flags, strategy_consistency_flags]
```

This smaller state includes:

- round progress and parity,
- the last two agent and opponent actions,
- whether either side has defected,
- opponent cooperation rate so far,
- and consistency flags for the deterministic opponent families.

This is a handcrafted state design used in the project rather than a generic RL representation.

## Opponent Strategies

The environment supports:

| Strategy | Behavior |
| --- | --- |
| `always_cooperate` | Always cooperates. |
| `always_defect` | Always defects. |
| `tit_for_tat` | Starts by cooperating, then copies the agent's previous action. |
| `grudger` | Cooperates until the agent defects once, then defects forever. |
| `forgiving_tit_for_tat` | Defects only when the previous two agent actions were both defections. |
| `random` | Randomly cooperates or defects. |
| `alternate` | Alternates between cooperation and defection. |
| `mixed` | Samples one named opponent strategy per episode. |

## Repository Structure

```text
.
|-- agent.py
|-- env.py
|-- model.py
|-- train.py
|-- evaluate.py
|-- evaluate_rule_based_baselines.py
|-- evaluate_fixed_tabular_baseline.py
|-- evaluate_adaptation_metrics.py
|-- build_state_ablation_summary.py
|-- build_multi_seed_state_comparison.py
|-- run_single_strategy_sweep.py
|-- run_cross_strategy_evaluation.py
|-- run_multi_seed_analysis.py
|-- tests/
|-- .github/workflows/tests.yml
|-- results/
|-- README.md
|-- FINAL_RESULTS_REPORT.md
|-- RESULTS.md
`-- requirements.txt
```

## Setup

Tested with Python 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Training

Train the main mixed-opponent `window_summary` experiment:

```bash
python train.py --strategy mixed --episodes 500 --rounds 200 --state-mode window_summary --history-window 20 --output-dir outputs/window_summary_k20_mixed_seed42_e500
```

Train the main mixed-opponent `strategy_summary` experiment:

```bash
python train.py --strategy mixed --episodes 500 --rounds 200 --state-mode strategy_summary --output-dir outputs/strategy_summary_mixed_seed42_e500
```

Train the opponent-aware GRU variant:

```bash
python train.py --strategy mixed --episodes 500 --rounds 200 --state-mode window_summary --history-window 20 --agent-arch opponent_gru --aux-opponent-loss-weight 0.2 --output-dir outputs/opponent_gru_window_summary_aux0p2_mixed_seed42_e500
```

## Evaluation

Evaluate a trained model against every named opponent:

```bash
python evaluate.py --model-path outputs/window_summary_k20_mixed_seed42_e500/prisoners_dilemma_model.pth --strategy all --episodes 30 --quiet
```

Run the adaptation evaluation:

```bash
python evaluate_adaptation_metrics.py --model-path outputs/window_summary_k20_mixed_seed42_e500/prisoners_dilemma_model.pth --output-dir results/adaptation_window_summary_seed42 --episodes 30 --label window_summary_mlp
```

## Tests

Run the local test suite:

```bash
python -m unittest discover -s tests -v
```

## Current Results

### Mixed-opponent single-seed state comparison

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

### Opponent-aware GRU single-seed run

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

### Fixed-opponent sweep under `window_summary`

| Train = Evaluate Opponent | Mean Score | Reference Score | Score Ratio |
| --- | ---: | ---: | ---: |
| Always Cooperate | 1000 | 1000 | 1.0000 |
| Always Defect | 200 | 200 | 1.0000 |
| Tit for Tat | 596 | 602 | 0.9900 |
| Grudger | 600 | 602 | 0.9967 |
| Forgiving Tit for Tat | 788 | 800 | 0.9850 |

### Fixed-opponent DQN vs tabular Q-learning

| Opponent | Tabular Score | DQN Score |
| --- | ---: | ---: |
| Always Cooperate | 802.0 | 1000.0 |
| Always Defect | 200.0 | 200.0 |
| Tit for Tat | 450.0 | 596.0 |
| Grudger | 157.0 | 600.0 |
| Forgiving Tit for Tat | 655.0 | 788.0 |

### Five-seed comparison (`seeds = 0, 1, 2, 3, 4`)

| Opponent | Window Summary Mean +/- Std | Strategy Summary Mean +/- Std |
| --- | ---: | ---: |
| Always Cooperate | 930.8 +/- 67.5 | 968.0 +/- 60.0 |
| Always Defect | 172.0 +/- 45.6 | 144.4 +/- 51.5 |
| Tit for Tat | 498.0 +/- 115.2 | 503.8 +/- 151.3 |
| Grudger | 178.4 +/- 45.4 | 174.8 +/- 50.9 |
| Forgiving Tit for Tat | 705.0 +/- 115.7 | 767.2 +/- 24.9 |
| Random | 517.8 +/- 68.5 | 575.6 +/- 32.4 |
| Alternate | 578.4 +/- 22.3 | 591.6 +/- 9.7 |
| **Overall Average** | **511.5** | **532.2** |

## Result Artifacts

- [FINAL_RESULTS_REPORT.md](FINAL_RESULTS_REPORT.md)
- [RESULTS.md](RESULTS.md)
- [results/payoff_reward_full_history_seed42_e500/](results/payoff_reward_full_history_seed42_e500/)
- [results/window_summary_k20_mixed_seed42_e500/](results/window_summary_k20_mixed_seed42_e500/)
- [results/strategy_summary_mixed_seed42_e500/](results/strategy_summary_mixed_seed42_e500/)
- [results/single_strategy_window_summary_k20_seed42/](results/single_strategy_window_summary_k20_seed42/)
- [results/cross_strategy_window_summary_k20_seed42/](results/cross_strategy_window_summary_k20_seed42/)
- [results/dqn_vs_baselines_summary/](results/dqn_vs_baselines_summary/)
- [results/multi_seed_window_summary_mixed_5seed/](results/multi_seed_window_summary_mixed_5seed/)
- [results/multi_seed_strategy_summary_mixed_5seed/](results/multi_seed_strategy_summary_mixed_5seed/)
- [results/multi_seed_state_comparison_5seed/](results/multi_seed_state_comparison_5seed/)
- [results/adaptation_comparison/](results/adaptation_comparison/)
- [results/tabular_fixed_baseline/](results/tabular_fixed_baseline/)

Key figures:

![Five-seed state comparison](results/multi_seed_state_comparison_5seed/multi_seed_state_comparison.png)

![Adaptation reward at 50](results/adaptation_comparison/adaptation_reward_at_50.png)

![Adaptation final reward](results/adaptation_comparison/adaptation_reward_at_200.png)
