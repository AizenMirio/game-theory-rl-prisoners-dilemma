# Results Notes

This file summarizes the current project outputs.

## Main Configuration

- reward: `agent_payoff`
- episodes: `500`
- rounds: `200`
- evaluation episodes per opponent: `30`
- mixed-opponent training unless otherwise stated

## Mixed-Opponent State Comparison

Single-seed (`seed=42`) results:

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

## Opponent-Aware GRU

Single-seed (`seed=42`) results:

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

## Fixed-Opponent Sweep

`window_summary` fixed-opponent DQN:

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

## Hand-Coded Rule Baselines

Mixed `window_summary` DQN versus best rule baseline:

| Opponent | DQN Score | Best Rule Baseline | Baseline Score | Gap |
| --- | ---: | --- | ---: | ---: |
| Always Cooperate | 970.0 | Always Defect | 1000.0 | -30.0 |
| Always Defect | 194.0 | Always Defect | 200.0 | -6.0 |
| Tit for Tat | 525.0 | Always Cooperate | 600.0 | -75.0 |
| Grudger | 197.0 | Always Cooperate | 600.0 | -403.0 |
| Forgiving Tit for Tat | 641.0 | Alternate | 800.0 | -159.0 |
| Random | 435.9 | Always Defect | 597.9 | -162.0 |
| Alternate | 545.0 | Always Defect | 600.0 | -55.0 |

## Five-Seed State Comparison

`window_summary` versus `strategy_summary` with `seeds = 0, 1, 2, 3, 4`:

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

## Adaptation Comparison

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
