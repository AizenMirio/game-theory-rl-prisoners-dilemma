# Mixed DQN Vs Best Rule-Based Baseline

The DQN below is the mixed-opponent compact-state run. For each opponent, the comparison uses the best mean score achieved by any hand-coded agent baseline.

| Opponent | Mixed DQN Score | Best Baseline | Baseline Score | Gap |
| --- | ---: | --- | ---: | ---: |
| Always Cooperate | 970.0 | Always Defect | 1000.0 | -30.0 |
| Always Defect | 194.0 | Always Defect | 200.0 | -6.0 |
| Tit for Tat | 525.0 | Always Cooperate | 600.0 | -75.0 |
| Grudger | 197.0 | Always Cooperate | 600.0 | -403.0 |
| Forgiving TFT | 641.0 | Alternate | 800.0 | -159.0 |
| Random | 435.8667 | Always Defect | 597.8667 | -162.0 |
| Alternate | 545.0 | Always Defect | 600.0 | -55.0 |
