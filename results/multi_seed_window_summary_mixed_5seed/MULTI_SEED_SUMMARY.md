# Multi-Seed Summary

Train strategy: `mixed`
Evaluation strategy: `all`
State mode: `window_summary`
History window: `20`
Agent architecture: `mlp`
Aux opponent loss weight: `0.0`
Seeds: `0, 1, 2, 3, 4`

| Opponent | Mean Score | Std Score | Mean Cooperate Rate | Std Cooperate Rate | Mean Defect Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| alternate | 578.4 | 22.2944 | 0.072 | 0.0698 | 0.928 |
| always_cooperate | 930.8 | 67.4875 | 0.173 | 0.1687 | 0.827 |
| always_defect | 172.0 | 45.607 | 0.14 | 0.228 | 0.86 |
| forgiving_tit_for_tat | 705.0 | 115.6996 | 0.431 | 0.0996 | 0.569 |
| grudger | 178.4 | 45.3502 | 0.188 | 0.2212 | 0.812 |
| random | 517.8133 | 68.4528 | 0.2719 | 0.2263 | 0.7281 |
| tit_for_tat | 498.0 | 115.1625 | 0.65 | 0.3235 | 0.35 |
