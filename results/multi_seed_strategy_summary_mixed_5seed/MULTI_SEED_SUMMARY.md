# Multi-Seed Summary

Train strategy: `mixed`
Evaluation strategy: `all`
State mode: `strategy_summary`
History window: `20`
Agent architecture: `mlp`
Aux opponent loss weight: `0.0`
Seeds: `0, 1, 2, 3, 4`

| Opponent | Mean Score | Std Score | Mean Cooperate Rate | Std Cooperate Rate | Mean Defect Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| alternate | 591.6 | 9.7488 | 0.032 | 0.0452 | 0.968 |
| always_cooperate | 968.0 | 60.0133 | 0.08 | 0.15 | 0.92 |
| always_defect | 144.4 | 51.5077 | 0.278 | 0.2575 | 0.722 |
| forgiving_tit_for_tat | 767.2 | 24.9351 | 0.513 | 0.0783 | 0.487 |
| grudger | 174.8 | 50.874 | 0.35 | 0.3348 | 0.65 |
| random | 575.6133 | 32.3849 | 0.0786 | 0.1085 | 0.9214 |
| tit_for_tat | 503.8 | 151.3161 | 0.738 | 0.3748 | 0.262 |
