# Cross-Strategy Evaluation

Each row is a model trained on one fixed opponent. Each column is the opponent used at evaluation time.

## Mean Agent Score

| Train \ Eval | Always Cooperate | Always Defect | Tit for Tat | Grudger | Forgiving TFT | Random | Alternate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Always Cooperate | 1000 | 200 | 204 | 204 | 208 | 591.2333 | 600 |
| Always Defect | 1000 | 200 | 204 | 204 | 208 | 591.6 | 600 |
| Tit for Tat | 788 | 6 | 596 | 51 | 610 | 307 | 330 |
| Grudger | 600 | 188 | 600 | 600 | 600 | 470.7 | 575 |
| Forgiving TFT | 800 | 66 | 510 | 69 | 788 | 437.6333 | 470 |

## Inferred Policy Archetypes

| Train Strategy | Mean Cooperate Rate Across Evals | Inferred Archetype |
| --- | ---: | --- |
| Always Cooperate | 0.000 | defect-heavy exploit |
| Always Defect | 0.000 | defect-heavy exploit |
| Tit for Tat | 0.899 | cooperate-heavy reciprocal |
| Grudger | 0.650 | mixed / selective |
| Forgiving TFT | 0.570 | mixed / selective |

Rows with similar matrices are behaving like the same broad policy template. If multiple training strategies collapse into the same archetype, the network is not doing robust online opponent identification.

