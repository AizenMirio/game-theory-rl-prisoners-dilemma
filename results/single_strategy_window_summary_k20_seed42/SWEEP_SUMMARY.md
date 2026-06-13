# Single-Strategy Sweep

Each row below trains one DQN against exactly one fixed opponent strategy, then evaluates that model on the same strategy.

| Train Strategy | Mean Score | Opponent Score | Cooperate Rate | Defect Rate | Final Epsilon | Reference Score | Score Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| always_cooperate | 1000 | 0 | 0.0 | 1.0 | 0.081572 | 1000 | 1.0000 |
| always_defect | 200 | 200 | 0.0 | 1.0 | 0.081572 | 200 | 1.0000 |
| tit_for_tat | 596 | 591 | 0.97 | 0.03 | 0.081572 | 602 | 0.9900 |
| grudger | 600 | 600 | 1.0 | 0.0 | 0.081572 | 602 | 0.9967 |
| forgiving_tit_for_tat | 788 | 303 | 0.49 | 0.51 | 0.081572 | 800 | 0.9850 |
