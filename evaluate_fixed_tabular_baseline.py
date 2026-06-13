"""Train and evaluate a tabular Q-learning baseline on fixed opponents."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from env import PrisonersDilemmaEnv


DEFAULT_STRATEGIES = [
    "always_cooperate",
    "always_defect",
    "tit_for_tat",
    "grudger",
    "forgiving_tit_for_tat",
]

THEORETICAL_REFERENCE = {
    "always_cooperate": 1000,
    "always_defect": 200,
    "tit_for_tat": 602,
    "grudger": 602,
    "forgiving_tit_for_tat": 800,
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay", type=float, default=0.995)
    parser.add_argument("--strategies", nargs="+", default=DEFAULT_STRATEGIES)
    parser.add_argument("--results-root", default="results/tabular_fixed_baseline")
    parser.add_argument(
        "--compare-dqn-summary",
        default="results/single_strategy_window_summary_k20_seed42/sweep_summary.csv",
    )
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def nth_last(history, n):
    if len(history) < n:
        return -1
    return int(history[-n])


def tabular_state(env: PrisonersDilemmaEnv):
    return (
        nth_last(env.history[0], 1),
        nth_last(env.history[0], 2),
        nth_last(env.history[1], 1),
        nth_last(env.history[1], 2),
        int(any(action == 1 for action in env.history[0])),
        int(env.iterations % 2),
    )


def epsilon_greedy(q_values, epsilon):
    if random.random() < epsilon:
        return random.randint(0, 1)
    return int(np.argmax(q_values))


def train_q_table(strategy_name: str, args):
    env = PrisonersDilemmaEnv(max_iterations=args.rounds, state_mode="window_summary", history_window=20)
    strategy = env.get_strategy(strategy_name)
    q_table = defaultdict(lambda: np.zeros(2, dtype=np.float32))
    epsilon = args.epsilon_start

    for _ in range(args.episodes):
        env.reset()
        done = False
        while not done:
            state = tabular_state(env)
            action = epsilon_greedy(q_table[state], epsilon)
            _, reward, done, _, _ = env.step(action, strategy)
            next_state = tabular_state(env)
            next_value = 0.0 if done else float(np.max(q_table[next_state]))
            td_target = reward + args.gamma * next_value
            q_table[state][action] += args.alpha * (td_target - q_table[state][action])
        epsilon = max(args.epsilon_end, epsilon * args.epsilon_decay)
    return q_table


def evaluate_q_table(q_table, strategy_name: str, args):
    env = PrisonersDilemmaEnv(max_iterations=args.rounds, state_mode="window_summary", history_window=20)
    strategy = env.get_strategy(strategy_name)
    episode_scores = []
    cooperate_rates = []
    defect_rates = []

    for _ in range(args.eval_episodes):
        env.reset()
        done = False
        total_score = 0
        cooperations = 0
        defections = 0
        while not done:
            state = tabular_state(env)
            action = int(np.argmax(q_table[state]))
            _, reward, done, player_score, _ = env.step(action, strategy)
            total_score += player_score
            cooperations += int(action == 0)
            defections += int(action == 1)
        episode_scores.append(total_score)
        cooperate_rates.append(cooperations / args.rounds)
        defect_rates.append(defections / args.rounds)

    return {
        "mean_player_score": round(float(np.mean(episode_scores)), 4),
        "mean_agent_cooperate_rate": round(float(np.mean(cooperate_rates)), 4),
        "mean_agent_defect_rate": round(float(np.mean(defect_rates)), 4),
    }


def read_csv(path: Path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows):
    lines = [
        "# Fixed-Opponent Tabular Baseline",
        "",
        "| Strategy | Tabular Score | DQN Score | Reference Score | Tabular Ratio | DQN Ratio | Gap (Tabular-DQN) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['strategy']} | {row['tabular_score']} | {row['dqn_score']} | {row['reference_score']} | "
            f"{row['tabular_ratio']} | {row['dqn_ratio']} | {row['tabular_minus_dqn']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    set_seed(args.seed)
    repo_root = Path(__file__).resolve().parent
    results_root = repo_root / args.results_root
    results_root.mkdir(parents=True, exist_ok=True)

    dqn_rows = read_csv(repo_root / args.compare_dqn_summary)
    dqn_lookup = {row["train_strategy"]: row for row in dqn_rows}

    output_rows = []
    for strategy in args.strategies:
        q_table = train_q_table(strategy, args)
        evaluation = evaluate_q_table(q_table, strategy, args)
        reference = THEORETICAL_REFERENCE[strategy]
        dqn_row = dqn_lookup.get(strategy, {})
        dqn_score = float(dqn_row["mean_player_score"]) if dqn_row else float("nan")
        dqn_ratio = float(dqn_row["score_ratio"]) if dqn_row and dqn_row["score_ratio"] else float("nan")

        output_rows.append(
            {
                "strategy": strategy,
                "tabular_score": evaluation["mean_player_score"],
                "dqn_score": round(dqn_score, 4) if dqn_row else "",
                "reference_score": reference,
                "tabular_ratio": round(evaluation["mean_player_score"] / reference, 4),
                "dqn_ratio": round(dqn_ratio, 4) if dqn_row else "",
                "tabular_minus_dqn": round(evaluation["mean_player_score"] - dqn_score, 4) if dqn_row else "",
                "tabular_cooperate_rate": evaluation["mean_agent_cooperate_rate"],
                "tabular_defect_rate": evaluation["mean_agent_defect_rate"],
            }
        )

    write_csv(results_root / "tabular_fixed_baseline_summary.csv", output_rows)
    write_markdown(results_root / "TABULAR_FIXED_BASELINE_SUMMARY.md", output_rows)
    print(f"Saved fixed tabular baseline results to {results_root}")


if __name__ == "__main__":
    main()
