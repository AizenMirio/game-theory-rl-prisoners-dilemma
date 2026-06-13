"""Evaluate simple hand-coded agent baselines against the environment opponents."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from env import PrisonersDilemmaEnv


AGENT_BASELINES = [
    "always_cooperate",
    "always_defect",
    "tit_for_tat",
    "grudger",
    "forgiving_tit_for_tat",
    "alternate",
    "win_stay_lose_shift",
    "random",
]

EVAL_OPPONENTS = [
    "always_cooperate",
    "always_defect",
    "tit_for_tat",
    "grudger",
    "forgiving_tit_for_tat",
    "random",
    "alternate",
]

LABELS = {
    "always_cooperate": "Always Cooperate",
    "always_defect": "Always Defect",
    "tit_for_tat": "Tit for Tat",
    "grudger": "Grudger",
    "forgiving_tit_for_tat": "Forgiving TFT",
    "alternate": "Alternate",
    "win_stay_lose_shift": "Win-Stay Lose-Shift",
    "random": "Random",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--output-dir", default="results/rule_based_baselines")
    return parser.parse_args()


def always_cooperate(_, __):
    return 0


def always_defect(_, __):
    return 1


def tit_for_tat(agent_history, _):
    return agent_history[-1] if agent_history else 0


def grudger(agent_history, _):
    return 1 if any(action == 1 for action in agent_history) else 0


def forgiving_tit_for_tat(agent_history, _):
    if len(agent_history) >= 2 and agent_history[-1] == 1 and agent_history[-2] == 1:
        return 1
    return 0


def win_stay_lose_shift(agent_history, opponent_history):
    if not agent_history:
        return 0
    last_agent = agent_history[-1]
    last_opponent = opponent_history[-1]
    last_payoff = {
        (0, 0): 3,
        (0, 1): 0,
        (1, 0): 5,
        (1, 1): 1,
    }[(last_agent, last_opponent)]
    if last_payoff >= 3:
        return last_agent
    return 1 - last_agent


def random_policy(_, __):
    return np.random.randint(0, 2)


def alternate_policy(agent_history, _):
    return len(agent_history) % 2


AGENT_POLICY_REGISTRY = {
    "always_cooperate": always_cooperate,
    "always_defect": always_defect,
    "tit_for_tat": tit_for_tat,
    "grudger": grudger,
    "forgiving_tit_for_tat": forgiving_tit_for_tat,
    "alternate": alternate_policy,
    "win_stay_lose_shift": win_stay_lose_shift,
    "random": random_policy,
}


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def evaluate_pair(agent_policy_name, opponent_name, rounds, episodes):
    policy_fn = AGENT_POLICY_REGISTRY[agent_policy_name]
    env = PrisonersDilemmaEnv(max_iterations=rounds)
    opponent_strategy = env.get_strategy(opponent_name)

    rows = []
    for episode in range(episodes):
        env.reset()
        total_agent = 0
        total_opponent = 0
        agent_cooperations = 0
        agent_defections = 0
        done = False

        while not done:
            action = policy_fn(env.history[0], env.history[1])
            _, reward, done, player_payoff, opponent_payoff = env.step(action, opponent_strategy)
            total_agent += reward
            total_opponent += opponent_payoff
            agent_cooperations += int(action == 0)
            agent_defections += int(action == 1)

        rows.append(
            {
                "agent_policy": agent_policy_name,
                "opponent_strategy": opponent_name,
                "episode": episode + 1,
                "agent_score": total_agent,
                "opponent_score": total_opponent,
                "agent_cooperate_rate": round(agent_cooperations / rounds, 6),
                "agent_defect_rate": round(agent_defections / rounds, 6),
            }
        )
    return rows


def summarize(rows):
    grouped = {}
    for row in rows:
        key = (row["agent_policy"], row["opponent_strategy"])
        grouped.setdefault(key, []).append(row)

    summary = []
    for agent_policy in AGENT_BASELINES:
        for opponent in EVAL_OPPONENTS:
            strategy_rows = grouped[(agent_policy, opponent)]
            summary.append(
                {
                    "agent_policy": agent_policy,
                    "opponent_strategy": opponent,
                    "episodes": len(strategy_rows),
                    "mean_agent_score": round(np.mean([r["agent_score"] for r in strategy_rows]), 4),
                    "mean_opponent_score": round(np.mean([r["opponent_score"] for r in strategy_rows]), 4),
                    "mean_agent_cooperate_rate": round(
                        np.mean([r["agent_cooperate_rate"] for r in strategy_rows]), 4
                    ),
                    "mean_agent_defect_rate": round(
                        np.mean([r["agent_defect_rate"] for r in strategy_rows]), 4
                    ),
                }
            )
    return summary


def write_markdown(path: Path, summary_rows):
    lines = [
        "# Rule-Based Baselines",
        "",
        "Each row is a simple hand-coded agent policy evaluated against each environment opponent.",
        "",
        "| Agent Policy | Opponent | Mean Agent Score | Mean Opponent Score | Cooperate Rate | Defect Rate |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        lines.append(
            f"| {LABELS[row['agent_policy']]} | {LABELS[row['opponent_strategy']]} | "
            f"{row['mean_agent_score']} | {row['mean_opponent_score']} | "
            f"{row['mean_agent_cooperate_rate']} | {row['mean_agent_defect_rate']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_heatmap(summary_rows, out_path: Path):
    lookup = {(row["agent_policy"], row["opponent_strategy"]): float(row["mean_agent_score"]) for row in summary_rows}
    matrix = np.zeros((len(AGENT_BASELINES), len(EVAL_OPPONENTS)))
    for i, agent_policy in enumerate(AGENT_BASELINES):
        for j, opponent in enumerate(EVAL_OPPONENTS):
            matrix[i, j] = lookup[(agent_policy, opponent)]

    fig, ax = plt.subplots(figsize=(12, 7), facecolor="white")
    im = ax.imshow(matrix, cmap="viridis", aspect="auto")
    ax.set_title("Rule-Based Baselines: Mean Agent Score", fontsize=18, fontweight="bold", pad=16)
    ax.set_xticks(range(len(EVAL_OPPONENTS)))
    ax.set_xticklabels([LABELS[name] for name in EVAL_OPPONENTS], rotation=25, ha="right")
    ax.set_yticks(range(len(AGENT_BASELINES)))
    ax.set_yticklabels([LABELS[name] for name in AGENT_BASELINES])

    for i in range(len(AGENT_BASELINES)):
        for j in range(len(EVAL_OPPONENTS)):
            value = matrix[i, j]
            color = "white" if value > matrix.max() * 0.55 else "#111827"
            ax.text(j, i, f"{value:.0f}", ha="center", va="center", color=color, fontsize=9, fontweight="bold")

    fig.colorbar(im, ax=ax, shrink=0.88, label="Mean agent score")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(42)
    rows = []
    for agent_policy in AGENT_BASELINES:
        for opponent in EVAL_OPPONENTS:
            rows.extend(evaluate_pair(agent_policy, opponent, args.rounds, args.episodes))

    summary_rows = summarize(rows)
    write_csv(output_dir / "baseline_episode_metrics.csv", rows)
    write_csv(output_dir / "baseline_summary.csv", summary_rows)
    write_markdown(output_dir / "BASELINE_SUMMARY.md", summary_rows)
    save_heatmap(summary_rows, output_dir / "baseline_score_heatmap.png")
    print(f"Saved baseline evaluation to {output_dir}")


if __name__ == "__main__":
    main()
