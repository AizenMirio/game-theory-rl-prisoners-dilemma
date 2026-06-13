"""Evaluate adaptation-speed metrics for a trained agent."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from agent import Agent
from env import PrisonersDilemmaEnv


ACTION_SIZE = 2
CHECKPOINTS = [10, 25, 50, 100, 200]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config-path")
    parser.add_argument("--label", default="model")
    return parser.parse_args()


def resolve_eval_config(model_path: Path, config_path_arg: str | None):
    config = {}
    config_path = Path(config_path_arg) if config_path_arg else model_path.with_name("run_config.json")
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    rounds = int(config.get("rounds", 200))
    state_mode = config.get("state_mode", "full_history")
    history_window = int(config.get("history_window", 20))
    agent_arch = config.get("agent_arch", "mlp")
    aux_opponent_loss_weight = float(config.get("aux_opponent_loss_weight", 0.0))
    return rounds, state_mode, history_window, agent_arch, aux_opponent_loss_weight


def stabilization_round(actions, window=20, tolerance=0.1):
    if len(actions) <= window:
        return len(actions)
    final_rate = float(np.mean(np.array(actions[-window:]) == 0))
    for start in range(0, len(actions) - window + 1):
        current_rate = float(np.mean(np.array(actions[start : start + window]) == 0))
        if abs(current_rate - final_rate) <= tolerance:
            return start + 1
    return len(actions)


def reward_at_checkpoints(cumulative_rewards):
    output = {}
    for checkpoint in CHECKPOINTS:
        index = min(checkpoint, len(cumulative_rewards)) - 1
        output[checkpoint] = cumulative_rewards[index]
    return output


def cooperate_rate_prefix(actions, checkpoint):
    prefix = actions[:checkpoint]
    return float(np.mean(np.array(prefix) == 0)) if prefix else 0.0


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows, label: str):
    lines = [
        f"# Adaptation Metrics: {label}",
        "",
        "| Opponent | Reward@10 | Reward@25 | Reward@50 | Reward@100 | Reward@200 | Coop@50 | Coop Final | Stabilization Round | Opponent Pred Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['strategy']} | {row['reward_at_10']} | {row['reward_at_25']} | {row['reward_at_50']} | "
            f"{row['reward_at_100']} | {row['reward_at_200']} | {row['coop_rate_at_50']} | "
            f"{row['coop_rate_final']} | {row['stabilization_round']} | {row['opponent_prediction_accuracy']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_curve_plot(curves, out_path: Path, label: str):
    fig, ax = plt.subplots(figsize=(13, 7), facecolor="white")
    for strategy, values in curves.items():
        ax.plot(values, linewidth=2, label=strategy)
    ax.set_title(f"Adaptation Curves: {label}", fontsize=18, fontweight="bold", pad=14)
    ax.set_xlabel("Round")
    ax.set_ylabel("Mean cumulative reward")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model_path = Path(args.model_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rounds, state_mode, history_window, agent_arch, aux_weight = resolve_eval_config(model_path, args.config_path)
    env = PrisonersDilemmaEnv(max_iterations=rounds, state_mode=state_mode, history_window=history_window)
    strategy_names = list(env.strategy_registry().keys())
    strategy_to_id = {name: idx for idx, name in enumerate(strategy_names)}
    summary_feature_count = env.state_size - 2 * history_window if state_mode == "window_summary" else 0
    agent = Agent(
        state_size=env.state_size,
        action_size=ACTION_SIZE,
        agent_arch=agent_arch,
        history_window=history_window,
        summary_feature_count=summary_feature_count,
        opponent_class_count=len(strategy_names),
        aux_opponent_loss_weight=aux_weight,
    )
    agent.q_network.load_state_dict(torch.load(model_path, map_location="cpu"))
    agent.q_network.eval()
    agent.epsilon = 0

    summary_rows = []
    curves = {}

    for strategy_name in strategy_names:
        strategy = env.get_strategy(strategy_name)
        checkpoint_rewards = {checkpoint: [] for checkpoint in CHECKPOINTS}
        coop_50 = []
        coop_final = []
        stabilization = []
        prediction_accuracy = []
        cumulative_trajectories = []

        for _ in range(args.episodes):
            state = env.reset()
            done = False
            actions = []
            cumulative_rewards = []
            total_reward = 0
            prediction_hits = []

            while not done:
                q_values, opponent_logits = agent.policy_outputs(state)
                action = int(np.argmax(q_values))
                if opponent_logits is not None:
                    predicted_id = int(np.argmax(opponent_logits))
                    prediction_hits.append(int(predicted_id == strategy_to_id[strategy_name]))
                next_state, reward, done, _, _ = env.step(action, strategy)
                total_reward += reward
                actions.append(action)
                cumulative_rewards.append(total_reward)
                state = next_state

            rewards_by_checkpoint = reward_at_checkpoints(cumulative_rewards)
            for checkpoint, value in rewards_by_checkpoint.items():
                checkpoint_rewards[checkpoint].append(value)
            coop_50.append(cooperate_rate_prefix(actions, 50))
            coop_final.append(float(np.mean(np.array(actions) == 0)))
            stabilization.append(stabilization_round(actions))
            if prediction_hits:
                prediction_accuracy.append(float(np.mean(prediction_hits)))
            cumulative_trajectories.append(cumulative_rewards)

        mean_curve = np.mean(np.array(cumulative_trajectories), axis=0)
        curves[strategy_name] = mean_curve
        summary_rows.append(
            {
                "strategy": strategy_name,
                "reward_at_10": round(statistics.mean(checkpoint_rewards[10]), 4),
                "reward_at_25": round(statistics.mean(checkpoint_rewards[25]), 4),
                "reward_at_50": round(statistics.mean(checkpoint_rewards[50]), 4),
                "reward_at_100": round(statistics.mean(checkpoint_rewards[100]), 4),
                "reward_at_200": round(statistics.mean(checkpoint_rewards[200]), 4),
                "coop_rate_at_50": round(statistics.mean(coop_50), 4),
                "coop_rate_final": round(statistics.mean(coop_final), 4),
                "stabilization_round": round(statistics.mean(stabilization), 2),
                "opponent_prediction_accuracy": round(statistics.mean(prediction_accuracy), 4)
                if prediction_accuracy
                else "",
            }
        )

    write_csv(output_dir / "adaptation_summary.csv", summary_rows)
    write_markdown(output_dir / "ADAPTATION_SUMMARY.md", summary_rows, args.label)
    save_curve_plot(curves, output_dir / "adaptation_curves.png", args.label)
    print(f"Saved adaptation metrics to {output_dir}")


if __name__ == "__main__":
    main()
