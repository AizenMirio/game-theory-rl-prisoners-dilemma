"""Train a DQN agent on repeated Prisoner's Dilemma."""

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from agent import Agent
from env import PrisonersDilemmaEnv

ACTION_SIZE = 2


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def moving_average(values, window):
    if len(values) < window:
        return np.array([])
    return np.convolve(values, np.ones(window) / window, mode="valid")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=200, help="Rounds per episode.")
    parser.add_argument(
        "--strategy",
        default="mixed",
        help="Opponent strategy name, or 'mixed' to sample a new strategy each episode.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-update-every", type=int, default=10)
    parser.add_argument("--moving-average-window", type=int, default=5)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay", type=float, default=0.995)
    parser.add_argument(
        "--state-mode",
        choices=["full_history", "window_summary", "strategy_summary"],
        default="full_history",
        help="Observation encoding used by the environment.",
    )
    parser.add_argument(
        "--history-window",
        type=int,
        default=20,
        help="Recent-action window size used by window_summary state mode.",
    )
    parser.add_argument(
        "--agent-arch",
        choices=["mlp", "opponent_gru"],
        default="mlp",
        help="Q-network architecture.",
    )
    parser.add_argument(
        "--aux-opponent-loss-weight",
        type=float,
        default=0.0,
        help="Auxiliary loss weight for opponent classification when supported by the architecture.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.agent_arch == "opponent_gru" and args.state_mode != "window_summary":
        raise ValueError("agent_arch='opponent_gru' currently requires state_mode='window_summary'.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = PrisonersDilemmaEnv(
        max_iterations=args.rounds,
        state_mode=args.state_mode,
        history_window=args.history_window,
    )
    strategy_names = list(env.strategy_registry().keys())
    strategy_to_id = {name: idx for idx, name in enumerate(strategy_names)}
    summary_feature_count = env.state_size - 2 * args.history_window if args.state_mode == "window_summary" else 0
    agent = Agent(
        state_size=env.state_size,
        action_size=ACTION_SIZE,
        lr=args.lr,
        gamma=args.gamma,
        batch_size=args.batch_size,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_decay=args.epsilon_decay,
        agent_arch=args.agent_arch,
        history_window=args.history_window,
        summary_feature_count=summary_feature_count,
        opponent_class_count=len(strategy_names),
        aux_opponent_loss_weight=args.aux_opponent_loss_weight,
    )

    rows = []

    print(
        f"Environment | state_mode={args.state_mode} history_window={args.history_window} state_size={env.state_size}"
    )

    for episode in range(args.episodes):
        state = env.reset()
        total_reward = 0
        total_player_score = 0
        total_computer_score = 0
        agent_cooperations = 0
        agent_defections = 0
        opponent_cooperations = 0
        opponent_defections = 0
        q_losses = []
        aux_losses = []
        total_losses = []
        opponent_accuracies = []
        done = False

        if args.strategy == "mixed":
            strategy_name = env.choose_strategy_name()
            computer_strategy = env.get_strategy(strategy_name)
        else:
            computer_strategy = env.get_strategy(args.strategy)
            strategy_name = args.strategy

        while not done:
            action = agent.act(state)
            next_state, reward, done, player_score, computer_score = env.step(action, computer_strategy)
            agent.store_transition(
                state,
                action,
                reward,
                next_state,
                done,
                opponent_id=strategy_to_id[strategy_name],
            )
            train_stats = agent.train()

            state = next_state
            total_reward += reward
            total_player_score += player_score
            total_computer_score += computer_score
            agent_cooperations += int(action == 0)
            agent_defections += int(action == 1)
            opponent_cooperations += int(env.last_computer_action == 0)
            opponent_defections += int(env.last_computer_action == 1)
            if train_stats is not None:
                q_losses.append(train_stats["q_loss"])
                total_losses.append(train_stats["total_loss"])
                if train_stats["aux_loss"]:
                    aux_losses.append(train_stats["aux_loss"])
                if train_stats["opponent_accuracy"] is not None:
                    opponent_accuracies.append(train_stats["opponent_accuracy"])

        if episode % args.target_update_every == 0:
            agent.update_target_network()
        agent.decay_epsilon()

        rows.append(
            {
                "episode": episode + 1,
                "strategy": strategy_name,
                "total_reward": total_reward,
                "player_score": total_player_score,
                "computer_score": total_computer_score,
                "agent_cooperate_rate": round(agent_cooperations / args.rounds, 6),
                "agent_defect_rate": round(agent_defections / args.rounds, 6),
                "opponent_cooperate_rate": round(opponent_cooperations / args.rounds, 6),
                "opponent_defect_rate": round(opponent_defections / args.rounds, 6),
                "mean_q_loss": round(float(np.mean(q_losses)), 6) if q_losses else "",
                "mean_aux_loss": round(float(np.mean(aux_losses)), 6) if aux_losses else "",
                "mean_total_loss": round(float(np.mean(total_losses)), 6) if total_losses else "",
                "mean_opponent_accuracy": round(float(np.mean(opponent_accuracies)), 6) if opponent_accuracies else "",
                "epsilon": round(agent.epsilon, 6),
            }
        )

        should_log = episode == 0 or (episode + 1) % args.log_every == 0 or episode + 1 == args.episodes
        aux_text = ""
        if opponent_accuracies:
            aux_text = f" opp_acc={float(np.mean(opponent_accuracies)):.2f}"
        if should_log:
            print(
                f"Episode {episode + 1:>4}/{args.episodes} | "
                f"strategy={strategy_name:<24} reward={total_reward:>7.1f} "
                f"player={total_player_score:>4} opponent={total_computer_score:>4} "
                f"defect_rate={agent_defections / args.rounds:.2f} epsilon={agent.epsilon:.3f}{aux_text}"
            )

    model_path = output_dir / "prisoners_dilemma_model.pth"
    torch.save(agent.q_network.state_dict(), model_path)

    metrics_path = output_dir / "training_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    config_path = output_dir / "run_config.json"
    config = {
        "episodes": args.episodes,
        "rounds": args.rounds,
        "strategy": args.strategy,
        "seed": args.seed,
        "target_update_every": args.target_update_every,
        "moving_average_window": args.moving_average_window,
        "lr": args.lr,
        "gamma": args.gamma,
        "batch_size": args.batch_size,
        "epsilon_start": args.epsilon_start,
        "epsilon_end": args.epsilon_end,
        "epsilon_decay": args.epsilon_decay,
        "state_mode": args.state_mode,
        "history_window": args.history_window,
        "state_size": env.state_size,
        "agent_arch": args.agent_arch,
        "aux_opponent_loss_weight": args.aux_opponent_loss_weight,
        "opponent_class_count": len(strategy_names),
        "summary_feature_count": summary_feature_count,
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(10, 5))
    defect_rates = [row["agent_defect_rate"] for row in rows]
    epsilons = [row["epsilon"] for row in rows]
    ma = moving_average(defect_rates, args.moving_average_window)
    if len(ma):
        ax.plot(
            range(args.moving_average_window - 1, args.moving_average_window - 1 + len(ma)),
            ma,
            label=f"Rolling defect rate ({args.moving_average_window})",
            linewidth=2,
        )
    ax.plot(epsilons, label="Epsilon", linewidth=2, alpha=0.8)
    ax.set_title(f"DQN training diagnostics ({args.strategy})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Rate")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    plot_path = output_dir / "training_diagnostics.png"
    fig.savefig(plot_path, dpi=160)

    print(f"\nSaved model: {model_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved config: {config_path}")
    print(f"Saved plot: {plot_path}")


if __name__ == "__main__":
    main()
