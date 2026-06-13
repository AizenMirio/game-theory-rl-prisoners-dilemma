"""Evaluate a trained DQN agent against Prisoner's Dilemma strategies."""

import argparse
import csv
import json
import random
import statistics
from pathlib import Path

import torch

from agent import Agent
from env import PrisonersDilemmaEnv

ACTION_SIZE = 2


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="outputs/prisoners_dilemma_model.pth")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--rounds", type=int)
    parser.add_argument(
        "--strategy",
        default="all",
        help="Strategy name, 'mixed', or 'all' to evaluate each named strategy.",
    )
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config-path", help="Optional training config JSON to reuse matching state settings.")
    parser.add_argument(
        "--state-mode",
        choices=["full_history", "window_summary", "strategy_summary"],
        help="Observation encoding used by the environment.",
    )
    parser.add_argument(
        "--history-window",
        type=int,
        help="Recent-action window size used by window_summary state mode.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print every round.")
    parser.add_argument("--quiet", action="store_true", help="Only print output file paths.")
    return parser.parse_args()


def resolve_eval_config(args):
    config = {}
    if args.config_path:
        config_path = Path(args.config_path)
    else:
        config_path = Path(args.model_path).with_name("run_config.json")
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))

    rounds = args.rounds if args.rounds is not None else config.get("rounds", 200)
    state_mode = args.state_mode or config.get("state_mode", "full_history")
    history_window = (
        args.history_window if args.history_window is not None else config.get("history_window", 20)
    )
    agent_arch = config.get("agent_arch", "mlp")
    aux_opponent_loss_weight = config.get("aux_opponent_loss_weight", 0.0)
    return rounds, state_mode, history_window, agent_arch, aux_opponent_loss_weight, config_path if config else None


def evaluate_strategy(agent, env, strategy_name, episodes, strategy_to_id, verbose=False, quiet=False):
    rows = []
    strategy = None if strategy_name == "mixed" else env.get_strategy(strategy_name)

    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        total_player_score = 0
        total_computer_score = 0
        agent_cooperations = 0
        agent_defections = 0
        opponent_cooperations = 0
        opponent_defections = 0
        opponent_predictions = []
        done = False
        if strategy_name == "mixed":
            actual_strategy_name = env.choose_strategy_name()
            computer_strategy = env.get_strategy(actual_strategy_name)
        else:
            actual_strategy_name = strategy_name
            computer_strategy = strategy

        if verbose:
            print(f"\nEpisode {episode + 1}/{episodes} | strategy={actual_strategy_name}")
            print(f"{'Round':<8}{'Agent':<12}{'Opponent':<12}{'Agent Payoff':<14}{'Opponent Payoff':<15}")
            print("-" * 65)

        while not done:
            q_values, opponent_logits = agent.policy_outputs(state)
            if opponent_logits is not None:
                predicted_id = int(opponent_logits.argmax())
                opponent_predictions.append(int(predicted_id == strategy_to_id[actual_strategy_name]))
            if random.random() < agent.epsilon:
                action = random.randint(0, agent.action_size - 1)
            else:
                action = int(torch.tensor(q_values).argmax().item())
            next_state, reward, done, player_score, computer_score = env.step(action, computer_strategy)
            state = next_state
            total_reward += reward
            total_player_score += player_score
            total_computer_score += computer_score
            agent_cooperations += int(action == 0)
            agent_defections += int(action == 1)
            opponent_cooperations += int(env.last_computer_action == 0)
            opponent_defections += int(env.last_computer_action == 1)

            if verbose:
                player_action = "cooperate" if action == 0 else "defect"
                computer_action = "cooperate" if env.last_computer_action == 0 else "defect"
                print(
                    f"{env.iterations:<8}{player_action:<12}{computer_action:<12}"
                    f"{player_score:<14}{computer_score:<15}"
                )

        rows.append(
            {
                "strategy": actual_strategy_name,
                "episode": episode + 1,
                "total_reward": total_reward,
                "player_score": total_player_score,
                "computer_score": total_computer_score,
                "agent_cooperate_rate": round(agent_cooperations / env.max_iterations, 6),
                "agent_defect_rate": round(agent_defections / env.max_iterations, 6),
                "opponent_cooperate_rate": round(opponent_cooperations / env.max_iterations, 6),
                "opponent_defect_rate": round(opponent_defections / env.max_iterations, 6),
                "opponent_prediction_accuracy": round(sum(opponent_predictions) / len(opponent_predictions), 6)
                if opponent_predictions
                else "",
            }
        )
        if not quiet:
            print(
                f"strategy={actual_strategy_name:<24} episode={episode + 1:>3} "
                f"reward={total_reward:>7.1f} player={total_player_score:>4} "
                f"opponent={total_computer_score:>4} defect_rate={agent_defections / env.max_iterations:.2f}"
            )
    return rows


def summarize(rows):
    by_strategy = {}
    for row in rows:
        by_strategy.setdefault(row["strategy"], []).append(row)

    summary_rows = []
    strategy_order = list(PrisonersDilemmaEnv().strategy_registry().keys())
    strategy_order.append("mixed")
    for strategy in [name for name in strategy_order if name in by_strategy]:
        strategy_rows = by_strategy[strategy]
        summary_rows.append(
            {
                "strategy": strategy,
                "episodes": len(strategy_rows),
                "mean_reward": round(statistics.mean(row["total_reward"] for row in strategy_rows), 4),
                "mean_player_score": round(statistics.mean(row["player_score"] for row in strategy_rows), 4),
                "mean_computer_score": round(statistics.mean(row["computer_score"] for row in strategy_rows), 4),
                "mean_agent_cooperate_rate": round(
                    statistics.mean(row["agent_cooperate_rate"] for row in strategy_rows), 4
                ),
                "mean_agent_defect_rate": round(
                    statistics.mean(row["agent_defect_rate"] for row in strategy_rows), 4
                ),
                "mean_opponent_cooperate_rate": round(
                    statistics.mean(row["opponent_cooperate_rate"] for row in strategy_rows), 4
                ),
                "mean_opponent_defect_rate": round(
                    statistics.mean(row["opponent_defect_rate"] for row in strategy_rows), 4
                ),
                "mean_opponent_prediction_accuracy": round(
                    statistics.mean(
                        float(row["opponent_prediction_accuracy"])
                        for row in strategy_rows
                        if row["opponent_prediction_accuracy"] != ""
                    ),
                    4,
                )
                if any(row["opponent_prediction_accuracy"] != "" for row in strategy_rows)
                else "",
            }
        )
    return summary_rows


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rounds, state_mode, history_window, agent_arch, aux_opponent_loss_weight, config_path = resolve_eval_config(args)
    env = PrisonersDilemmaEnv(
        max_iterations=rounds,
        state_mode=state_mode,
        history_window=history_window,
    )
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
        aux_opponent_loss_weight=aux_opponent_loss_weight,
    )
    agent.q_network.load_state_dict(torch.load(args.model_path, map_location="cpu"))
    agent.q_network.eval()
    agent.epsilon = 0

    if not args.quiet:
        source = str(config_path) if config_path else "CLI/defaults"
        print(
            f"Environment | state_mode={state_mode} history_window={history_window} "
            f"state_size={env.state_size} rounds={rounds} arch={agent_arch} source={source}"
        )

    if args.strategy == "all":
        strategies = list(env.strategy_registry().keys())
    elif args.strategy == "mixed":
        strategies = ["mixed"]
    else:
        env.get_strategy(args.strategy)
        strategies = [args.strategy]

    rows = []
    for strategy_name in strategies:
        rows.extend(
            evaluate_strategy(agent, env, strategy_name, args.episodes, strategy_to_id, args.verbose, args.quiet)
        )

    metrics_path = output_dir / "evaluation_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = summarize(rows)
    summary_path = output_dir / "evaluation_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nSaved evaluation metrics: {metrics_path}")
    print(f"Saved evaluation summary: {summary_path}")


if __name__ == "__main__":
    main()


