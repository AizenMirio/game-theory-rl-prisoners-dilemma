"""Train and evaluate one DQN per fixed opponent strategy.

This script is intentionally simple: for each selected opponent strategy, it
trains a fresh model against only that strategy, evaluates the model on the
same strategy, and writes one aggregated CSV/Markdown summary.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path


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
    "random": 600,
    "alternate": 600,
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument(
        "--state-mode",
        choices=["full_history", "window_summary", "strategy_summary"],
        default="full_history",
        help="Observation encoding used during training.",
    )
    parser.add_argument(
        "--history-window",
        type=int,
        default=20,
        help="Recent-action window size used by window_summary state mode.",
    )
    parser.add_argument("--agent-arch", choices=["mlp", "opponent_gru"], default="mlp")
    parser.add_argument("--aux-opponent-loss-weight", type=float, default=0.0)
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=DEFAULT_STRATEGIES,
        help="Fixed opponent strategies to sweep.",
    )
    parser.add_argument("--output-root", default="outputs/single_strategy_payoff_history_seed42")
    parser.add_argument("--results-root", default="results/single_strategy_payoff_history_seed42")
    return parser.parse_args()


def run_command(args, cwd):
    print(" ".join(args))
    subprocess.run(args, cwd=cwd, check=True)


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


def write_markdown(path: Path, rows):
    lines = [
        "# Single-Strategy Sweep",
        "",
        "Each row below trains one DQN against exactly one fixed opponent strategy, then evaluates that model on the same strategy.",
        "",
        "| Train Strategy | Mean Score | Opponent Score | Cooperate Rate | Defect Rate | Final Epsilon | Reference Score | Score Ratio |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['train_strategy']} | {row['mean_player_score']} | {row['mean_computer_score']} | "
            f"{row['mean_agent_cooperate_rate']} | {row['mean_agent_defect_rate']} | {row['final_epsilon']} | "
            f"{row['reference_score']} | {row['score_ratio']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    cwd = Path(__file__).resolve().parent
    python_exe = sys.executable

    output_root = cwd / args.output_root
    results_root = cwd / args.results_root
    output_root.mkdir(parents=True, exist_ok=True)
    results_root.mkdir(parents=True, exist_ok=True)

    aggregate_rows = []

    for strategy in args.strategies:
        strategy_output = output_root / strategy
        strategy_results = results_root / strategy
        strategy_output.mkdir(parents=True, exist_ok=True)
        strategy_results.mkdir(parents=True, exist_ok=True)

        run_command(
            [
                python_exe,
                "train.py",
                "--strategy",
                strategy,
                "--episodes",
                str(args.episodes),
                "--rounds",
                str(args.rounds),
                "--seed",
                str(args.seed),
                "--log-every",
                str(args.log_every),
                "--state-mode",
                args.state_mode,
                "--history-window",
                str(args.history_window),
                "--agent-arch",
                args.agent_arch,
                "--aux-opponent-loss-weight",
                str(args.aux_opponent_loss_weight),
                "--output-dir",
                str(strategy_output),
            ],
            cwd=cwd,
        )

        run_command(
            [
                python_exe,
                "evaluate.py",
                "--model-path",
                str(strategy_output / "prisoners_dilemma_model.pth"),
                "--strategy",
                strategy,
                "--episodes",
                str(args.eval_episodes),
                "--rounds",
                str(args.rounds),
                "--seed",
                str(args.seed),
                "--quiet",
                "--output-dir",
                str(strategy_output),
            ],
            cwd=cwd,
        )

        training_metrics = read_csv(strategy_output / "training_metrics.csv")
        evaluation_summary = read_csv(strategy_output / "evaluation_summary.csv")
        summary_row = evaluation_summary[0]
        final_training_row = training_metrics[-1]

        aggregate_row = {
            "train_strategy": strategy,
            "eval_strategy": summary_row["strategy"],
            "episodes": summary_row["episodes"],
            "mean_reward": summary_row["mean_reward"],
            "mean_player_score": summary_row["mean_player_score"],
            "mean_computer_score": summary_row["mean_computer_score"],
            "mean_agent_cooperate_rate": summary_row["mean_agent_cooperate_rate"],
            "mean_agent_defect_rate": summary_row["mean_agent_defect_rate"],
            "mean_opponent_cooperate_rate": summary_row["mean_opponent_cooperate_rate"],
            "mean_opponent_defect_rate": summary_row["mean_opponent_defect_rate"],
            "final_epsilon": final_training_row["epsilon"],
            "reference_score": THEORETICAL_REFERENCE.get(strategy, ""),
            "score_ratio": "",
        }
        if aggregate_row["reference_score"]:
            ratio = float(aggregate_row["mean_player_score"]) / float(aggregate_row["reference_score"])
            aggregate_row["score_ratio"] = f"{ratio:.4f}"
        aggregate_rows.append(aggregate_row)

        for filename in [
            "training_metrics.csv",
            "training_diagnostics.png",
            "evaluation_metrics.csv",
            "evaluation_summary.csv",
        ]:
            shutil.copy2(strategy_output / filename, strategy_results / filename)

    aggregate_csv = results_root / "sweep_summary.csv"
    aggregate_md = results_root / "SWEEP_SUMMARY.md"
    write_csv(aggregate_csv, aggregate_rows)
    write_markdown(aggregate_md, aggregate_rows)

    print(f"Saved aggregate CSV: {aggregate_csv}")
    print(f"Saved aggregate Markdown: {aggregate_md}")


if __name__ == "__main__":
    main()
