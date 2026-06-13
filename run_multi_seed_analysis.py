"""Train and aggregate repeated runs across multiple seeds."""

from __future__ import annotations

import argparse
import csv
import statistics
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-strategy", default="mixed")
    parser.add_argument("--eval-strategy", default="all")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument(
        "--state-mode",
        choices=["full_history", "window_summary", "strategy_summary"],
        default="window_summary",
    )
    parser.add_argument("--history-window", type=int, default=20)
    parser.add_argument("--agent-arch", choices=["mlp", "opponent_gru"], default="mlp")
    parser.add_argument("--aux-opponent-loss-weight", type=float, default=0.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--output-root", default="outputs/multi_seed")
    parser.add_argument("--results-root", default="results/multi_seed")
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


def write_markdown(path: Path, aggregate_rows, config):
    lines = [
        "# Multi-Seed Summary",
        "",
        f"Train strategy: `{config['train_strategy']}`",
        f"Evaluation strategy: `{config['eval_strategy']}`",
        f"State mode: `{config['state_mode']}`",
        f"History window: `{config['history_window']}`",
        f"Agent architecture: `{config['agent_arch']}`",
        f"Aux opponent loss weight: `{config['aux_opponent_loss_weight']}`",
        f"Seeds: `{', '.join(str(seed) for seed in config['seeds'])}`",
        "",
        "| Opponent | Mean Score | Std Score | Mean Cooperate Rate | Std Cooperate Rate | Mean Defect Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in aggregate_rows:
        lines.append(
            f"| {row['strategy']} | {row['mean_player_score']} | {row['std_player_score']} | "
            f"{row['mean_agent_cooperate_rate']} | {row['std_agent_cooperate_rate']} | "
            f"{row['mean_agent_defect_rate']} |"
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

    per_seed_rows = []
    grouped = {}

    for seed in args.seeds:
        seed_output = output_root / f"seed_{seed}"
        seed_output.mkdir(parents=True, exist_ok=True)

        run_command(
            [
                python_exe,
                "train.py",
                "--strategy",
                args.train_strategy,
                "--episodes",
                str(args.episodes),
                "--rounds",
                str(args.rounds),
                "--seed",
                str(seed),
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
                str(seed_output),
            ],
            cwd=cwd,
        )

        run_command(
            [
                python_exe,
                "evaluate.py",
                "--model-path",
                str(seed_output / "prisoners_dilemma_model.pth"),
                "--strategy",
                args.eval_strategy,
                "--episodes",
                str(args.eval_episodes),
                "--seed",
                str(seed),
                "--quiet",
                "--output-dir",
                str(seed_output),
            ],
            cwd=cwd,
        )

        summary_rows = read_csv(seed_output / "evaluation_summary.csv")
        for row in summary_rows:
            seed_row = {
                "seed": seed,
                "strategy": row["strategy"],
                "mean_player_score": row["mean_player_score"],
                "mean_computer_score": row["mean_computer_score"],
                "mean_agent_cooperate_rate": row["mean_agent_cooperate_rate"],
                "mean_agent_defect_rate": row["mean_agent_defect_rate"],
            }
            per_seed_rows.append(seed_row)
            grouped.setdefault(row["strategy"], []).append(seed_row)

    aggregate_rows = []
    for strategy, rows in grouped.items():
        scores = [float(row["mean_player_score"]) for row in rows]
        coop_rates = [float(row["mean_agent_cooperate_rate"]) for row in rows]
        defect_rates = [float(row["mean_agent_defect_rate"]) for row in rows]
        aggregate_rows.append(
            {
                "strategy": strategy,
                "seed_count": len(rows),
                "mean_player_score": round(statistics.mean(scores), 4),
                "std_player_score": round(statistics.pstdev(scores), 4),
                "mean_agent_cooperate_rate": round(statistics.mean(coop_rates), 4),
                "std_agent_cooperate_rate": round(statistics.pstdev(coop_rates), 4),
                "mean_agent_defect_rate": round(statistics.mean(defect_rates), 4),
                "std_agent_defect_rate": round(statistics.pstdev(defect_rates), 4),
            }
        )

    aggregate_rows.sort(key=lambda row: row["strategy"])
    write_csv(results_root / "multi_seed_per_seed.csv", per_seed_rows)
    write_csv(results_root / "multi_seed_summary.csv", aggregate_rows)
    write_markdown(
        results_root / "MULTI_SEED_SUMMARY.md",
        aggregate_rows,
        {
            "train_strategy": args.train_strategy,
            "eval_strategy": args.eval_strategy,
            "state_mode": args.state_mode,
            "history_window": args.history_window,
            "agent_arch": args.agent_arch,
            "aux_opponent_loss_weight": args.aux_opponent_loss_weight,
            "seeds": args.seeds,
        },
    )
    print(f"Saved multi-seed analysis to {results_root}")


if __name__ == "__main__":
    main()
