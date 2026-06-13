"""Cross-evaluate fixed-opponent DQN models against all available opponents.

This script reuses models trained by `run_single_strategy_sweep.py`. For each
trained model, it runs `evaluate.py --strategy all`, aggregates the results
into matrix-style CSVs, writes a Markdown summary, and generates simple
heatmaps for quick inspection.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


TRAIN_STRATEGIES = [
    "always_cooperate",
    "always_defect",
    "tit_for_tat",
    "grudger",
    "forgiving_tit_for_tat",
]

EVAL_STRATEGIES = [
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
    "random": "Random",
    "alternate": "Alternate",
}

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
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models-root", default="outputs/single_strategy_payoff_history_seed42")
    parser.add_argument("--results-root", default="results/cross_strategy_payoff_history_seed42")
    parser.add_argument("--train-strategies", nargs="+", default=TRAIN_STRATEGIES)
    parser.add_argument("--eval-strategies", nargs="+", default=EVAL_STRATEGIES)
    return parser.parse_args()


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


def run_command(args, cwd):
    print(" ".join(args))
    subprocess.run(args, cwd=cwd, check=True)


def write_matrix_csv(path: Path, row_keys, col_keys, data_lookup, field_name):
    rows = []
    for row_key in row_keys:
        row = {"train_strategy": row_key}
        for col_key in col_keys:
            row[col_key] = data_lookup[(row_key, col_key)][field_name]
        rows.append(row)
    write_csv(path, rows)


def write_markdown(path: Path, train_strategies, eval_strategies, lookup):
    row_profiles = []
    for train in train_strategies:
        coop_rates = [float(lookup[(train, eval_s)]["mean_agent_cooperate_rate"]) for eval_s in eval_strategies]
        avg_coop = sum(coop_rates) / len(coop_rates)
        if avg_coop <= 0.10:
            archetype = "defect-heavy exploit"
        elif avg_coop >= 0.85:
            archetype = "cooperate-heavy reciprocal"
        else:
            archetype = "mixed / selective"
        row_profiles.append((LABELS[train], avg_coop, archetype))

    lines = [
        "# Cross-Strategy Evaluation",
        "",
        "Each row is a model trained on one fixed opponent. Each column is the opponent used at evaluation time.",
        "",
        "## Mean Agent Score",
        "",
        "| Train \\ Eval | " + " | ".join(LABELS[s] for s in eval_strategies) + " |",
        "| --- | " + " | ".join("---:" for _ in eval_strategies) + " |",
    ]
    for train in train_strategies:
        scores = [lookup[(train, eval_s)]["mean_player_score"] for eval_s in eval_strategies]
        lines.append("| " + LABELS[train] + " | " + " | ".join(scores) + " |")

    lines.extend(
        [
            "",
            "## Inferred Policy Archetypes",
            "",
            "| Train Strategy | Mean Cooperate Rate Across Evals | Inferred Archetype |",
            "| --- | ---: | --- |",
        ]
    )
    for label, avg_coop, archetype in row_profiles:
        lines.append(f"| {label} | {avg_coop:.3f} | {archetype} |")
    lines.extend(
        [
            "",
            "Rows with similar matrices are behaving like the same broad policy template. "
            "If multiple training strategies collapse into the same archetype, the network is not doing robust online opponent identification.",
            "",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_heatmap(train_strategies, eval_strategies, lookup, field_name, out_path, title, cmap, fmt=".0f", reference=False):
    matrix = np.zeros((len(train_strategies), len(eval_strategies)), dtype=float)
    for i, train in enumerate(train_strategies):
        for j, eval_s in enumerate(eval_strategies):
            value = float(lookup[(train, eval_s)][field_name])
            if reference:
                value /= THEORETICAL_REFERENCE[eval_s]
            matrix[i, j] = value

    fig, ax = plt.subplots(figsize=(12, 6.5), facecolor="white")
    im = ax.imshow(matrix, cmap=cmap, aspect="auto")
    ax.set_title(title, fontsize=18, fontweight="bold", pad=16)
    ax.set_xticks(range(len(eval_strategies)))
    ax.set_xticklabels([LABELS[s] for s in eval_strategies], rotation=25, ha="right")
    ax.set_yticks(range(len(train_strategies)))
    ax.set_yticklabels([LABELS[s] for s in train_strategies])

    for i in range(len(train_strategies)):
        for j in range(len(eval_strategies)):
            value = matrix[i, j]
            shown = f"{value:{fmt}}" if not reference else f"{100 * value:.0f}%"
            color = "white" if (value > 0.65 if reference else value > matrix.max() * 0.55) else "#111827"
            ax.text(j, i, shown, ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, shrink=0.88)
    cbar.set_label("Reference-normalized score" if reference else field_name.replace("_", " ").title())
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    cwd = Path(__file__).resolve().parent
    python_exe = sys.executable
    models_root = cwd / args.models_root
    results_root = cwd / args.results_root
    results_root.mkdir(parents=True, exist_ok=True)

    aggregate_rows = []
    lookup = {}

    for train_strategy in args.train_strategies:
        model_dir = models_root / train_strategy
        model_path = model_dir / "prisoners_dilemma_model.pth"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing model for {train_strategy}: {model_path}")

        eval_dir = results_root / train_strategy
        eval_dir.mkdir(parents=True, exist_ok=True)

        run_command(
            [
                python_exe,
                "evaluate.py",
                "--model-path",
                str(model_path),
                "--strategy",
                "all",
                "--episodes",
                str(args.eval_episodes),
                "--rounds",
                str(args.rounds),
                "--seed",
                str(args.seed),
                "--quiet",
                "--output-dir",
                str(eval_dir),
            ],
            cwd=cwd,
        )

        summary_rows = read_csv(eval_dir / "evaluation_summary.csv")
        by_strategy = {row["strategy"]: row for row in summary_rows}

        for eval_strategy in args.eval_strategies:
            row = by_strategy[eval_strategy]
            result = {
                "train_strategy": train_strategy,
                "eval_strategy": eval_strategy,
                "episodes": row["episodes"],
                "mean_reward": row["mean_reward"],
                "mean_player_score": row["mean_player_score"],
                "mean_computer_score": row["mean_computer_score"],
                "mean_agent_cooperate_rate": row["mean_agent_cooperate_rate"],
                "mean_agent_defect_rate": row["mean_agent_defect_rate"],
                "mean_opponent_cooperate_rate": row["mean_opponent_cooperate_rate"],
                "mean_opponent_defect_rate": row["mean_opponent_defect_rate"],
                "reference_score": str(THEORETICAL_REFERENCE[eval_strategy]),
                "score_ratio": f"{float(row['mean_player_score']) / THEORETICAL_REFERENCE[eval_strategy]:.4f}",
            }
            aggregate_rows.append(result)
            lookup[(train_strategy, eval_strategy)] = result

    write_csv(results_root / "cross_eval_summary.csv", aggregate_rows)
    write_markdown(results_root / "CROSS_EVAL_SUMMARY.md", args.train_strategies, args.eval_strategies, lookup)
    write_matrix_csv(
        results_root / "score_matrix.csv",
        args.train_strategies,
        args.eval_strategies,
        lookup,
        "mean_player_score",
    )
    write_matrix_csv(
        results_root / "cooperate_rate_matrix.csv",
        args.train_strategies,
        args.eval_strategies,
        lookup,
        "mean_agent_cooperate_rate",
    )
    write_matrix_csv(
        results_root / "score_ratio_matrix.csv",
        args.train_strategies,
        args.eval_strategies,
        lookup,
        "score_ratio",
    )

    save_heatmap(
        args.train_strategies,
        args.eval_strategies,
        lookup,
        "mean_player_score",
        results_root / "score_heatmap.png",
        "Cross-Evaluation: Mean Agent Score",
        "viridis",
    )
    save_heatmap(
        args.train_strategies,
        args.eval_strategies,
        lookup,
        "mean_player_score",
        results_root / "score_ratio_heatmap.png",
        "Cross-Evaluation: Score as % of Simple Reference",
        "magma",
        reference=True,
    )
    save_heatmap(
        args.train_strategies,
        args.eval_strategies,
        lookup,
        "mean_agent_cooperate_rate",
        results_root / "cooperate_rate_heatmap.png",
        "Cross-Evaluation: Agent Cooperate Rate",
        "YlGnBu",
        fmt=".2f",
    )

    print(f"Saved aggregate summary: {results_root / 'cross_eval_summary.csv'}")


if __name__ == "__main__":
    main()
