"""Build a compact single-seed state-encoding comparison summary."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


EXPERIMENTS = [
    ("payoff_reward_full_history_seed42_e500", "Full History"),
    ("window_summary_k20_mixed_seed42_e500", "Window Summary"),
    ("strategy_summary_mixed_seed42_e500", "Strategy Summary"),
]

STRATEGY_ORDER = [
    "always_cooperate",
    "always_defect",
    "tit_for_tat",
    "grudger",
    "forgiving_tit_for_tat",
    "random",
    "alternate",
]

STRATEGY_LABELS = {
    "always_cooperate": "Always Cooperate",
    "always_defect": "Always Defect",
    "tit_for_tat": "Tit for Tat",
    "grudger": "Grudger",
    "forgiving_tit_for_tat": "Forgiving TFT",
    "random": "Random",
    "alternate": "Alternate",
}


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
        "# Single-Seed State Encoding Summary",
        "",
        "This table compares the three single-seed state encodings used in the project.",
        "",
        "| Opponent | Full History | Window Summary | Strategy Summary |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {STRATEGY_LABELS[row['strategy']]} | {row['full_history_score']} | "
            f"{row['window_summary_score']} | {row['strategy_summary_score']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_plot(rows, out_path: Path):
    labels = [STRATEGY_LABELS[row["strategy"]] for row in rows]
    full_history = np.array([float(row["full_history_score"]) for row in rows])
    window_summary = np.array([float(row["window_summary_score"]) for row in rows])
    strategy_summary = np.array([float(row["strategy_summary_score"]) for row in rows])

    x = np.arange(len(rows))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 7.5), facecolor="white")
    ax.bar(x - width, full_history, width, label="Full history", color="#98A2B3")
    ax.bar(x, window_summary, width, label="Window summary", color="#2F6FDB")
    ax.bar(x + width, strategy_summary, width, label="Strategy summary", color="#2EAD4F")
    ax.set_title("Single-Seed State Comparison: Mean Agent Score by Opponent", fontsize=20, fontweight="bold", pad=16)
    ax.text(
        0.0,
        1.02,
        "Structured state encodings improve mixed-opponent performance, with the compact "
        "strategy-oriented summary giving the strongest overall single-seed result.",
        transform=ax.transAxes,
        fontsize=11,
        color="#475467",
    )
    ax.set_ylabel("Mean agent score over 200 rounds")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.00))
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    repo_root = Path(__file__).resolve().parent
    results_root = repo_root / "results"

    summaries = {}
    for folder_name, _ in EXPERIMENTS:
        summary_rows = read_csv(results_root / folder_name / "evaluation_summary.csv")
        summaries[folder_name] = {row["strategy"]: row for row in summary_rows}

    rows = []
    for strategy in STRATEGY_ORDER:
        rows.append(
            {
                "strategy": strategy,
                "full_history_score": summaries["payoff_reward_full_history_seed42_e500"][strategy]["mean_player_score"],
                "window_summary_score": summaries["window_summary_k20_mixed_seed42_e500"][strategy]["mean_player_score"],
                "strategy_summary_score": summaries["strategy_summary_mixed_seed42_e500"][strategy]["mean_player_score"],
            }
        )

    out_dir = results_root / "state_ablation_summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "state_ablation_summary.csv", rows)
    write_markdown(out_dir / "STATE_ABLATION_SUMMARY.md", rows)
    save_plot(rows, out_dir / "state_ablation_scores.png")
    print(f"Saved ablation summary to {out_dir}")


if __name__ == "__main__":
    main()
