"""Build a merged multi-seed comparison artifact for state encodings."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ORDER = [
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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--window-summary-path",
        default="results/multi_seed_window_summary_mixed/multi_seed_summary.csv",
    )
    parser.add_argument(
        "--strategy-summary-path",
        default="results/multi_seed_strategy_summary_mixed/multi_seed_summary.csv",
    )
    parser.add_argument("--out-dir", default="results/multi_seed_state_comparison")
    parser.add_argument(
        "--subtitle",
        default="Comparison across mixed-opponent multi-seed runs.",
    )
    return parser.parse_args()


def write_markdown(path: Path, rows, subtitle: str):
    lines = [
        "# Multi-Seed State Comparison",
        "",
        subtitle,
        "",
        "| Opponent | Window Summary Mean | Window Summary Std | Strategy Summary Mean | Strategy Summary Std | Mean Difference |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {LABELS[row['strategy']]} | {row['window_mean']} | {row['window_std']} | "
            f"{row['strategy_mean']} | {row['strategy_std']} | {row['mean_difference']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_plot(rows, out_path: Path, subtitle: str):
    labels = [LABELS[row["strategy"]] for row in rows]
    window_mean = np.array([float(row["window_mean"]) for row in rows])
    window_std = np.array([float(row["window_std"]) for row in rows])
    strategy_mean = np.array([float(row["strategy_mean"]) for row in rows])
    strategy_std = np.array([float(row["strategy_std"]) for row in rows])

    x = np.arange(len(rows))
    width = 0.36

    fig, ax = plt.subplots(figsize=(14, 8), facecolor="white")
    ax.bar(
        x - width / 2,
        window_mean,
        width,
        yerr=window_std,
        capsize=4,
        label="Window summary",
        color="#2F6FDB",
    )
    ax.bar(
        x + width / 2,
        strategy_mean,
        width,
        yerr=strategy_std,
        capsize=4,
        label="Strategy summary",
        color="#2EAD4F",
    )
    ax.set_title("Multi-Seed Comparison: Mixed-Opponent State Encodings", fontsize=20, fontweight="bold", pad=16)
    ax.text(
        0.0,
        1.02,
        subtitle,
        transform=ax.transAxes,
        fontsize=11,
        color="#475467",
    )
    ax.set_ylabel("Mean agent score over 200 rounds")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.00))
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    window_rows = read_csv(repo_root / args.window_summary_path)
    strategy_rows = read_csv(repo_root / args.strategy_summary_path)
    window_lookup = {row["strategy"]: row for row in window_rows}
    strategy_lookup = {row["strategy"]: row for row in strategy_rows}

    merged_rows = []
    for strategy in ORDER:
        w = window_lookup[strategy]
        s = strategy_lookup[strategy]
        merged_rows.append(
            {
                "strategy": strategy,
                "window_mean": w["mean_player_score"],
                "window_std": w["std_player_score"],
                "strategy_mean": s["mean_player_score"],
                "strategy_std": s["std_player_score"],
                "mean_difference": f"{float(s['mean_player_score']) - float(w['mean_player_score']):.4f}",
            }
        )

    out_dir = repo_root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "multi_seed_state_comparison.csv", merged_rows)
    write_markdown(out_dir / "MULTI_SEED_STATE_COMPARISON.md", merged_rows, args.subtitle)
    save_plot(merged_rows, out_dir / "multi_seed_state_comparison.png", args.subtitle)
    print(f"Saved multi-seed state comparison to {out_dir}")


if __name__ == "__main__":
    main()
