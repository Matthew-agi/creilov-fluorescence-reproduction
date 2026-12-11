"""Draw the README figures using the recorded measurements only."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
FIGURES = RESULTS / "figures"
INK = "#152b42"
TEAL = "#00796e"
ORANGE = "#bb5129"
BLUE = "#446aaa"
MUTED = "#52687b"
GRID = "#dbe4ea"


def figure(title, subtitle, height=3.55, panels=1, left=0.09, right=0.96):
    fig, axes = plt.subplots(1, panels, figsize=(10, height))
    fig.subplots_adjust(
        left=left, right=right, bottom=0.59 / height, top=1 - 0.94 / height, wspace=0.33
    )
    fig.text(0.035, 1 - 0.34 / height, title, weight="bold", size=15)
    fig.text(0.035, 1 - 0.64 / height, subtitle, color=MUTED, size=10)
    for axis in fig.axes:
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=GRID, lw=0.75)
        axis.tick_params(length=0, pad=6, colors=MUTED)
    return fig, axes


def save(fig, name):
    fig.savefig(FIGURES / (name + ".png"), dpi=180, facecolor="white")
    plt.close(fig)


def judge():
    folder = RESULTS / "implementation/judge"
    frame = pd.read_parquet(folder / "held-out.parquet")
    metrics = json.loads((folder / "held-out.json").read_text())
    fig, (axis, error) = figure(
        "Fluorescence prediction on held-out variants",
        f"{len(frame):,} measured variants    /    100 predictors    /    Pearson {metrics['pearson']:.4f}    /    Spearman {metrics['spearman']:.4f}",
        4.25,
        2,
    )
    measured = frame.log_mean
    prediction = frame["median"]
    axis.plot([2.9, 4.25], [2.9, 4.25], ls="--", color=MUTED, lw=1)
    axis.scatter(measured, prediction, s=8, alpha=0.28, color=TEAL, edgecolors="none")
    axis.set(
        xlim=(2.9, 4.25),
        ylim=(2.9, 4.25),
        xlabel="Measured log fluorescence",
        ylabel="Predicted log fluorescence",
    )
    residual = prediction - measured
    error.hist(residual, bins=45, color=BLUE, edgecolor="white", linewidth=0.4)
    error.axvline(0, ls="--", color=INK, lw=1.1)
    error.set(xlabel="Prediction minus measurement", ylabel="Variants")
    error.text(
        0.96,
        0.88,
        f"Mean absolute error  {residual.abs().mean():.4f}",
        ha="right",
        transform=error.transAxes,
        fontsize=9,
    )
    save(fig, "holdout")


def autocast():
    rows = pd.read_csv(RESULTS / "experiments/autocast/first-update.csv").iloc[
        [0, 1, 3, 2]
    ]
    fig, axes = figure(
        "The first update changed with the autocast cache",
        "Reproduction on RTX A6000    /    Same SFT checkpoint and seed 2549    /    Raw weights before averaging",
        3.5,
        2,
        left=0.296,
        right=0.91,
    )
    positions = np.arange(len(rows))
    names = [
        "Archived · cache on",
        "Archived · cache off",
        "Optimized · replay cache on",
        "Optimized · replay cache off",
    ]
    for axis, column, xlabel, limit in zip(
        axes,
        ["delta_l2", "cosine_to_optimized_replay_off"],
        ["Weight change (L2 norm)", "Cosine to optimized default"],
        [12, 1],
        strict=True,
    ):
        axis.grid(False)
        axis.grid(axis="x", color=GRID, lw=0.75)
        axis.barh(positions, rows[column], height=0.46, color=[ORANGE, TEAL, BLUE, INK])
        axis.set(xlim=(0, limit), xlabel=xlabel)
        axis.set_yticks(positions, names if axis is axes[0] else [""] * len(names))
        axis.invert_yaxis()
        for index, value in enumerate(rows[column]):
            axis.text(
                value + limit * 0.028,
                index,
                f"{value:.4f}",
                va="center",
                fontsize=9,
                weight="bold",
            )
    save(fig, "autocast")


def seeds():
    audit = json.loads((RESULTS / "experiments/seed-variance/summary.json").read_text())
    fig, axis = figure(
        "The second update widened the spread across seeds",
        "Change in mean predicted log fluorescence relative to SFT    /    1,000 five-edit draws per checkpoint",
        3.65,
        left=0.145,
        right=0.85,
    )
    axis.grid(False)
    axis.axvline(0, color=INK, lw=1)
    axis.axvline(0.015, color=MUTED, ls="--", lw=1)
    axis.set(xlim=(-0.020, 0.020), ylim=(-0.55, 3), xlabel="Change from SFT")
    axis.set_xticks(
        np.linspace(-0.02, 0.02, 5), ["−0.020", "−0.010", "0", "+0.010", "+0.020"]
    )
    axis.text(
        0.015,
        2.69,
        "Paper  +0.015",
        ha="center",
        color=MUTED,
        size=9,
        backgroundcolor="white",
    )
    first, last = [row["seeds"] for row in audit["updates"]]
    axis.set_yticks([2, 1, 0], [f"Seed {row['seed']}" for row in first])
    axis.text(0.021, 2.69, "Unique at end", size=9, color=MUTED)
    for index, (start, end) in enumerate(zip(first, last, strict=True)):
        row = 2 - index
        change = end["delta"]
        axis.plot([start["delta"], change], [row, row], lw=2, color="#a9bdc9")
        axis.scatter(
            start["delta"],
            row,
            s=69,
            color="white",
            edgecolor=BLUE,
            linewidth=1.8,
            zorder=3,
            label="Update 1" if index == 0 else None,
        )
        axis.scatter(
            change,
            row,
            s=43,
            color=TEAL,
            zorder=4,
            label="Update 2" if index == 0 else None,
        )
        axis.text(
            change,
            row + 0.21,
            f"{change:+.5f}",
            color=TEAL,
            ha="center",
            size=9,
            weight="bold",
        )
        axis.text(0.021, row, f"{end['unique']:,} / 1,000", va="center", fontsize=10)
    axis.legend(
        frameon=False,
        loc="upper left",
        ncol=2,
        fontsize=9,
        borderaxespad=0,
        columnspacing=1,
        handletextpad=0.2,
    )
    save(fig, "seeds")


def extension():
    directory = RESULTS / "extension"
    history = pd.read_csv(directory / "training-rounds.csv")
    before = json.loads((directory / "before.json").read_text())
    fig, axis = figure(
        "Training reward over 100 collection rounds",
        "1,024 rollouts per round    /    5 edits per rollout    /    6,400 optimizer updates",
        3.95,
        left=0.115,
    )
    axis.plot(
        history["round"],
        history.mean_training_reward,
        color="#7dbbb7",
        lw=1.35,
        label="Round mean",
    )
    axis.plot(
        history["round"],
        history.mean_training_reward.rolling(5).mean(),
        color=TEAL,
        lw=2.5,
        label="Trailing five rounds",
    )
    axis.axhline(
        before["baseline"], color=ORANGE, ls="--", lw=1.3, label="SFT baseline"
    )
    axis.set(
        xlim=(1, 100),
        ylim=(0.962, 0.970),
        xlabel="Collection round",
        ylabel="Normalized reward",
    )
    axis.set_xticks([1, 20, 40, 60, 80, 100])
    axis.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axis.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.19), fontsize=9)
    save(fig, "training")


def throughput():
    table = pd.read_csv(RESULTS / "experiments/throughput/curve.csv")
    fig, axis = figure(
        "Forward throughput at a fixed workload",
        "RTX A6000    /    1,024 inputs of 121 tokens    /    Median of three passes with FP16 autocast",
        3.6,
        left=0.10,
    )
    axis.set_xscale("log", base=2)
    axis.set_xticks(table.batch, table.batch.astype(str))
    axis.set(
        xlabel="Inputs per batch",
        ylabel="Inputs per second",
        ylim=(0, 335),
        xlim=(0.87, 1210),
    )
    axis.fill_between(
        table.batch,
        table["items"] / table.max_seconds,
        table["items"] / table.min_seconds,
        color="#c9dedc",
    )
    axis.plot(table.batch, table.items_per_second, color=TEAL, marker="o", ms=5, lw=2)
    for size, offset in [(1, (0, 19)), (8, (0, 14)), (512, (0, 12))]:
        row = table[table.batch == size].iloc[0]
        axis.annotate(
            f"{row.items_per_second:.1f} / s",
            (size, row.items_per_second),
            xytext=offset,
            textcoords="offset points",
            ha="left" if size == 1 else "center",
            weight="bold",
            fontsize=9,
        )
    save(fig, "throughput")


def main():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.labelpad": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    FIGURES.mkdir(exist_ok=True)
    for draw in (judge, autocast, seeds, extension, throughput):
        draw()


if __name__ == "__main__":
    main()
