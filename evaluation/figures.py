"""Draw the README figures using the recorded measurements only."""

import json
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FormatStrFormatter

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


def canvas(title, subtitle, height):
    fig = plt.figure(figsize=(10, height))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 10), ylim=(height, 0))
    ax.axis("off")
    ax.text(0.35, 0.36, title, size=15, weight="bold")
    ax.text(0.35, 0.68, subtitle, size=10, color=MUTED)
    return fig, ax


def card(ax, x, y, width, label, body, color, fill):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            1.02,
            boxstyle="round,pad=0.02,rounding_size=0.09",
            facecolor=fill,
            edgecolor="none",
        )
    )
    ax.text(x + 0.15, y + 0.28, label, color=color, weight="bold", size=10.5)
    ax.text(x + 0.15, y + 0.60, body, size=9.5, linespacing=1.35)


def arrow(ax, start, end):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "-|>",
            "lw": 1.5,
            "color": MUTED,
            "shrinkA": 2,
            "shrinkB": 2,
        },
    )


def methodology():
    fig, ax = canvas(
        "How the CreiLOV study used experimental measurements",
        "The judge estimates fluorescence. ESM-2 proposes sequences.",
        4.03,
    )
    green, blue = "#e5f4f0", "#eaf0f9"
    items = [
        ("Measured examples", "6,925 sequence and\nfluorescence pairs"),
        ("Fluorescence judge", "100 models learn to\npredict brightness."),
        ("Independent test", "Compare predictions with\n2,401 lab measurements."),
        ("Teaching examples", "The authors’ search yielded\n86 distinct sequences."),
        ("Supervised training", "ESM-2 learns to predict\nthe hidden letters."),
        ("Reinforcement learning", "The judge scores ESM-2’s\nown proposals."),
    ]
    xs = [0.36, 3.62, 6.88]
    for i, (label, body) in enumerate(items):
        row, col = divmod(i, 3)
        y = (1.02, 2.62)[row]
        card(ax, xs[col], y, 2.76, label, body, (TEAL, BLUE)[row], (green, blue)[row])
        if col:
            arrow(ax, (xs[col - 1] + 2.79, y + 0.51), (xs[col] - 0.03, y + 0.51))
    for x, label in [
        (1.74, "Scored the authors’ search"),
        (8.26, "Scored training proposals"),
    ]:
        ax.plot([5, 5, x], [2.08, 2.30, 2.30], lw=1.3, color=MUTED)
        arrow(ax, (x, 2.30), (x, 2.61))
        ax.text(
            (5 + x) / 2,
            2.30,
            label,
            ha="center",
            va="center",
            color=MUTED,
            size=8.6,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
        )
    save(fig, "methodology")


def diversity():
    fig, ax = canvas(
        "How many distinct sequences did 1,000 draws produce?",
        "Both evaluations used the same extended PPO model. Only the rule for selecting its proposals changed.",
        3.96,
    )
    data = RESULTS / "extension"
    paths = ["eval-study/samples.parquet", "eval-exact-five/ppo-samples.parquet"]
    for i, (name, path, color) in enumerate(
        zip(["Study sampler", "Five-edit limit"], paths, [ORANGE, TEAL])
    ):
        rows = pd.read_parquet(data / path)
        assert len(rows) == 1000 and rows.distance.nunique() == 1
        distinct = rows.sequence.nunique()
        y = 1.55 + 1.08 * i
        ax.text(0.36, y - 0.05, name, weight="bold", color=color, size=11)
        ax.text(
            0.36,
            y + 0.23,
            f"{rows.distance.iloc[0]} edits per sequence",
            color=MUTED,
            size=9.7,
        )
        ax.plot([2.8, 8.12], [y, y], lw=13, color="#e6edf2", solid_capstyle="butt")
        end = 2.8 + 5.32 * distinct / len(rows)
        ax.plot([2.8, end], [y, y], lw=13, color=color, solid_capstyle="butt")
        ax.plot(end, y, "|", ms=15, mew=2, color=color)
        ax.text(
            9.62,
            y + 0.08,
            f"{distinct:,}",
            size=17,
            weight="bold",
            ha="right",
            color=color,
        )
    ax.text(9.62, 1.03, "Distinct outputs", color=MUTED, ha="right", size=9)
    ax.text(
        0.36,
        3.50,
        "The second sampler introduced randomness by drawing five proposals from a fixed list of 73.",
        size=10,
    )
    ax.text(
        0.36,
        3.77,
        "The difference in output counts alone cannot tell us how diverse the model’s predictions were.",
        size=9.5,
        color=MUTED,
    )
    save(fig, "diversity")


def overlap():
    root = RESULTS / "extension/search"

    def pool(arm):
        frame = pd.read_csv(root / arm / "pool.csv")
        assert frame.site_zero.nunique() == len(frame) == 73
        return set(zip(frame.site_zero, frame.alt))

    common = len(pool("sft") & pool("ppo"))
    both = comb(common, 5)
    total = comb(73, 5)
    leaders = [
        pd.read_csv(root / arm / "exhaustive-top10.csv") for arm in ("sft", "ppo")
    ]
    assert leaders[0].sequence.tolist() == leaders[1].sequence.tolist()
    fig, ax = canvas(
        "Different proposal lists, identical top ten",
        f"SFT and extended PPO shared {common} of 73 proposals. Each list contained {total:,} five-edit combinations.",
        4.05,
    )
    ax.text(0.36, 1.17, "Share of each list found in both", weight="bold", size=11)
    ax.text(
        9.62,
        1.17,
        f"{both:,} of {total:,}   /   {both / total:.2%}",
        ha="right",
        color=TEAL,
        weight="bold",
        size=11,
    )
    ax.barh(1.57, 9.26, left=0.36, height=0.33, color="#e2eaf2")
    ax.barh(1.57, 9.26 * both / total, left=0.36, height=0.33, color=TEAL)
    ax.text(
        0.36, 2.25, "Did the same sequence appear at each rank?", weight="bold", size=11
    )
    ax.text(
        9.62,
        2.25,
        "10 of 10   /   100%",
        ha="right",
        color=TEAL,
        weight="bold",
        size=11,
    )
    for i, x in enumerate(np.linspace(0.75, 9.23, 10)):
        ax.scatter(x, 2.81, s=750, color=TEAL, edgecolors="none")
        ax.text(
            x,
            2.81,
            str(i + 1),
            va="center",
            ha="center",
            size=11,
            color="white",
            weight="bold",
        )
    ax.text(
        0.36,
        3.51,
        "Each circle marks a rank where both lists contained the same sequence.",
        size=10,
    )
    ax.text(
        0.36,
        3.78,
        "The same 100 predictors scored both lists. These rankings describe predicted fluorescence.",
        size=9.5,
        color=MUTED,
    )
    save(fig, "overlap")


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
    for draw in (methodology, judge, diversity, seeds, extension, overlap):
        draw()


if __name__ == "__main__":
    main()
