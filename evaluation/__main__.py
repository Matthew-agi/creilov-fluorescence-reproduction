"""Verify the reported metrics offline or regenerate README tables and figures."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.seed_variance.analyze import check_summary, summarize

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
STUDY = RESULTS / "implementation"
EXTENSION = RESULTS / "extension"
EXPERIMENTS = RESULTS / "experiments"


def read(path):
    return json.loads(path.read_text())


def table(header, rows):
    def line(values):
        return "| " + " | ".join(values) + " |"

    return "\n".join(
        [
            line(header),
            line(["---"] + ["---:"] * (len(header) - 1)),
            *(line(row) for row in rows),
        ]
    )


def draws(folder):
    frame = pd.read_parquet(folder / "samples.parquet")
    assert frame.draw.tolist() == list(range(1000)) and frame.distance.eq(5).all()
    return frame["median"].to_numpy(float)


def correlations():
    folder = STUDY / "judge"
    held = pd.read_parquet(folder / "held-out.parquet")
    with np.load(folder / "held-out-members.npz") as ensemble:
        assert ensemble["scores"].shape == (100, 2401)
        np.testing.assert_array_equal(held["row"], ensemble["rows"])
        np.testing.assert_allclose(
            held["median"], np.median(ensemble["scores"], axis=0)
        )
    recorded = read(folder / "held-out.json")
    for metric in ["pearson", "spearman"]:
        measured = held["median"].corr(held["log_mean"], method=metric)
        np.testing.assert_allclose(measured, recorded[metric])
    return table(
        ["Correlation with measured fluorescence", "Published", "My predictors"],
        [
            ["Pearson", "0.940", f"{recorded['pearson']:.5f}"],
            ["Spearman", "0.933", f"{recorded['spearman']:.5f}"],
        ],
    )


def reproduction(audit):
    archived = np.mean([row["mean_first_100"] for row in audit["updates"][-1]["seeds"]])
    return table(
        ["Mean predicted log fluorescence", "Published", "My evaluation"],
        [
            [
                "Pretrained ESM-2",
                "4.030",
                f"{draws(STUDY / 'pretrained')[:100].mean():.5f}",
            ],
            ["SFT", "4.184", f"{draws(STUDY / 'sft')[:100].mean():.5f}"],
            ["PPO", "4.199", f"{archived:.5f}"],
            [
                "Authors’ released PPO model scored by my judge",
                "—",
                f"{draws(STUDY / 'released')[:100].mean():.5f}",
            ],
        ],
    )


def ppo_gains(audit):
    sft = draws(STUDY / "sft")
    runs = audit["updates"][-1]["seeds"]
    rows = [["Paper, 100 draws", "4.184", "4.199", "+0.015"]]
    for n, key in [(100, "mean_first_100"), (1000, "mean")]:
        before = sft[:n].mean()
        after = np.mean([run[key] for run in runs])
        rows.append(
            [
                f"My three runs, {n:,} draws per model",
                f"{before:.5f}",
                f"{after:.5f}",
                f"{after - before:+.5f}".replace("-", "−"),
            ]
        )
    return table(["Comparison", "SFT", "PPO", "Change"], rows)


def search():
    folder = EXTENSION / "search"
    summary = pd.read_csv(folder / "summary.csv").set_index(["model", "result"])
    rows = []
    winners = {}
    for arm, label in [
        ("sft", "SFT"),
        ("released", "Released PPO"),
        ("ppo", "Extended PPO"),
    ]:
        whole = summary.loc[(arm, "all")]
        assert whole["count"] == 15020334
        random = pd.read_csv(folder / arm / "random-1000.csv")
        leaders = pd.read_csv(folder / arm / "exhaustive-top10.csv")
        winners[arm] = leaders.sequence.tolist()
        for kind, frame, size in [
            ("random-1000", random, 1000),
            ("exhaustive-top10", leaders, 10),
        ]:
            assert len(frame) == frame.sequence.nunique() == size
            stats = summary.loc[(arm, kind)]
            np.testing.assert_allclose(
                [frame["median"].mean(), frame["median"].max()],
                [stats["mean"], stats.best],
                atol=1e-6,
            )
        np.testing.assert_allclose(whole.best, leaders["median"].max(), atol=1e-6)
        rows.append(
            [
                label,
                *[
                    f"{value:.5f}"
                    for value in (
                        whole["mean"],
                        random["median"].mean(),
                        random["median"].max(),
                        leaders["median"].max(),
                    )
                ],
            ]
        )
    assert winners["sft"] == winners["ppo"]
    return table(
        [
            "Model",
            "Mean of all combinations",
            "Mean of 1,000 random draws",
            "Best of 1,000",
            "Best overall",
        ],
        rows,
    )


def judge_rates(folder):
    records = pd.read_csv(folder / "judge-training.csv").set_index("run")
    batched = records.loc["batched"]
    digest = hashlib.sha256()
    active = batched.completed_models
    with gzip.open(STUDY / "judge/reward-epochs.jsonl.gz") as log:
        for epoch, line in enumerate(log, 1):
            digest.update(line)
            row = json.loads(line)
            assert row["epoch"] == epoch and row["width"] == active == 100
            assert row["steps"] == epoch * batched.updates_per_epoch
            active = row["active"]
    assert active == 0 and epoch == batched.epochs_per_model
    assert digest.hexdigest() == batched.log_sha256
    seconds = (
        pd.to_datetime(records.last_metrics_write_utc)
        - pd.to_datetime(records.stage_start_utc)
    ).dt.total_seconds()
    updates = (
        records.completed_models * records.epochs_per_model * records.updates_per_epoch
    )
    return updates / seconds


def check_autocast():
    changes = pd.read_csv(EXPERIMENTS / "autocast/first-update.csv").set_index(
        ["implementation", "cache_enabled"]
    )
    assert changes.loc[("archived", True), "changed_tensors"] == 11
    assert changes.loc[("archived", False), "changed_tensors"] == 27
    np.testing.assert_allclose(
        changes.loc[("archived", False), "cosine_to_optimized_replay_off"],
        0.9957,
        atol=0.00005,
    )


def throughput():
    folder = EXPERIMENTS / "throughput"
    rates = judge_rates(folder)
    timings = pd.read_json(folder / "timings.jsonl", lines=True)
    curve = pd.read_csv(folder / "curve.csv").set_index("batch")
    assert (
        timings["items"].eq(1024).all() and timings.groupby("batch").size().eq(3).all()
    )
    np.testing.assert_allclose(
        timings.groupby("batch").seconds.median().loc[curve.index], curve.total_seconds
    )
    np.testing.assert_allclose(
        curve["items"] / curve.total_seconds, curve.items_per_second
    )
    return table(
        ["Workload on one A6000", "One at a time", "Batched", "Throughput gain"],
        [
            [
                "Predictor updates per second",
                f"{rates.serial:,.0f}",
                f"{rates.batched:,.0f}",
                f"**{rates.batched / rates.serial:.1f}×**",
            ],
        ],
    )


def training_steps():
    data = pd.read_csv(EXPERIMENTS / "throughput/training-steps.csv")
    rows = []
    for stage, step, original, optimized, speedup in data.itertuples(index=False):
        # Times and ratios were reported with different rounding precision.
        assert original > optimized > 0.005
        assert (original - 0.005) / (optimized + 0.005) <= speedup + 0.05
        assert (original + 0.005) / (optimized - 0.005) >= speedup - 0.05
        rows.append(
            [
                stage,
                str(step),
                f"{original:.2f} s",
                f"{optimized:.2f} s",
                f"**{speedup:.1f}×**",
            ]
        )
    return table(["Stage", "Step", "Archived", "Optimized", "Reported speedup"], rows)


def check_extension():
    history = pd.read_csv(EXTENSION / "training-rounds.csv")
    config = read(ROOT / "extension/configs/recorded.json")
    assert history["round"].tolist() == list(range(1, config["rounds"] + 1))
    assert (
        history.iloc[-1].adam_updates == 6400
        and history.iloc[-1].training_rollouts == 102400
    )
    assert config["sft_sha256"] == read(STUDY / "sft/summary.json")["checkpoint"]
    for source, distance, unique, mean in [
        ("eval-study/samples.parquet", 73, 1, 2.75224),
        ("eval-exact-five/ppo-samples.parquet", 5, 1000, 4.07475),
    ]:
        frame = pd.read_parquet(EXTENSION / source)
        assert (
            len(frame) == 1000
            and frame.distance.eq(distance).all()
            and frame.sequence.nunique() == unique
        )
        np.testing.assert_allclose(frame["median"].mean(), mean, atol=0.000005)
    np.testing.assert_allclose(
        [
            read(EXTENSION / "before.json")["held_out"]["mean"],
            read(EXTENSION / "after.json")["mean"],
        ],
        [0.963303, 0.968200],
        atol=5e-7,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--render",
        action="store_true",
        help="Regenerate the figures and README tables derived from recorded results",
    )
    args = parser.parse_args()
    audit = summarize()
    check_summary(audit)
    check_autocast()
    check_extension()
    path = ROOT / "README.md"
    current = path.read_text()
    rendered = current
    for section, values in [
        ("correlations", correlations()),
        ("reproduction", reproduction(audit)),
        ("throughput", throughput()),
        ("steps", training_steps()),
        ("gains", ppo_gains(audit)),
        ("search", search()),
    ]:
        start = f"<!-- {section}:start -->"
        end = f"<!-- {section}:end -->"
        before, rest = rendered.split(start)
        _, after = rest.split(end)
        rendered = before + start + "\n\n" + values + "\n\n" + end + after
    if args.render:
        from evaluation import figures

        figures.main()
        path.write_text(rendered)
    elif rendered != current:
        raise SystemExit("README tables differ from the recorded results")
    print(
        "Verified the judge, archived PPO seeds, recorded controls, extension, shortlists and throughput tables."
    )


if __name__ == "__main__":
    main()
