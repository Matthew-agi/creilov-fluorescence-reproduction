"""Recalculate the archived PPO seed and sampling comparisons from saved draws."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RESULTS = Path(__file__).resolve().parents[2] / "results"
AUDIT = RESULTS / "experiments/seed-variance"
SFT = RESULTS / "implementation/sft"
SEEDS = (2549, 2550, 2551)


def read_draws(folder):
    metadata = json.loads((folder / "summary.json").read_text())
    frame = pd.read_parquet(folder / "samples.parquet")
    scores = frame["median"].to_numpy(dtype=float)
    if (
        metadata["seed"] != 7028
        or frame["draw"].tolist() != list(range(1000))
        or not frame["distance"].eq(5).all()
        or not np.isfinite(scores).all()
        or frame["sequence"].nunique() != metadata["unique"]
        or not np.isclose(
            scores.mean(), float(metadata["mean_median"]), rtol=0, atol=1e-6
        )
    ):
        raise ValueError(f"Inconsistent saved draws in {folder}")
    return scores, metadata["unique"]


def sampling_noise(scores):
    rng = np.random.default_rng(7028)
    differences = []
    for _ in range(20):
        first = rng.choice(scores, size=(10000, 100)).mean(axis=1)
        second = rng.choice(scores, size=(10000, 100)).mean(axis=1)
        differences.append(first - second)
    differences = np.concatenate(differences)
    return {
        "comparisons": len(differences),
        "draws_per_group": 100,
        "central_95_percent": np.quantile(differences, [0.025, 0.975]).tolist(),
        "absolute_gap_at_least_0.014": int((np.abs(differences) >= 0.014).sum()),
    }


def summarize():
    baseline, unique = read_draws(SFT)
    report = {
        "sft_mean": baseline.mean(),
        "sft_unique": unique,
        "sft_sampling_noise": sampling_noise(baseline),
        "updates": [],
    }
    for update in (1, 2):
        rows = []
        for seed in SEEDS:
            scores, unique = read_draws(AUDIT / f"seed-{seed}" / f"update-{update}")
            rows.append(
                {
                    "seed": seed,
                    "mean_first_100": scores[:100].mean(),
                    "mean": scores.mean(),
                    "delta": scores.mean() - baseline.mean(),
                    "unique": unique,
                }
            )
        changes = np.array([row["delta"] for row in rows])
        test = stats.ttest_1samp(changes, popmean=0)
        report["updates"].append(
            {
                "update": update,
                "seeds": rows,
                "mean_delta": changes.mean(),
                "sample_sd": changes.std(ddof=1),
                "t_interval_95": list(test.confidence_interval()),
                "two_sided_p": test.pvalue,
            }
        )
    return report


def check_summary(report):
    def rounded(value):
        return round(float(value), 10)

    recorded = json.loads((AUDIT / "summary.json").read_text(), parse_float=rounded)
    actual = json.loads(
        json.dumps(report, default=float, allow_nan=False), parse_float=rounded
    )
    if recorded != actual:
        raise ValueError("Seed analysis differs from saved predictions")
