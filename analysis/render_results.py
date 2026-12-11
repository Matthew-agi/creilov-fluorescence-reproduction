"""Regenerate README result tables directly from the committed predictions."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"
extended = DATA / "ppo-sft-five-k1024"
original = DATA / "run-fast/evaluation"
controls = DATA / "clipping-mask-v1/eval-comparison"
output = []


def paragraph(text):
    output.extend([text.strip(), ""])


def table(headers, rows):
    def row(items):
        return "| " + " | ".join(str(x) for x in items) + " |"

    output.extend([row(headers), row(["---"] * len(headers))])
    output.extend(row(r) for r in rows)
    output.append("")


def read(path):
    return json.loads(path.read_text())


def describe(path):
    frame = pd.read_parquet(path)
    assert len(frame) == 1000 and frame.draw.tolist() == list(range(1000))
    score = frame["median"].astype(float)
    return [
        f"{score[:100].mean():.5f}",
        f"{score.mean():.5f}",
        f"{score.max():.5f}",
        frame.sequence.nunique(),
        ", ".join(map(str, sorted(frame.distance.unique()))),
    ]


def run():
    held = pd.read_parquet(DATA / "run-fast/held-out.parquet")
    with np.load(DATA / "run-fast/held-out-members.npz") as ensemble:
        assert ensemble["scores"].shape == (100, 2401)
        np.testing.assert_array_equal(held["row"], ensemble["rows"])
        np.testing.assert_allclose(
            held["median"], np.median(ensemble["scores"], axis=0)
        )
    observed = read(DATA / "completed-a6000/held-out.json")
    for metric in ("pearson", "spearman"):
        assert np.isclose(
            held["median"].corr(held["log_mean"], method=metric), observed[metric]
        )

    paragraph("## 1. Reproducing the paper")
    paragraph(
        f"We retrained the 100 fluorescence predictors and checked their median prediction "
        f"against 2,401 held-out measurements. Pearson correlation was **{observed['pearson']:.5f}** "
        f"and Spearman correlation was **{observed['spearman']:.5f}**. Both match the published "
        "values of 0.940 and 0.933 at three decimals. [Holdout results](results/completed-a6000/held-out.json)"
    )
    paragraph(
        "We then fine-tuned ESM-2 on the 86 archived teaching sequences and ran the authors’ "
        "two-update PPO code from that checkpoint with three training seeds. The paper reports "
        "mean predicted log fluorescence on 100 draws. We use the first 100 draws for that "
        "comparison and all 1,000 to check diversity and sensitivity to sampling. Higher is better. "
        "[Supplementary Table 11](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf)"
    )

    def original_file(arm):
        return original / f"{arm}-5mut-n1000/samples.parquet"

    audit = DATA / "ppo-audit"
    baseline = controls / "sft-optimizer/evaluation/sft-5mut-n1000/samples.parquet"
    rows = [
        ["Pretrained ESM-2", "4.030", *describe(original_file("base"))],
        ["Supervised fine-tuning (SFT)", "4.184", *describe(baseline)],
    ]
    final = read(audit / "summary.json")["updates"][-1]
    for run_result in final["seeds"]:
        seed = run_result["seed"]
        draws = audit / f"seed-{seed}/update-2/samples.parquet"
        rows.append([f"Archived PPO · seed {seed}", "4.199", *describe(draws)])
    rows.append(
        ["Authors’ released checkpoint", "4.199", *describe(original_file("released"))]
    )
    header = [
        "Mean, first 100",
        "Mean, 1,000",
        "Best of 1,000",
        "Unique / 1,000",
        "Actual edits",
    ]
    table(["Model", "Paper, 100", *header], rows)
    paragraph(
        f"**The PPO gain varied by seed.** The paper reported +0.015 over SFT. "
        f"Our three runs averaged {final['mean_delta']:+.5f} with a between-seed standard deviation "
        f"of {final['sample_sd']:.5f}. The one run that improved repeated a single sequence "
        "1,000 times. The released checkpoint is an independent evaluation of the authors’ weights. "
        "All scores here are predictions from our reconstructed ensemble, with repeated draws included. "
        "[Seed analysis and sampling uncertainty](results/ppo-audit/)"
    )
    paragraph("## 2. Why the optimized implementation diverged")
    updates = pd.read_csv(audit / "first-update.csv").set_index(
        ["implementation", "cache_enabled"]
    )
    cached = updates.loc[("archived", True)]
    uncached = updates.loc[("archived", False)]
    optimized = updates.loc[("optimized", False)]
    paragraph(
        f"Our optimized two-update run returned one eight-edit sequence, scoring "
        f"**{optimized.final_ema_mean:.5f}**. To find where training diverged, we compared "
        "the first weight update from the same SFT checkpoint and training seed. "
        f"Disabling the archived mixed-precision weight cache increased the number of tensors "
        f"that changed from **{int(cached.changed_tensors)} to {int(uncached.changed_tensors)}**. "
        "The cosine similarity with the optimized update rose from "
        f"**{cached.cosine_to_optimized_replay_off:.4f} to {uncached.cosine_to_optimized_replay_off:.4f}**."
    )
    paragraph(
        "A small PyTorch test on the A6000 traced the difference to cached weights created "
        "with gradient tracking disabled. The cache-off run saved its first checkpoint before "
        "it stopped, so we can explain the first update but cannot assign it a final score. "
        "[Controlled comparison and GPU test](results/ppo-audit/#why-the-optimized-run-diverged)"
    )
    paragraph("## 3. Extending PPO to five edits")
    paragraph(
        "The archived code gives every action in a batch the same reward. We tested whether "
        "scoring each completed sequence individually could improve performance at exactly five edits. "
        "We also changed the training budget and sampling procedure, so the comparison measures "
        "the combined effect of those changes."
    )
    paragraph(
        "Starting from the same SFT checkpoint, we collected 1,024 sequences per round for 100 rounds. "
        "Each rollout picked five distinct positions at random. At each position ESM-2 saw the edits "
        "already made before choosing a replacement. Two passes per round with minibatches of 32 "
        "gave 6,400 Adam updates. [Run configuration](results/ppo-sft-five-k1024/config.json)"
    )
    rows = sorted(extended.glob("round-[0-9][0-9][0-9].json"))
    rounds = pd.DataFrame([read(p) for p in rows])
    assert (
        rounds["round"].tolist() == list(range(1, 101))
        and rounds.iloc[-1].adam_updates == 6400
    )
    if "--check" not in sys.argv:
        rounds.to_csv(extended / "training-rounds.csv", index=False)
        fig, ax = plt.subplots(figsize=(8.3, 3.5), layout="constrained")
        ax.plot(
            rounds["round"],
            rounds.mean_training_reward,
            color="#137a81",
            lw=1,
            alpha=0.65,
            label="Round mean",
        )
        ax.plot(
            rounds["round"],
            rounds.mean_training_reward.rolling(5).mean(),
            color="#18364c",
            lw=2,
            label="Five-round mean",
        )
        ax.axhline(
            read(extended / "before.json")["baseline"],
            ls="--",
            color="#98591c",
            label="SFT training baseline",
        )
        ax.set(xlabel="Collection round", ylabel="Normalized reward")
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
        fig.savefig(extended / "training-reward.png", dpi=150)
        plt.close(fig)
    start = read(extended / "before.json")["held_out"]["mean"]
    released = read(extended / "eval-study/released-random-sites.json")["mean"]
    finish = read(extended / "after.json")["mean"]
    paragraph(
        f"**Mean reward on 1,024 fresh rollouts rose from {start:.6f} to {finish:.6f}** "
        f"({finish - start:+.6f}). The released checkpoint scored {released:.6f}. "
        "For each sequence, this reward divides the fifth percentile of the 100 predictions "
        "by 4.1498. The study tables use median predicted log fluorescence. "
        "[SFT](results/ppo-sft-five-k1024/before.json) · [Released](results/ppo-sft-five-k1024/eval-study/released-random-sites.json) · [PPO](results/ppo-sft-five-k1024/after.json)"
    )
    paragraph(
        "![Mean training reward for all 100 rounds](results/ppo-sft-five-k1024/training-reward.png)"
    )
    paragraph("### How the sampler changes the result")
    paragraph(
        "The study sampler applies every proposal above 90% confidence in one pass before checking "
        "the edit count. Final PPO crossed that threshold at 73 positions on the original parent. "
        "The sampler applied them together and returned one 73-edit sequence. Capping the draw at "
        "five selects a random subset of those original proposals. Neither procedure revisits the "
        "model after each edit as the training rollouts do."
    )
    files = [
        ("Final PPO · study sampler", extended / "eval-study/samples.parquet"),
        (
            "Final PPO · exact-five subset",
            extended / "eval-exact-five/ppo-samples.parquet",
        ),
    ]
    table(
        ["Policy / sampler", *header], [[name, *describe(path)] for name, path in files]
    )
    paragraph(
        "[Study-sampler scores](results/ppo-sft-five-k1024/eval-study/comparison.csv) · [Exact-five scores and draw-level predictions](results/ppo-sft-five-k1024/eval-exact-five)"
    )
    paragraph("### Comparing five-edit candidates at equal search budgets")
    paragraph(
        "For each model we took its highest-ranked replacement at each of its top 73 positions "
        "and scored every way to choose five. Each pool has 15,020,334 candidates. We also drew "
        "1,000 distinct combinations using the same ranks across pools. Only four proposals exceeded "
        "90% confidence for SFT and the released model, so this comparison covers a broader set "
        "of edits than their study sampler."
    )
    d = DATA / "exhaustive-and-random"
    rows = []
    s = pd.read_csv(d / "summary.csv").set_index(["model", "result"])
    for arm, label in [
        ("sft", "Starting SFT"),
        ("released", "Released aligned"),
        ("ppo", "Final PPO"),
    ]:
        whole, top, rand = [
            s.loc[(arm, key)] for key in ["all", "exhaustive-top10", "random-1000"]
        ]
        draws = pd.read_csv(d / arm / "random-1000.csv")
        leaders = pd.read_csv(d / arm / "exhaustive-top10.csv")
        assert (
            whole["count"] == 15020334
            and draws.sequence.nunique() == 1000
            and np.isclose(rand["mean"], draws["median"].mean())
            and np.isclose(top.best, leaders["median"].max())
        )
        rows.append(
            [
                label,
                *[
                    f"{v:.5f}"
                    for v in [
                        whole["mean"],
                        top.best,
                        top["mean"],
                        rand["mean"],
                        rand.best,
                    ]
                ],
            ]
        )
    table(
        [
            "Policy",
            "Exhaustive mean",
            "Exhaustive best",
            "Top-ten mean",
            "Random 1,000 mean",
            "Random 1,000 best",
        ],
        rows,
    )
    paragraph(
        "PPO had the highest pool mean and best score among the 1,000 random draws. "
        "SFT and PPO shared the same ten exhaustive winners in the same order. "
        "The judge scored the T7S control at 4.22164, above every candidate in these pools. "
        "[Search summaries](results/exhaustive-and-random/summary.csv) · "
        "[Top ten per model](results/exhaustive-and-random/top-ten-per-model.csv) · "
        "[Random draws and full scores](results/exhaustive-and-random/)"
    )
    md = ROOT / "README.md"
    start = "<!-- measured-results:start -->"
    end = "<!-- measured-results:end -->"
    original_text = md.read_text()
    before, section = original_text.split(start)
    _, after = section.split(end)
    rendered = before + start + "\n\n" + "\n".join(output) + "\n" + end + after
    if "--check" in sys.argv:
        if original_text != rendered:
            raise SystemExit("README results differ from saved data")
    else:
        md.write_text(rendered)


if __name__ == "__main__":
    run()
