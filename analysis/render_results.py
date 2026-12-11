"""Regenerate README result tables directly from the committed predictions."""

from pathlib import Path
import json
import sys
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

    paragraph("## Reproduction of the fluorescence study")
    paragraph(
        "The paper reports mean predicted log fluorescence of **4.030 pretrained → 4.184 SFT → 4.199 aligned** for ESM-2 650M, with 92 unique aligned sequences in 100 draws. We ran the authors’ released aligned checkpoint and retrained the 100 reward predictors. On the 2,401-row holdout, the ensemble reached Pearson **0.93992** and Spearman **0.93269** versus the reported **0.940** and **0.933**. The 86 archived teaching sequences supplied the SFT panel. [Paper](https://www.nature.com/articles/s41467-026-77557-2) · [Supplementary Table 11](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf) · [Holdout metrics](results/completed-a6000/held-out.json)"
    )
    paragraph(
        "For the tables below, a sequence’s score is the **median predicted log fluorescence across 100 frozen predictors**. A draw mean includes repeats. “Best” is the highest score in the stated sample. The first 100 draws match the paper’s evaluation budget. The remaining columns use all 1,000 draws at evaluation seed 7028. All new candidate scores are computational predictions."
    )

    def original_file(arm):
        return original / f"{arm}-5mut-n1000/samples.parquet"

    def correction(folder):
        return controls / folder / "evaluation/sft-5mut-n1000/samples.parquet"

    rows = []
    for label, path in [
        ("Pretrained ESM-2", original_file("base")),
        ("Corrected SFT used to initialize PPO", correction("sft-optimizer")),
        (
            "Our study-style PPO, final EMA",
            controls / "ppo-optimizer/evaluation/ema-1-5mut-n1000/samples.parquet",
        ),
        ("Authors’ released aligned model", original_file("released")),
    ]:
        rows.append([label, *describe(path)])
    header = [
        "Policy / sampler",
        "Mean, first 100",
        "Mean, 1,000",
        "Best of 1,000",
        "Unique / 1,000",
        "Actual edits",
    ]
    table(header, rows)
    paragraph(
        "Our SFT reached **4.19484** on 100 draws versus the paper’s **4.184**. Running the released aligned model through our judge gave **4.19571** versus the published **4.199**. Our own two-update PPO recreation did worse: it scored **3.99885** and repeatedly returned the same eight-edit sequence. The study sampler applies every edit above 90% confidence before it checks the five-edit target."
    )
    paragraph(
        "SFT used the 86 archived teachers, masking differences from natural CreiLOV before C43A. We restricted gradients to optimizer-selected parameters. The optimized study-style PPO used the archived settings: two 15-edit training rollouts for its first update and three for its second, with the top sequence determining a shared batch reward. Each table row uses the same evaluation judge. [Study settings](TRAINING-SETTINGS.md) · [SFT draws](results/clipping-mask-v1/eval-comparison/sft-optimizer/evaluation) · [Study-style PPO draws](results/clipping-mask-v1/eval-comparison/ppo-optimizer/evaluation)"
    )
    paragraph("## Five-edit PPO extension")
    paragraph(
        "We initialized from the corrected-gradient SFT checkpoint. Each of **100 rounds** collected **1,024 sequences**. The environment chose five different positions uniformly, and ESM-2 sampled a replacement at each in the current sequence. PPO used each sequence’s terminal reward, two passes, minibatches of 32, Adam at 1e-5 and ratio clipping at 0.2. This gave **102,400 training rollouts and 6,400 Adam updates**. [Run configuration](results/ppo-sft-five-k1024/config.json)"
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
    paragraph(
        "Using the same held-out sampling seed for 1,024 five-edit rollouts per model, **SFT scored 0.963303**, **the released policy 0.963277**, and **final PPO 0.968200**. The gain over SFT was **0.004897**. This reward takes the fifth percentile across ensemble predictions per sequence, divides by 4.1498, and averages across rollouts. [Starting SFT](results/ppo-sft-five-k1024/before.json) · [Released control](results/ppo-sft-five-k1024/eval-study/released-random-sites.json) · [Final PPO](results/ppo-sft-five-k1024/after.json)"
    )
    paragraph(
        "![Mean training reward for all 100 rounds](results/ppo-sft-five-k1024/training-reward.png)"
    )
    paragraph("### Study sampler and exact-five sampling")
    paragraph(
        "The study sampler applies every high-confidence proposal before checking the edit target. The final PPO model proposed 73 substitutions on the parent and returned the same 73-edit sequence every time. The exact-five sampler instead draws five of those substitutions uniformly without replacement within a sequence. For SFT and the released model, four edits cross the threshold and the study sampler chooses the fifth."
    )
    files = [
        ("Starting SFT", correction("sft-optimizer")),
        ("Released aligned", original_file("released")),
        ("Final PPO · study sampler", extended / "eval-study/samples.parquet"),
        (
            "Final PPO · exact-five sampler",
            extended / "eval-exact-five/ppo-samples.parquet",
        ),
    ]
    table(header, [[name, *describe(p)] for name, p in files])
    paragraph(
        "[Study-sampler scores](results/ppo-sft-five-k1024/eval-study/comparison.csv) · [Exact-five scores and draw-level predictions](results/ppo-sft-five-k1024/eval-exact-five)"
    )
    paragraph("### Exhaustive search and a uniform draw of 1,000 distinct combinations")
    paragraph(
        "Each policy nominated its top replacement at 73 distinct positions on the parent. All 73 exceeded 90% probability for final PPO; four did for SFT and four for the released policy. Each pool contains **15,020,334** distinct five-edit combinations. The random sample uses the same 1,000 combination ranks across policies, with no repeated combination. This protocol gives all three models the same search budget. It samples a broader pool for SFT and the released policy than their study sampler uses."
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
        "Final PPO raised the pool mean by **0.04123** over SFT and **0.02532** over the released model. PPO and SFT shared the same ten highest-scoring variants in the same order. Their best was **R5D, H6P, T7S, E67H, K112I** at **4.21299**. The released model’s best was **R5D, H6K, T7S, E67R, K112I** at **4.21221**. The same predictors scored the T7S control **4.22164**, above every candidate in these pools. The extension improved average predicted fluorescence across the broad pool and the best of 1,000 random combinations. SFT tied its exhaustive best, and the released model and SFT scored higher under the study sampler. [Search summaries](results/exhaustive-and-random/summary.csv) · [Top ten per model](results/exhaustive-and-random/top-ten-per-model.csv) · [Pools, random draws and full score arrays](results/exhaustive-and-random)"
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
