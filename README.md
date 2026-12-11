# Reproducing RLXF on CreiLOV with ESM-2

**Does reinforcement learning improve predicted fluorescence beyond supervised fine-tuning?** We reproduced the paper’s fluorescence predictor accuracy. Across three training seeds, the authors’ two-update PPO procedure gave no consistent gain over our supervised model. A longer five-edit experiment improved average reward on fresh rollouts and tied the supervised model’s best exhaustive score.

This repository implements the CreiLOV experiment from [Blalock et al., *Functional alignment of protein language models via reinforcement learning*](https://www.nature.com/articles/s41467-026-77557-2). We used the authors’ archived training classes, rebuilt the data and evaluation pipeline, and tested our GPU optimizations against the archived code. The new results measure predicted fluorescence. The experimental measurements come from the authors’ workbook.

[Paper reproduction](#1-reproducing-the-paper) · [PPO audit](results/ppo-audit/) · [Five-edit extension](#3-extending-ppo-to-five-edits) · [Verify the results](#verify-the-results)

<!-- measured-results:start -->

## 1. Reproducing the paper

We retrained the 100 fluorescence predictors and checked their median prediction against 2,401 held-out measurements. Pearson correlation was **0.93992** and Spearman correlation was **0.93269**. Both match the published values of 0.940 and 0.933 at three decimals. [Holdout results](results/completed-a6000/held-out.json)

We then fine-tuned ESM-2 on the 86 archived teaching sequences and ran the authors’ two-update PPO code from that checkpoint with three training seeds. The paper reports mean predicted log fluorescence on 100 draws. We use the first 100 draws for that comparison and all 1,000 to check diversity and sensitivity to sampling. Higher is better. [Supplementary Table 11](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf)

| Model | Paper, 100 | Mean, first 100 | Mean, 1,000 | Best of 1,000 | Unique / 1,000 | Actual edits |
| --- | --- | --- | --- | --- | --- | --- |
| Pretrained ESM-2 | 4.030 | 4.02837 | 4.02846 | 4.12807 | 999 | 5 |
| Supervised fine-tuning (SFT) | 4.184 | 4.19484 | 4.19470 | 4.21161 | 567 | 5 |
| Archived PPO · seed 2549 | 4.199 | 4.19428 | 4.19441 | 4.21161 | 538 | 5 |
| Archived PPO · seed 2550 | 4.199 | 4.21053 | 4.21053 | 4.21053 | 1 | 5 |
| Archived PPO · seed 2551 | 4.199 | 4.18096 | 4.17849 | 4.21299 | 998 | 5 |
| Authors’ released checkpoint | 4.199 | 4.19571 | 4.19565 | 4.21161 | 514 | 5 |

**The PPO gain varied by seed.** The paper reported +0.015 over SFT. Our three runs averaged -0.00023 with a between-seed standard deviation of 0.01602. The one run that improved repeated a single sequence 1,000 times. The released checkpoint is an independent evaluation of the authors’ weights. All scores here are predictions from our reconstructed ensemble, with repeated draws included. [Seed analysis and sampling uncertainty](results/ppo-audit/)

## 2. Why the optimized implementation diverged

Our optimized two-update run returned one eight-edit sequence, scoring **3.99885**. To find where training diverged, we compared the first weight update from the same SFT checkpoint and training seed. Disabling the archived mixed-precision weight cache increased the number of tensors that changed from **11 to 27**. The cosine similarity with the optimized update rose from **0.0441 to 0.9957**.

A small PyTorch test on the A6000 traced the difference to cached weights created with gradient tracking disabled. The cache-off run saved its first checkpoint before it stopped, so we can explain the first update but cannot assign it a final score. [Controlled comparison and GPU test](results/ppo-audit/#why-the-optimized-run-diverged)

## 3. Extending PPO to five edits

The archived code gives every action in a batch the same reward. We tested whether scoring each completed sequence individually could improve performance at exactly five edits. We also changed the training budget and sampling procedure, so the comparison measures the combined effect of those changes.

Starting from the same SFT checkpoint, we collected 1,024 sequences per round for 100 rounds. Each rollout picked five distinct positions at random. At each position ESM-2 saw the edits already made before choosing a replacement. Two passes per round with minibatches of 32 gave 6,400 Adam updates. [Run configuration](results/ppo-sft-five-k1024/config.json)

**Mean reward on 1,024 fresh rollouts rose from 0.963303 to 0.968200** (+0.004897). The released checkpoint scored 0.963277. For each sequence, this reward divides the fifth percentile of the 100 predictions by 4.1498. The study tables use median predicted log fluorescence. [SFT](results/ppo-sft-five-k1024/before.json) · [Released](results/ppo-sft-five-k1024/eval-study/released-random-sites.json) · [PPO](results/ppo-sft-five-k1024/after.json)

![Mean training reward for all 100 rounds](results/ppo-sft-five-k1024/training-reward.png)

### How the sampler changes the result

The study sampler applies every proposal above 90% confidence in one pass before checking the edit count. Final PPO crossed that threshold at 73 positions on the original parent. The sampler applied them together and returned one 73-edit sequence. Capping the draw at five selects a random subset of those original proposals. Neither procedure revisits the model after each edit as the training rollouts do.

| Policy / sampler | Mean, first 100 | Mean, 1,000 | Best of 1,000 | Unique / 1,000 | Actual edits |
| --- | --- | --- | --- | --- | --- |
| Final PPO · study sampler | 2.75224 | 2.75224 | 2.75224 | 1 | 73 |
| Final PPO · exact-five subset | 4.07713 | 4.07475 | 4.18131 | 1000 | 5 |

[Study-sampler scores](results/ppo-sft-five-k1024/eval-study/comparison.csv) · [Exact-five scores and draw-level predictions](results/ppo-sft-five-k1024/eval-exact-five)

### Comparing five-edit candidates at equal search budgets

For each model we took its highest-ranked replacement at each of its top 73 positions and scored every way to choose five. Each pool has 15,020,334 candidates. We also drew 1,000 distinct combinations using the same ranks across pools. Only four proposals exceeded 90% confidence for SFT and the released model, so this comparison covers a broader set of edits than their study sampler.

| Policy | Exhaustive mean | Exhaustive best | Top-ten mean | Random 1,000 mean | Random 1,000 best |
| --- | --- | --- | --- | --- | --- |
| Starting SFT | 4.03388 | 4.21299 | 4.21130 | 4.03436 | 4.17867 |
| Released aligned | 4.04979 | 4.21221 | 4.21102 | 4.05149 | 4.18092 |
| Final PPO | 4.07511 | 4.21299 | 4.21130 | 4.07603 | 4.19339 |

PPO had the highest pool mean and best score among the 1,000 random draws. SFT and PPO shared the same ten exhaustive winners in the same order. The judge scored the T7S control at 4.22164, above every candidate in these pools. [Search summaries](results/exhaustive-and-random/summary.csv) · [Top ten per model](results/exhaustive-and-random/top-ten-per-model.csv) · [Random draws and full scores](results/exhaustive-and-random/)

<!-- measured-results:end -->

## Verify the results

These checks use saved predictions and run on CPU without model downloads. The first recalculates the seed statistics and bootstrap, the second checks the README tables, and the third verifies the three exhaustive score arrays and shortlists.

```sh
uv sync --locked --python 3.11
.venv/bin/python analysis/ppo_audit.py --check
.venv/bin/python analysis/render_results.py --check
.venv/bin/python analysis/verify_search.py
```

To refresh the summaries, run the first two commands after setup without `--check`. The [PPO audit](results/ppo-audit/) documents which measurements require the remote checkpoints or GPU.

## Run the optimized pipeline and extension

The following commands use the optimized implementation. The archived seed experiments in the reproduction table used the original PPO training loop. The analysis above explains why those paths give different results.

Run these commands from the repository root on the training host. Keep the Hugging Face cache, downloaded archive, policy weights and optimizer checkpoints on that host. Use a fresh output directory for each training lineage.

```sh
uv sync --locked --python 3.11
export CUDA_VISIBLE_DEVICES=0 HF_HOME="$PWD/runs/hf" MPLBACKEND=Agg
study() { .venv/bin/python reproduce.py "$@" --run "$PWD/run-fast" --fast; }
study prepare
study reward
study holdout
study sft --panel archived --gradient-scope optimizer
study ppo --gradient-scope optimizer
for arm in base sft ema-0 ema-1 released; do
  study evaluate --arm "$arm" --samples 1000 --mutations 5 --archived-overshoot || break
done
study report
```

The current SFT path masks differences from natural CreiLOV before C43A. The initial reproduction used the fluorescent parent for masking. The [initial source revision](https://github.com/Matthew-agi/creilov-fluorescence-reproduction/tree/c7851f2) preserves that earlier setup. To regenerate the teaching panel, use a separate prepared directory, link its reward-model directory to the completed ensemble, run `anneal`, then run `sft --panel regenerated`. The results reported here used the 86 archived teachers.

The extension reads the SFT checkpoint from the directory name used in the recorded run. On a fresh checkout, link the SFT just trained above at that location.

```sh
mkdir -p clipping-mask-v1/sft-optimizer
ln -s "$PWD/run-fast/sft.pt" clipping-mask-v1/sft-optimizer/sft.pt
.venv/bin/python ppo_five_edits.py "$PWD" "$PWD/ppo-sft-five-k1024"
.venv/bin/python rescore_five_subsets.py "$PWD" "$PWD/ppo-sft-five-k1024/eval-study" --archived-overshoot
.venv/bin/python rescore_five_subsets.py "$PWD" "$PWD/ppo-sft-five-k1024/eval-exact-five"
.venv/bin/python compare_candidate_search.py "$PWD" "$PWD/matched-candidate-search"
```

The [training settings](TRAINING-SETTINGS.md) document the sources of the study hyperparameters. The [throughput notes](THROUGHPUT.md) describe ensemble batching. The GPU training path shares live policy weights with gradient replay. Standalone policy comparisons use the ESM masked-token head, and the judge uses a custom ensemble of 100 MLPs. The recorded runs used PyTorch for these operations.

The [archived PPO settings](reference/ppo-650m-v12.yaml) and [experiment audit](results/ppo-audit/) document the two-update baseline. The [extension configuration](results/ppo-sft-five-k1024/config.json) records the separate training budget and reward.

## Local verification

```sh
uv sync --locked --python 3.11
uv run --locked python reproduce.py prepare --run runs/local
CREILOV_RUN="$PWD/runs/local" MPLBACKEND=Agg uv run --locked python -m unittest discover -v
```

The additional `smoke.py` test accepts the prepared run and a local Hugging Face 8M ESM-2 model directory. The tested revision of `facebook/esm2_t6_8M_UR50D` is `c731040fcd8d73dceaa04b0a8e6329b345b0f5df`. Download its config, tokenizer files and model.safetensors into that directory for a requested local run. Then run `MPLBACKEND=Agg uv run --locked python smoke.py runs/local /path/to/8m`. The test runs on two CPU threads, in a temporary directory, and discards learned weights. It verifies mask positions including the ESM special-token offset, archived training-to-inference MLP checkpoint parity, a changed SFT weight, changed PPO weights, raw and EMA checkpoint output, and two scored evaluation draws. The separate test suite exercises two annealing steps, report pairing, assay controls, release references and splits.

## Limits of the reproduction

- The archive supplied the teaching panel and released aligned model. It lacked the authors’ trained ensemble, intermediate SFT checkpoint, serialized masked training frame and complete historical environment. We reconstructed those inputs where possible. The optimized implementation batches probability computations. Numerical identity with the authors’ training updates has not been established.
- The high-throughput path changes random-number consumption and numerical ordering. The scores in each comparison use a shared judge. Training-seed variation, variation across evaluation draws and laboratory uncertainty are different quantities.
- The measured fluorescence counts come from the published assays. The new candidates and top-ten rankings have predicted scores only. The authors did not assay an SFT-only arm. The workbook replay uses reported per-variant fluorescence and optical density and checks the reported quantum-yield means. See the [release audit](verification/release-check.json) for coverage.
