# CreiLOV fluorescence reproduction and five-edit PPO

This repository reproduces the CreiLOV fluorescence study with ESM-2 650M and extends it with a 100-round PPO run. The results below compare our policies with the authors’ released model using the same retrained ensemble of fluorescence predictors. The cellular assay results come from the authors’ workbook.

**Main result.** The 100-predictor ensemble reproduced the published holdout correlations, and SFT reached the paper’s predicted fluorescence level. Our two-update PPO recreation repeatedly produced one eight-edit sequence. Starting from the same SFT policy, our 100-round PPO extension improved reward on fresh five-edit rollouts and raised the mean score of its five-edit candidate pool. SFT tied PPO for the best candidate found by exhaustive search.

<!-- measured-results:start -->

## Reproduction of the fluorescence study

The paper reports mean predicted log fluorescence of **4.030 pretrained → 4.184 SFT → 4.199 aligned** for ESM-2 650M, with 92 unique aligned sequences in 100 draws. We ran the authors’ released aligned checkpoint and retrained the 100 reward predictors. On the 2,401-row holdout, the ensemble reached Pearson **0.93992** and Spearman **0.93269** versus the reported **0.940** and **0.933**. The 86 archived teaching sequences supplied the SFT panel. [Paper](https://www.nature.com/articles/s41467-026-77557-2) · [Supplementary Table 11](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf) · [Holdout metrics](results/completed-a6000/held-out.json)

For the tables below, a sequence’s score is the **median predicted log fluorescence across 100 frozen predictors**. A draw mean includes repeats. “Best” is the highest score in the stated sample. The first 100 draws match the paper’s evaluation budget. The remaining columns use all 1,000 draws at evaluation seed 7028. All new candidate scores are computational predictions.

| Policy / sampler | Mean, first 100 | Mean, 1,000 | Best of 1,000 | Unique / 1,000 | Actual edits |
| --- | --- | --- | --- | --- | --- |
| Pretrained ESM-2 | 4.02837 | 4.02846 | 4.12807 | 999 | 5 |
| Corrected SFT used to initialize PPO | 4.19484 | 4.19470 | 4.21161 | 567 | 5 |
| Our study-style PPO, final EMA | 3.99885 | 3.99885 | 3.99885 | 1 | 8 |
| Authors’ released aligned model | 4.19571 | 4.19565 | 4.21161 | 514 | 5 |

Our SFT reached **4.19484** on 100 draws versus the paper’s **4.184**. Running the released aligned model through our judge gave **4.19571** versus the published **4.199**. Our own two-update PPO recreation did worse: it scored **3.99885** and repeatedly returned the same eight-edit sequence. The study sampler applies every edit above 90% confidence before it checks the five-edit target.

SFT used the 86 archived teachers, masking differences from natural CreiLOV before C43A. We restricted gradients to optimizer-selected parameters. The optimized study-style PPO used the archived settings: two 15-edit training rollouts for its first update and three for its second, with the top sequence determining a shared batch reward. Each table row uses the same evaluation judge. [Study settings](TRAINING-SETTINGS.md) · [SFT draws](results/clipping-mask-v1/eval-comparison/sft-optimizer/evaluation) · [Study-style PPO draws](results/clipping-mask-v1/eval-comparison/ppo-optimizer/evaluation)

## Five-edit PPO extension

We initialized from the corrected-gradient SFT checkpoint. Each of **100 rounds** collected **1,024 sequences**. The environment chose five different positions uniformly, and ESM-2 sampled a replacement at each in the current sequence. PPO used each sequence’s terminal reward, two passes, minibatches of 32, Adam at 1e-5 and ratio clipping at 0.2. This gave **102,400 training rollouts and 6,400 Adam updates**. [Run configuration](results/ppo-sft-five-k1024/config.json)

Using the same held-out sampling seed for 1,024 five-edit rollouts per model, **SFT scored 0.963303**, **the released policy 0.963277**, and **final PPO 0.968200**. The gain over SFT was **0.004897**. This reward takes the fifth percentile across ensemble predictions per sequence, divides by 4.1498, and averages across rollouts. [Starting SFT](results/ppo-sft-five-k1024/before.json) · [Released control](results/ppo-sft-five-k1024/eval-study/released-random-sites.json) · [Final PPO](results/ppo-sft-five-k1024/after.json)

![Mean training reward for all 100 rounds](results/ppo-sft-five-k1024/training-reward.png)

### Study sampler and exact-five sampling

The study sampler applies every high-confidence proposal before checking the edit target. The final PPO model proposed 73 substitutions on the parent and returned the same 73-edit sequence every time. The exact-five sampler instead draws five of those substitutions uniformly without replacement within a sequence. For SFT and the released model, four edits cross the threshold and the study sampler chooses the fifth.

| Policy / sampler | Mean, first 100 | Mean, 1,000 | Best of 1,000 | Unique / 1,000 | Actual edits |
| --- | --- | --- | --- | --- | --- |
| Starting SFT | 4.19484 | 4.19470 | 4.21161 | 567 | 5 |
| Released aligned | 4.19571 | 4.19565 | 4.21161 | 514 | 5 |
| Final PPO · study sampler | 2.75224 | 2.75224 | 2.75224 | 1 | 73 |
| Final PPO · exact-five sampler | 4.07713 | 4.07475 | 4.18131 | 1000 | 5 |

[Study-sampler scores](results/ppo-sft-five-k1024/eval-study/comparison.csv) · [Exact-five scores and draw-level predictions](results/ppo-sft-five-k1024/eval-exact-five)

### Exhaustive search and a uniform draw of 1,000 distinct combinations

Each policy nominated its top replacement at 73 distinct positions on the parent. All 73 exceeded 90% probability for final PPO; four did for SFT and four for the released policy. Each pool contains **15,020,334** distinct five-edit combinations. The random sample uses the same 1,000 combination ranks across policies, with no repeated combination. This protocol gives all three models the same search budget. It samples a broader pool for SFT and the released policy than their study sampler uses.

| Policy | Exhaustive mean | Exhaustive best | Top-ten mean | Random 1,000 mean | Random 1,000 best |
| --- | --- | --- | --- | --- | --- |
| Starting SFT | 4.03388 | 4.21299 | 4.21130 | 4.03436 | 4.17867 |
| Released aligned | 4.04979 | 4.21221 | 4.21102 | 4.05149 | 4.18092 |
| Final PPO | 4.07511 | 4.21299 | 4.21130 | 4.07603 | 4.19339 |

Final PPO raised the pool mean by **0.04123** over SFT and **0.02532** over the released model. PPO and SFT shared the same ten highest-scoring variants in the same order. Their best was **R5D, H6P, T7S, E67H, K112I** at **4.21299**. The released model’s best was **R5D, H6K, T7S, E67R, K112I** at **4.21221**. The same predictors scored the T7S control **4.22164**, above every candidate in these pools. The extension improved average predicted fluorescence across the broad pool and the best of 1,000 random combinations. SFT tied its exhaustive best, and the released model and SFT scored higher under the study sampler. [Search summaries](results/exhaustive-and-random/summary.csv) · [Top ten per model](results/exhaustive-and-random/top-ten-per-model.csv) · [Pools, random draws and full score arrays](results/exhaustive-and-random)

<!-- measured-results:end -->

## Reproduce the runs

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

## Rebuild the results

The [results directory](results/) contains predictions, configurations, logs, per-round metrics and exhaustive scores. To check the published tables and the full candidate score arrays using only these files, run:

```sh
.venv/bin/python analysis/render_results.py --check
.venv/bin/python analysis/verify_search.py
```

Run `analysis/render_results.py` without `--check` to regenerate the tables, training curve and per-round CSV.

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
