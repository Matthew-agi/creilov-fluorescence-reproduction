# CreiLOV fluorescence prediction with ESM-2 and PPO

**Does reinforcement learning improve predicted fluorescence beyond supervised fine-tuning (SFT)?** I reproduced the paper’s fluorescence prediction accuracy. The gain from proximal policy optimization (PPO) was less consistent. Across three runs, one matched the reported gain, one barely changed, and one lost about as much as the first gained.

In a [100-round extension](#extending-ppo-to-five-edits), PPO improved the mean predicted score and the best score among 1,000 random draws. When I scored every five-edit combination in each model’s proposal pool, SFT and extended PPO found the same ten leaders.

[Paper by Blalock et al.](https://www.nature.com/articles/s41467-026-77557-2) · [Authors’ code](https://github.com/RomeroLab/RLXF/tree/ccf68ae56917f5794deadd5d91b1074924d43703) · [Implementation](implementation/) · [Extension](extension/) · [Verify the results](#verify-the-results)

## Reproducing the CreiLOV experiment

CreiLOV is a fluorescent protein. The study trained 100 predictors on measurements of its variants. Together they act as a judge for sequences proposed by ESM-2, a protein language model with 650 million parameters.

I rebuilt the data pipeline, trained all 100 predictors together on one GPU, and fine-tuned ESM-2 on the authors’ 86 teaching sequences. My optimized PPO implementation diverged from the authors’ archived code. **The reproduction table uses the archived PPO code** with three training seeds starting from the same SFT model. I also scored the authors’ released model with my judge.

<!-- reproduction:start -->

| Metric | Published | Reproduction |
| --- | ---: | ---: |
| Judge · Pearson correlation | 0.940 | 0.93992 |
| Judge · Spearman correlation | 0.933 | 0.93269 |
| Pretrained ESM-2 | 4.030 | 4.02837 |
| SFT | 4.184 | 4.19484 |
| PPO · mean across three training seeds | 4.199 | 4.19525 |
| Authors’ released PPO checkpoint | 4.199 | 4.19571 |

<!-- reproduction:end -->

The correlations compare the judge with 2,401 held-out measurements. The other rows report mean predicted log fluorescence over 100 draws per model, matching the sample count in [Supplementary Table 11](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf). Each draw contributes the median prediction across the 100 predictors. Repeated sequences count.

![Predicted versus measured fluorescence and the error distribution on the holdout](results/figures/holdout.png)

## What changed on the GPU

The original trainer ran one predictor at a time. I kept the data on the RTX A6000, batched the matrix operations across predictors, and used CUDA graphs to replay repeated work. Each predictor kept its own weights, shuffled batches, optimizer state and stopping decision.

<!-- throughput:start -->

| Workload on one A6000 | Original | Batched | Throughput gain |
| --- | ---: | ---: | ---: |
| Predictor training, updates across all active models per second | 175 | 7,506 | **42.8×** |
| ESM-2 forward passes, inputs per second | 30.34 | 279.54 | **9.21×** |

<!-- throughput:end -->

The serial run finished two predictors in 20 min 54 s before starting a third. The batched run finished all 100 in 24 min 26 s. Each completed predictor received 110,000 updates. The resulting judge matched both published correlations to three decimal places.

For ESM-2, I grouped independent inputs into batches. Processing the same 1,024 inputs took **33.75 seconds** individually and **3.66 seconds** in two batches of 512. Doubling the batch size again used more memory with no measurable gain. These two speedups cover different parts of the pipeline. [Timing records and calculations](docs/performance.md)

![Measured ESM-2 forward throughput for eleven batch sizes on the same 1,024 inputs](results/figures/throughput.png)

I also changed how PPO computed gradients. My implementation saved the sequence seen at each decision and recomputed the probabilities together before updating the model. I expected this to preserve the update. The five-edit evaluation gave me a reason to check.

## Why the optimized run diverged

Starting with the same SFT weights and training seed 2549, the archived code produced **538 distinct five-edit sequences** in 1,000 draws. My optimized version returned **the same eight-edit sequence 1,000 times**. The sampler could exceed the requested five edits, so I compared the weights directly.

My first PPO update was **22.7 times larger**. I traced the difference to PyTorch’s mixed-precision weight cache (autocast). In my PyTorch 2.6.0 environment, the archived loop reused copies of linear weights created with gradient tracking disabled. Only 11 of the 27 selected tensors changed. Disabling the cache in that loop brought all 27 into the update and raised the cosine similarity between the two updates from **0.0441 to 0.9957**, where 1 means identical direction.

![First update size and direction for archived and optimized runs with different cache settings](results/figures/autocast.png)

**This finding applies to my reproduction.** The authors’ original runtime is unknown. The cache-off control stopped after one update, so it explains the initial divergence but leaves the effect on the final score unresolved. [Controlled comparisons and isolated GPU test](docs/ppo-investigation.md#why-the-optimized-run-diverged)

## Did the paper’s PPO gain repeat?

The paper reported a gain of **+0.015** from SFT to PPO. To see how reliably I could reproduce it, I ran the archived PPO code with training seeds 2549, 2550 and 2551. Each run started from the same SFT weights and used the same judge.

Each PPO run consisted of two updates. ESM-2 generated two complete sequences for the first update, then three more for the second. Each generated training sequence is one rollout. Training targeted 15 edits. The paper’s evaluation asked for five.

I saved the moving average of the model weights after each update. I evaluated those six checkpoints and the starting SFT model on **1,000 draws each**, using the same evaluation seed. The reproduction table above uses the first 100 draws from each final model. The chart uses all 1,000 and measures change from the SFT mean of **4.19470**.

![Change from SFT after each update for all three seeds, including final diversity](results/figures/seeds.png)

After the first update, all three models scored within 0.001 of SFT. After the second, the changes were **−0.00029, +0.01583 and −0.01622** in seed order. The only model that improved returned the same sequence on every draw.

The average change was **−0.00023**. The standard deviation across seeds was **0.01602**, about as large as the paper’s reported gain. For comparison, when I repeatedly drew two groups of 100 from the same SFT predictions, 95% of the differences fell within about ±0.004. The result depended heavily on the training seed. Three runs cannot establish whether PPO improved the average score or whether five rollouts caused the variation. [Statistical analysis](docs/ppo-investigation.md) · [Saved predictions](results/experiments/seed-variance/)

## Extending PPO to five edits

I wanted to understand what PPO could learn from five rollouts. The archived code used the best sequence’s relative score as the reward for **every action in the batch**. Even if one sequence scored much worse, its edits received the same reward as the winner’s. The code also compared action probabilities with the frozen SFT model, even after the first update.

The sampler raised a separate question. It first scored possible edits against the unchanged parent. It applied every replacement above 90% confidence together, so none of those choices accounted for the others. If more edits were needed, it chose positions using fixed weights but predicted each new letter from the sequence as edited so far. **Only the initial group of edits shared the unchanged context.** [Sampler used in the comparisons](implementation/ppo/fast_policy.py)

I tested a more conventional PPO update and matched the training task to the five-edit evaluation.

| Training choice | Archived PPO | Extended PPO |
| --- | --- | --- |
| Training samples | Two rollouts, then three | 1,024 per round for 100 rounds |
| Feedback | Best score shared across the batch | Each sequence’s reward minus a fixed SFT baseline |
| Probability comparison | Frozen SFT model | Model that generated that round’s rollouts |
| Edits | Target of 15, starting with high-confidence edits together | Five distinct random positions, predicting each replacement after the previous edit |

I changed these choices together. The comparison measures their combined effect.

On 1,024 fresh rollouts per model, average normalized reward increased from **0.963303 for SFT to 0.968200 for PPO**. The released model scored **0.963277**. This metric uses the fifth percentile across the predictors divided by 4.1498. [Run settings](extension/configs/recorded.json) · [Training history](results/extension/training-rounds.csv)

![Mean normalized training reward over 100 rounds and the starting SFT baseline](results/figures/training.png)

### How the sampling rule changed the result

With SFT and the authors’ released PPO model, four proposals crossed the study sampler’s confidence threshold. That left one random choice. With my extended PPO model, **73 proposals** crossed it. The sampler applied all 73 before checking the five-edit target and returned one sequence scoring **2.75224**.

I then drew exactly five of those 73 proposals at a time. This gave 1,000 distinct sequences averaging **4.07475**. That test capped the edit count while keeping the original proposals fixed. It differs from the sequential sampling used during training.

For an equal-budget comparison, I took the top 73 proposals at distinct positions from each model and scored all **15,020,334** five-edit combinations per pool. I also sampled the same 1,000 distinct combination ranks from each pool.

<!-- search:start -->

| Model | Full pool mean | Random 1,000 mean | Best of 1,000 | Exhaustive best |
| --- | ---: | ---: | ---: | ---: |
| SFT | 4.03388 | 4.03436 | 4.17867 | 4.21298 |
| Released PPO | 4.04979 | 4.05149 | 4.18092 | 4.21221 |
| Extended PPO | 4.07511 | 4.07603 | 4.19339 | 4.21298 |

<!-- search:end -->

PPO improved the pool average and the best of 1,000 random draws. Exhaustive scoring gave SFT and PPO **the same top ten in the same order**. These are computational predictions. [Full sampling comparisons](docs/reproduction.md#evaluation-protocols) · [Ranked results](results/extension/search/)

## Verify the results

From a fresh checkout with [uv](https://docs.astral.sh/uv/), run the CPU checks against the saved predictions. No GPU or model download is required.

```sh
uv run --locked --python 3.11 python -m evaluation
```

On a CUDA host, run the isolated autocast test with synthetic inputs. The output lists which layers received gradients in each case.

```sh
uv run --locked --python 3.11 python -m experiments.autocast.check
```

[Reproduction guide](docs/reproduction.md) · [Hyperparameter sources](docs/hyperparameters.md) · [Tests](tests/) · [GPU launch and monitoring](infrastructure/)

## Limitations

The authors’ trained judge, intermediate SFT weights and serialized training masks were unavailable. I reconstructed those stages and reused the archived teaching panel. The published laboratory comparison omitted an SFT-only arm. I checked the published measurements against the authors’ workbook. The extension has one training seed and no new laboratory measurements.
