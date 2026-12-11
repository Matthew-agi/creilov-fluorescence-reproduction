# CreiLOV fluorescence prediction with ESM-2 and PPO

**Does reinforcement learning improve predicted fluorescence beyond supervised fine-tuning?** I reproduced the paper’s fluorescence prediction accuracy, then ran its two-update training procedure three times. One run matched the reported gain, one barely changed, and one lost about as much as the first gained.

In a [100-round extension](#extending-ppo-to-five-edits), PPO improved the mean predicted score and the best score among 1,000 random draws. When I scored every five-edit combination in each model’s proposal pool, SFT and extended PPO found the same ten leaders.

[Paper by Blalock et al.](https://www.nature.com/articles/s41467-026-77557-2) · [Authors’ code](https://github.com/RomeroLab/RLXF/tree/ccf68ae56917f5794deadd5d91b1074924d43703) · [Implementation](implementation/) · [Extension](extension/) · [Verify the results](#verify-the-results)

## Reproducing the CreiLOV experiment

CreiLOV is a fluorescent protein. The study used measurements of its variants to train 100 predictors. Together they act as a judge for sequences proposed by ESM-2, a protein language model with 650 million parameters. I rebuilt the data pipeline, retrained the predictors, and used the authors’ archived training classes and 86 teaching sequences for supervised fine-tuning (SFT). I then ran proximal policy optimization (PPO) from the same SFT checkpoint with three training seeds.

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

The correlations compare the judge with 2,401 held-out measurements. The sequence scores are means over 100 draws, matching [Supplementary Table 11](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf). Each draw contributes the median predicted log fluorescence across the 100 predictors. Repeated sequences count. I evaluated the authors’ released checkpoint separately to check how my judge scored their trained model.

![Predicted versus measured fluorescence and the error distribution on the holdout](results/figures/holdout.png)

## Why the optimized run diverged

I traced a discrepancy between two implementations **in my reproduction** to PyTorch’s mixed-precision weight cache (autocast). The authors’ original runtime is unknown, so this finding applies only to my runs.

My faster implementation returned **the same eight-edit sequence 1,000 times** when asked for five edits. I compared both implementations immediately after the first optimizer step, using the same starting weights and seed. The optimized update was **22.7 times larger**.

In my PyTorch 2.6.0 environment, a preliminary pass with gradient tracking disabled cached copies of the linear weights. The archived training loop reused those copies. Only 11 of the 27 selected tensors changed. Disabling that cache in the archived loop brought all 27 into the update and raised its directional similarity with the optimized update from **0.0441 to 0.9957**.

![First update size and direction for archived and optimized runs with different cache settings](results/figures/autocast.png)

The cache-off run saved one checkpoint before it stopped. This isolates the first-update discrepancy. The effect on its final score remains unknown. [Controlled comparisons and isolated GPU test](docs/ppo-investigation.md#why-the-optimized-run-diverged)

## Did the paper’s PPO gain repeat?

I evaluated each archived-code checkpoint on 1,000 five-edit draws. The second update widened the differences between training seeds. **The only run that improved on SFT returned one distinct sequence.** Across all three runs, the mean change was **−0.00023**, with a between-seed standard deviation of **0.01602**. The paper reported **+0.015**.

![Change from SFT after each update for all three seeds, including final diversity](results/figures/seeds.png)

Drawing two groups of 100 from the same SFT predictions produced differences within about ±0.004 in 95% of 200,000 comparisons. Training varied substantially more. Three runs leave considerable uncertainty about PPO’s average effect. [Statistical analysis and limitations](docs/ppo-investigation.md) · [Saved predictions](results/experiments/seed-variance/)

## Extending PPO to five edits

The archived procedure gave every action in a batch the same reward. I tested a longer run in which each completed sequence received its own score. Each rollout selected five different positions at random. At each position the model saw the changes already made. I collected **1,024 rollouts per round for 100 rounds**. The reward assignment, sampling procedure and training budget all changed together.

On 1,024 fresh rollouts per model, average normalized reward increased from **0.963303 for SFT to 0.968200 for PPO**. The released model scored **0.963277**. This metric uses the fifth percentile across the predictors divided by 4.1498. [Run settings](extension/configs/recorded.json) · [Training history](results/extension/training-rounds.csv)

![Mean normalized training reward over 100 rounds and the starting SFT baseline](results/figures/training.png)

### How the sampling rule changed the result

The study sampler applied all 73 high-confidence proposals from its initial survey of the parent at once. It returned one 73-edit sequence scoring **2.75224**. Drawing exactly five proposals from that survey gave 1,000 distinct sequences averaging **4.07475**. Both procedures used proposals from the original parent. Training queried the model again after every edit.

For an equal-budget comparison, I took the top 73 proposals at distinct positions from each model and scored all **15,020,334** five-edit combinations per pool. I also sampled the same 1,000 distinct combination ranks from each pool.

<!-- search:start -->

| Model | Full pool mean | Random 1,000 mean | Best of 1,000 | Exhaustive best |
| --- | ---: | ---: | ---: | ---: |
| SFT | 4.03388 | 4.03436 | 4.17867 | 4.21298 |
| Released PPO | 4.04979 | 4.05149 | 4.18092 | 4.21221 |
| Extended PPO | 4.07511 | 4.07603 | 4.19339 | 4.21298 |

<!-- search:end -->

PPO improved the pool average and the best of 1,000 random draws. Exhaustive scoring gave SFT and PPO **the same top ten in the same order**. These are computational predictions. [Full sampling comparisons](docs/reproduction.md#evaluation-protocols) · [Ranked results](results/extension/search/)

## GPU performance

I batched the 100 independent reward models on one RTX A6000. I measured ESM-2 forward throughput separately, holding the workload fixed at 1,024 inputs. Batch 512 reduced median time from **33.75 seconds to 3.66 seconds** compared with batch 1, a **9.21×** speedup for the forward pass. Doubling the batch again gave essentially the same throughput. [Timing data and methodology](docs/performance.md)

![Measured ESM-2 forward throughput for eleven batch sizes on the same 1,024 inputs](results/figures/throughput.png)

## Verify the results

From a fresh checkout with [uv](https://docs.astral.sh/uv/), run the CPU checks against the saved predictions. No GPU or model download is required.

```sh
uv run --locked --python 3.11 python -m evaluation
```

[Reproduction guide](docs/reproduction.md) · [Hyperparameter sources](docs/hyperparameters.md) · [Tests](tests/) · [GPU launch and monitoring](infrastructure/)

## Limitations

The authors’ trained judge, intermediate SFT weights and serialized training masks were unavailable. I reconstructed those stages and reused the archived teaching panel. The published laboratory comparison omitted an SFT-only arm. I checked the published measurements against the authors’ workbook. The extension has one training seed and no new laboratory measurements.
