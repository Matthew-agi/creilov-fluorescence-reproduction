# Did the two PPO updates improve on supervised fine-tuning?

**We could reproduce a gain as large as the paper’s in one run. We could also reproduce a loss of the same size.** The only run that beat supervised fine-tuning (SFT) after both updates returned the same sequence in all 1,000 draws.

We investigated two questions. How much did the result depend on the training seed? Why did a faster implementation produce a much larger weight update from the same starting checkpoint?

## Training variation

We ran the authors’ archived PPO code from a common reconstructed SFT checkpoint. The first update used two rollouts and the second used three. We evaluated the exponential moving average (EMA) after each update with the same batched study sampler, evaluation seed 7028 and 100 frozen predictors. All draws in this table had exactly five edits. Each cell averages the median predicted log fluorescence per sequence, counting repeated draws.

| Training seed | After update 1 | After update 2 | Final change from SFT | Distinct final sequences / 1,000 |
| --- | ---: | ---: | ---: | ---: |
| [SFT baseline](../clipping-mask-v1/eval-comparison/sft-optimizer/evaluation/sft-5mut-n1000) | 4.19470 | 4.19470 | — | 567 |
| [2549](seed-2549/) | 4.19381 | 4.19441 | −0.00029 | 538 |
| [2550](seed-2550/) | 4.19512 | 4.21053 | +0.01583 | 1 |
| [2551](seed-2551/) | 4.19497 | 4.17849 | −0.01622 | 998 |

The independent observations for training variability are the **three training runs**. All three share the same SFT weights and reward ensemble. The intervals below use a one-sample Student’s t test on the three differences from SFT with two degrees of freedom. With three runs, these intervals are sensitive to distributional assumptions.

| Checkpoint | Mean change | Between-seed SD | 95% interval for mean change | Two-sided p |
| --- | ---: | ---: | ---: | ---: |
| Update 1 | −0.00007 | 0.00071 | [−0.00184, +0.00170] | 0.878 |
| Update 2 | −0.00023 | 0.01602 | [−0.04002, +0.03957] | 0.983 |

The second update increased the spread across seeds. The interval includes both a meaningful improvement and a meaningful regression. These results leave the average effect uncertain. We did not run a randomized-reward or random-weight control.

### How much can sampling alone explain?

The paper reports a change from 4.184 to 4.199 on 100 draws per model. To estimate sampling variation at that budget, we drew two independent groups of 100 scores with replacement from our 1,000 SFT scores and subtracted their means. Across 200,000 comparisons, the central 95% fell between −0.00406 and +0.00405. None reached an absolute gap of 0.014, the lower bound implied by rounding the two published means to three decimals. [Supplementary Table 11](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf)

The paper’s +0.015 exceeds the sampling variation we observed for a fixed SFT model. It is comparable to the 0.01602 standard deviation across our retrained PPO policies. This bootstrap describes our SFT distribution. The authors’ intermediate SFT checkpoint and repeated training seeds were unavailable for that comparison.

### What feedback did PPO receive?

The [archived settings](../../reference/ppo-650m-v12.yaml) assign the best sequence’s relative score to every action in the batch. For a fixed batch and a positive, detached total reward, that scalar factors out of the clipped objective. It changes the scale of the policy gradient while preserving its direction. The lower-scoring trajectory receives the same scalar as the higher-scoring trajectory. This is a property of the objective. The effect of replacing the reward on the complete training run remains unmeasured.

## Why the optimized run diverged

The fast implementation returned one eight-edit sequence in 1,000 draws. We compared the first **raw** policy update with the same SFT parent before looking at the final EMA scores. All four runs used training seed 2549. The two archived runs shared the same runner, PPO source and configuration hashes. The only experimental change within that pair was the autocast weight cache setting.

| Implementation | Cache setting | Tensors changed / 27 | First update L2 norm | Cosine to optimized default | Mean after both updates | Actual edits |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Archived | On throughout | 11 | 0.510608 | 0.0441 | 4.19441 | 5 |
| Archived | Off throughout | 27 | 11.573473 | 0.9957 | — | — |
| Optimized | Off during replay | 27 | 11.573489 | 1.0000 | 3.99885 | 8 |
| Optimized | On during replay | 27 | 11.573358 | 0.9048 | 3.98061 | 8 |

The archived cache-off run stopped after saving its first checkpoint. That checkpoint isolates the first-update discrepancy. It cannot establish the final score. The two optimized scores describe eight-edit outputs and fall outside the five-edit comparison. [Recorded checkpoint comparisons](first-update.csv)

The original archived run updated ten normalization tensors and the output bias, covering 12,833 elements. Turning off the cache brought all 27 selected tensors into the update, covering 27,879,713 elements. The first update became 22.7 times larger. Its direction nearly matched the optimized default. Changing gradient clipping scope alone in the optimized path produced identical first-update weights.

### Why the two cache switches behaved differently

On an RTX A6000 with PyTorch 2.6.0 and CUDA 12.4, we tested a small linear layer followed by layer normalization. A forward pass with gradients disabled populated the mixed-precision weight cache. Reusing those copies left the linear layer disconnected from the gradient calculation. The normalization parameters still had gradients.

| Isolated test after the initial forward pass | Linear layer received gradients |
| --- | --- |
| Cache enabled, ordinary backward | No |
| Cache disabled, ordinary backward | Yes |
| Cache enabled, one checkpoint replay | No |
| Cache enabled, two checkpoint replays | Yes |
| Two replays with worker cache clearing suppressed | No |
| Two replays after restoring cache clearing | Yes |

PyTorch shares cached weights across threads and tracks autocast nesting per thread. The first replay on the backward worker reused disconnected weights. Exiting that replay cleared the cache, so the second replay created new copies with gradient tracking. This explains why enabling the cache inside the optimized replay still updated all 27 tensors. The authors’ original runtime is unknown. [PyTorch cache implementation](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/autocast_mode.cpp#L34-L44) · [Context exit](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/amp/autocast_mode.py#L357-L360) · [Replay implementation](../../fast_policy.py#L171)

## Verify the evidence

Run `uv run --locked python analysis/ppo_audit.py --check` from the repository root. The [analysis](../../analysis/ppo_audit.py) recalculates the [seed statistics and bootstrap](summary.json) from six EMA prediction files and the SFT baseline on CPU. Each draw directory includes its checkpoint hash and evaluation seed. The checkpoint comparisons and isolated GPU observations are recorded measurements. Recomputing those requires the original remote weights or GPU runtime.
